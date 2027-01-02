//! The JIR-R interpreter: evaluates a [`Func`] with every SSA value and every cell a heap object.

use std::collections::BTreeMap;

use mires_jir_ssa::repr::{
    BlockTarget, CellId, Func, Op, OpKind, Proj, RBlockId, RCallee, RTerm, Root, ValueId,
};
use mires_object::index_vec::IndexVec;
use mires_object::jir::interns::{Interns, StrId};
use mires_object::jir::semantic::{DirectItemRef, DropGlue, TypeId};
use mires_object::jir::types::TypeTable;

use super::eval;
use super::heap::{
    Heap, HeapSlot, NavMode, Navigated, NavigatedPlace, PathStep, PlaceRef, WritePath,
};
use super::value::{HeapId, Location, Step, Value};
use super::{Budget, Event, Hooks, Outcome, Trap};

/// Evaluates `func` with `args` bound to its parameters.
pub fn run_func(
    func: &Func,
    table: &TypeTable,
    interns: &Interns,
    args: Vec<Value>,
    hooks: &Hooks<'_>,
) -> Outcome {
    let mut heap = Heap::new();
    let tracked: Vec<Value> = args
        .iter()
        .filter(|arg| matches!(arg, Value::Ptr(_) | Value::Slice { .. } | Value::Dyn { .. }))
        .cloned()
        .collect();
    let (ret, trace) = {
        let mut interpreter = ReprInterpreter::new(func, table, interns, hooks, &mut heap);
        let ret = interpreter.run(args);
        (ret, interpreter.trace)
    };
    Outcome {
        ret,
        trace,
        pointees: super::pointee_snapshots(&tracked, &heap),
    }
}

/// Where a suspended caller resumes after a direct or indirect callee returns or unwinds.
enum CallSite {
    /// Plain op call: resume at `next_op` inside `block`; unwind propagates to enclosing callers.
    Plain { block: RBlockId, next_op: usize },
    /// `RTerm::Invoke` terminator: branch to `normal` on return or `unwind` on catchable trap.
    Invoke {
        normal: BlockTarget,
        unwind: BlockTarget,
    },
}

/// Per-invocation execution state of one active JIR-R function frame.
struct Frame<'a> {
    func: &'a Func,
    /// The heap slot of each value, once defined on the current path.
    values: IndexVec<ValueId, Option<HeapId>>,
    /// The heap object of each cell, once allocated.
    cells: IndexVec<CellId, Option<HeapId>>,
    pending_unwind: Option<Trap>,
}

impl<'a> Frame<'a> {
    fn new(func: &'a Func) -> Self {
        Self {
            func,
            values: IndexVec::from_elem(None, func.values.len()),
            cells: IndexVec::from_elem(None, func.cells.len()),
            pending_unwind: None,
        }
    }
}

/// A suspended caller frame waiting for a direct or indirect callee to return or unwind.
/// Frames live on the interpreter heap rather than the host call stack.
struct SuspendedCaller<'a> {
    frame: Frame<'a>,
    result: Option<ValueId>,
    callee: DirectItemRef,
    args: Vec<Value>,
    site: CallSite,
}

/// Where execution is currently positioned inside the active [`Frame`].
enum ExecCursor {
    /// Entering `block` with edge arguments (`incoming`) and an optional invoke return value to
    /// define right after binding block parameters.
    EnterBlock {
        block: RBlockId,
        incoming: Vec<Value>,
        invoke_result: Option<(ValueId, Value)>,
    },
    /// Executing `plain_ops[next_op]` (or the block terminator once `next_op == plain_ops.len()`).
    AtOp { block: RBlockId, next_op: usize },
}

/// Resolved target of a call op before looking up a callee body or hook.
enum CallTarget {
    Direct(DirectItemRef),
    Indirect(StrId),
}

impl CallTarget {
    fn link_name(&self) -> StrId {
        match self {
            Self::Direct(direct) => direct.link_name,
            Self::Indirect(link_name) => *link_name,
        }
    }

    fn into_direct_ref(self, resolved_func: &Func) -> DirectItemRef {
        match self {
            Self::Direct(direct) => direct,
            Self::Indirect(link_name) => DirectItemRef {
                item: resolved_func.item,
                link_name,
            },
        }
    }
}

/// Result of executing one block terminator step inside the run loop.
enum TermStep {
    Continue(ExecCursor),
    Return(Value),
    Unwind(Trap),
}

/// The JIR-R evaluator over a caller-owned heap.
pub struct ReprInterpreter<'a> {
    frame: Frame<'a>,
    table: &'a TypeTable,
    interns: &'a Interns,
    hooks: &'a Hooks<'a>,
    heap: &'a mut Heap,
    budget: Budget,
    callees: Option<&'a BTreeMap<StrId, &'a Func>>,
    pub trace: Vec<Event>,
}

impl<'a> ReprInterpreter<'a> {
    pub fn new(
        func: &'a Func,
        table: &'a TypeTable,
        interns: &'a Interns,
        hooks: &'a Hooks<'a>,
        heap: &'a mut Heap,
    ) -> Self {
        Self {
            frame: Frame::new(func),
            table,
            interns,
            hooks,
            heap,
            budget: Budget {
                remaining: hooks.step_limit,
            },
            trace: Vec::new(),
            callees: None,
        }
    }

    /// Execute direct callees over the same heap and step budget instead of calling the hook.
    /// Every function must use this interpreter's type and intern tables. Missing callees and
    /// calls beyond 128 nested frames trap rather than fabricate a result.
    pub fn with_callees(mut self, callees: &'a BTreeMap<StrId, &'a Func>) -> Self {
        self.callees = Some(callees);
        self
    }

    fn slot(&self, v: ValueId) -> Result<HeapId, Trap> {
        self.frame
            .values
            .get(v)
            .copied()
            .flatten()
            .ok_or(Trap::Malformed("use of an undefined value"))
    }

    fn ty(&self, v: ValueId) -> Result<TypeId, Trap> {
        self.frame
            .func
            .ty(v)
            .ok_or(Trap::Malformed("use of a missing value"))
    }

    fn read(&self, v: ValueId) -> Result<Value, Trap> {
        let value = self.heap.read(&Location::root(self.slot(v)?))?;
        if matches!(value, Value::Undef) {
            return Err(Trap::Ub("read of an undefined value"));
        }
        Ok(value)
    }

    fn read_many(&self, values: &[ValueId]) -> Result<Vec<Value>, Trap> {
        values.iter().map(|v| self.read(*v)).collect()
    }

    fn define(&mut self, v: ValueId, value: Value) -> Result<(), Trap> {
        let slot = self
            .frame
            .values
            .get_mut(v)
            .ok_or(Trap::Malformed("definition of a missing value"))?;
        // A block re-entered in a loop redefines its values: give each definition fresh storage
        // so a pointer taken in an earlier iteration keeps naming that iteration's value.
        *slot = Some(self.heap.alloc(value));
        Ok(())
    }

    fn cell(&self, c: CellId) -> Result<HeapId, Trap> {
        self.frame
            .cells
            .get(c)
            .copied()
            .flatten()
            .ok_or(Trap::Ub("use of an unallocated cell"))
    }

    fn steps(&self, path: &[Proj]) -> Result<Vec<PathStep>, Trap> {
        path.iter()
            .map(|proj| {
                Ok(match proj {
                    Proj::Deref => PathStep::Deref,
                    Proj::Field { field, .. } => PathStep::Field { field: *field },
                    Proj::Index(v) => {
                        let index = self
                            .read(*v)?
                            .as_int()
                            .ok_or(Trap::Ub("non-integer index"))?;
                        if index < 0 {
                            return Err(Trap::Ub("negative index"));
                        }
                        PathStep::Index(index as u64)
                    }
                    Proj::ConstantIndex {
                        offset,
                        min_length,
                        from_end,
                    } => PathStep::ConstantIndex {
                        offset: *offset,
                        min_length: *min_length,
                        from_end: *from_end,
                    },
                    Proj::Subslice { from, to, from_end } => PathStep::Subslice {
                        from: *from,
                        to: *to,
                        from_end: *from_end,
                    },
                    Proj::Downcast { variant } => PathStep::Downcast { variant: *variant },
                })
            })
            .collect()
    }

    fn navigate(&self, root: &Root, path: &[Proj], mode: NavMode) -> Result<Navigated, Trap> {
        let (heap, ty) = match root {
            Root::Value(v) => (self.slot(*v)?, self.ty(*v)?),
            Root::Cell(c) => (
                self.cell(*c)?,
                self.frame
                    .func
                    .cells
                    .get(*c)
                    .ok_or(Trap::Malformed("use of a missing cell"))?
                    .ty,
            ),
        };
        let steps = self.steps(path)?;
        self.heap.navigate(
            PlaceRef::Loc(Location::root(heap)),
            ty,
            steps,
            self.table,
            mode,
        )
    }

    /// The mutable storage of value `base`, downcast to `variant` when given, at field `field`.
    fn field_slot(
        &mut self,
        base: ValueId,
        variant: Option<u32>,
        field: u32,
    ) -> Result<HeapSlot<'_>, Trap> {
        let ty = self.ty(base)?;
        let heap = self.slot(base)?;
        let path = WritePath::root(heap).child(Step::Field(field), Some((ty, variant)));
        self.heap.slot_for_write(&path, self.table)
    }

    fn define_result(&mut self, op: &Op, value: Value) -> Result<(), Trap> {
        let result = op
            .result
            .ok_or(Trap::Malformed("value op without a result"))?;
        self.define(result, value)
    }

    fn op(&mut self, op: &Op) -> Result<(), Trap> {
        match &op.kind {
            OpKind::Const(tree) => {
                let ty = self.ty(op.result.ok_or(Trap::Malformed("Const without a result"))?)?;
                let value = eval::const_tree(tree, ty, self.table, self.interns)?;
                self.define_result(op, value)
            }
            OpKind::Copy(v) | OpKind::Move(v) => {
                let value = self.read(*v)?;
                self.define_result(op, value)
            }
            OpKind::Binary { op: bin, l, r, ty } => {
                let result_ty = self.ty(op
                    .result
                    .ok_or(Trap::Malformed("Binary without a result"))?)?;
                let l = self.read(*l)?;
                let r = self.read(*r)?;
                let value = eval::binary(*bin, &l, &r, *ty, result_ty, self.table)?;
                self.define_result(op, value)
            }
            OpKind::Unary { op: un, v, .. } => {
                let v = self.read(*v)?;
                let value = eval::unary(*un, &v)?;
                self.define_result(op, value)
            }
            OpKind::Cast { kind, v, to, .. } => {
                let v = self.read(*v)?;
                let value = eval::cast(*kind, &v, *to, self.table, self.heap)?;
                self.define_result(op, value)
            }
            OpKind::Aggregate {
                ty,
                variant,
                active_field,
                fields,
            } => {
                let value = self.eval_aggregate(*ty, *variant, *active_field, fields)?;
                self.define_result(op, value)
            }
            OpKind::Repeat { v, count } => {
                let value = self.read(*v)?;
                let ty = self.ty(op
                    .result
                    .ok_or(Trap::Malformed("Repeat without a result"))?)?;
                self.define_result(
                    op,
                    Value::Aggregate {
                        ty,
                        variant: 0,
                        fields: vec![value; *count as usize],
                    },
                )
            }
            OpKind::Field {
                base,
                variant,
                field,
            } => {
                let value = self.eval_field(*base, *variant, *field)?;
                self.define_result(op, value)
            }
            OpKind::SetField {
                base,
                variant,
                field,
                v,
            } => {
                let value = self.read(*v)?;
                self.field_slot(*base, *variant, *field)?.set(value);
                Ok(())
            }
            OpKind::Discriminant(base) => {
                let value = self.read(*base)?;
                let ty = self.ty(op
                    .result
                    .ok_or(Trap::Malformed("Discriminant without a result"))?)?;
                let discr = eval::discriminant(&value, ty, self.table)?;
                self.define_result(op, discr)
            }
            OpKind::SetDiscriminant { base, variant } => {
                let ty = self.ty(*base)?;
                let heap = self.slot(*base)?;
                let mut slot = self.heap.slot(&Location::root(heap))?;
                eval::set_discriminant(&mut slot, *variant, ty, self.table)
            }
            OpKind::CellAlloc(cell) => {
                let heap = self.heap.alloc_uninit();
                *self
                    .frame
                    .cells
                    .get_mut(*cell)
                    .ok_or(Trap::Malformed("alloc of a missing cell"))? = Some(heap);
                Ok(())
            }
            OpKind::CellLoad(cell) => {
                let value = self.heap.read(&Location::root(self.cell(*cell)?))?;
                if matches!(value, Value::Undef) {
                    return Err(Trap::Ub("load of an uninitialized cell"));
                }
                self.define_result(op, value)
            }
            OpKind::CellStore { cell, v } => {
                let value = self.read(*v)?;
                let heap = self.cell(*cell)?;
                self.heap.write(&Location::root(heap), value)
            }
            OpKind::BorrowView { root, path, .. } | OpKind::RawView { root, path, .. } => {
                let value = self.eval_view(root, path, op.result)?;
                self.define_result(op, value)
            }
            OpKind::SliceView { ptr, len } => {
                let value = self.eval_slice_view(*ptr, *len)?;
                self.define_result(op, value)
            }
            OpKind::Deref(ptr) => {
                let pointer = self.read(*ptr)?;
                if let Value::Dyn { data, .. } = pointer {
                    return self.define_result(op, Value::Ptr(data));
                }
                let place = Heap::place_of(&pointer)?;
                let value = self.heap.read_place(&place)?;
                if matches!(value, Value::Undef) {
                    return Err(Trap::Ub("read of uninitialized storage"));
                }
                self.define_result(op, value)
            }
            OpKind::StoreThrough { ptr, v } => {
                let value = self.read(*v)?;
                let pointer = self.read(*ptr)?;
                let PlaceRef::Loc(location) = Heap::place_of(&pointer)? else {
                    return Err(Trap::Ub("store through an unsized pointer"));
                };
                self.heap.write(&location, value)
            }
            OpKind::Call { callee, args, .. } => self.eval_call(callee, args, op.result),
            OpKind::Intrinsic {
                name, types, args, ..
            } => self.eval_intrinsic(*name, types, args, op.result),
            OpKind::Host { .. } => Err(Trap::Unsupported("host operation")),
            OpKind::Drop { root, path, glue } => self.eval_drop(root, path, *glue),
            OpKind::Assert {
                cond,
                expected,
                msg,
                ..
            } => {
                let cond = self
                    .read(*cond)?
                    .as_bool()
                    .ok_or(Trap::Ub("assert on a non-bool"))?;
                if cond != *expected {
                    return Err(Trap::Assert(eval::assert_kind(msg)));
                }
                Ok(())
            }
            // A spill register is a module-scope `let` the flat call ABI writes; the interpreter
            // runs one function on its own heap and has nowhere to put one.
            OpKind::SpillRead(_) | OpKind::SpillWrite { .. } => {
                Err(Trap::Unsupported("spill register"))
            }
            OpKind::NativeMap(_) => Err(Trap::Unsupported("native map op")),
            OpKind::NativeRc(_) => Err(Trap::Unsupported("native rc op")),
            OpKind::NativeVec(_) => Err(Trap::Unsupported("native vec op")),
            OpKind::SoaVec(_) => Err(Trap::Unsupported("soa vec op")),
            OpKind::VtableEq { fat, vtable } => {
                let fat_val = self.read(*fat)?;
                let value = eval::vtable_eq(&fat_val, *vtable)?;
                self.define_result(op, value)
            }
        }
    }

    fn eval_aggregate(
        &self,
        ty: TypeId,
        variant: u32,
        active_field: Option<u32>,
        fields: &[ValueId],
    ) -> Result<Value, Trap> {
        let values = self.read_many(fields)?;
        match active_field {
            Some(active) => {
                let mut union = super::heap::fresh_aggregate(ty, 0, self.table)?;
                if let Value::Aggregate { fields: slots, .. } = &mut union {
                    let slot = slots
                        .get_mut(active as usize)
                        .ok_or(Trap::Malformed("union active field out of range"))?;
                    *slot = values.into_iter().next().unwrap_or(Value::Unit);
                }
                Ok(union)
            }
            None => Ok(Value::Aggregate {
                ty,
                variant,
                fields: values,
            }),
        }
    }

    fn eval_field(&self, base: ValueId, variant: Option<u32>, field: u32) -> Result<Value, Trap> {
        let value = self.read(base)?;
        let Value::Aggregate {
            variant: active,
            fields,
            ..
        } = value
        else {
            return Err(Trap::Ub("field of a non-aggregate"));
        };
        if variant.is_some_and(|v| v != active) {
            return Err(Trap::Ub("downcast to an inactive variant"));
        }
        let value = fields
            .into_iter()
            .nth(field as usize)
            .ok_or(Trap::Ub("field out of range"))?;
        if matches!(value, Value::Undef) {
            return Err(Trap::Ub("read of an uninitialized field"));
        }
        Ok(value)
    }

    fn eval_view(
        &mut self,
        root: &Root,
        path: &[Proj],
        result: Option<ValueId>,
    ) -> Result<Value, Trap> {
        let navigated = self.navigate(root, path, NavMode::WriteOrBorrow)?;
        if let NavigatedPlace::Loc(write_path) = &navigated.place {
            if write_path.has_creatable_steps() {
                self.heap.slot_for_write(write_path, self.table)?;
            }
        }
        let addr = navigated.place.address_of();
        // When a thin pointer (`*const T` / `&T`) is taken directly from a slice place
        // (e.g. `slice.as_ptr()` lowered as `RawView(source, [Deref]) : *const T`),
        // decay `Value::Slice { buf, off, .. }` to its element pointer `buf[off]`.
        // Preserve `Value::Slice` when the projection ends in `Proj::Subslice` (e.g.
        // `&mut [T; K]` from `[_, rest @ ..]` on an array), because the subslice still
        // represents a contiguous view of length `K` rather than element `buf[off]`.
        Ok(match addr {
            Value::Slice { buf, off, .. }
                if !matches!(path.last(), Some(Proj::Subslice { .. }))
                    && result
                        .and_then(|v| self.frame.func.ty(v))
                        .is_some_and(|ty| is_thin_ptr_ty(ty, self.table)) =>
            {
                Value::Ptr(buf.child(Step::Index(off)))
            }
            other => other,
        })
    }

    fn eval_slice_view(&self, ptr: ValueId, len: ValueId) -> Result<Value, Trap> {
        let len = self
            .read(len)?
            .as_int()
            .ok_or(Trap::Ub("non-integer slice length"))?;
        if len < 0 {
            return Err(Trap::Ub("negative slice length"));
        }
        match self.read(ptr)? {
            Value::Slice { buf, off, .. } => Ok(Value::Slice {
                buf,
                off,
                len: len as u64,
            }),
            Value::Ptr(location) => match location.path.last() {
                Some(Step::Index(index)) => {
                    let mut buf = location.clone();
                    buf.path.pop();
                    Ok(Value::Slice {
                        buf,
                        off: *index,
                        len: len as u64,
                    })
                }
                _ => Ok(Value::Slice {
                    buf: location,
                    off: 0,
                    len: len as u64,
                }),
            },
            _ => Err(Trap::Unsupported("slice view of a non-pointer")),
        }
    }

    fn resolve_call_target(&self, callee: &RCallee) -> Result<Option<CallTarget>, Trap> {
        match *callee {
            RCallee::Direct { item, link_name } => {
                Ok(Some(CallTarget::Direct(DirectItemRef { item, link_name })))
            }
            RCallee::Indirect { function, .. } => match self.read(function)? {
                Value::Fn(link_name) => Ok(Some(CallTarget::Indirect(link_name))),
                _ => Err(Trap::Unsupported("indirect call on non-function value")),
            },
            RCallee::Foreign { .. }
            | RCallee::Virtual { .. }
            | RCallee::Runtime { .. }
            | RCallee::Nop => Ok(None),
        }
    }

    fn eval_call(
        &mut self,
        callee: &RCallee,
        args: &[ValueId],
        result: Option<ValueId>,
    ) -> Result<(), Trap> {
        let arg_vals = self.read_many(args)?;
        let returned = match *callee {
            RCallee::Direct { item, link_name } => {
                let direct = DirectItemRef { item, link_name };
                let call_res = (self.hooks.call)(&direct, arg_vals.clone());
                self.trace.push(Event::Call {
                    callee: direct,
                    args: arg_vals,
                    result: call_res.clone(),
                });
                call_res?
            }
            RCallee::Indirect { function, .. } => match self.read(function)? {
                Value::Fn(_) => {
                    return Err(Trap::Unsupported("indirect call without callee table"));
                }
                _ => return Err(Trap::Unsupported("indirect call on non-function value")),
            },
            RCallee::Nop => Value::Unit,
            RCallee::Runtime { .. } => return Err(Trap::Unsupported("runtime member call")),
            RCallee::Foreign { .. } => return Err(Trap::Unsupported("foreign call")),
            RCallee::Virtual { .. } => return Err(Trap::Unsupported("virtual call")),
        };
        match result {
            Some(r) => self.define(r, returned),
            None => Ok(()),
        }
    }

    fn eval_intrinsic(
        &mut self,
        name: StrId,
        types: &[TypeId],
        args: &[ValueId],
        result: Option<ValueId>,
    ) -> Result<(), Trap> {
        let sym = self
            .interns
            .str(name)
            .ok_or(Trap::Malformed("intrinsic names a missing string"))?;
        let arg_vals = self.read_many(args)?;
        let result_ty = result.map(|r| self.ty(r)).transpose()?;
        let value = eval::intrinsic(sym, types, &arg_vals, result_ty, self.table, self.heap)?;
        match result {
            Some(r) => self.define(r, value),
            None => Ok(()),
        }
    }

    fn eval_drop(&mut self, root: &Root, path: &[Proj], glue: DropGlue) -> Result<(), Trap> {
        if !matches!(glue, DropGlue::None) {
            let navigated = self.navigate(root, path, NavMode::WriteOrBorrow)?;
            let value = self
                .heap
                .read_place(&navigated.place.to_place_ref())
                .unwrap_or(Value::Undef);
            self.trace.push(Event::Drop {
                ty: navigated.ty,
                value: value.clone(),
            });
            if let Some(drop) = self.hooks.drop {
                drop(navigated.ty, &value)?;
            }
        }
        Ok(())
    }

    fn resolve_direct_call(&self, op: &Op) -> Result<Option<ResolvedCall<'a>>, Trap> {
        let Some(callees) = self.callees else {
            return Ok(None);
        };
        let OpKind::Call { callee, args, .. } = &op.kind else {
            return Ok(None);
        };
        let target = match callee {
            RCallee::Direct { .. } => self.resolve_call_target(callee)?,
            RCallee::Indirect { function, .. } => match self.read(*function)? {
                Value::Fn(link_name) => Some(CallTarget::Indirect(link_name)),
                _ => return Ok(None),
            },
            _ => return Ok(None),
        };
        let Some(target) = target else {
            return Ok(None);
        };
        let func = *callees
            .get(&target.link_name())
            .ok_or_else(|| Trap::Hook("callee body unavailable".to_owned()))?;
        let arg_vals = self.read_many(args)?;
        if arg_vals.len() != func.params().len() {
            return Err(Trap::Malformed(
                "argument count differs from the parameter count",
            ));
        }
        let callee_ref = target.into_direct_ref(func);
        Ok(Some((callee_ref, func, arg_vals)))
    }

    fn push_caller_frame(
        &mut self,
        callers: &mut Vec<SuspendedCaller<'a>>,
        (callee_ref, callee_func, arg_vals): ResolvedCall<'a>,
        result: Option<ValueId>,
        site: CallSite,
    ) -> Result<ExecCursor, Trap> {
        if callers.len() == 128 {
            return Err(Trap::Unsupported("direct-call depth limit"));
        }
        let suspended = std::mem::replace(&mut self.frame, Frame::new(callee_func));
        callers.push(SuspendedCaller {
            frame: suspended,
            result,
            callee: callee_ref,
            args: arg_vals.clone(),
            site,
        });
        Ok(ExecCursor::EnterBlock {
            block: RBlockId(0),
            incoming: arg_vals,
            invoke_result: None,
        })
    }

    fn step_terminator(
        &mut self,
        term: &RTerm,
        callers: &mut Vec<SuspendedCaller<'a>>,
    ) -> Result<TermStep, Trap> {
        match term {
            RTerm::Goto(target) => Ok(TermStep::Continue(ExecCursor::EnterBlock {
                block: target.block,
                incoming: self.read_many(&target.args)?,
                invoke_result: None,
            })),
            RTerm::Switch {
                scrut,
                cases,
                default,
                ..
            } => {
                let bits = self
                    .read(*scrut)?
                    .as_switch_bits()
                    .ok_or(Trap::Ub("switch on a non-integer"))?;
                let next = cases
                    .iter()
                    .find(|case| case.value == bits)
                    .map_or(default, |case| &case.target);
                Ok(TermStep::Continue(ExecCursor::EnterBlock {
                    block: next.block,
                    incoming: self.read_many(&next.args)?,
                    invoke_result: None,
                }))
            }
            RTerm::Return(v) => {
                let returned = match v {
                    Some(v) => self.read(*v)?,
                    None => eval::zero_sized(self.frame.func.sig.result, self.table)?,
                };
                let Some(caller) = callers.pop() else {
                    return Ok(TermStep::Return(returned));
                };
                self.frame = caller.frame;
                self.trace.push(Event::Call {
                    callee: caller.callee,
                    args: caller.args,
                    result: Ok(returned.clone()),
                });
                let cursor = match caller.site {
                    CallSite::Invoke { normal, .. } => ExecCursor::EnterBlock {
                        block: normal.block,
                        incoming: self.read_many(&normal.args)?,
                        invoke_result: caller.result.map(|r| (r, returned)),
                    },
                    CallSite::Plain {
                        block: caller_block,
                        next_op: caller_next_op,
                    } => {
                        if let Some(result) = caller.result {
                            self.define(result, returned)?;
                        }
                        ExecCursor::AtOp {
                            block: caller_block,
                            next_op: caller_next_op,
                        }
                    }
                };
                Ok(TermStep::Continue(cursor))
            }
            RTerm::Invoke { op, normal, unwind } => {
                if let Some(resolved) = self.resolve_direct_call(op)? {
                    let cursor = self.push_caller_frame(
                        callers,
                        resolved,
                        op.result(),
                        CallSite::Invoke {
                            normal: normal.clone(),
                            unwind: unwind.clone(),
                        },
                    )?;
                    return Ok(TermStep::Continue(cursor));
                }
                match self.op(op) {
                    Ok(()) => Ok(TermStep::Continue(ExecCursor::EnterBlock {
                        block: normal.block,
                        incoming: self.read_many(&normal.args)?,
                        invoke_result: None,
                    })),
                    Err(trap) if is_catchable_unwind(&trap) => {
                        self.frame.pending_unwind = Some(trap);
                        Ok(TermStep::Continue(ExecCursor::EnterBlock {
                            block: unwind.block,
                            incoming: self.read_many(&unwind.args)?,
                            invoke_result: None,
                        }))
                    }
                    Err(trap) => Err(trap),
                }
            }
            RTerm::Unreachable => Err(Trap::Unreachable),
            RTerm::Throw(val_opt) => Ok(TermStep::Unwind(match val_opt {
                None => self.frame.pending_unwind.take().unwrap_or(Trap::Unwind),
                Some(_) => Trap::Unwind,
            })),
        }
    }

    fn unwind_callers(
        &mut self,
        callers: &mut Vec<SuspendedCaller<'a>>,
        unwind_trap: Trap,
    ) -> Result<ExecCursor, Trap> {
        while let Some(caller) = callers.pop() {
            self.trace.push(Event::Call {
                callee: caller.callee,
                args: caller.args,
                result: Err(unwind_trap.clone()),
            });
            self.frame = caller.frame;
            if let CallSite::Invoke { unwind, .. } = caller.site {
                self.frame.pending_unwind = Some(unwind_trap);
                return Ok(ExecCursor::EnterBlock {
                    block: unwind.block,
                    incoming: self.read_many(&unwind.args)?,
                    invoke_result: None,
                });
            }
        }
        Err(unwind_trap)
    }

    /// Runs the function to its return, executing `RTerm::Invoke` unwinding and cleanup paths.
    pub fn run(&mut self, args: Vec<Value>) -> Result<Value, Trap> {
        if args.len() != self.frame.func.params().len() {
            return Err(Trap::Malformed(
                "argument count differs from the parameter count",
            ));
        }
        self.frame.pending_unwind = None;
        let mut callers: Vec<SuspendedCaller<'a>> = Vec::new();
        let outcome = (|| {
            let mut cursor = ExecCursor::EnterBlock {
                block: RBlockId(0),
                incoming: args,
                invoke_result: None,
            };
            loop {
                let (block, next_op) = match cursor {
                    ExecCursor::EnterBlock {
                        block,
                        incoming,
                        invoke_result,
                    } => {
                        let current = self
                            .frame
                            .func
                            .blocks
                            .get(block)
                            .ok_or(Trap::Malformed("terminator names a missing block"))?;
                        if current.params.len() != incoming.len() {
                            return Err(Trap::Malformed(
                                "edge argument count differs from the parameters",
                            ));
                        }
                        for (param, value) in current.params.iter().zip(incoming) {
                            self.define(*param, value)?;
                        }
                        if let Some((res_id, res_val)) = invoke_result {
                            self.define(res_id, res_val)?;
                        }
                        (block, 0)
                    }
                    ExecCursor::AtOp { block, next_op } => (block, next_op),
                };

                let current = self
                    .frame
                    .func
                    .blocks
                    .get(block)
                    .ok_or(Trap::Malformed("terminator names a missing block"))?;

                let unwind_trap = if let Some(op) = current.plain_ops.get(next_op) {
                    self.budget.step()?;
                    if let Some(resolved) = self.resolve_direct_call(op)? {
                        cursor = self.push_caller_frame(
                            &mut callers,
                            resolved,
                            op.result,
                            CallSite::Plain {
                                block,
                                next_op: next_op + 1,
                            },
                        )?;
                        continue;
                    }
                    match self.op(op) {
                        Ok(()) => {
                            cursor = ExecCursor::AtOp {
                                block,
                                next_op: next_op + 1,
                            };
                            continue;
                        }
                        Err(trap) if is_catchable_unwind(&trap) => trap,
                        Err(trap) => return Err(trap),
                    }
                } else {
                    self.budget.step()?;
                    match self.step_terminator(&current.term, &mut callers)? {
                        TermStep::Continue(next) => {
                            cursor = next;
                            continue;
                        }
                        TermStep::Return(value) => return Ok(value),
                        TermStep::Unwind(trap) => trap,
                    }
                };

                cursor = self.unwind_callers(&mut callers, unwind_trap)?;
            }
        })();
        if let Err(trap) = &outcome {
            for caller in callers.iter().rev() {
                self.trace.push(Event::Call {
                    callee: caller.callee,
                    args: caller.args.clone(),
                    result: Err(trap.clone()),
                });
            }
        }
        if let Some(root) = callers.into_iter().next() {
            self.frame = root.frame;
        }
        outcome
    }
}

type ResolvedCall<'a> = (DirectItemRef, &'a Func, Vec<Value>);

fn is_thin_ptr_ty(ty: TypeId, table: &TypeTable) -> bool {
    use mires_object::jir::types::TypeKind;
    let Some(desc) = table.get(table.peeled(ty)) else {
        return false;
    };
    let pointee = match desc.kind {
        TypeKind::RawPointer { pointee, .. } | TypeKind::Reference { pointee, .. } => pointee,
        _ => return false,
    };
    !matches!(
        table.get(table.peeled(pointee)).map(|d| &d.kind),
        Some(TypeKind::Slice(_) | TypeKind::Str | TypeKind::Dynamic { .. })
    )
}

fn is_catchable_unwind(trap: &Trap) -> bool {
    matches!(trap, Trap::Unwind | Trap::Assert(_))
}
