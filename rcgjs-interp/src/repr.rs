//! The JIR-R interpreter: evaluates a [`Func`] with every SSA value and every cell a heap object.

use std::collections::BTreeMap;

use rcgjs_object::index_vec::IndexVec;
use rcgjs_object::jir::interns::{Interns, StrId};
use rcgjs_object::jir::repr::{
    CellId, Func, Op, OpKind, Proj, RAssertMessage, RBlockId, RTerm, Root, ValueId,
};
use rcgjs_object::jir::semantic::{Callee, DirectItemRef, DropGlue, TypeId};
use rcgjs_object::jir::types::TypeTable;

use super::eval;
use super::heap::{Heap, Navigated, PathStep, PlaceRef};
use super::value::{HeapId, Location, Value};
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
        .filter(|arg| matches!(arg, Value::Ptr(_) | Value::Slice { .. }))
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

/// A suspended direct caller. Frames use the interpreter heap, not the host call stack.
struct Caller<'a> {
    func: &'a Func,
    values: IndexVec<ValueId, Option<HeapId>>,
    cells: IndexVec<CellId, Option<HeapId>>,
    block: RBlockId,
    next_op: usize,
    result: Option<ValueId>,
    callee: DirectItemRef,
    args: Vec<Value>,
    normal_edge: Option<(RBlockId, Vec<ValueId>)>,
    unwind_edge: Option<(RBlockId, Vec<ValueId>)>,
    pending_unwind: Option<Trap>,
}

/// The JIR-R evaluator over a caller-owned heap.
pub struct ReprInterpreter<'a> {
    func: &'a Func,
    table: &'a TypeTable,
    interns: &'a Interns,
    hooks: &'a Hooks<'a>,
    heap: &'a mut Heap,
    /// The heap slot of each value, once defined on the current path.
    values: IndexVec<ValueId, Option<HeapId>>,
    /// The heap object of each cell, once allocated.
    cells: IndexVec<CellId, Option<HeapId>>,
    budget: Budget,
    callees: Option<&'a BTreeMap<StrId, &'a Func>>,
    pending_unwind: Option<Trap>,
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
            func,
            table,
            interns,
            hooks,
            heap,
            values: IndexVec::from_elem(None, func.values.len()),
            cells: IndexVec::from_elem(None, func.cells.len()),
            budget: Budget {
                remaining: hooks.step_limit,
            },
            trace: Vec::new(),
            callees: None,
            pending_unwind: None,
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
        self.values
            .get(v)
            .copied()
            .flatten()
            .ok_or(Trap::Malformed("use of an undefined value"))
    }

    fn ty(&self, v: ValueId) -> Result<TypeId, Trap> {
        self.func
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

    fn define(&mut self, v: ValueId, value: Value) -> Result<(), Trap> {
        let slot = self
            .values
            .get_mut(v)
            .ok_or(Trap::Malformed("definition of a missing value"))?;
        // A block re-entered in a loop redefines its values: give each definition fresh storage
        // so a pointer taken in an earlier iteration keeps naming that iteration's value.
        *slot = Some(self.heap.alloc(value));
        Ok(())
    }

    fn cell(&self, c: CellId) -> Result<HeapId, Trap> {
        self.cells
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

    fn navigate(&self, root: &Root, path: &[Proj], strict: bool) -> Result<Navigated, Trap> {
        let (heap, ty) = match root {
            Root::Value(v) => (self.slot(*v)?, self.ty(*v)?),
            Root::Cell(c) => (
                self.cell(*c)?,
                self.func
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
            strict,
        )
    }

    /// The mutable storage of value `base`, downcast to `variant` when given, at field `field`.
    fn field_slot(
        &mut self,
        base: ValueId,
        variant: Option<u32>,
        field: u32,
    ) -> Result<super::heap::HeapSlot<'_>, Trap> {
        let ty = self.ty(base)?;
        let heap = self.slot(base)?;
        let location = Location::root(heap).child(super::value::Step::Field(field));
        let created = [(ty, variant)];
        self.heap.slot(&location, Some(&created), self.table)
    }

    fn define_result(&mut self, op: &Op, value: Value) -> Result<(), Trap> {
        let result = op
            .result
            .ok_or(Trap::Malformed("value op without a result"))?;
        self.define(result, value)
    }

    fn op(&mut self, op: &Op) -> Result<(), Trap> {
        match &op.kind {
            OpKind::Const(_)
            | OpKind::Copy(_)
            | OpKind::Move(_)
            | OpKind::Materialize(_)
            | OpKind::Binary { .. }
            | OpKind::Unary { .. }
            | OpKind::Cast { .. } => self.eval_scalar_op(op),
            OpKind::Aggregate { .. }
            | OpKind::Repeat { .. }
            | OpKind::Field { .. }
            | OpKind::SetField { .. }
            | OpKind::Discriminant(_)
            | OpKind::SetDiscriminant { .. } => self.eval_data_op(op),
            OpKind::CellAlloc(_)
            | OpKind::CellLoad(_)
            | OpKind::CellStore { .. }
            | OpKind::BorrowView { .. }
            | OpKind::RawView { .. }
            | OpKind::SliceView { .. }
            | OpKind::Deref(_)
            | OpKind::StoreThrough { .. } => self.eval_view_or_cell_op(op),
            OpKind::Call { .. }
            | OpKind::Intrinsic { .. }
            | OpKind::Host { .. }
            | OpKind::Drop { .. }
            | OpKind::Assert { .. }
            | OpKind::Convert { .. }
            | OpKind::Zombie(_)
            | OpKind::SpillRead(_)
            | OpKind::SpillWrite { .. } => self.eval_call_or_intrinsic(op),
        }
    }

    fn eval_scalar_op(&mut self, op: &Op) -> Result<(), Trap> {
        let value = match &op.kind {
            OpKind::Const(tree) => {
                let ty = self.ty(op.result.ok_or(Trap::Malformed("Const without a result"))?)?;
                eval::const_tree(tree, ty, self.table, self.interns)?
            }
            OpKind::Copy(v) | OpKind::Move(v) | OpKind::Materialize(v) => self.read(*v)?,
            OpKind::Binary { op: bin, l, r, ty } => {
                let result_ty = self.ty(op
                    .result
                    .ok_or(Trap::Malformed("Binary without a result"))?)?;
                let l = self.read(*l)?;
                let r = self.read(*r)?;
                eval::binary(*bin, &l, &r, *ty, result_ty, self.table)?
            }
            OpKind::Unary { op: un, v, .. } => {
                let v = self.read(*v)?;
                eval::unary(*un, &v)?
            }
            OpKind::Cast { kind, v, to, .. } => {
                let v = self.read(*v)?;
                eval::cast(*kind, &v, *to, self.table, self.heap)?
            }
            _ => unreachable!("non-scalar op routed to eval_scalar_op"),
        };
        self.define_result(op, value)
    }

    fn eval_data_op(&mut self, op: &Op) -> Result<(), Trap> {
        let value = match &op.kind {
            OpKind::Aggregate {
                ty,
                variant,
                active_field,
                fields,
            } => {
                let values = fields
                    .iter()
                    .map(|field| self.read(*field))
                    .collect::<Result<Vec<_>, _>>()?;
                match active_field {
                    Some(active) => {
                        let mut union = super::heap::fresh_aggregate(*ty, 0, self.table)?;
                        if let Value::Aggregate { fields: slots, .. } = &mut union {
                            let slot = slots
                                .get_mut(*active as usize)
                                .ok_or(Trap::Malformed("union active field out of range"))?;
                            *slot = values.into_iter().next().unwrap_or(Value::Unit);
                        }
                        union
                    }
                    None => Value::Aggregate {
                        ty: *ty,
                        variant: *variant,
                        fields: values,
                    },
                }
            }
            OpKind::Repeat { v, count } => {
                let value = self.read(*v)?;
                let ty = self.ty(op
                    .result
                    .ok_or(Trap::Malformed("Repeat without a result"))?)?;
                Value::Aggregate {
                    ty,
                    variant: 0,
                    fields: vec![value; *count as usize],
                }
            }
            OpKind::Field {
                base,
                variant,
                field,
            } => {
                let value = self.read(*base)?;
                let Value::Aggregate {
                    variant: active,
                    fields,
                    ..
                } = value
                else {
                    return Err(Trap::Ub("field of a non-aggregate"));
                };
                if variant.is_some_and(|variant| variant != active) {
                    return Err(Trap::Ub("downcast to an inactive variant"));
                }
                let value = fields
                    .into_iter()
                    .nth(*field as usize)
                    .ok_or(Trap::Ub("field out of range"))?;
                if matches!(value, Value::Undef) {
                    return Err(Trap::Ub("read of an uninitialized field"));
                }
                value
            }
            OpKind::SetField {
                base,
                variant,
                field,
                v,
            } => {
                let value = self.read(*v)?;
                *self.field_slot(*base, *variant, *field)? = value;
                return Ok(());
            }
            OpKind::Discriminant(base) => {
                let value = self.read(*base)?;
                let ty = self.ty(op
                    .result
                    .ok_or(Trap::Malformed("Discriminant without a result"))?)?;
                eval::discriminant(&value, ty, self.table)?
            }
            OpKind::SetDiscriminant { base, variant } => {
                let ty = self.ty(*base)?;
                let heap = self.slot(*base)?;
                let mut slot = self.heap.slot(&Location::root(heap), None, self.table)?;
                eval::set_discriminant(&mut slot, *variant, ty, self.table)?;
                return Ok(());
            }
            _ => unreachable!("non-data op routed to eval_data_op"),
        };
        self.define_result(op, value)
    }

    fn eval_view_or_cell_op(&mut self, op: &Op) -> Result<(), Trap> {
        let value = match &op.kind {
            OpKind::CellAlloc(cell) => {
                let heap = self.heap.alloc(Value::Undef);
                *self
                    .cells
                    .get_mut(*cell)
                    .ok_or(Trap::Malformed("alloc of a missing cell"))? = Some(heap);
                return Ok(());
            }
            OpKind::CellLoad(cell) => {
                let value = self.heap.read(&Location::root(self.cell(*cell)?))?;
                if matches!(value, Value::Undef) {
                    return Err(Trap::Ub("load of an uninitialized cell"));
                }
                value
            }
            OpKind::CellStore { cell, v } => {
                let value = self.read(*v)?;
                let heap = self.cell(*cell)?;
                self.heap.write(&Location::root(heap), value)?;
                return Ok(());
            }
            OpKind::BorrowView { root, path, .. } | OpKind::RawView { root, path, .. } => {
                let navigated = self.navigate(root, path, false)?;
                if let PlaceRef::Loc(location) = &navigated.place {
                    let created = navigated.created.clone();
                    if !created.is_empty() {
                        self.heap.slot(location, Some(&created), self.table)?;
                    }
                }
                let addr = Heap::address_of(&navigated.place);
                // When a thin pointer (`*const T` / `&T`) is taken directly from a slice place
                // (e.g. `slice.as_ptr()` lowered as `RawView(source, [Deref]) : *const T`),
                // decay `Value::Slice { buf, off, .. }` to its element pointer `buf[off]`.
                // Preserve `Value::Slice` when the projection ends in `Proj::Subslice` (e.g.
                // `&mut [T; K]` from `[_, rest @ ..]` on an array), because the subslice still
                // represents a contiguous view of length `K` rather than element `buf[off]`.
                match addr {
                    Value::Slice { buf, off, .. }
                        if !matches!(path.last(), Some(Proj::Subslice { .. }))
                            && op
                                .result
                                .and_then(|v| self.func.ty(v))
                                .is_some_and(|ty| is_thin_ptr_ty(ty, self.table)) =>
                    {
                        Value::Ptr(buf.child(super::value::Step::Index(off)))
                    }
                    other => other,
                }
            }
            OpKind::SliceView { ptr, len } => {
                let len = self
                    .read(*len)?
                    .as_int()
                    .ok_or(Trap::Ub("non-integer slice length"))?;
                if len < 0 {
                    return Err(Trap::Ub("negative slice length"));
                }
                match self.read(*ptr)? {
                    Value::Slice { buf, off, .. } => Value::Slice {
                        buf,
                        off,
                        len: len as u64,
                    },
                    Value::Ptr(location) => match location.path.last() {
                        Some(super::value::Step::Index(index)) => {
                            let mut buf = location.clone();
                            buf.path.pop();
                            Value::Slice {
                                buf,
                                off: *index,
                                len: len as u64,
                            }
                        }
                        _ => Value::Slice {
                            buf: location,
                            off: 0,
                            len: len as u64,
                        },
                    },
                    _ => return Err(Trap::Unsupported("slice view of a non-pointer")),
                }
            }
            OpKind::Deref(ptr) => {
                let pointer = self.read(*ptr)?;
                let place = Heap::place_of(&pointer)?;
                let value = self.heap.read_place(&place)?;
                if matches!(value, Value::Undef) {
                    return Err(Trap::Ub("read of uninitialized storage"));
                }
                value
            }
            OpKind::StoreThrough { ptr, v } => {
                let value = self.read(*v)?;
                let pointer = self.read(*ptr)?;
                let PlaceRef::Loc(location) = Heap::place_of(&pointer)? else {
                    return Err(Trap::Ub("store through an unsized pointer"));
                };
                self.heap.write(&location, value)?;
                return Ok(());
            }
            _ => unreachable!("non-view/cell op routed to eval_view_or_cell_op"),
        };
        self.define_result(op, value)
    }

    fn eval_call_or_intrinsic(&mut self, op: &Op) -> Result<(), Trap> {
        match &op.kind {
            OpKind::Call {
                callee,
                function,
                args,
                ..
            } => {
                let args = args
                    .iter()
                    .map(|arg| self.read(*arg))
                    .collect::<Result<Vec<_>, _>>()?;
                let returned = match callee {
                    Callee::Direct { item, link_name } => {
                        let callee = DirectItemRef {
                            item: *item,
                            link_name: *link_name,
                        };
                        let result = (self.hooks.call)(&callee, args.clone());
                        self.trace.push(Event::Call {
                            callee,
                            args,
                            result: result.clone(),
                        });
                        result?
                    }
                    Callee::Indirect { .. } => {
                        let fn_val = function
                            .ok_or(Trap::Malformed("indirect call without function operand"))
                            .and_then(|f| self.read(f))?;
                        let Value::Fn(link_name) = fn_val else {
                            return Err(Trap::Unsupported("indirect call on non-function value"));
                        };
                        let callee = DirectItemRef {
                            item: rcgjs_object::jir::semantic::ItemId {
                                definition: rcgjs_object::jir::semantic::DefinitionId {
                                    crate_id: 0,
                                    local_hash: 0,
                                },
                                instantiation: 0,
                            },
                            link_name,
                        };
                        let result = (self.hooks.call)(&callee, args.clone());
                        self.trace.push(Event::Call {
                            callee,
                            args,
                            result: result.clone(),
                        });
                        result?
                    }
                    Callee::Nop => Value::Unit,
                    Callee::Runtime { .. } => return Err(Trap::Unsupported("runtime member call")),
                    Callee::Foreign { .. } => return Err(Trap::Unsupported("foreign call")),
                    Callee::Intrinsic { .. } => {
                        return Err(Trap::Malformed("Call with an intrinsic callee"))
                    }
                    Callee::Virtual { .. } => return Err(Trap::Unsupported("virtual call")),
                };
                match op.result {
                    Some(result) => self.define(result, returned),
                    None => Ok(()),
                }
            }
            OpKind::Intrinsic {
                name, types, args, ..
            } => {
                let sym = self
                    .interns
                    .str(*name)
                    .ok_or(Trap::Malformed("intrinsic names a missing string"))?;
                let arg_vals = args
                    .iter()
                    .map(|arg| self.read(*arg))
                    .collect::<Result<Vec<_>, _>>()?;
                let result_ty = op.result.map(|r| self.ty(r)).transpose()?;
                let value =
                    eval::intrinsic(sym, types, &arg_vals, result_ty, self.table, self.heap)?;
                match op.result {
                    Some(result) => self.define(result, value),
                    None => Ok(()),
                }
            }
            OpKind::Host { .. } => Err(Trap::Unsupported("host operation")),
            OpKind::Drop { root, path, glue } => {
                if !matches!(glue, DropGlue::None) {
                    let navigated = self.navigate(root, path, false)?;
                    let value = self
                        .heap
                        .read_place(&navigated.place)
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
                    return Err(Trap::Assert(assert_kind(msg)));
                }
                Ok(())
            }
            OpKind::Convert { v, .. } => {
                // Carrier conversions change only JS runtime representation, not Rust semantic value.
                let value = self.read(*v)?;
                match op.result {
                    Some(result) => self.define(result, value),
                    None => Ok(()),
                }
            }
            OpKind::Zombie(_) => Err(Trap::Unsupported("zombie")),
            // A spill register is a module-scope `let` the flat call ABI writes; the interpreter
            // runs one function on its own heap and has nowhere to put one.
            OpKind::SpillRead(_) | OpKind::SpillWrite { .. } => {
                Err(Trap::Unsupported("spill register"))
            }
            _ => unreachable!("non-call/effect op routed to eval_call_or_intrinsic"),
        }
    }

    fn resolve_direct_call<'b>(&self, op: &'b Op) -> Result<Option<ResolvedCall<'a>>, Trap> {
        let Some(callees) = self.callees else {
            return Ok(None);
        };
        let OpKind::Call {
            callee,
            function,
            args,
            ..
        } = &op.kind
        else {
            return Ok(None);
        };
        let (item, link_name) = match callee {
            Callee::Direct { item, link_name } => (*item, *link_name),
            Callee::Indirect { .. } => {
                let fn_val = function
                    .ok_or(Trap::Malformed("indirect call without function operand"))
                    .and_then(|f| self.read(f))?;
                let Value::Fn(link_name) = fn_val else {
                    return Ok(None);
                };
                let item = callees.get(&link_name).map(|f| f.item).unwrap_or(
                    rcgjs_object::jir::semantic::ItemId {
                        definition: rcgjs_object::jir::semantic::DefinitionId {
                            crate_id: 0,
                            local_hash: 0,
                        },
                        instantiation: 0,
                    },
                );
                (item, link_name)
            }
            _ => return Ok(None),
        };
        let func = *callees
            .get(&link_name)
            .ok_or_else(|| Trap::Hook("callee body unavailable".to_owned()))?;
        let arg_vals = args
            .iter()
            .map(|arg| self.read(*arg))
            .collect::<Result<Vec<_>, _>>()?;
        if arg_vals.len() != func.params.len() {
            return Err(Trap::Malformed(
                "argument count differs from the parameter count",
            ));
        }
        Ok(Some((DirectItemRef { item, link_name }, func, arg_vals)))
    }

    fn push_caller_frame(
        &mut self,
        callers: &mut Vec<Caller<'a>>,
        (callee_ref, callee_func, arg_vals): ResolvedCall<'a>,
        block: RBlockId,
        next_op: usize,
        result: Option<ValueId>,
    ) -> Result<Vec<Value>, Trap> {
        if callers.len() == 128 {
            return Err(Trap::Unsupported("direct-call depth limit"));
        }
        callers.push(Caller {
            func: self.func,
            values: std::mem::replace(
                &mut self.values,
                IndexVec::from_elem(None, callee_func.values.len()),
            ),
            cells: std::mem::replace(
                &mut self.cells,
                IndexVec::from_elem(None, callee_func.cells.len()),
            ),
            block,
            next_op,
            result,
            callee: callee_ref,
            args: arg_vals.clone(),
            normal_edge: None,
            unwind_edge: None,
            pending_unwind: self.pending_unwind.take(),
        });
        self.func = callee_func;
        Ok(arg_vals)
    }

    /// Runs the function to its return, executing `RTerm::Invoke` unwinding and cleanup paths.
    pub fn run(&mut self, args: Vec<Value>) -> Result<Value, Trap> {
        if args.len() != self.func.params.len() {
            return Err(Trap::Malformed(
                "argument count differs from the parameter count",
            ));
        }
        self.pending_unwind = None;
        let mut callers: Vec<Caller<'a>> = Vec::new();
        let outcome = (|| {
            let mut block = RBlockId(0);
            let mut next_op = 0;
            let mut incoming = Some(args);
            let mut pending_invoke_result: Option<(ValueId, Value)> = None;
            'exec: loop {
                let current = self
                    .func
                    .blocks
                    .get(block)
                    .ok_or(Trap::Malformed("terminator names a missing block"))?;
                if let Some(incoming) = incoming.take() {
                    if current.params.len() != incoming.len() {
                        return Err(Trap::Malformed(
                            "edge argument count differs from the parameters",
                        ));
                    }
                    for (param, value) in current.params.iter().zip(incoming) {
                        self.define(*param, value)?;
                    }
                }
                if let Some((res_id, res_val)) = pending_invoke_result.take() {
                    self.define(res_id, res_val)?;
                }

                let unwind_trap: Trap = if let Some(op) = current.plain_ops.get(next_op) {
                    self.budget.step()?;
                    if let Some(resolved) = self.resolve_direct_call(op)? {
                        let arg_vals = self.push_caller_frame(
                            &mut callers,
                            resolved,
                            block,
                            next_op + 1,
                            op.result,
                        )?;
                        block = RBlockId(0);
                        next_op = 0;
                        incoming = Some(arg_vals);
                        continue;
                    }
                    match self.op(op) {
                        Ok(()) => {
                            next_op += 1;
                            continue;
                        }
                        Err(trap) if is_catchable_unwind(&trap) => trap,
                        Err(trap) => return Err(trap),
                    }
                } else {
                    self.budget.step()?;
                    match &current.term {
                        RTerm::Goto(target, args) => {
                            incoming = Some(
                                args.iter()
                                    .map(|arg| self.read(*arg))
                                    .collect::<Result<Vec<_>, _>>()?,
                            );
                            block = *target;
                            next_op = 0;
                            continue;
                        }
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
                            let (next, args) = cases
                                .iter()
                                .find(|(value, _, _)| *value == bits)
                                .map_or((default.0, &default.1), |(_, target, args)| {
                                    (*target, args)
                                });
                            incoming = Some(
                                args.iter()
                                    .map(|arg| self.read(*arg))
                                    .collect::<Result<Vec<_>, _>>()?,
                            );
                            block = next;
                            next_op = 0;
                            continue;
                        }
                        RTerm::Return(v) => {
                            let returned = match v {
                                Some(v) => self.read(*v)?,
                                None => eval::zero_sized(self.func.sig.result, self.table)?,
                            };
                            let Some(caller) = callers.pop() else {
                                return Ok(returned);
                            };
                            self.func = caller.func;
                            self.values = caller.values;
                            self.cells = caller.cells;
                            self.pending_unwind = caller.pending_unwind;
                            self.trace.push(Event::Call {
                                callee: caller.callee,
                                args: caller.args,
                                result: Ok(returned.clone()),
                            });
                            if let Some((normal_blk, normal_args)) = caller.normal_edge {
                                let eval_args = normal_args
                                    .iter()
                                    .map(|arg| self.read(*arg))
                                    .collect::<Result<Vec<_>, _>>()?;
                                pending_invoke_result = caller.result.map(|r| (r, returned));
                                block = normal_blk;
                                next_op = 0;
                                incoming = Some(eval_args);
                            } else {
                                if let Some(result) = caller.result {
                                    self.define(result, returned)?;
                                }
                                block = caller.block;
                                next_op = caller.next_op;
                            }
                            continue;
                        }
                        RTerm::Invoke { op, normal, unwind } => {
                            if let Some((callee_ref, callee_func, arg_vals)) =
                                self.resolve_direct_call(op)?
                            {
                                if callers.len() == 128 {
                                    return Err(Trap::Unsupported("direct-call depth limit"));
                                }
                                callers.push(Caller {
                                    func: self.func,
                                    values: std::mem::replace(
                                        &mut self.values,
                                        IndexVec::from_elem(None, callee_func.values.len()),
                                    ),
                                    cells: std::mem::replace(
                                        &mut self.cells,
                                        IndexVec::from_elem(None, callee_func.cells.len()),
                                    ),
                                    block,
                                    next_op: 0,
                                    result: op.result,
                                    callee: callee_ref,
                                    args: arg_vals.clone(),
                                    normal_edge: Some((normal.0, normal.1.clone())),
                                    unwind_edge: Some((unwind.0, unwind.1.clone())),
                                    pending_unwind: self.pending_unwind.take(),
                                });
                                self.func = callee_func;
                                block = RBlockId(0);
                                next_op = 0;
                                incoming = Some(arg_vals);
                                continue;
                            }
                            match self.op(op) {
                                Ok(()) => {
                                    let eval_args = normal
                                        .1
                                        .iter()
                                        .map(|arg| self.read(*arg))
                                        .collect::<Result<Vec<_>, _>>()?;
                                    block = normal.0;
                                    next_op = 0;
                                    incoming = Some(eval_args);
                                    continue;
                                }
                                Err(trap) if is_catchable_unwind(&trap) => {
                                    self.pending_unwind = Some(trap);
                                    let eval_args = unwind
                                        .1
                                        .iter()
                                        .map(|arg| self.read(*arg))
                                        .collect::<Result<Vec<_>, _>>()?;
                                    block = unwind.0;
                                    next_op = 0;
                                    incoming = Some(eval_args);
                                    continue;
                                }
                                Err(trap) => return Err(trap),
                            }
                        }
                        RTerm::Unreachable => return Err(Trap::Unreachable),
                        RTerm::Throw(val_opt) => match val_opt {
                            None => self.pending_unwind.take().unwrap_or(Trap::Unwind),
                            Some(_) => Trap::Unwind,
                        },
                    }
                };

                while let Some(caller) = callers.pop() {
                    self.trace.push(Event::Call {
                        callee: caller.callee,
                        args: caller.args,
                        result: Err(unwind_trap.clone()),
                    });
                    self.func = caller.func;
                    self.values = caller.values;
                    self.cells = caller.cells;
                    if let Some((u_blk, u_args)) = caller.unwind_edge {
                        self.pending_unwind = Some(unwind_trap);
                        let eval_args = u_args.iter().map(|arg| self.read(*arg)).collect::<Result<
                            Vec<_>,
                            _,
                        >>(
                        )?;
                        block = u_blk;
                        next_op = 0;
                        incoming = Some(eval_args);
                        continue 'exec;
                    }
                }
                return Err(unwind_trap);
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
            self.func = root.func;
            self.values = root.values;
            self.cells = root.cells;
        }
        outcome
    }
}

type ResolvedCall<'a> = (DirectItemRef, &'a Func, Vec<Value>);

fn is_thin_ptr_ty(ty: TypeId, table: &TypeTable) -> bool {
    use rcgjs_object::jir::types::TypeKind;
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

fn assert_kind(message: &RAssertMessage) -> &'static str {
    match message {
        RAssertMessage::BoundsCheck { .. } => "bounds check",
        RAssertMessage::Overflow { .. } => "arithmetic overflow",
        RAssertMessage::OverflowNeg(_) => "negation overflow",
        RAssertMessage::DivisionByZero(_) => "division by zero",
        RAssertMessage::RemainderByZero(_) => "remainder by zero",
        RAssertMessage::ResumedAfterReturn(_) => "resumed after return",
        RAssertMessage::ResumedAfterPanic(_) => "resumed after panic",
        RAssertMessage::ResumedAfterDrop(_) => "resumed after drop",
        RAssertMessage::MisalignedPointer { .. } => "misaligned pointer",
        RAssertMessage::NullPointer => "null pointer",
        RAssertMessage::NullReference => "null reference",
        RAssertMessage::InvalidEnum(_) => "invalid enum",
    }
}
