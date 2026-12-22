//! The JIR-S interpreter: evaluates a [`Body`] with every local a heap object.

use mires_object::index_vec::IndexVec;
use mires_object::jir::interns::Interns;
use mires_object::jir::semantic::{
    AggregateKind, BlockId, Body, Call, Callee, Constant, FnBody, LocalId, LocalRole, Operand,
    OperandKind, Place, Projection, Rvalue, StatementKind, Terminator, TypeId,
};
use mires_object::jir::types::TypeTable;

use super::eval;
use super::heap::{fresh_aggregate, Heap, NavMode, Navigated, NavigatedPlace, PathStep, PlaceRef};
use super::value::{HeapId, Location, Value};
use super::{Budget, Event, Hooks, Outcome, Trap};

/// Evaluates `body` (a function) with `args` bound to its argument locals.
///
/// A spread argument is passed as its tuple, one value per MIR argument.
pub fn run_body(
    body: &Body,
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
    let (ret, trace) = match SemanticInterpreter::new(body, table, interns, hooks, &mut heap, args)
    {
        Ok(mut interpreter) => (interpreter.run(), interpreter.trace),
        Err(trap) => (Err(trap), Vec::new()),
    };
    Outcome {
        ret,
        trace,
        pointees: super::pointee_snapshots(&tracked, &heap),
    }
}

/// The JIR-S evaluator over a caller-owned heap, so a test can share the heap between a body and
/// a function.
pub struct SemanticInterpreter<'a> {
    func: &'a FnBody,
    table: &'a TypeTable,
    interns: &'a Interns,
    hooks: &'a Hooks<'a>,
    heap: &'a mut Heap,
    locals: IndexVec<LocalId, HeapId>,
    budget: Budget,
    pub trace: Vec<Event>,
}

impl<'a> SemanticInterpreter<'a> {
    pub fn new(
        body: &'a Body,
        table: &'a TypeTable,
        interns: &'a Interns,
        hooks: &'a Hooks<'a>,
        heap: &'a mut Heap,
        args: Vec<Value>,
    ) -> Result<Self, Trap> {
        let Some(func) = body.as_fn() else {
            return Err(Trap::Unsupported("evaluating a static or vtable body"));
        };
        let mut locals = IndexVec::with_capacity(func.locals.len());
        let mut args = args.into_iter();
        for local in &func.locals {
            let id = match local.role {
                LocalRole::Argument => {
                    let value = args
                        .next()
                        .ok_or(Trap::Malformed("fewer arguments than argument locals"))?;
                    heap.alloc(value)
                }
                LocalRole::Return | LocalRole::Temporary => heap.alloc_uninit(),
            };
            locals.push(id);
        }
        if args.next().is_some() {
            return Err(Trap::Malformed("more arguments than argument locals"));
        }
        Ok(Self {
            func,
            table,
            interns,
            hooks,
            heap,
            locals,
            budget: Budget {
                remaining: hooks.step_limit,
            },
            trace: Vec::new(),
        })
    }

    fn local(&self, local: LocalId) -> Result<HeapId, Trap> {
        self.locals
            .get(local)
            .copied()
            .ok_or(Trap::Malformed("statement names a missing local"))
    }

    fn local_type(&self, local: LocalId) -> Result<TypeId, Trap> {
        self.func
            .locals
            .get(local)
            .map(|local| local.ty)
            .ok_or(Trap::Malformed("statement names a missing local"))
    }

    fn steps(&self, projection: &[Projection]) -> Result<Vec<PathStep>, Trap> {
        projection
            .iter()
            .map(|projection| {
                Ok(match projection {
                    Projection::Deref => PathStep::Deref,
                    Projection::Field { field, .. } => PathStep::Field {
                        field: field.as_u32(),
                    },
                    Projection::Index(local) => {
                        let index = self
                            .heap
                            .read(&Location::root(self.local(*local)?))?
                            .as_int()
                            .ok_or(Trap::Ub("non-integer index"))?;
                        if index < 0 {
                            return Err(Trap::Ub("negative index"));
                        }
                        PathStep::Index(index as u64)
                    }
                    Projection::ConstantIndex {
                        offset,
                        min_length,
                        from_end,
                    } => PathStep::ConstantIndex {
                        offset: *offset,
                        min_length: *min_length,
                        from_end: *from_end,
                    },
                    Projection::Subslice { from, to, from_end } => PathStep::Subslice {
                        from: *from,
                        to: *to,
                        from_end: *from_end,
                    },
                    Projection::Downcast { variant } => PathStep::Downcast {
                        variant: variant.as_u32(),
                    },
                    Projection::OpaqueCast(_) | Projection::UnwrapUnsafeBinder(_) => {
                        return Err(Trap::Unsupported("binder projection"));
                    }
                })
            })
            .collect()
    }

    fn navigate(&self, place: &Place, mode: NavMode) -> Result<Navigated, Trap> {
        let steps = self.steps(&place.projection)?;
        let start = PlaceRef::Loc(Location::root(self.local(place.local)?));
        self.heap.navigate(
            start,
            self.local_type(place.local)?,
            steps,
            self.table,
            mode,
        )
    }

    fn read_place(&self, place: &Place) -> Result<Value, Trap> {
        let navigated = self.navigate(place, NavMode::Read)?;
        let value = self.heap.read_place(&navigated.place.to_place_ref())?;
        if matches!(value, Value::Undef) {
            return Err(Trap::Ub("read of uninitialized storage"));
        }
        Ok(value)
    }

    fn write_place(&mut self, place: &Place, value: Value) -> Result<(), Trap> {
        let navigated = self.navigate(place, NavMode::WriteOrBorrow)?;
        let NavigatedPlace::Loc(write_path) = navigated.place else {
            return Err(Trap::Ub("write to an unsized place"));
        };
        self.heap
            .slot_for_write(&write_path, self.table)?
            .set(value);
        Ok(())
    }

    fn operand(&self, operand: &Operand) -> Result<Value, Trap> {
        match &operand.kind {
            OperandKind::Copy(place) | OperandKind::Move(place) => self.read_place(place),
            OperandKind::Constant(constant) => self.constant(constant, operand.ty),
            OperandKind::RuntimeCheck(value) => Ok(Value::Bool(*value)),
        }
    }

    fn constant(&self, constant: &Constant, ty: TypeId) -> Result<Value, Trap> {
        match constant {
            Constant::ZeroSized => eval::zero_sized(ty, self.table),
            Constant::Scalar { bits, .. } => eval::scalar(*bits, ty, self.table),
            Constant::String(id) => self
                .interns
                .str(*id)
                .map(|s| Value::Str(s.to_owned()))
                .ok_or(Trap::Malformed("string constant names a missing string")),
            Constant::Pointer { target, .. } => match target {
                mires_object::jir::semantic::GlobalReference::Function(item) => {
                    Ok(Value::Fn(item.link_name))
                }
                _ => Err(Trap::Unsupported("pointer constant to a static or type")),
            },
            Constant::Memory(tree) => eval::const_tree(tree, ty, self.table, self.interns),
        }
    }

    fn rvalue(&mut self, rvalue: &Rvalue, result_ty: TypeId) -> Result<Value, Trap> {
        match rvalue {
            Rvalue::Use(operand) | Rvalue::WrapUnsafeBinder(operand) => self.operand(operand),
            Rvalue::CopyForDeref(place) => self.read_place(place),
            Rvalue::Repeat { value, count } => {
                let value = self.operand(value)?;
                Ok(Value::Aggregate {
                    ty: result_ty,
                    variant: 0,
                    fields: vec![value; *count as usize],
                })
            }
            Rvalue::Reference { place, .. }
            | Rvalue::RawPointer { place, .. }
            | Rvalue::Reborrow { place, .. } => {
                let navigated = self.navigate(place, NavMode::WriteOrBorrow)?;
                if let NavigatedPlace::Loc(write_path) = &navigated.place {
                    // Borrowing a place brings its storage into existence (a `&mut` to a
                    // not-yet-initialized aggregate written through the reference).
                    if let Some(Projection::Downcast { .. }) = place.projection.last() {
                        return Err(Trap::Unsupported("reference to a downcast place"));
                    }
                    if write_path.has_creatable_steps() {
                        self.heap.slot_for_write(write_path, self.table)?;
                    }
                }
                Ok(navigated.place.address_of())
            }
            Rvalue::Cast {
                kind,
                value,
                result,
            } => {
                let value = self.operand(value)?;
                eval::cast(*kind, &value, *result, self.table, self.heap)
            }
            Rvalue::Binary { op, left, right } => {
                let l = self.operand(left)?;
                let r = self.operand(right)?;
                eval::binary(*op, &l, &r, left.ty, result_ty, self.table)
            }
            Rvalue::Unary { op, value } => {
                let v = self.operand(value)?;
                eval::unary(*op, &v)
            }
            Rvalue::Discriminant(place) => {
                let value = self.read_place(place)?;
                eval::discriminant(&value, result_ty, self.table)
            }
            Rvalue::Aggregate {
                kind,
                result,
                operands,
            } => {
                let fields = operands
                    .iter()
                    .map(|operand| self.operand(operand))
                    .collect::<Result<Vec<_>, _>>()?;
                let variant = match kind {
                    AggregateKind::Adt { variant, .. } => variant.as_u32(),
                    AggregateKind::RawPointer { .. } => {
                        return Err(Trap::Unsupported("raw pointer aggregate"));
                    }
                    _ => 0,
                };
                if let AggregateKind::Adt {
                    active_field: Some(active),
                    ..
                } = kind
                {
                    // A union: place the one operand at its field.
                    let mut union = fresh_aggregate(*result, 0, self.table)?;
                    if let Value::Aggregate { fields: slots, .. } = &mut union {
                        let slot = slots
                            .get_mut(active.as_usize())
                            .ok_or(Trap::Malformed("union active field out of range"))?;
                        *slot = fields.into_iter().next().unwrap_or(Value::Unit);
                    }
                    return Ok(union);
                }
                Ok(Value::Aggregate {
                    ty: *result,
                    variant,
                    fields,
                })
            }
        }
    }

    fn statement(&mut self, statement: &StatementKind) -> Result<(), Trap> {
        match statement {
            StatementKind::Assign { destination, value } => {
                let value = self.rvalue(value, destination.ty)?;
                self.write_place(destination, value)
            }
            StatementKind::SetDiscriminant { place, variant } => {
                let navigated = self.navigate(place, NavMode::WriteOrBorrow)?;
                let NavigatedPlace::Loc(write_path) = navigated.place else {
                    return Err(Trap::Ub("set discriminant of an unsized place"));
                };
                let mut slot = self.heap.slot_for_write(&write_path, self.table)?;
                eval::set_discriminant(&mut slot, variant.as_u32(), navigated.ty, self.table)
            }
            StatementKind::StorageLive(local) => {
                let heap = self.local(*local)?;
                self.heap.clear_root(heap)
            }
            StatementKind::StorageDead(_) | StatementKind::Nop => Ok(()),
            StatementKind::Assume(operand) => {
                if self.operand(operand)?.as_bool() == Some(false) {
                    return Err(Trap::Ub("assume(false)"));
                }
                Ok(())
            }
            StatementKind::CopyNonOverlapping {
                source,
                destination,
                count,
            } => {
                let src_v = self.operand(source)?;
                let dst_v = self.operand(destination)?;
                let count_v = self.operand(count)?;
                eval::intrinsic(
                    "copy_nonoverlapping",
                    &[],
                    &[src_v, dst_v, count_v],
                    None,
                    self.table,
                    self.heap,
                )?;
                Ok(())
            }
        }
    }

    fn call(&mut self, call: &Call) -> Result<Option<BlockId>, Trap> {
        let args = call
            .arguments
            .iter()
            .map(|argument| self.operand(argument))
            .collect::<Result<Vec<_>, _>>()?;
        let result = match &call.callee {
            Callee::Direct(callee) => {
                let callee = *callee;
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
            Callee::Indirect { .. } => return Err(Trap::Unsupported("indirect call")),
            Callee::Intrinsic { .. } => return Err(Trap::Unsupported("intrinsic call")),
            Callee::Virtual { .. } => return Err(Trap::Unsupported("virtual call")),
        };
        if !self.table.is_zst(call.destination.ty) || call.destination.projection.is_empty() {
            self.write_place(&call.destination, result)?;
        }
        Ok(call.target)
    }

    /// Runs the body to its return, executing cleanup blocks on unwind.
    pub fn run(&mut self) -> Result<Value, Trap> {
        let mut block = BlockId(0);
        let mut pending_unwind: Option<Trap> = None;
        loop {
            let basic_block = self
                .func
                .blocks
                .get(block)
                .ok_or(Trap::Malformed("terminator names a missing block"))?;
            for statement in &basic_block.statements {
                self.budget.step()?;
                self.statement(&statement.kind)?;
            }
            self.budget.step()?;
            block = match &basic_block.terminator {
                Terminator::Goto(target) => *target,
                Terminator::FalseEdge { real, .. } | Terminator::FalseUnwind { real, .. } => *real,
                Terminator::Switch {
                    discriminant,
                    targets,
                    otherwise,
                } => {
                    let bits = self
                        .operand(discriminant)?
                        .as_switch_bits()
                        .ok_or(Trap::Ub("switch on a non-integer"))?;
                    targets
                        .iter()
                        .find(|(value, _)| *value == bits)
                        .map_or(*otherwise, |(_, target)| *target)
                }
                Terminator::Return => {
                    // A zero-sized result carries no bits, so it is the type's one value however
                    // much of the return place was written -- a `MaybeUninit<Z>::uninit()` leaves
                    // the union's other arm `Undef` -- exactly as JIR-R returns it.
                    if self.table.is_zst(self.func.signature.result) {
                        return eval::zero_sized(self.func.signature.result, self.table);
                    }
                    let ret = self.heap.read(&Location::root(self.local(LocalId(0))?))?;
                    if matches!(ret, Value::Undef) {
                        return Err(Trap::Ub("return of uninitialized storage"));
                    }
                    return Ok(ret);
                }
                Terminator::Unreachable => return Err(Trap::Unreachable),
                Terminator::Call(call) => match self.call(call) {
                    Ok(Some(target)) => target,
                    Ok(None) => return Err(Trap::Unreachable),
                    Err(trap) if matches!(trap, Trap::Unwind | Trap::Assert(_)) => {
                        if let mires_object::jir::semantic::Unwind::Cleanup(cleanup) = call.unwind {
                            pending_unwind = Some(trap);
                            cleanup
                        } else {
                            return Err(trap);
                        }
                    }
                    Err(trap) => return Err(trap),
                },
                Terminator::Drop {
                    place,
                    target,
                    unwind,
                    glue,
                    ..
                } => {
                    let value = self.read_place(place).unwrap_or(Value::Undef);
                    let mut drop_err = None;
                    if !matches!(glue, mires_object::jir::semantic::DropGlue::None) {
                        self.trace.push(Event::Drop {
                            ty: place.ty,
                            value: value.clone(),
                        });
                        if let Some(drop) = self.hooks.drop {
                            if let Err(trap) = drop(place.ty, &value) {
                                drop_err = Some(trap);
                            }
                        }
                    }
                    match drop_err {
                        None => *target,
                        Some(trap) if matches!(trap, Trap::Unwind | Trap::Assert(_)) => {
                            if let mires_object::jir::semantic::Unwind::Cleanup(cleanup) = *unwind {
                                pending_unwind = Some(trap);
                                cleanup
                            } else {
                                return Err(trap);
                            }
                        }
                        Some(trap) => return Err(trap),
                    }
                }
                Terminator::Assert {
                    condition,
                    expected,
                    message,
                    target,
                    unwind,
                    ..
                } => {
                    let condition = self
                        .operand(condition)?
                        .as_bool()
                        .ok_or(Trap::Ub("assert on a non-bool"))?;
                    if condition != *expected {
                        let trap = Trap::Assert(eval::assert_kind(message));
                        if let mires_object::jir::semantic::Unwind::Cleanup(cleanup) = *unwind {
                            pending_unwind = Some(trap);
                            cleanup
                        } else {
                            return Err(trap);
                        }
                    } else {
                        *target
                    }
                }
                Terminator::UnwindResume => {
                    return Err(pending_unwind.take().unwrap_or(Trap::Unwind));
                }
                Terminator::UnwindTerminate(_) => return Err(Trap::Unwind),
            };
        }
    }
}
