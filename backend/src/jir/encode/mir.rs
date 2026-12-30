//! Function-level MIR -> JIR-S encoding: bodies, blocks, statements, rvalues, terminators,
//! operands, places, and pure MIR-to-JIR enum conversions.

use mires_marker_abi::export::ExportFieldFlags;
use rustc_attr_ir::LangItem;
use rustc_data_structures::fx::FxHashSet;
use rustc_hir::def_id::DefId;
use rustc_middle::mir;
use rustc_middle::ty::adjustment::PointerCoercion;
use rustc_middle::ty::{self, Instance, Ty, TyCtxt};
use rustc_span::Symbol;

use mires_object::index_vec::IndexVec;
use mires_object::jir::decline::EncodeDecline;
use mires_object::jir::origin::{CallerLocation, OriginKind};
use mires_object::jir::semantic::{
    AbiSignature, AggregateKind, AssertMessage, BasicBlock, BinaryOp, BlockId, Body, BodySemantic,
    BorrowKind, CastKind, CoroutineDesugaring, CoroutineKind, CoroutineSource, FnBody, InlineHint,
    Local, LocalId, LocalRole, Operand, OperandKind, Place, Projection, RawPointerKind, Rvalue,
    Signature, SpreadArgument, Statement, StatementKind, TerminateReason, Terminator, UnaryOp,
    Unwind,
};
use mires_object::jir::types::{BoundaryKind, FieldIdx, VariantIdx};

use super::call::MarkerSection;
use super::origins::{local_names, resolve_caller_location_span};
use super::{item_id, FnEncoder};
use crate::cgu::BoundaryCache;
use crate::jir::types::definition_id;
use crate::naming::Namer;
use crate::value::typing_env;

/// How a function body's CFG and semantics are produced during MIR -> JIR-S encoding.
enum FnBodyStrategy<'a, 'tcx> {
    /// A `#[js_extern]` binding used as a function value, lowered as a synthetic host call block.
    HostExtern(&'a str),
    /// An eligible `#[derive(ToJs)]` / `#[derive(FromJs)]` impl stubbed for link-time `MarshalPool`.
    DerivedCodec(BodySemantic, Ty<'tcx>),
    /// Ordinary MIR body encoding.
    Mir,
}

/// Vtable adjustment required for a `dyn -> dyn` trait-object upcast coercion.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum DynUpcast {
    /// Primary supertrait or auto-trait-only upcast: vtable prefix is unchanged.
    PrimaryOrAuto,
    /// Non-primary supertrait whose vtable pointer sits at `vtable[slot]`.
    NonPrimarySlot(u32),
}

impl DynUpcast {
    fn slot(self) -> Option<u32> {
        match self {
            Self::PrimaryOrAuto => None,
            Self::NonPrimarySlot(slot) => Some(slot),
        }
    }
}

impl<'a, 'tcx> FnEncoder<'a, 'tcx> {
    pub(super) fn function_body(&mut self) -> Result<Body, EncodeDecline> {
        let tcx = self.tcx();
        let mir = self.mir;

        let link_section = tcx.codegen_fn_attrs(self.instance.def_id()).link_section;
        let strategy = match MarkerSection::classify(link_section.as_ref().map(Symbol::as_str)) {
            MarkerSection::Extern(descriptor) => FnBodyStrategy::HostExtern(descriptor),
            _ if mir.arg_count == 1
                && mir.spread_arg.is_none()
                && !self.instance.def.requires_caller_location(tcx) =>
            {
                match self.detect_derived_codec() {
                    Some((semantic, self_ty)) => FnBodyStrategy::DerivedCodec(semantic, self_ty),
                    None => FnBodyStrategy::Mir,
                }
            }
            _ => FnBodyStrategy::Mir,
        };
        let local_count = match strategy {
            FnBodyStrategy::HostExtern(_) | FnBodyStrategy::DerivedCodec(..) => mir.arg_count + 1,
            FnBodyStrategy::Mir => mir.local_decls.len(),
        };
        let local_names = local_names(mir);
        let mut locals = Vec::with_capacity(local_count);
        self.local_tys.clear();
        self.local_tys.reserve(local_count);
        for (local, declaration) in mir.local_decls.iter_enumerated().take(local_count) {
            let ty = self.type_id(declaration.ty)?;
            self.local_tys.push(ty);
            let role = if local == mir::RETURN_PLACE {
                LocalRole::Return
            } else if local.as_usize() <= mir.arg_count {
                LocalRole::Argument
            } else {
                LocalRole::Temporary
            };
            locals.push(Local { role, ty });
            let name = local_names[local.as_usize()]
                .as_deref()
                .map(|name| self.core.types.str(name));
            let origin = self.origin(
                if role == LocalRole::Argument {
                    OriginKind::Argument
                } else {
                    OriginKind::Local
                },
                declaration.source_info,
                name,
            );
            self.core.origins.push_local(origin);
        }
        let signature = Signature {
            arguments: locals
                .iter()
                .filter(|local| local.role == LocalRole::Argument)
                .map(|local| local.ty)
                .collect(),
            result: locals[mir::RETURN_PLACE.as_usize()].ty,
            abi: self.abi_signature()?,
        };
        let (semantic, blocks) = match strategy {
            FnBodyStrategy::HostExtern(descriptor) => {
                (self.body_semantic()?, self.host_function_body(descriptor)?)
            }
            FnBodyStrategy::DerivedCodec(codec_semantic, self_ty) => {
                // Ensure `Self` and its transitive descriptors/export schemas are interned even if
                // the signature carries `&Self` or `Result<Self, JsDecodeError>`.
                self.core.types.type_id(self_ty)?;
                // Minimal valid 1-block stub CFG: link-time `MarshalPool` synthesizes the entire
                // `ToJs`/`FromJs` body from `Interns::types` and `Interns::export_schemas` without
                // leaking `JsObject`/`JsArray`/`JsDecodeError` helper references into `.o`
                // dependencies.
                let origin = self.origin(
                    OriginKind::Terminator,
                    mir.basic_blocks[mir::START_BLOCK].terminator.source_info,
                    None,
                );
                self.core.origins.push_terminator(origin);
                let blocks = vec![BasicBlock {
                    cleanup: false,
                    statements: Vec::new(),
                    terminator: Terminator::Unreachable,
                }];
                (codec_semantic, blocks)
            }
            FnBodyStrategy::Mir => {
                let semantic = self.body_semantic()?;
                let mut blocks = Vec::with_capacity(mir.basic_blocks.len());
                for (block, data) in mir.basic_blocks.iter_enumerated() {
                    blocks.push(self.basic_block(block, data)?);
                }
                (semantic, blocks)
            }
        };
        Ok(Body::Function(FnBody {
            item: item_id(tcx, self.instance),
            semantic,
            signature,
            locals: IndexVec::from(locals),
            blocks: IndexVec::from(blocks),
        }))
    }

    fn abi_signature(&mut self) -> Result<AbiSignature, EncodeDecline> {
        let mir = self.mir;
        let spread = match mir.spread_arg {
            Some(local) => {
                let ty = self.monomorphize(mir.local_decls[local].ty);
                let ty::Tuple(elements) = ty.kind() else {
                    return Err(EncodeDecline::SpreadNotTuple);
                };
                Some(SpreadArgument {
                    local: LocalId(local.as_usize() as u32),
                    arity: u16::try_from(elements.len())
                        .map_err(|_| EncodeDecline::SpreadTooLarge)?,
                })
            }
            None => None,
        };
        let caller_location = self.instance.def.requires_caller_location(self.tcx());
        let inline = match self.instance.def {
            ty::InstanceKind::Item(def_id) => {
                if self.tcx().lang_items().panic_impl() == Some(def_id) {
                    InlineHint::Never
                } else if matches!(
                    self.tcx().def_kind(def_id),
                    rustc_hir::def::DefKind::Fn | rustc_hir::def::DefKind::AssocFn
                ) {
                    if crate::should_prevent_mir_inline(self.tcx(), def_id) {
                        InlineHint::None
                    } else {
                        match self.tcx().codegen_fn_attrs(def_id).inline {
                            rustc_attr_ir::InlineAttr::Never => InlineHint::Never,
                            rustc_attr_ir::InlineAttr::Hint => InlineHint::Hint,
                            rustc_attr_ir::InlineAttr::Always
                            | rustc_attr_ir::InlineAttr::Force { .. } => InlineHint::Always,
                            rustc_attr_ir::InlineAttr::None => InlineHint::None,
                        }
                    }
                } else {
                    InlineHint::None
                }
            }
            _ => InlineHint::None,
        };
        let parameters = mir
            .arg_count
            .checked_sub(usize::from(spread.is_some()))
            .and_then(|count| count.checked_add(spread.map_or(0, |spread| spread.arity.into())))
            .and_then(|count| count.checked_add(usize::from(caller_location)))
            .and_then(|count| u16::try_from(count).ok())
            .ok_or(EncodeDecline::TooManyParameters)?;
        Ok(AbiSignature {
            parameters,
            spread,
            caller_location,
            inline,
        })
    }

    fn body_semantic(&mut self) -> Result<BodySemantic, EncodeDecline> {
        if let ty::InstanceKind::Shim(ty::ShimKind::DropGlue(_, Some(ty))) = self.instance.def {
            let mono_ty = self.monomorphize(ty);
            let loop_bound = crate::jir::classify::drop_glue_loop_bound(self.tcx(), mono_ty);
            return Ok(BodySemantic::DropGlue {
                ty: self.core.types.type_id(mono_ty)?,
                loop_bound,
            });
        }
        if matches!(
            self.instance.def,
            ty::InstanceKind::Item(def_id)
                if self.tcx().lang_items().panic_impl() == Some(def_id)
        ) {
            return Ok(BodySemantic::PanicImpl);
        }
        if !matches!(
            self.instance.def,
            ty::InstanceKind::Shim(ty::ShimKind::DropGlue(..))
        ) {
            if let Some(op) = crate::jir::classify::standard_operation(
                self.tcx(),
                self.instance.def_id(),
                self.instance.args,
            ) {
                return Ok(BodySemantic::Standard(op));
            }
            if matches!(self.instance.def, ty::InstanceKind::Item(_)) {
                if let Some(op) = crate::jir::classify::str_op(
                    self.tcx(),
                    self.instance.def_id(),
                    self.instance.args,
                ) {
                    return Ok(BodySemantic::Standard(op));
                }
            }
        }
        if crate::jir::classify::is_std_container_drop(self.tcx(), self.instance) {
            return Ok(BodySemantic::StdContainerDrop);
        }
        if let Some(section) = super::fn_export_section(self.tcx(), self.instance) {
            if section.is_marshaled()
                && self
                    .core
                    .types
                    .namer
                    .linkage_of(self.instance)
                    .is_exported()
            {
                return Ok(if section.is_unchecked() {
                    BodySemantic::JsExportUnchecked
                } else {
                    BodySemantic::JsExport
                });
            }
        }
        if super::is_js_export_out_fn(self.tcx(), self.instance) {
            return Ok(BodySemantic::JsExportOut);
        }
        if let ty::InstanceKind::Item(def_id) = self.instance.def {
            if matches!(
                self.tcx().def_kind(def_id),
                rustc_hir::def::DefKind::Fn | rustc_hir::def::DefKind::AssocFn
            ) {
                if let Some(section) = self.tcx().codegen_fn_attrs(def_id).link_section {
                    match section.as_str() {
                        mires_marker_abi::export::EXPORT_TO_JS_SECTION => {
                            return Ok(BodySemantic::JsMarshalToJs);
                        }
                        mires_marker_abi::export::EXPORT_FROM_JS_SECTION => {
                            return Ok(BodySemantic::JsMarshalFromJs);
                        }
                        _ => {}
                    }
                }
            }
        }
        Ok(BodySemantic::Ordinary)
    }

    fn basic_block(
        &mut self,
        block: mir::BasicBlock,
        data: &mir::BasicBlockData<'tcx>,
    ) -> Result<BasicBlock, EncodeDecline> {
        let id = block_id(block);
        let mut statements = Vec::with_capacity(data.statements.len());
        for (index, statement) in data.statements.iter().enumerate() {
            let origin = self.origin(OriginKind::Statement, statement.source_info, None);
            self.core.origins.push_statement(origin);
            let kind =
                self.statement(&statement.kind)
                    .map_err(|reason| EncodeDecline::AtStatement {
                        block: id.0,
                        index: index as u32,
                        reason: Box::new(reason),
                    })?;
            statements.push(Statement { kind });
        }
        let terminator = &data.terminator;
        let origin = self.origin(OriginKind::Terminator, terminator.source_info, None);
        self.core.origins.push_terminator(origin);
        let terminator = self
            .terminator(terminator.source_info, &terminator.kind)
            .map_err(|reason| EncodeDecline::AtTerminator {
                block: id.0,
                reason: Box::new(reason),
            })?;
        Ok(BasicBlock {
            cleanup: data.is_cleanup,
            statements,
            terminator,
        })
    }

    fn statement(
        &mut self,
        statement: &mir::StatementKind<'tcx>,
    ) -> Result<StatementKind, EncodeDecline> {
        Ok(match statement {
            mir::StatementKind::Assign(assignment) => StatementKind::Assign {
                destination: self.place(assignment.0)?,
                value: self.rvalue(&assignment.1)?,
            },
            mir::StatementKind::SetDiscriminant {
                place,
                variant_index,
            } => StatementKind::SetDiscriminant {
                place: self.place(**place)?,
                variant: VariantIdx(variant_index.as_u32()),
            },
            mir::StatementKind::StorageLive(local) => {
                StatementKind::StorageLive(LocalId(local.as_usize() as u32))
            }
            mir::StatementKind::StorageDead(local) => {
                StatementKind::StorageDead(LocalId(local.as_usize() as u32))
            }
            mir::StatementKind::Intrinsic(intrinsic) => match &**intrinsic {
                mir::NonDivergingIntrinsic::Assume(value) => {
                    StatementKind::Assume(self.operand(value)?)
                }
                mir::NonDivergingIntrinsic::CopyNonOverlapping(copy) => {
                    // SSA lowering needs the intrinsic name after the intern table is frozen.
                    self.core.types.str("copy_nonoverlapping");
                    StatementKind::CopyNonOverlapping {
                        source: self.operand(&copy.src)?,
                        destination: self.operand(&copy.dst)?,
                        count: self.operand(&copy.count)?,
                    }
                }
            },
            mir::StatementKind::FakeRead(..)
            | mir::StatementKind::PlaceMention(..)
            | mir::StatementKind::AscribeUserType(..)
            | mir::StatementKind::Coverage(..)
            | mir::StatementKind::ConstEvalCounter
            | mir::StatementKind::StorageAlloc(_)
            | mir::StatementKind::Nop
            | mir::StatementKind::BackwardIncompatibleDropHint { .. } => StatementKind::Nop,
        })
    }

    fn rvalue(&mut self, rvalue: &mir::Rvalue<'tcx>) -> Result<Rvalue, EncodeDecline> {
        let tcx = self.tcx();
        Ok(match rvalue {
            mir::Rvalue::Use(value, _) => Rvalue::Use(self.operand(value)?),
            mir::Rvalue::Repeat(value, count) => Rvalue::Repeat {
                value: self.operand(value)?,
                count: self
                    .monomorphize(*count)
                    .try_to_target_usize(tcx)
                    .ok_or(EncodeDecline::RepeatCount)?,
            },
            mir::Rvalue::Ref(_, kind, place) => Rvalue::Reference {
                kind: borrow_kind(*kind),
                place: self.place(*place)?,
            },
            mir::Rvalue::RawPtr(kind, place) => Rvalue::RawPointer {
                kind: raw_pointer_kind(*kind),
                place: self.place(*place)?,
            },
            mir::Rvalue::Cast(kind, value, result) => {
                let from_ty = self.monomorphize(value.ty(&self.mir.local_decls, tcx));
                let to_ty = self.monomorphize(*result);
                self.record_cast_refs(*kind, from_ty, to_ty);
                if matches!(
                    kind,
                    mir::CastKind::PtrToPtr
                        | mir::CastKind::Transmute
                        | mir::CastKind::BoxDerefTransmute
                ) {
                    let peeled_from = crate::value::peel_transparent(tcx, from_ty);
                    let peeled_to = crate::value::peel_transparent(tcx, to_ty);
                    if let (Some(fp), Some(tp)) = (
                        peeled_from.builtin_deref(true),
                        peeled_to.builtin_deref(true),
                    ) {
                        if fp != tp {
                            self.core.types.record_type_name(fp)?;
                            self.core.types.record_type_name(tp)?;
                        }
                    }
                }
                let encoded_kind = self.encode_cast_kind(*kind, from_ty, to_ty);
                Rvalue::Cast {
                    kind: encoded_kind,
                    value: self.operand(value)?,
                    result: self.core.types.type_id(to_ty)?,
                }
            }
            mir::Rvalue::BinaryOp(op, operands) => Rvalue::Binary {
                op: binary_op(*op),
                left: self.operand(&operands.0)?,
                right: self.operand(&operands.1)?,
            },
            mir::Rvalue::UnaryOp(op, value) => Rvalue::Unary {
                op: unary_op(*op),
                value: self.operand(value)?,
            },
            mir::Rvalue::Discriminant(place) => Rvalue::Discriminant(self.place(*place)?),
            mir::Rvalue::Aggregate(kind, operands) => Rvalue::Aggregate {
                kind: self.aggregate_kind(kind)?,
                result: self.type_id(rvalue.ty(&self.mir.local_decls, tcx))?,
                operands: operands
                    .iter()
                    .map(|operand| self.operand(operand))
                    .collect::<Result<_, _>>()?,
            },
            mir::Rvalue::CopyForDeref(place) => Rvalue::CopyForDeref(self.place(*place)?),
            mir::Rvalue::WrapUnsafeBinder(value, _) => {
                Rvalue::WrapUnsafeBinder(self.operand(value)?)
            }
            mir::Rvalue::Reborrow(_, mutable, place) => Rvalue::Reborrow {
                mutable: mutable.is_mut(),
                place: self.place(*place)?,
            },
            mir::Rvalue::ThreadLocalRef(_) => return Err(EncodeDecline::ThreadLocal),
        })
    }

    fn aggregate_kind(
        &mut self,
        kind: &mir::AggregateKind<'tcx>,
    ) -> Result<AggregateKind, EncodeDecline> {
        let tcx = self.tcx();
        Ok(match kind {
            mir::AggregateKind::Array(element) => AggregateKind::Array(self.type_id(*element)?),
            mir::AggregateKind::Tuple => AggregateKind::Tuple,
            mir::AggregateKind::Adt(definition, variant, _, _, active_field) => {
                AggregateKind::Adt {
                    definition: definition_id(tcx, *definition),
                    variant: VariantIdx(variant.as_u32()),
                    active_field: active_field.map(|field| FieldIdx(field.as_u32())),
                }
            }
            mir::AggregateKind::Closure(definition, _) => {
                AggregateKind::Closure(definition_id(tcx, *definition))
            }
            mir::AggregateKind::Coroutine(definition, _) => {
                AggregateKind::Coroutine(definition_id(tcx, *definition))
            }
            mir::AggregateKind::CoroutineClosure(definition, _) => {
                AggregateKind::CoroutineClosure(definition_id(tcx, *definition))
            }
            mir::AggregateKind::RawPtr(pointee, mutable) => AggregateKind::RawPointer {
                pointee: self.type_id(*pointee)?,
                mutable: mutable.is_mut(),
            },
        })
    }

    fn terminator(
        &mut self,
        source_info: mir::SourceInfo,
        terminator: &mir::TerminatorKind<'tcx>,
    ) -> Result<Terminator, EncodeDecline> {
        Ok(match terminator {
            mir::TerminatorKind::Goto { target, .. } => Terminator::Goto(block_id(*target)),
            mir::TerminatorKind::SwitchInt { discr, targets } => Terminator::Switch {
                discriminant: self.operand(discr)?,
                targets: targets
                    .iter()
                    .map(|(value, target)| (value, block_id(target)))
                    .collect(),
                otherwise: block_id(targets.otherwise()),
            },
            mir::TerminatorKind::Return => Terminator::Return,
            mir::TerminatorKind::Unreachable => Terminator::Unreachable,
            mir::TerminatorKind::Call {
                func,
                args,
                destination,
                target,
                unwind,
                fn_span,
                ..
            } => {
                let call_source_info = mir::SourceInfo {
                    span: *fn_span,
                    scope: source_info.scope,
                };
                Terminator::Call(self.call(
                    func,
                    args,
                    *destination,
                    *target,
                    *unwind,
                    call_source_info,
                )?)
            }
            mir::TerminatorKind::Drop {
                place,
                target,
                unwind,
                replace,
                drop,
            } => Terminator::Drop {
                place: self.place(*place)?,
                target: block_id(*target),
                unwind: unwind_action(*unwind),
                replace: *replace,
                async_drop: drop.map(block_id),
                glue: self.drop_glue(*place),
            },
            mir::TerminatorKind::Assert {
                cond,
                expected,
                msg,
                target,
                unwind,
            } => {
                // Drop optional arithmetic overflow checks here where the crate's own
                // `-Coverflow-checks` flag is known, so `mires-link` can emit every remaining
                // `Assert` faithfully (enabling dev-mode overflow checks without affecting
                // release builds or sysroot crates compiled with `-Coverflow-checks=off`).
                if !self.tcx().sess.overflow_checks()
                    && matches!(
                        &**msg,
                        mir::AssertKind::Overflow(
                            mir::BinOp::Add
                                | mir::BinOp::Sub
                                | mir::BinOp::Mul
                                | mir::BinOp::Shl
                                | mir::BinOp::Shr,
                            _,
                            _,
                        )
                    )
                {
                    return Ok(Terminator::Goto(block_id(*target)));
                }
                // Phase C spells a failed MIR assert as a call to a track-caller panic lang item.
                // The Location type is otherwise absent from a producer rlib whose only bounds
                // checks live in that producer, so preserve its descriptor with the assertion.
                self.describe_caller_location_type()?;
                self.record_assert_panic(msg);
                let track_caller = match resolve_caller_location_span(
                    self.tcx(),
                    self.mir,
                    self.instance,
                    source_info,
                ) {
                    Some(span) => CallerLocation::Site(self.caller_location_fact(span)?),
                    None => CallerLocation::None,
                };
                Terminator::Assert {
                    condition: self.operand(cond)?,
                    expected: *expected,
                    message: self.assert_message(msg)?,
                    target: block_id(*target),
                    unwind: unwind_action(*unwind),
                    track_caller,
                }
            }
            mir::TerminatorKind::UnwindResume => Terminator::UnwindResume,
            mir::TerminatorKind::UnwindTerminate(reason) => {
                Terminator::UnwindTerminate(terminate_reason(*reason))
            }
            mir::TerminatorKind::FalseEdge {
                real_target,
                imaginary_target,
            } => Terminator::FalseEdge {
                real: block_id(*real_target),
                imaginary: block_id(*imaginary_target),
            },
            mir::TerminatorKind::FalseUnwind {
                real_target,
                unwind,
            } => Terminator::FalseUnwind {
                real: block_id(*real_target),
                unwind: unwind_action(*unwind),
            },
            other => {
                return Err(EncodeDecline::UnsupportedTerminator {
                    name: other.name().to_owned(),
                })
            }
        })
    }

    fn assert_message(
        &mut self,
        message: &mir::AssertMessage<'tcx>,
    ) -> Result<AssertMessage, EncodeDecline> {
        Ok(match message {
            mir::AssertKind::BoundsCheck { len, index } => AssertMessage::BoundsCheck {
                length: self.operand(len)?,
                index: self.operand(index)?,
            },
            mir::AssertKind::Overflow(op, left, right) => AssertMessage::Overflow {
                op: binary_op(*op),
                left: self.operand(left)?,
                right: self.operand(right)?,
            },
            mir::AssertKind::OverflowNeg(value) => AssertMessage::OverflowNeg(self.operand(value)?),
            mir::AssertKind::DivisionByZero(value) => {
                AssertMessage::DivisionByZero(self.operand(value)?)
            }
            mir::AssertKind::RemainderByZero(value) => {
                AssertMessage::RemainderByZero(self.operand(value)?)
            }
            mir::AssertKind::ResumedAfterReturn(kind) => {
                AssertMessage::ResumedAfterReturn(coroutine_kind(*kind))
            }
            mir::AssertKind::ResumedAfterPanic(kind) => {
                AssertMessage::ResumedAfterPanic(coroutine_kind(*kind))
            }
            mir::AssertKind::ResumedAfterDrop(kind) => {
                AssertMessage::ResumedAfterDrop(coroutine_kind(*kind))
            }
            mir::AssertKind::MisalignedPointerDereference { required, found } => {
                AssertMessage::MisalignedPointer {
                    required: self.operand(required)?,
                    found: self.operand(found)?,
                }
            }
            mir::AssertKind::NullPointerDereference => AssertMessage::NullPointer,
            mir::AssertKind::NullReferenceConstructed => AssertMessage::NullReference,
            mir::AssertKind::InvalidEnumConstruction(value) => {
                AssertMessage::InvalidEnum(self.operand(value)?)
            }
        })
    }

    pub(super) fn operand(
        &mut self,
        operand: &mir::Operand<'tcx>,
    ) -> Result<Operand, EncodeDecline> {
        let tcx = self.tcx();
        match operand {
            mir::Operand::Copy(place) => {
                let place = self.place(*place)?;
                Ok(Operand {
                    ty: place.ty,
                    kind: OperandKind::Copy(place),
                })
            }
            mir::Operand::Move(place) => {
                let place = self.place(*place)?;
                Ok(Operand {
                    ty: place.ty,
                    kind: OperandKind::Move(place),
                })
            }
            mir::Operand::Constant(constant) => {
                let ty = self.type_id(operand.ty(&self.mir.local_decls, tcx))?;
                let constant = self.constant(constant)?;
                Ok(Operand {
                    ty,
                    kind: OperandKind::Constant(constant),
                })
            }
            mir::Operand::RuntimeChecks(check) => {
                let ty = self.type_id(operand.ty(&self.mir.local_decls, tcx))?;
                Ok(Operand {
                    ty,
                    kind: OperandKind::RuntimeCheck(check.value(tcx.sess)),
                })
            }
        }
    }

    pub(super) fn place(&mut self, place: mir::Place<'tcx>) -> Result<Place, EncodeDecline> {
        let tcx = self.tcx();
        if place.projection.is_empty() {
            let ty = match self.local_tys.get(place.local.as_usize()).copied() {
                Some(ty) => ty,
                None => self.type_id(place.ty(&self.mir.local_decls, tcx).ty)?,
            };
            return Ok(Place {
                local: LocalId(place.local.as_usize() as u32),
                projection: Vec::new(),
                ty,
            });
        }
        let mut projection = Vec::with_capacity(place.projection.len());
        for (base_ref, element) in place.iter_projections() {
            projection.push(match element {
                mir::PlaceElem::Deref => Projection::Deref,
                mir::PlaceElem::Field(field, ty) => Projection::Field {
                    field: FieldIdx(field.as_u32()),
                    ty: self.type_id(ty)?,
                },
                mir::PlaceElem::Index(local) => Projection::Index(LocalId(local.as_usize() as u32)),
                mir::PlaceElem::ConstantIndex {
                    offset,
                    min_length,
                    from_end,
                } => Projection::ConstantIndex {
                    offset,
                    min_length,
                    from_end,
                },
                mir::PlaceElem::Subslice { from, to, from_end } => {
                    Projection::Subslice { from, to, from_end }
                }
                mir::PlaceElem::Downcast(_, variant) => Projection::Downcast {
                    variant: VariantIdx(variant.as_u32()),
                },
                mir::PlaceElem::OpaqueCast(ty) => Projection::OpaqueCast(self.type_id(ty)?),
                mir::PlaceElem::UnwrapUnsafeBinder(ty) => {
                    Projection::UnwrapUnsafeBinder(self.type_id(ty)?)
                }
                mir::PlaceElem::PhantomDeref => {
                    return Err(EncodeDecline::Invalid {
                        message: "encountered `PhantomDeref` projection in codegen MIR".to_owned(),
                    });
                }
                mir::PlaceElem::Wrap(wrapper) => {
                    let base_ty = self.monomorphize(base_ref.ty(&self.mir.local_decls, tcx).ty);
                    let wrapped_ty = wrapper.wrap_type(tcx, base_ty);
                    Projection::OpaqueCast(self.type_id(wrapped_ty)?)
                }
            });
        }
        Ok(Place {
            local: LocalId(place.local.as_usize() as u32),
            projection,
            ty: self.type_id(place.ty(&self.mir.local_decls, tcx).ty)?,
        })
    }

    /// Records the panic lang item referenced by a MIR `Assert` terminator so JIR lowering
    /// (`emit.rs::assert_failure`) and link reachability find it in `summary.deps`.
    fn record_assert_panic(&mut self, msg: &mir::AssertMessage<'tcx>) {
        let tcx = self.tcx();
        let lang_item = match msg {
            mir::AssertKind::BoundsCheck { .. } => LangItem::PanicBoundsCheck,
            mir::AssertKind::MisalignedPointerDereference { .. } => {
                LangItem::PanicMisalignedPointerDereference
            }
            mir::AssertKind::InvalidEnumConstruction(_) => LangItem::PanicInvalidEnumConstruction,
            other => other.panic_function(),
        };
        if let Some(def_id) = tcx
            .lang_items()
            .get(lang_item)
            .filter(|def_id| tcx.generics_of(*def_id).count() == 0)
        {
            let panic = Instance::mono(tcx, def_id);
            self.core
                .extra_refs
                .insert(self.core.types.namer.fn_name(panic));
        }
    }

    /// Records auxiliary link-level references implied by pointer coercions (`Unsize` vtables,
    /// `ReifyFnPointer` target items, `ClosureFnPointer` `call_once` shims).
    fn record_cast_refs(&mut self, kind: mir::CastKind, from_ty: Ty<'tcx>, to_ty: Ty<'tcx>) {
        let mir::CastKind::PointerCoercion(coercion, _) = kind else {
            return;
        };
        let tcx = self.tcx();
        match coercion {
            PointerCoercion::Unsize => self.record_unsize_vtables(from_ty, to_ty),
            PointerCoercion::ReifyFnPointer(_) => {
                if let ty::FnDef(def, args) = crate::value::peel_pattern(from_ty).kind() {
                    if let Some(Ok(Some(inst))) = args
                        .no_bound_vars()
                        .map(|a| Instance::try_resolve(tcx, typing_env(), def, a))
                    {
                        self.core
                            .extra_refs
                            .insert(self.core.types.namer.fn_name(inst));
                    }
                }
            }
            PointerCoercion::ClosureFnPointer(_) => {
                if let ty::Closure(def, args) = crate::value::peel_pattern(from_ty).kind() {
                    let shim = Instance::resolve_closure(tcx, def, args, ty::ClosureKind::FnOnce);
                    self.core
                        .extra_refs
                        .insert(self.core.types.namer.fn_name(shim));
                }
            }
            _ => {}
        }
    }

    /// Resolves a MIR `CastKind` to JIR-S `CastKind`, recording the exact supertrait vtable slot
    /// (`CastKind::DynUpcast { slot }`) for `dyn -> dyn` pointer unsizing coercions.
    fn encode_cast_kind(
        &self,
        kind: mir::CastKind,
        from_ty: Ty<'tcx>,
        to_ty: Ty<'tcx>,
    ) -> CastKind {
        if let mir::CastKind::PointerCoercion(PointerCoercion::Unsize, _) = kind {
            if let Some(upcast) = self.dyn_upcast_slot(from_ty, to_ty, 0) {
                return CastKind::DynUpcast {
                    slot: upcast.slot(),
                };
            }
        }
        cast_kind(kind)
    }

    /// Returns `Some(upcast)` when an `Unsize` coercion pair performs a `dyn -> dyn` trait-object
    /// upcast (directly or through transparent wrappers / matching `CoerceUnsized` structs).
    fn dyn_upcast_slot(&self, from_ty: Ty<'tcx>, to_ty: Ty<'tcx>, depth: u32) -> Option<DynUpcast> {
        if depth >= 16 {
            return None;
        }
        let tcx = self.tcx();
        let from_ty = crate::value::peel_pattern(from_ty);
        let to_ty = crate::value::peel_pattern(to_ty);
        match (from_ty.kind(), to_ty.kind()) {
            (
                ty::Ref(_, source, _) | ty::RawPtr(source, _),
                ty::Ref(_, target, _) | ty::RawPtr(target, _),
            ) => {
                let (source_tail, target_tail) =
                    tcx.struct_lockstep_tails_for_codegen(source, target, typing_env());
                if matches!(source_tail.kind(), ty::Dynamic(..))
                    && matches!(target_tail.kind(), ty::Dynamic(..))
                {
                    if source_tail == target_tail {
                        return Some(DynUpcast::PrimaryOrAuto);
                    }
                    let upcast = tcx
                        .supertrait_vtable_slot((source_tail, target_tail))
                        .map_or(DynUpcast::PrimaryOrAuto, |idx| {
                            DynUpcast::NonPrimarySlot(idx as u32)
                        });
                    return Some(upcast);
                }
                None
            }
            (ty::Adt(def_a, args_a), ty::Adt(def_b, args_b)) => {
                if let (Some(from_field), Some(to_field)) = (
                    crate::value::transparent_field(tcx, from_ty),
                    crate::value::transparent_field(tcx, to_ty),
                ) {
                    return self.dyn_upcast_slot(from_field, to_field, depth + 1);
                }
                if def_a == def_b && def_a.is_struct() {
                    let variant = def_a.non_enum_variant();
                    for field in &variant.fields {
                        let field_from =
                            tcx.normalize_erasing_regions(typing_env(), field.ty(tcx, args_a));
                        let field_to =
                            tcx.normalize_erasing_regions(typing_env(), field.ty(tcx, args_b));
                        if field_from != field_to && !crate::value::is_zst(tcx, field_from) {
                            return self.dyn_upcast_slot(field_from, field_to, depth + 1);
                        }
                    }
                }
                None
            }
            _ => None,
        }
    }

    /// Walks an `Unsize` coercion pair to queue any concrete-to-`dyn` vtable for interning and
    /// record its link name in `extra_refs`.
    fn record_unsize_vtables(&mut self, from_ty: Ty<'tcx>, to_ty: Ty<'tcx>) {
        let tcx = self.tcx();
        let from_ty = crate::value::peel_pattern(from_ty);
        let to_ty = crate::value::peel_pattern(to_ty);
        match (from_ty.kind(), to_ty.kind()) {
            (
                ty::Ref(_, source, _) | ty::RawPtr(source, _),
                ty::Ref(_, target, _) | ty::RawPtr(target, _),
            ) => {
                let (source, target) =
                    tcx.struct_lockstep_tails_for_codegen(source, target, typing_env());
                if !matches!(source.kind(), ty::Dynamic(..)) {
                    if let ty::Dynamic(data, ..) = target.kind() {
                        let principal = data
                            .principal()
                            .map(|p| tcx.instantiate_bound_regions_with_erased(p));
                        self.core.pending_vtables.push((source, principal));
                        let name = self.core.types.namer.vtable_name(source, principal);
                        self.core.extra_refs.insert(name);
                    }
                }
            }
            (ty::Adt(def_a, args_a), ty::Adt(def_b, args_b)) => {
                if let (Some(from_field), Some(to_field)) = (
                    crate::value::transparent_field(tcx, from_ty),
                    crate::value::transparent_field(tcx, to_ty),
                ) {
                    self.record_unsize_vtables(from_field, to_field);
                } else if def_a == def_b {
                    let variant = def_a.non_enum_variant();
                    for field in &variant.fields {
                        let field_from =
                            tcx.normalize_erasing_regions(typing_env(), field.ty(tcx, args_a));
                        let field_to =
                            tcx.normalize_erasing_regions(typing_env(), field.ty(tcx, args_b));
                        if field_from != field_to && !crate::value::is_zst(tcx, field_from) {
                            self.record_unsize_vtables(field_from, field_to);
                        }
                    }
                }
            }
            _ => {}
        }
    }
    /// Detects an eligible `#[derive(ToJs)]` or `#[derive(FromJs)]` trait impl method whose body
    /// can be replaced directly by link-time `MarshalPool` (`BodySemantic::{JsCodecToJs, JsCodecFromJs}`).
    fn detect_derived_codec(&mut self) -> Option<(BodySemantic, Ty<'tcx>)> {
        let tcx = self.tcx();
        let ty::InstanceKind::Item(def_id) = self.instance.def else {
            return None;
        };
        let associated = tcx.opt_associated_item(def_id)?;
        let ty::AssocContainer::TraitImpl(Ok(trait_item)) = associated.container else {
            return None;
        };
        let trait_def = tcx.parent(trait_item);
        if tcx.crate_name(trait_def.krate).as_str() != "mires" {
            return None;
        }
        let (semantic, dir) = match (
            tcx.item_name(trait_def).as_str(),
            tcx.item_name(def_id).as_str(),
        ) {
            ("ToJs", "to_js") => (BodySemantic::JsCodecToJs, CodecDir::ToJs),
            ("FromJs", "from_js") => (BodySemantic::JsCodecFromJs, CodecDir::FromJs),
            _ => return None,
        };
        let self_ty = tcx.normalize_erasing_regions(
            typing_env(),
            tcx.type_of(tcx.parent(def_id))
                .instantiate(tcx, self.instance.args),
        );
        let namer = self.core.types.namer;
        let mut boundary_cache = self.core.types.boundary_cache();
        if is_marshal_codec_eligible(tcx, namer, self_ty, dir, &mut boundary_cache) {
            Some((semantic, self_ty))
        } else {
            None
        }
    }
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum CodecDir {
    ToJs,
    FromJs,
}

fn has_derived_codec(tcx: TyCtxt<'_>, def_id: DefId, dir: CodecDir) -> bool {
    match dir {
        CodecDir::ToJs => crate::naming::has_derived_to_js(tcx, def_id),
        CodecDir::FromJs => crate::naming::has_derived_from_js(tcx, def_id),
    }
}

/// Whether `self_ty` is a `#[derive(ToJs)]` / `#[derive(FromJs)]` ADT whose entire transitive
/// field graph is supported by link-time `MarshalPool` codec lowering.
fn is_marshal_codec_eligible<'tcx>(
    tcx: TyCtxt<'tcx>,
    namer: &Namer<'tcx>,
    self_ty: Ty<'tcx>,
    dir: CodecDir,
    boundary_cache: &mut BoundaryCache<'_>,
) -> bool {
    let self_ty = tcx.normalize_erasing_regions(typing_env(), ty::Unnormalized::new_wip(self_ty));
    let ty::Adt(def, _) = self_ty.kind() else {
        return false;
    };
    if def.is_union()
        || crate::jir::classify::classify_boundary_cached(tcx, def.did(), boundary_cache)
            != BoundaryKind::None
        || !has_derived_codec(tcx, def.did(), dir)
    {
        return false;
    }
    let mut visited = FxHashSet::default();
    is_codec_ty_eligible(tcx, namer, self_ty, dir, boundary_cache, &mut visited)
}

fn is_codec_ty_eligible<'tcx>(
    tcx: TyCtxt<'tcx>,
    namer: &Namer<'tcx>,
    ty: Ty<'tcx>,
    dir: CodecDir,
    boundary_cache: &mut BoundaryCache<'_>,
    visited: &mut FxHashSet<Ty<'tcx>>,
) -> bool {
    let ty = crate::value::peel_pattern(
        tcx.normalize_erasing_regions(typing_env(), ty::Unnormalized::new_wip(ty)),
    );
    if !visited.insert(ty) {
        return true;
    }
    match ty.kind() {
        ty::Bool | ty::Char | ty::Float(ty::FloatTy::F32 | ty::FloatTy::F64) => true,
        ty::Int(int_ty) => !matches!(int_ty, ty::IntTy::I128),
        ty::Uint(uint_ty) => !matches!(uint_ty, ty::UintTy::U128),
        ty::Tuple(elems) => elems
            .iter()
            .all(|elem| is_codec_ty_eligible(tcx, namer, elem, dir, boundary_cache, visited)),
        ty::Array(elem, _) => is_codec_ty_eligible(tcx, namer, elem, dir, boundary_cache, visited),
        ty::Adt(def, args) => {
            is_codec_adt_eligible(tcx, namer, def, args, dir, boundary_cache, visited)
        }
        _ => false,
    }
}

fn is_codec_adt_eligible<'tcx>(
    tcx: TyCtxt<'tcx>,
    namer: &Namer<'tcx>,
    def: ty::AdtDef<'tcx>,
    args: ty::GenericArgs<'tcx>,
    dir: CodecDir,
    boundary_cache: &mut BoundaryCache<'_>,
    visited: &mut FxHashSet<Ty<'tcx>>,
) -> bool {
    let boundary = crate::jir::classify::classify_boundary_cached(tcx, def.did(), boundary_cache);
    match boundary {
        BoundaryKind::String
        | BoundaryKind::HostAny
        | BoundaryKind::JsString
        | BoundaryKind::JsUint8Array
        | BoundaryKind::JsObject
        | BoundaryKind::JsArray
        | BoundaryKind::Opaque => true,
        BoundaryKind::Vec => {
            crate::jir::classify::allocator_matches_global(tcx, args, 1) == Some(true)
                && args.types().next().is_some_and(|elem| {
                    is_codec_ty_eligible(tcx, namer, elem, dir, boundary_cache, visited)
                })
        }
        BoundaryKind::Option => args.types().next().is_some_and(|inner| {
            is_codec_ty_eligible(tcx, namer, inner, dir, boundary_cache, visited)
        }),
        BoundaryKind::Box => {
            crate::jir::classify::allocator_matches_global(tcx, args, 1) == Some(true)
                && args.types().next().is_some_and(|inner| {
                    inner.is_sized(tcx, typing_env())
                        && is_codec_ty_eligible(tcx, namer, inner, dir, boundary_cache, visited)
                })
        }
        BoundaryKind::Result => {
            let mut type_args = args.types();
            let (Some(ok_ty), Some(err_ty)) = (type_args.next(), type_args.next()) else {
                return false;
            };
            is_codec_ty_eligible(tcx, namer, ok_ty, dir, boundary_cache, visited)
                && is_codec_ty_eligible(tcx, namer, err_ty, dir, boundary_cache, visited)
        }
        BoundaryKind::HostHashMap => {
            let mut type_args = args.types();
            let (Some(key_ty), Some(val_ty)) = (type_args.next(), type_args.next()) else {
                return false;
            };
            let key_is_string = matches!(
                key_ty.kind(),
                ty::Adt(k_def, _)
                    if crate::jir::classify::classify_boundary_cached(
                        tcx,
                        k_def.did(),
                        boundary_cache
                    ) == BoundaryKind::String
            );
            key_is_string && is_codec_ty_eligible(tcx, namer, val_ty, dir, boundary_cache, visited)
        }
        BoundaryKind::BTreeMap
        | BoundaryKind::StdHashMap
        | BoundaryKind::BTreeSet
        | BoundaryKind::StdHashSet
        | BoundaryKind::HostHashSet
        | BoundaryKind::JsMapEntries
        | BoundaryKind::JsBTreeMapEntries
        | BoundaryKind::JsSetEntries
        | BoundaryKind::JsBTreeSetEntries
        | BoundaryKind::JsFn
        | BoundaryKind::JsCallback
        | BoundaryKind::Promise
        | BoundaryKind::TypedPromise
        | BoundaryKind::HostBox
        | BoundaryKind::DisposableCallback => false,
        BoundaryKind::None => {
            if def.is_union()
                || (def.is_enum() && def.variants().is_empty())
                || !has_derived_codec(tcx, def.did(), dir)
            {
                return false;
            }
            let loaded_schema = namer.export_schema_loaded(def.did());
            let is_enum = def.is_enum();
            for variant in def.variants() {
                let variant_opt = is_enum.then(|| variant.name.as_str());
                for field in &variant.fields {
                    let flags = loaded_schema.as_ref().map_or(ExportFieldFlags::NONE, |s| {
                        s.schema.field_flags(variant_opt, field.name.as_str())
                    });
                    let field_ty = tcx.normalize_erasing_regions(typing_env(), field.ty(tcx, args));
                    if dir == CodecDir::FromJs
                        && flags.needs_default()
                        && crate::jir::types::resolve_default_instance(tcx, field_ty).is_none()
                    {
                        return false;
                    }
                    if flags.is_skip() {
                        continue;
                    }
                    if flags.skip_if_none()
                        && !matches!(
                            field_ty.kind(),
                            ty::Adt(f_def, _)
                                if crate::jir::classify::classify_boundary_cached(
                                    tcx,
                                    f_def.did(),
                                    boundary_cache
                                ) == BoundaryKind::Option
                        )
                    {
                        return false;
                    }
                    if !is_codec_ty_eligible(tcx, namer, field_ty, dir, boundary_cache, visited) {
                        return false;
                    }
                }
            }
            true
        }
    }
}

pub(super) fn block_id(block: mir::BasicBlock) -> BlockId {
    BlockId(block.as_usize() as u32)
}

fn borrow_kind(kind: mir::BorrowKind) -> BorrowKind {
    match kind {
        mir::BorrowKind::Shared => BorrowKind::Shared,
        mir::BorrowKind::Fake(mir::FakeBorrowKind::Shallow) => BorrowKind::FakeShallow,
        mir::BorrowKind::Fake(mir::FakeBorrowKind::Deep) => BorrowKind::FakeDeep,
        mir::BorrowKind::Mut {
            kind: mir::MutBorrowKind::Default,
        } => BorrowKind::Mutable,
        mir::BorrowKind::Mut {
            kind: mir::MutBorrowKind::TwoPhaseBorrow,
        } => BorrowKind::TwoPhase,
        mir::BorrowKind::Mut {
            kind: mir::MutBorrowKind::ClosureCapture,
        } => BorrowKind::ClosureCapture,
    }
}

fn raw_pointer_kind(kind: mir::RawPtrKind) -> RawPointerKind {
    match kind {
        mir::RawPtrKind::Const => RawPointerKind::Const,
        mir::RawPtrKind::Mut => RawPointerKind::Mutable,
        mir::RawPtrKind::FakeForPtrMetadata => RawPointerKind::FakeForMetadata,
    }
}

fn cast_kind(kind: mir::CastKind) -> CastKind {
    match kind {
        mir::CastKind::PointerExposeProvenance => CastKind::PointerExposeProvenance,
        mir::CastKind::PointerWithExposedProvenance => CastKind::PointerWithExposedProvenance,
        mir::CastKind::PointerCoercion(..) => CastKind::PointerCoercion,
        mir::CastKind::IntToInt => CastKind::IntToInt,
        mir::CastKind::FloatToInt => CastKind::FloatToInt,
        mir::CastKind::FloatToFloat => CastKind::FloatToFloat,
        mir::CastKind::IntToFloat => CastKind::IntToFloat,
        mir::CastKind::PtrToPtr => CastKind::PtrToPtr,
        mir::CastKind::FnPtrToPtr => CastKind::FnPtrToPtr,
        mir::CastKind::Transmute | mir::CastKind::BoxDerefTransmute => CastKind::Transmute,
        mir::CastKind::Subtype => CastKind::Subtype,
    }
}

fn unary_op(op: mir::UnOp) -> UnaryOp {
    match op {
        mir::UnOp::Not => UnaryOp::Not,
        mir::UnOp::Neg => UnaryOp::Neg,
        mir::UnOp::PtrMetadata => UnaryOp::PtrMetadata,
    }
}

fn binary_op(op: mir::BinOp) -> BinaryOp {
    match op {
        mir::BinOp::Add => BinaryOp::Add,
        mir::BinOp::AddUnchecked => BinaryOp::AddUnchecked,
        mir::BinOp::AddWithOverflow => BinaryOp::AddWithOverflow,
        mir::BinOp::Sub => BinaryOp::Sub,
        mir::BinOp::SubUnchecked => BinaryOp::SubUnchecked,
        mir::BinOp::SubWithOverflow => BinaryOp::SubWithOverflow,
        mir::BinOp::Mul => BinaryOp::Mul,
        mir::BinOp::MulUnchecked => BinaryOp::MulUnchecked,
        mir::BinOp::MulWithOverflow => BinaryOp::MulWithOverflow,
        mir::BinOp::Div => BinaryOp::Div,
        mir::BinOp::Rem => BinaryOp::Rem,
        mir::BinOp::BitXor => BinaryOp::BitXor,
        mir::BinOp::BitAnd => BinaryOp::BitAnd,
        mir::BinOp::BitOr => BinaryOp::BitOr,
        mir::BinOp::Shl => BinaryOp::Shl,
        mir::BinOp::ShlUnchecked => BinaryOp::ShlUnchecked,
        mir::BinOp::Shr => BinaryOp::Shr,
        mir::BinOp::ShrUnchecked => BinaryOp::ShrUnchecked,
        mir::BinOp::Eq => BinaryOp::Eq,
        mir::BinOp::Lt => BinaryOp::Lt,
        mir::BinOp::Le => BinaryOp::Le,
        mir::BinOp::Ne => BinaryOp::Ne,
        mir::BinOp::Ge => BinaryOp::Ge,
        mir::BinOp::Gt => BinaryOp::Gt,
        mir::BinOp::Cmp => BinaryOp::Cmp,
        mir::BinOp::Offset => BinaryOp::Offset,
    }
}

fn coroutine_kind(kind: rustc_hir::CoroutineKind) -> CoroutineKind {
    match kind {
        rustc_hir::CoroutineKind::Desugared(kind, source) => CoroutineKind::Desugared {
            kind: match kind {
                rustc_hir::CoroutineDesugaring::Async => CoroutineDesugaring::Async,
                rustc_hir::CoroutineDesugaring::Gen => CoroutineDesugaring::Gen,
                rustc_hir::CoroutineDesugaring::AsyncGen => CoroutineDesugaring::AsyncGen,
            },
            source: match source {
                rustc_hir::CoroutineSource::Block => CoroutineSource::Block,
                rustc_hir::CoroutineSource::Closure => CoroutineSource::Closure,
                rustc_hir::CoroutineSource::Fn => CoroutineSource::Function,
            },
        },
        rustc_hir::CoroutineKind::Coroutine(movability) => CoroutineKind::Coroutine {
            movable: matches!(movability, rustc_hir::Movability::Movable),
        },
    }
}

pub(super) fn unwind_action(action: mir::UnwindAction) -> Unwind {
    match action {
        mir::UnwindAction::Continue => Unwind::Continue,
        mir::UnwindAction::Unreachable => Unwind::Unreachable,
        mir::UnwindAction::Terminate(reason) => Unwind::Terminate(terminate_reason(reason)),
        mir::UnwindAction::Cleanup(block) => Unwind::Cleanup(block_id(block)),
    }
}

fn terminate_reason(reason: mir::UnwindTerminateReason) -> TerminateReason {
    match reason {
        mir::UnwindTerminateReason::Abi => TerminateReason::Abi,
        mir::UnwindTerminateReason::InCleanup => TerminateReason::InCleanup,
    }
}
