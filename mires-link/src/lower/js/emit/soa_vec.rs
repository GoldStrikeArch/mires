//! Phase C JavaScript lowering for first-class typed SSA
//! [`mires_jir_ssa::repr::OpKind::SoaVec`] operations.
//!
//! Resolves `SoaLayout` once from [`mires_jir_ssa::repr::SoaVecMeta::elem_ty`] and dispatches
//! exhaustively over all 29 [`SoaVecAction`] variants directly into the shared layout-driven
//! builders in [`crate::lower::js::soa`] (zero `VecRepr` / `HeapPlan` re-queries).

use mires_jir_ssa::repr::{Op, SoaVecAction, SoaVecOp, ValueId};

use crate::jir::decline::OpClass;

use super::super::call::Lowered;
use super::super::{decline, JsCx, Res};

impl JsCx<'_> {
    /// Lowers a committed [`mires_jir_ssa::repr::OpKind::SoaVec`] operation into prelude
    /// statements and an optional value expression.
    pub(in super::super) fn lower_soa_vec_op(&mut self, op: &Op, soa: &SoaVecOp) -> Res<Lowered> {
        let layout = self.soa_layout(soa.meta.elem_ty).ok_or_else(|| {
            decline(
                OpClass::Call,
                format!(
                    "committed {} references element type {:032x} with no SoA layout",
                    soa.op_name(),
                    soa.meta.elem_ty.0
                ),
            )
        })?;
        let mut args_buf = [ValueId(0); 3];
        let args = soa.action.args_buf(&mut args_buf);

        let lowered = match soa.action {
            // Core universal SoA `Vec` hooks (all 20).
            SoaVecAction::New
            | SoaVecAction::WithCapacity { .. }
            | SoaVecAction::FromElemZeroed { .. }
            | SoaVecAction::FromArray { .. }
            | SoaVecAction::Capacity { .. }
            | SoaVecAction::AsPtr { .. }
            | SoaVecAction::AsMutPtr { .. }
            | SoaVecAction::AsSlice { .. }
            | SoaVecAction::AsMutSlice { .. }
            | SoaVecAction::Reserve { .. }
            | SoaVecAction::ReserveExact { .. }
            | SoaVecAction::TryReserve { .. }
            | SoaVecAction::TryReserveExact { .. }
            | SoaVecAction::ShrinkTo { .. }
            | SoaVecAction::TryShrinkTo { .. }
            | SoaVecAction::GrowOne { .. }
            | SoaVecAction::Push { .. }
            | SoaVecAction::PushMut { .. }
            | SoaVecAction::Pop { .. }
            | SoaVecAction::IntoBoxedSlice { .. } => {
                let std_op = soa.action.std_op().ok_or_else(|| {
                    decline(
                        OpClass::Call,
                        format!("{} missing StandardOperation", soa.op_name()),
                    )
                })?;
                self.lower_soa_vec_call_with_layout(op, layout, std_op, args)?
            }
            // SoA `Vec` methods (4).
            SoaVecAction::Resize { .. } => self.lower_soa_vec_resize_with_layout(layout, args)?,
            SoaVecAction::Clear { .. }
            | SoaVecAction::Truncate { .. }
            | SoaVecAction::SwapRemove { .. } => {
                let std_op = soa.action.std_op().ok_or_else(|| {
                    decline(
                        OpClass::Call,
                        format!("{} missing StandardOperation", soa.op_name()),
                    )
                })?;
                self.lower_soa_vec_method_with_layout(op, layout, std_op, args)?
            }
            // SoA slice reverse / revswap (2).
            SoaVecAction::SliceReverse { .. } => {
                self.lower_soa_slice_reverse_with_layout(layout, true, args)?
            }
            SoaVecAction::SliceRevSwap { .. } => {
                self.lower_soa_slice_reverse_with_layout(layout, false, args)?
            }
            // SoA slice & pointer intrinsics (3).
            SoaVecAction::SliceGetUnchecked { .. }
            | SoaVecAction::TypedSwapNonoverlapping { .. }
            | SoaVecAction::PtrCopy { .. } => {
                let name = soa.action.intrinsic_name().ok_or_else(|| {
                    decline(
                        OpClass::Call,
                        format!("{} missing intrinsic name", soa.op_name()),
                    )
                })?;
                self.lower_soa_intrinsic_with_layout(op, layout, name, args)?
            }
        };

        lowered.ok_or_else(|| {
            decline(
                OpClass::Call,
                format!(
                    "committed {} failed to lower for SoA element type {:032x}",
                    soa.op_name(),
                    soa.meta.elem_ty.0
                ),
            )
        })
    }
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, BTreeSet};
    use std::num::NonZeroU64;
    use std::process::Command;

    use mires_jir_ssa::repr::{
        BlockTarget, CallLikeThrowingOpKind, Carrier, CarrierCommit, FuncBuilder, InvokeOp, OpKind,
        PreAbi, RAssertMessage, RCallee, RTerm, Root, SoaVecAction, SwitchCase,
    };
    use mires_jsast::jsast;
    use mires_object::index_vec::{Idx, IndexVec};
    use mires_object::item::JsName;
    use mires_object::jir::interns::Interns;
    use mires_object::jir::origin::{CallerLocation, OriginId};
    use mires_object::jir::semantic::{
        AbiSignature, BinaryOp, BodySemantic, CallSemantic, CastKind, ConstTree, DefinitionId,
        FnBody, ItemId, Signature, StandardOperation, UnaryOp,
    };
    use mires_object::jir::summary::ItemSummary;
    use mires_object::jir::types::{
        AdtKind, FieldDescriptor, FieldKey, HeapAllocator, IntFacts, IntWidth, JsFacts, JsShape,
        LayoutFacts, NominalAbi, PinnedBoundary, PointerForm, StructCandidate, StructMeta,
        TypeDescriptor, TypeId, TypeKind,
    };
    use mires_object::jir::Body;
    use mires_object::opts::{OptimizerConfig, Opts, Profile};

    use crate::analysis::heap::HeapPlan;
    use crate::lower::js::function::lower_probe_verified;
    use crate::lower::js::soa::needed_helper_items;
    use crate::lower::{CallRetargets, LowerInput, StrWireRepr, WholeProgramPlans};
    use crate::opt::soa_vec_lower::lower_soa_vec;
    use crate::opt::witness::WitnessBatch;
    use crate::plan::soa_vec::{
        SoaAggregate, SoaAggregateKind, SoaChild, SoaChildKind, SoaColIdx, SoaField, SoaFieldKey,
        SoaFields, SoaLayout, SoaPlan, SoaScalar,
    };

    struct SoaE2eTypes {
        interns: Interns,
        s_hook: mires_object::jir::interns::StrId,
        s_slice_get_unchecked: mires_object::jir::interns::StrId,
        t_unit: TypeId,
        t_bool: TypeId,
        t_i32: TypeId,
        t_usize: TypeId,
        t_pair: TypeId,
        t_vec: TypeId,
        t_ref_vec: TypeId,
        t_mut_vec: TypeId,
        t_ref_slice: TypeId,
        t_mut_slice: TypeId,
        t_ref_pair: TypeId,
        soa_plan: SoaPlan,
    }

    #[expect(
        clippy::too_many_lines,
        reason = "fixture constructs a complete TypeTable and SoaPlan for Point { x: i32, y: i32 }"
    )]
    fn build_soa_e2e_types() -> SoaE2eTypes {
        let mut interns = Interns::new();
        let s_vec = interns.intern_str("Vec");
        let s_global = interns.intern_str("Global");
        let s_pair = interns.intern_str("Point");
        let s_x = interns.intern_str("x");
        let s_y = interns.intern_str("y");
        let s_buf = interns.intern_str("buf");
        let s_len = interns.intern_str("len");
        let s_hook = interns.intern_str("soa_hook");
        let s_slice_get_unchecked = interns.intern_str("slice_get_unchecked");

        let t_unit = TypeId(1);
        let t_bool = TypeId(2);
        let t_i32 = TypeId(3);
        let t_usize = TypeId(4);
        let t_global = TypeId(5);
        let t_pair = TypeId(6);
        let t_vec = TypeId(7);
        let t_ref_vec = TypeId(8);
        let t_mut_vec = TypeId(9);
        let t_slice = TypeId(10);
        let t_ref_slice = TypeId(11);
        let t_mut_slice = TypeId(12);
        let t_ref_pair = TypeId(13);

        let nz1 = NonZeroU64::new(1).expect("align 1");
        let nz4 = NonZeroU64::new(4).expect("align 4");
        let sz1 = LayoutFacts::sized(1, nz1);
        let sz4 = LayoutFacts::sized(4, nz4);
        let sz8 = LayoutFacts::sized(8, nz4);
        let sz12 = LayoutFacts::sized(12, nz4);

        interns.intern_type(TypeDescriptor {
            id: t_unit,
            name: None,
            kind: TypeKind::Tuple(Vec::new()),
            layout: LayoutFacts::zst(),
            js: JsFacts::plain(t_unit),
        });
        interns.intern_type(TypeDescriptor {
            id: t_bool,
            name: None,
            kind: TypeKind::Bool,
            layout: sz1,
            js: JsFacts::plain(t_bool),
        });
        interns.intern_type(TypeDescriptor {
            id: t_i32,
            name: None,
            kind: TypeKind::Integer {
                signed: true,
                width: IntWidth::W32,
            },
            layout: sz4,
            js: JsFacts {
                shape: JsShape::Int(IntFacts {
                    signed: true,
                    width: IntWidth::W32,
                }),
                ..JsFacts::plain(t_i32)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: t_usize,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: sz4,
            js: JsFacts {
                shape: JsShape::Int(IntFacts {
                    signed: false,
                    width: IntWidth::W32,
                }),
                ..JsFacts::plain(t_usize)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: t_global,
            name: Some(s_global),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 0,
                    local_hash: 99,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_global,
                    fields: IndexVec::new(),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::zst(),
            js: JsFacts::plain(t_global),
        });
        interns.intern_type(TypeDescriptor {
            id: t_pair,
            name: Some(s_pair),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 0,
                    local_hash: 100,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_pair,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(s_x),
                            ty: t_i32,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_y),
                            ty: t_i32,
                            offset: 4,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            layout: sz8,
            js: JsFacts {
                is_indirect: true,
                ..JsFacts::plain(t_pair)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: t_vec,
            name: Some(s_vec),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 0,
                    local_hash: 101,
                },
                args: vec![t_pair, t_global],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_vec,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(s_buf),
                            ty: t_usize,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_len),
                            ty: t_usize,
                            offset: 4,
                        },
                    ]),
                    meta: StructMeta {
                        candidate: StructCandidate::Vec(HeapAllocator::Global),
                        ..StructMeta::default()
                    },
                },
            },
            layout: sz12,
            js: JsFacts {
                is_indirect: true,
                ..JsFacts::plain(t_vec)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: t_ref_vec,
            name: None,
            kind: TypeKind::Reference {
                pointee: t_vec,
                mutable: false,
            },
            layout: sz4,
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::Thin),
                ..JsFacts::plain(t_ref_vec)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: t_mut_vec,
            name: None,
            kind: TypeKind::Reference {
                pointee: t_vec,
                mutable: true,
            },
            layout: sz4,
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::Thin),
                ..JsFacts::plain(t_mut_vec)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: t_slice,
            name: None,
            kind: TypeKind::Slice(t_pair),
            layout: LayoutFacts::unsized_layout(0, nz4),
            js: JsFacts::plain(t_slice),
        });
        interns.intern_type(TypeDescriptor {
            id: t_ref_slice,
            name: None,
            kind: TypeKind::Reference {
                pointee: t_slice,
                mutable: false,
            },
            layout: sz8,
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::FatSlice),
                ..JsFacts::plain(t_ref_slice)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: t_mut_slice,
            name: None,
            kind: TypeKind::Reference {
                pointee: t_slice,
                mutable: true,
            },
            layout: sz8,
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::FatSlice),
                ..JsFacts::plain(t_mut_slice)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: t_ref_pair,
            name: None,
            kind: TypeKind::Reference {
                pointee: t_pair,
                mutable: false,
            },
            layout: sz4,
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::Slot),
                ..JsFacts::plain(t_ref_pair)
            },
        });

        let mut field_to_child = BTreeMap::new();
        field_to_child.insert(0, 0);
        field_to_child.insert(1, 1);
        let layout = SoaLayout {
            elem_ty: t_pair,
            root: SoaAggregate {
                ty: t_pair,
                kind: SoaAggregateKind::Struct,
                children: vec![
                    SoaChild {
                        field_idx: 0,
                        key: SoaFieldKey::StructProp("x".to_owned()),
                        ty: t_i32,
                        kind: SoaChildKind::Leaf {
                            col_idx: SoaColIdx::new(0),
                        },
                    },
                    SoaChild {
                        field_idx: 1,
                        key: SoaFieldKey::StructProp("y".to_owned()),
                        ty: t_i32,
                        kind: SoaChildKind::Leaf {
                            col_idx: SoaColIdx::new(1),
                        },
                    },
                ],
                field_to_child,
            },
            fields: SoaFields::from(vec![
                SoaField {
                    field_path: vec![0],
                    col_name: "f0".to_owned(),
                    ty: t_i32,
                    scalar: SoaScalar::I32,
                    non_zero_zeroed: None,
                    is_heap_smi_u32: false,
                    null_zeroed: false,
                },
                SoaField {
                    field_path: vec![1],
                    col_name: "f1".to_owned(),
                    ty: t_i32,
                    scalar: SoaScalar::I32,
                    non_zero_zeroed: None,
                    is_heap_smi_u32: false,
                    null_zeroed: false,
                },
            ]),
            elem_size: NonZeroU64::new(8).expect("size 8"),
            min_cap: 4,
            max_elems: 268_435_455,
            id: 0,
            empty_name: JsName::new("$__mires_soa_e0".to_owned()),
            alloc_name: JsName::new("$__mires_soa_alloc_0".to_owned()),
            zeroed_name: JsName::new("$__mires_soa_zero_0".to_owned()),
            grow_name: JsName::new("$__mires_soa_grow_0".to_owned()),
            reserve_name: JsName::new("$__mires_soa_res_0".to_owned()),
            try_reserve_name: JsName::new("$__mires_soa_try_0".to_owned()),
            shrink_name: JsName::new("$__mires_soa_shr_0".to_owned()),
            copy_name: JsName::new("$__mires_soa_copy_0".to_owned()),
        };
        let soa_plan = SoaPlan::from_layouts_for_test(BTreeMap::from([(t_pair, layout)]));

        SoaE2eTypes {
            interns,
            s_hook,
            s_slice_get_unchecked,
            t_unit,
            t_bool,
            t_i32,
            t_usize,
            t_pair,
            t_vec,
            t_ref_vec,
            t_mut_vec,
            t_ref_slice,
            t_mut_slice,
            t_ref_pair,
            soa_plan,
        }
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "end-to-end test lowers SoaVec ops, runs GVN+Range+Witness+DCE, emits JS with SoA helpers, and executes in Node"
    )]
    fn end_to_end_soa_vec_ssa_gvn_bce_witness_invoke_and_helpers_execute_in_node() {
        let env = build_soa_e2e_types();
        let o = OriginId(0);
        let item = ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 888,
            },
            instantiation: 0,
        };
        let sig = Signature {
            arguments: vec![env.t_usize],
            result: env.t_i32,
            abi: AbiSignature {
                parameters: 1,
                ..AbiSignature::default()
            },
        };
        let mut b = FuncBuilder::new(item, sig.clone());
        let p_idx = b.param(env.t_usize, o);
        let cell = b.cell(env.t_vec, false, o);
        let bb_push2 = b.block();
        let bb_rev = b.block();
        let bb_check = b.block();
        let bb_in = b.block();
        let bb_after_clear = b.block();
        let bb_oob = b.block();
        let bb_err = b.block();

        let mk_callee = |hash: u64| RCallee::Direct {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 0,
                    local_hash: hash,
                },
                instantiation: 0,
            },
            link_name: env.s_hook,
        };

        let v_new = b.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: mk_callee(1),
                args: Vec::new(),
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::NativeVecNew),
            },
            env.t_vec,
            o,
        );
        b.effect(FuncBuilder::ENTRY, OpKind::CellAlloc(cell), o);
        b.effect(FuncBuilder::ENTRY, OpKind::CellStore { cell, v: v_new }, o);
        let v_mut = b.op(
            FuncBuilder::ENTRY,
            OpKind::BorrowView {
                root: Root::Cell(cell),
                path: Vec::new(),
                mutable: true,
            },
            env.t_mut_vec,
            o,
        );
        let c10 = b.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Scalar {
                bits: 10,
                width: IntWidth::W32,
            }),
            env.t_i32,
            o,
        );
        let c20 = b.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Scalar {
                bits: 20,
                width: IntWidth::W32,
            }),
            env.t_i32,
            o,
        );
        let p0 = b.op(
            FuncBuilder::ENTRY,
            OpKind::Aggregate {
                ty: env.t_pair,
                variant: 0,
                active_field: None,
                fields: vec![c10, c20],
            },
            env.t_pair,
            o,
        );
        b.terminate(
            FuncBuilder::ENTRY,
            RTerm::Invoke {
                op: Box::new(InvokeOp::call_like(
                    None,
                    o,
                    CallLikeThrowingOpKind::Call {
                        callee: mk_callee(2),
                        args: vec![v_mut, p0],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Standard(StandardOperation::NativeVecPush),
                    },
                )),
                normal: BlockTarget::bare(bb_push2),
                unwind: BlockTarget::bare(bb_err),
            },
        );

        let c30 = b.op(
            bb_push2,
            OpKind::Const(ConstTree::Scalar {
                bits: 30,
                width: IntWidth::W32,
            }),
            env.t_i32,
            o,
        );
        let c40 = b.op(
            bb_push2,
            OpKind::Const(ConstTree::Scalar {
                bits: 40,
                width: IntWidth::W32,
            }),
            env.t_i32,
            o,
        );
        let p1 = b.op(
            bb_push2,
            OpKind::Aggregate {
                ty: env.t_pair,
                variant: 0,
                active_field: None,
                fields: vec![c30, c40],
            },
            env.t_pair,
            o,
        );
        b.terminate(
            bb_push2,
            RTerm::Invoke {
                op: Box::new(InvokeOp::call_like(
                    None,
                    o,
                    CallLikeThrowingOpKind::Call {
                        callee: mk_callee(2),
                        args: vec![v_mut, p1],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Standard(StandardOperation::NativeVecPush),
                    },
                )),
                normal: BlockTarget::bare(bb_rev),
                unwind: BlockTarget::bare(bb_err),
            },
        );

        let mut_slice = b.op(
            bb_rev,
            OpKind::Call {
                callee: mk_callee(3),
                args: vec![v_mut],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::NativeVecAsMutSlice),
            },
            env.t_mut_slice,
            o,
        );
        b.terminate(
            bb_rev,
            RTerm::Invoke {
                op: Box::new(InvokeOp::call_like(
                    None,
                    o,
                    CallLikeThrowingOpKind::Call {
                        callee: mk_callee(4),
                        args: vec![mut_slice],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Standard(StandardOperation::SliceReverse),
                    },
                )),
                normal: BlockTarget::bare(bb_check),
                unwind: BlockTarget::bare(bb_err),
            },
        );

        let v_ref = b.op(
            bb_check,
            OpKind::BorrowView {
                root: Root::Cell(cell),
                path: Vec::new(),
                mutable: false,
            },
            env.t_ref_vec,
            o,
        );
        let s1 = b.op(
            bb_check,
            OpKind::Call {
                callee: mk_callee(5),
                args: vec![v_ref],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::VecAsSlice),
            },
            env.t_ref_slice,
            o,
        );
        let len1 = b.op(
            bb_check,
            OpKind::Unary {
                op: UnaryOp::PtrMetadata,
                v: s1,
                ty: env.t_ref_slice,
            },
            env.t_usize,
            o,
        );
        let guard_cmp = b.op(
            bb_check,
            OpKind::Binary {
                op: BinaryOp::Lt,
                l: p_idx,
                r: len1,
                ty: env.t_usize,
            },
            env.t_bool,
            o,
        );
        b.terminate(
            bb_check,
            RTerm::Switch {
                scrut: guard_cmp,
                scrut_ty: env.t_bool,
                cases: vec![SwitchCase {
                    value: 1,
                    target: BlockTarget::bare(bb_in),
                }],
                default: BlockTarget::bare(bb_oob),
            },
        );

        let s2 = b.op(
            bb_in,
            OpKind::Call {
                callee: mk_callee(5),
                args: vec![v_ref],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::VecAsSlice),
            },
            env.t_ref_slice,
            o,
        );
        let len2 = b.op(
            bb_in,
            OpKind::Unary {
                op: UnaryOp::PtrMetadata,
                v: s2,
                ty: env.t_ref_slice,
            },
            env.t_usize,
            o,
        );
        let cmp = b.op(
            bb_in,
            OpKind::Binary {
                op: BinaryOp::Lt,
                l: p_idx,
                r: len2,
                ty: env.t_usize,
            },
            env.t_bool,
            o,
        );
        b.effect(
            bb_in,
            OpKind::Assert {
                cond: cmp,
                expected: true,
                msg: RAssertMessage::BoundsCheck {
                    length: len2,
                    index: p_idx,
                },
                track_caller: CallerLocation::None,
            },
            o,
        );
        let elem_ptr = b.op(
            bb_in,
            OpKind::Intrinsic {
                name: env.s_slice_get_unchecked,
                types: vec![env.t_pair],
                args: vec![s2, p_idx],
                fallback: None,
                track_caller: CallerLocation::None,
            },
            env.t_ref_pair,
            o,
        );
        let elem = b.op(bb_in, OpKind::Deref(elem_ptr), env.t_pair, o);
        let fx = b.op(
            bb_in,
            OpKind::Field {
                base: elem,
                variant: None,
                field: 0,
            },
            env.t_i32,
            o,
        );
        let fy = b.op(
            bb_in,
            OpKind::Field {
                base: elem,
                variant: None,
                field: 1,
            },
            env.t_i32,
            o,
        );
        let sum = b.op(
            bb_in,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: fx,
                r: fy,
                ty: env.t_i32,
            },
            env.t_i32,
            o,
        );
        b.terminate(
            bb_in,
            RTerm::Invoke {
                op: Box::new(InvokeOp::call_like(
                    None,
                    o,
                    CallLikeThrowingOpKind::Call {
                        callee: mk_callee(6),
                        args: vec![v_mut],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Standard(StandardOperation::VecClear),
                    },
                )),
                normal: BlockTarget::bare(bb_after_clear),
                unwind: BlockTarget::bare(bb_err),
            },
        );

        let cap = b.op(
            bb_after_clear,
            OpKind::Call {
                callee: mk_callee(7),
                args: vec![v_ref],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::NativeVecCapacity),
            },
            env.t_usize,
            o,
        );
        let cap_i32 = b.op(
            bb_after_clear,
            OpKind::Cast {
                kind: CastKind::IntToInt,
                v: cap,
                from: env.t_usize,
                to: env.t_i32,
            },
            env.t_i32,
            o,
        );
        let ret = b.op(
            bb_after_clear,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: sum,
                r: cap_i32,
                ty: env.t_i32,
            },
            env.t_i32,
            o,
        );
        b.terminate(bb_after_clear, RTerm::Return(Some(ret)));

        let oob_val = b.op(
            bb_oob,
            OpKind::Const(ConstTree::Scalar {
                bits: 999,
                width: IntWidth::W32,
            }),
            env.t_i32,
            o,
        );
        b.terminate(bb_oob, RTerm::Return(Some(oob_val)));

        let err_val = b.op(
            bb_err,
            OpKind::Const(ConstTree::Scalar {
                bits: 777,
                width: IntWidth::W32,
            }),
            env.t_i32,
            o,
        );
        b.terminate(bb_err, RTerm::Return(Some(err_val)));

        let heap = HeapPlan::default().with_native_vec(true);
        let plans = WholeProgramPlans {
            heap: &heap,
            soa: Some(&env.soa_plan),
            ..WholeProgramPlans::default()
        };
        let vf = b
            .finish()
            .into_verified_with_interns::<PreAbi>(&env.interns)
            .expect("pre-lowering SoA IR verifies");
        let lowered = lower_soa_vec(vf, &env.interns.types, &env.interns, &plans, None)
            .expect("lower_soa_vec succeeds");
        assert!(lowered.carrier_policy().allows(Carrier::SoaVec));
        assert!(matches!(
            &lowered.blocks[FuncBuilder::ENTRY].term,
            RTerm::Invoke { op, .. }
                if matches!(
                    &op.kind,
                    OpKind::SoaVec(s) if matches!(s.action, SoaVecAction::Push { .. })
                )
        ));
        assert!(
            matches!(lowered.blocks[bb_rev].term, RTerm::Goto(_)),
            "infallible SliceReverse Invoke must be pruned to Goto"
        );
        assert!(
            matches!(lowered.blocks[bb_in].term, RTerm::Goto(_)),
            "infallible Clear Invoke must be pruned to Goto"
        );

        let (verified_opt, (), _) = lowered
            .try_commit_carriers_with_interns(
                &env.interns,
                CarrierCommit::allowing(Carrier::SoaVec),
                |fm| {
                    let gvn_changed = crate::opt::gvn::run(fm.raw_mut(), &env.interns.types, None);
                    assert!(
                        gvn_changed,
                        "GVN must CSE duplicate OpKind::SoaVec(AsSlice)"
                    );
                    let mut witnesses = WitnessBatch::new();
                    let range_stats =
                        crate::opt::range::run(fm.raw_mut(), &env.interns.types, &mut witnesses);
                    assert_eq!(
                        range_stats.asserts_removed, 1,
                        "Range BCE must prove idx < PtrMetadata(SoaVec::AsSlice) from dominating guard"
                    );
                    witnesses
                        .check_with_interns(&*fm, &env.interns.types, Some(&env.interns), None)
                        .expect("SoaVec BCE witness verifies");
                    let _ = crate::opt::dce::run(fm.raw_mut(), &env.interns.types);
                },
            )
            .expect("post-opt SoaVec IR verifies");

        let as_slice_ops = verified_opt
            .blocks
            .iter()
            .flat_map(|blk| blk.all_ops())
            .filter(|op| {
                matches!(
                    &op.kind,
                    OpKind::SoaVec(s) if matches!(s.action, SoaVecAction::AsSlice { .. })
                )
            })
            .count();
        assert_eq!(
            as_slice_ops, 1,
            "expected exactly 1 SoaVec::AsSlice after GVN+DCE"
        );

        let opts = Opts::default()
            .with_optimizer(OptimizerConfig::on())
            .with_profile(Some(Profile::ReleaseSpeed));
        let name = JsName::new("soavec_e2e".to_owned());
        let summary = ItemSummary::synthetic_available(name.clone(), Some(item));
        let body = Body::Function(FnBody {
            item,
            signature: sig,
            locals: IndexVec::new(),
            blocks: IndexVec::new(),
            semantic: BodySemantic::Ordinary,
        });
        let call_retargets = CallRetargets::default();
        let input = LowerInput {
            name: &name,
            body: crate::item::BodyRef::Decoded(&body),
            summary: &summary,
            origins: None,
            origin_object: None,
            table: &env.interns.types,
            interns: &env.interns,
            opts: &opts,
            plans: &plans,
            call_retargets: &call_retargets,
            str_repr: StrWireRepr::Bytes,
            ascii: None,
        };
        let out =
            lower_probe_verified(&input, &verified_opt).expect("lower_probe_verified succeeds");
        let js = jsast::stmt_to_string(&out.item.decl);
        assert!(
            js.contains("try {"),
            "throwing Invoke(SoaVec::Push) must emit try/catch:\n{js}"
        );

        let helper_items = needed_helper_items(&env.soa_plan, &out.item.refs, &BTreeSet::new());
        let helpers_js: String = helper_items
            .iter()
            .map(|it| it.js.as_str())
            .collect::<Vec<_>>()
            .join("\n");

        let shim_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("runtime")
            .join("shim.js");
        let shim = std::fs::read_to_string(&shim_path).expect("read runtime/shim.js");
        // After SliceReverse of [(10,20), (30,40)] -> [(30,40), (10,20)] and Clear (cap = min_cap = 4):
        // idx 0 -> 30 + 40 + 4 = 74, idx 1 -> 10 + 20 + 4 = 34, idx 5 -> 999.
        let script = format!(
            "{shim}\n{helpers_js}\n{js}\n\
             const r0 = soavec_e2e(0);\n\
             const r1 = soavec_e2e(1);\n\
             const r5 = soavec_e2e(5);\n\
             if (r0 !== 74 || r1 !== 34 || r5 !== 999) throw new Error('unexpected: ' + [r0, r1, r5]);\n"
        );
        use std::io::Write as _;
        use std::process::Stdio;
        let mut child = Command::new("node")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn node");
        child
            .stdin
            .take()
            .expect("node stdin")
            .write_all(script.as_bytes())
            .expect("write script to node stdin");
        let output = child.wait_with_output().expect("wait for node");
        assert!(
            output.status.success(),
            "Node execution failed:\nstdout: {}\nstderr: {}\nHelpers:\n{helpers_js}\nJS:\n{js}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr),
        );
    }

    #[test]
    fn committed_soa_vec_declines_without_soa_layout() {
        let env = build_soa_e2e_types();
        let o = OriginId(0);
        let item = ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 889,
            },
            instantiation: 0,
        };
        let sig = Signature {
            arguments: Vec::new(),
            result: env.t_unit,
            abi: AbiSignature::default(),
        };
        let mut b = FuncBuilder::new(item, sig.clone());
        let _v = b.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 0,
                            local_hash: 1,
                        },
                        instantiation: 0,
                    },
                    link_name: env.s_hook,
                },
                args: Vec::new(),
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::NativeVecNew),
            },
            env.t_vec,
            o,
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));

        let heap = HeapPlan::default().with_native_vec(true);
        let plans_with_soa = WholeProgramPlans {
            heap: &heap,
            soa: Some(&env.soa_plan),
            ..WholeProgramPlans::default()
        };
        let vf = b
            .finish()
            .into_verified_with_interns::<PreAbi>(&env.interns)
            .expect("pre-lowering IR verifies");
        let lowered = lower_soa_vec(vf, &env.interns.types, &env.interns, &plans_with_soa, None)
            .expect("lower_soa_vec commits Carrier::SoaVec");
        assert!(lowered.carrier_policy().allows(Carrier::SoaVec));

        let plans = WholeProgramPlans {
            heap: &heap,
            soa: None,
            ..WholeProgramPlans::default()
        };
        let opts = Opts::default().with_optimizer(OptimizerConfig::on());
        let name = JsName::new("soavec_missing_layout".to_owned());
        let summary = ItemSummary::synthetic_available(name.clone(), Some(item));
        let body = Body::Function(FnBody {
            item,
            signature: sig,
            locals: IndexVec::new(),
            blocks: IndexVec::new(),
            semantic: BodySemantic::Ordinary,
        });
        let call_retargets = CallRetargets::default();
        let input = LowerInput {
            name: &name,
            body: crate::item::BodyRef::Decoded(&body),
            summary: &summary,
            origins: None,
            origin_object: None,
            table: &env.interns.types,
            interns: &env.interns,
            opts: &opts,
            plans: &plans,
            call_retargets: &call_retargets,
            str_repr: StrWireRepr::Bytes,
            ascii: None,
        };
        let err = match lower_probe_verified(&input, &lowered) {
            Ok(_) => panic!("committed SoaVec op must fail closed when SoaPlan has no layout"),
            Err(err) => err,
        };
        assert!(
            err.to_string().contains("no SoA layout"),
            "unexpected decline reason: {err}"
        );
    }
}
