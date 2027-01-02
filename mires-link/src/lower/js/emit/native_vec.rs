//! Phase C JavaScript lowering for first-class typed SSA
//! [`mires_jir_ssa::repr::OpKind::NativeVec`] operations.
//!
//! Dispatches exhaustively over all 36 [`NativeVecAction`] variants directly into the shared
//! mechanical builders in [`crate::lower::js::call::native_vec`] using self-contained
//! [`mires_jir_ssa::repr::NativeVecMeta`] (zero `HeapPlan` / `SoaPlan` re-queries).

use mires_jir_ssa::repr::{
    NativeVecAction, NativeVecOp, NativeVecStorage, Op, TypedArrayKind, ValueId,
};

use crate::jir::decline::OpClass;

use super::super::call::native_vec::NativeVecInfo;
use super::super::call::Lowered;
use super::super::{decline, JsCx, Res};

impl JsCx<'_> {
    /// Lowers a committed [`mires_jir_ssa::repr::OpKind::NativeVec`] operation into prelude
    /// statements and an optional value expression.
    pub(in super::super) fn lower_native_vec_op(
        &mut self,
        op: &Op,
        nv: &NativeVecOp,
    ) -> Res<Lowered> {
        let info = NativeVecInfo::from_meta(self.table, nv.meta).ok_or_else(|| {
            decline(
                OpClass::Call,
                format!(
                    "committed {} references unknown element type {:032x}",
                    nv.op_name(),
                    nv.meta.elem_ty.0
                ),
            )
        })?;
        let mut args_buf = [ValueId(0); 3];
        let args = nv.action.args_buf(&mut args_buf);
        let std_op = nv.action.std_op();
        let is_utf16_str = matches!(nv.meta.storage, NativeVecStorage::Utf16Str);

        let lowered = match nv.action {
            // Core universal flat `NativeVec` hooks (all 21 + `AsSlice`).
            NativeVecAction::New
            | NativeVecAction::WithCapacity { .. }
            | NativeVecAction::FromElemZeroed { .. }
            | NativeVecAction::FromArray { .. }
            | NativeVecAction::FromRawParts { .. }
            | NativeVecAction::AsPtr { .. }
            | NativeVecAction::AsMutPtr { .. }
            | NativeVecAction::AsSlice { .. }
            | NativeVecAction::AsMutSlice { .. }
            | NativeVecAction::TryReserve { .. }
            | NativeVecAction::TryReserveExact { .. }
            | NativeVecAction::ShrinkTo { .. }
            | NativeVecAction::TryShrinkTo { .. }
            | NativeVecAction::Pop { .. }
            | NativeVecAction::IntoBoxedSlice { .. }
            | NativeVecAction::Reserve { .. }
            | NativeVecAction::ReserveExact { .. }
            | NativeVecAction::GrowOne { .. }
            | NativeVecAction::Push { .. }
            | NativeVecAction::PushMut { .. } => {
                self.lower_native_vec_call_with_info(op, &info, std_op, args)?
            }
            NativeVecAction::Capacity { .. } => {
                if is_utf16_str {
                    self.lower_utf16_str_vec_or_slice_call(op, std_op, args)?
                } else {
                    self.lower_native_vec_call_with_info(op, &info, std_op, args)?
                }
            }
            // Resize (handles `Utf16Str`, `TypedArray`, and `JsArray` uniformly via `info`).
            NativeVecAction::Resize { .. } => {
                self.lower_native_vec_resize_with_info(&info, args)?
            }
            // Methods with dedicated `Utf16Str` string-backed lowering when `storage == Utf16Str`.
            NativeVecAction::Len { .. }
            | NativeVecAction::IsEmpty { .. }
            | NativeVecAction::ShrinkToFit { .. }
            | NativeVecAction::Truncate { .. }
            | NativeVecAction::Clear { .. }
            | NativeVecAction::Clone { .. }
            | NativeVecAction::SliceToVec { .. } => {
                if is_utf16_str {
                    self.lower_utf16_str_vec_or_slice_call(op, std_op, args)?
                } else {
                    self.lower_native_vec_method_with_info(op, &info, std_op, args)?
                }
            }
            NativeVecAction::ExtendFromSlice { .. } => {
                if is_utf16_str {
                    self.lower_utf16_str_vec_or_slice_call(op, std_op, args)?
                } else if self.utf16_str_enabled()
                    && matches!(
                        nv.meta.storage,
                        NativeVecStorage::TypedArray(TypedArrayKind::U16)
                    )
                    && crate::analysis::utf16_str::is_u16_ty(self.table, nv.meta.elem_ty)
                {
                    self.lower_utf16_typed_array_extend_from_slice(args)?
                } else {
                    self.lower_native_vec_method_with_info(op, &info, std_op, args)?
                }
            }
            // General flat `NativeVec` methods.
            NativeVecAction::FromElem { .. }
            | NativeVecAction::SplitOff { .. }
            | NativeVecAction::Remove { .. }
            | NativeVecAction::SwapRemove { .. }
            | NativeVecAction::Append { .. }
            | NativeVecAction::Insert { .. } => {
                self.lower_native_vec_method_with_info(op, &info, std_op, args)?
            }
        };

        lowered.ok_or_else(|| {
            decline(
                OpClass::Call,
                format!(
                    "committed {} failed to lower for {:?}",
                    nv.op_name(),
                    nv.meta.storage
                ),
            )
        })
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU64;
    use std::process::Command;

    use mires_jir_ssa::repr::{
        BlockTarget, CallLikeThrowingOpKind, Carrier, CarrierCommit, FuncBuilder, InvokeOp,
        NativeVecAction, OpKind, PreAbi, RAssertMessage, RCallee, RTerm, Root, SwitchCase,
    };
    use mires_jsast::jsast;
    use mires_object::index_vec::IndexVec;
    use mires_object::item::JsName;
    use mires_object::jir::interns::Interns;
    use mires_object::jir::origin::{CallerLocation, OriginId};
    use mires_object::jir::semantic::{
        AbiSignature, BinaryOp, BodySemantic, CallSemantic, ConstTree, DefinitionId, FnBody,
        ItemId, Signature, StandardOperation, TypeId, UnaryOp,
    };
    use mires_object::jir::summary::ItemSummary;
    use mires_object::jir::types::{
        AdtKind, FieldDescriptor, FieldKey, HeapAllocator, IntFacts, IntWidth, JsFacts, JsShape,
        LayoutFacts, NominalAbi, PinnedBoundary, PointerForm, StructCandidate, StructMeta,
        TypeDescriptor, TypeKind,
    };
    use mires_object::jir::Body;
    use mires_object::opts::{OptimizerConfig, Opts, Profile};

    use crate::analysis::heap::HeapPlan;
    use crate::lower::js::function::lower_probe_verified;
    use crate::lower::{CallRetargets, LowerInput, StrWireRepr, WholeProgramPlans};
    use crate::opt::native_vec_lower::lower_native_vec;
    use crate::opt::witness::WitnessBatch;

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "end-to-end test constructs type table, SSA IR with Invoke+Assert, runs GVN+Range+Witness+DCE, lowers to JS, and executes in Node"
    )]
    fn end_to_end_native_vec_ssa_gvn_bce_witness_and_invoke_executes_in_node() {
        let mut interns = Interns::new();
        let s_vec = interns.intern_str("Vec");
        let s_global = interns.intern_str("Global");
        let s_f0 = interns.intern_str("buf");
        let s_hook = interns.intern_str("nv_hook");

        let t_unit = TypeId(1);
        let t_bool = TypeId(2);
        let t_i32 = TypeId(3);
        let t_usize = TypeId(4);
        let t_global = TypeId(5);
        let t_vec = TypeId(6);
        let t_ref_vec = TypeId(7);
        let t_slice = TypeId(8);
        let t_ref_slice = TypeId(9);

        let nz4 = NonZeroU64::new(4).expect("align 4");
        let sz1 = LayoutFacts::sized(1, NonZeroU64::new(1).expect("align 1"));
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
            id: t_vec,
            name: Some(s_vec),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 0,
                    local_hash: 100,
                },
                args: vec![t_i32, t_global],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_vec,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_f0),
                        ty: t_usize,
                        offset: 0,
                    }]),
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
                mutable: true,
            },
            layout: sz4,
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::Thin),
                ..JsFacts::plain(t_ref_vec)
            },
        });
        interns.intern_type(TypeDescriptor {
            id: t_slice,
            name: None,
            kind: TypeKind::Slice(t_i32),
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

        let o = OriginId(0);
        let item = ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 777,
            },
            instantiation: 0,
        };
        let sig = Signature {
            arguments: vec![t_usize],
            result: t_usize,
            abi: AbiSignature {
                parameters: 1,
                ..AbiSignature::default()
            },
        };
        let mut b = FuncBuilder::new(item, sig.clone());
        let p_idx = b.param(t_usize, o);
        let cell = b.cell(t_vec, false, o);
        let bb_ok = b.block();
        let bb_in = b.block();
        let bb_oob = b.block();
        let bb_err = b.block();

        let v_new = b.op(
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
                    link_name: s_hook,
                },
                args: Vec::new(),
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::NativeVecNew),
            },
            t_vec,
            o,
        );
        b.effect(FuncBuilder::ENTRY, OpKind::CellAlloc(cell), o);
        b.effect(FuncBuilder::ENTRY, OpKind::CellStore { cell, v: v_new }, o);
        let v_ref = b.op(
            FuncBuilder::ENTRY,
            OpKind::BorrowView {
                root: Root::Cell(cell),
                path: Vec::new(),
                mutable: true,
            },
            t_ref_vec,
            o,
        );
        let elem = b.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Scalar {
                bits: 42,
                width: IntWidth::W32,
            }),
            t_i32,
            o,
        );
        b.terminate(
            FuncBuilder::ENTRY,
            RTerm::Invoke {
                op: Box::new(InvokeOp::call_like(
                    None,
                    o,
                    CallLikeThrowingOpKind::Call {
                        callee: RCallee::Direct {
                            item: ItemId {
                                definition: DefinitionId {
                                    crate_id: 0,
                                    local_hash: 2,
                                },
                                instantiation: 0,
                            },
                            link_name: s_hook,
                        },
                        args: vec![v_ref, elem],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Standard(StandardOperation::NativeVecPush),
                    },
                )),
                normal: BlockTarget::bare(bb_ok),
                unwind: BlockTarget::bare(bb_err),
            },
        );

        let len1 = b.op(
            bb_ok,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 0,
                            local_hash: 3,
                        },
                        instantiation: 0,
                    },
                    link_name: s_hook,
                },
                args: vec![v_ref],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::VecLen),
            },
            t_usize,
            o,
        );
        let guard_cmp = b.op(
            bb_ok,
            OpKind::Binary {
                op: BinaryOp::Lt,
                l: p_idx,
                r: len1,
                ty: t_usize,
            },
            t_bool,
            o,
        );
        b.terminate(
            bb_ok,
            RTerm::Switch {
                scrut: guard_cmp,
                scrut_ty: t_bool,
                cases: vec![SwitchCase {
                    value: 1,
                    target: BlockTarget::bare(bb_in),
                }],
                default: BlockTarget::bare(bb_oob),
            },
        );

        let len2 = b.op(
            bb_in,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 0,
                            local_hash: 3,
                        },
                        instantiation: 0,
                    },
                    link_name: s_hook,
                },
                args: vec![v_ref],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::VecLen),
            },
            t_usize,
            o,
        );
        let slice = b.op(
            bb_in,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 0,
                            local_hash: 4,
                        },
                        instantiation: 0,
                    },
                    link_name: s_hook,
                },
                args: vec![v_ref],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::VecAsSlice),
            },
            t_ref_slice,
            o,
        );
        let slen = b.op(
            bb_in,
            OpKind::Unary {
                op: UnaryOp::PtrMetadata,
                v: slice,
                ty: t_ref_slice,
            },
            t_usize,
            o,
        );
        let cmp = b.op(
            bb_in,
            OpKind::Binary {
                op: BinaryOp::Lt,
                l: p_idx,
                r: slen,
                ty: t_usize,
            },
            t_bool,
            o,
        );
        b.effect(
            bb_in,
            OpKind::Assert {
                cond: cmp,
                expected: true,
                msg: RAssertMessage::BoundsCheck {
                    length: slen,
                    index: p_idx,
                },
                track_caller: CallerLocation::None,
            },
            o,
        );
        let sum = b.op(
            bb_in,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: len1,
                r: len2,
                ty: t_usize,
            },
            t_usize,
            o,
        );
        b.terminate(bb_in, RTerm::Return(Some(sum)));

        let oob_val = b.op(
            bb_oob,
            OpKind::Const(ConstTree::Scalar {
                bits: 10,
                width: IntWidth::W32,
            }),
            t_usize,
            o,
        );
        b.terminate(bb_oob, RTerm::Return(Some(oob_val)));

        let err_val = b.op(
            bb_err,
            OpKind::Const(ConstTree::Scalar {
                bits: 999,
                width: IntWidth::W32,
            }),
            t_usize,
            o,
        );
        b.terminate(bb_err, RTerm::Return(Some(err_val)));

        let heap = HeapPlan::default().with_native_vec(true);
        let plans = WholeProgramPlans {
            heap: &heap,
            ..WholeProgramPlans::default()
        };
        let vf = b
            .finish()
            .into_verified_with_interns::<PreAbi>(&interns)
            .expect("pre-lowering IR verifies");
        let lowered = lower_native_vec(vf, &interns.types, &interns, &plans, None)
            .expect("lower_native_vec succeeds");
        assert!(lowered.carrier_policy().allows(Carrier::NativeVec));
        assert!(matches!(
            &lowered.blocks[FuncBuilder::ENTRY].term,
            RTerm::Invoke { op, .. }
                if matches!(
                    &op.kind,
                    OpKind::NativeVec(nv) if matches!(nv.action, NativeVecAction::Push { .. })
                )
        ));

        let (verified_opt, (), _) = lowered
            .try_commit_carriers_with_interns(
                &interns,
                CarrierCommit::allowing(Carrier::NativeVec),
                |fm| {
                    let gvn_changed = crate::opt::gvn::run(fm.raw_mut(), &interns.types, None);
                    assert!(gvn_changed, "GVN must CSE duplicate OpKind::NativeVec(Len)");
                    let mut witnesses = WitnessBatch::new();
                    let range_stats =
                        crate::opt::range::run(fm.raw_mut(), &interns.types, &mut witnesses);
                    assert_eq!(
                        range_stats.asserts_removed, 1,
                        "Range BCE must prove idx < PtrMetadata(NativeVec::AsSlice) from dominating NativeVec::Len guard"
                    );
                    witnesses
                        .check_with_interns(&*fm, &interns.types, Some(&interns), None)
                        .expect("NativeVec BCE witness verifies");
                    let _ = crate::opt::dce::run(fm.raw_mut(), &interns.types);
                },
            )
            .expect("post-opt NativeVec IR verifies");

        let len_ops = verified_opt
            .blocks
            .iter()
            .flat_map(|blk| blk.all_ops())
            .filter(|op| {
                matches!(
                    &op.kind,
                    OpKind::NativeVec(nv) if matches!(nv.action, NativeVecAction::Len { .. })
                )
            })
            .count();
        assert_eq!(
            len_ops, 1,
            "expected exactly 1 NativeVec::Len after GVN+DCE"
        );

        let opts = Opts::default()
            .with_optimizer(OptimizerConfig::on())
            .with_profile(Some(Profile::ReleaseSpeed));
        let name = JsName::new("nv_e2e".to_owned());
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
            table: &interns.types,
            interns: &interns,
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
            "throwing Invoke(NativeVec::Push) must emit try/catch:\n{js}"
        );

        let shim_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("runtime")
            .join("shim.js");
        let shim = std::fs::read_to_string(&shim_path).expect("read runtime/shim.js");
        let script = format!(
            "{shim}\n{js}\nconst r0 = nv_e2e(0);\nconst r5 = nv_e2e(5);\nif (r0 !== 2 || r5 !== 10) throw new Error('unexpected: ' + r0 + ', ' + r5);\n"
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
            "Node execution failed:\nstdout: {}\nstderr: {}\nJS:\n{js}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr),
        );
    }
}
