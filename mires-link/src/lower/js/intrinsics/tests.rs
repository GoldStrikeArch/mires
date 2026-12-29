use mires_jir_ssa::repr::{Carrier, Func, Op, OpKind, RBlock, RBlockId, RTerm, ValueDef, ValueId};
use mires_jsast::jsast;
use mires_object::item::{ItemSummary, JsName};
use mires_object::jir::interns::Interns;
use mires_object::jir::origin::OriginId;
use mires_object::jir::semantic::{
    AbiSignature, Body, BodySemantic, ConstTree, DefinitionId, FnBody, ItemId, Signature,
};
use mires_object::jir::types::{
    IntFacts, JsFacts, LayoutFacts, PointerForm, TypeDescriptor, TypeId, TypeKind,
};

use crate::analysis::byte_views::ByteViewPlan;
use crate::analysis::heap::HeapPlan;
use crate::lower::js::{host, unsize};
use crate::lower::LowerInput;
use crate::opts::{Opts, Profile};

fn mk_desc(id: u128, kind: TypeKind, size: u64) -> TypeDescriptor {
    let tid = TypeId(id);
    let int = match kind {
        TypeKind::Integer { signed, width } => Some(IntFacts { signed, width }),
        _ => None,
    };
    TypeDescriptor {
        id: tid,
        name: None,
        kind,
        layout: LayoutFacts::sized(size, std::num::NonZeroU64::new(size.max(1)).unwrap()),
        js: JsFacts {
            is_indirect: false,
            needs_clone: false,
            peeled: tid,
            transparent: None,
            crosses_transparent_union: false,
            byte_element: false,
            shape: match int {
                Some(i) => mires_object::jir::types::JsShape::Int(i),
                None => mires_object::jir::types::JsShape::Plain,
            },
            is_freeze: false,
        },
    }
}

fn abi_params(parameters: u16) -> AbiSignature {
    AbiSignature {
        parameters,
        ..AbiSignature::default()
    }
}

fn verify_and_lower(input: &crate::lower::LowerInput<'_>, func: &Func) -> String {
    let verified = func
        .clone()
        .into_verified::<crate::jir::repr::AnyStage>(input.table)
        .expect("valid test func");
    jsast::stmt_to_string(
        &crate::lower::lower_func_probe(input, &verified)
            .expect("lower")
            .decl,
    )
}

#[test]
fn tier_a_inline_copy_nonoverlapping_handles_dynamic_and_const_counts() {
    let mut interns = Interns::new();
    let copy_name = interns.intern_str("copy_nonoverlapping");
    let unit = TypeId(1);
    let u8_ty = TypeId(2);
    let usize_ty = TypeId(3);
    let ptr_const_u8 = TypeId(4);
    let ptr_mut_u8 = TypeId(5);
    interns
        .types
        .insert(mk_desc(1, TypeKind::Tuple(Vec::new()), 0));
    interns.types.insert(mk_desc(
        2,
        TypeKind::Integer {
            signed: false,
            width: mires_object::jir::types::IntWidth::W8,
        },
        1,
    ));
    interns.types.insert(mk_desc(
        3,
        TypeKind::Integer {
            signed: false,
            width: mires_object::jir::types::IntWidth::W32,
        },
        4,
    ));
    let mut pc = mk_desc(
        4,
        TypeKind::RawPointer {
            pointee: u8_ty,
            mutable: false,
        },
        4,
    );
    pc.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::Slot);
    interns.types.insert(pc);
    let mut pm = mk_desc(
        5,
        TypeKind::RawPointer {
            pointee: u8_ty,
            mutable: true,
        },
        4,
    );
    pm.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::Slot);
    interns.types.insert(pm);

    let heap = HeapPlan::test_unregistered().with_native_string(false);

    let lower = |func: &Func| -> String {
        let body = Body::Function(FnBody {
            item: func.item,
            locals: mires_object::index_vec::IndexVec::new(),
            blocks: mires_object::index_vec::IndexVec::new(),
            semantic: BodySemantic::Ordinary,
            signature: func.sig.clone(),
        });
        let summary = ItemSummary::synthetic_available(JsName::from("copy_test"), None);
        let js_name = JsName::new("copy_test".to_owned());
        let opts = crate::opts::Opts::default()
            .with_optimizer(crate::opts::OptimizerConfig::on())
            .with_profile(Some(Profile::ReleaseSpeed));
        let items = host::ItemIndex::new();
        let vtables = unsize::VtableIndex::new();
        let _plans_1 = crate::lower::WholeProgramPlans {
            items: &items,
            drop_glue: host::EMPTY_DROP_GLUE,
            vtables: &vtables,
            byte_views: ByteViewPlan::ProxyFreeElideScalar,
            heap: &heap,
            track_panic_unwind: false,
            ..crate::lower::WholeProgramPlans::default()
        };
        let input = LowerInput {
            name: &js_name,
            summary: &summary,
            body: crate::item::BodyRef::Decoded(&body),
            origins: None,
            interns: &interns,
            table: &interns.types,
            opts: &opts,
            call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
            str_repr: crate::lower::StrWireRepr::Bytes,
            origin_object: None,
            plans: &_plans_1,
            ascii: None,
        };
        verify_and_lower(&input, func)
    };

    // 1. Dynamic count: guarded by `> 0`, inline `<= 32` loop, `.set(.subarray())` for `> 32`,
    //    fallback to `__rt.copy_nonoverlapping` for non-TypedArray.
    let f_dyn = Func {
        item: ItemId {
            definition: DefinitionId {
                crate_id: 9,
                local_hash: 10,
            },
            instantiation: 1,
        },
        sig: Signature {
            arguments: vec![ptr_const_u8, ptr_mut_u8, usize_ty],
            result: unit,
            abi: abi_params(3),
        },
        cells: mires_object::index_vec::IndexVec::new(),
        values: mires_object::index_vec::IndexVec::from(vec![
            ValueDef {
                ty: ptr_const_u8,
                carrier: Carrier::Baseline,
                origin: OriginId(0),
            },
            ValueDef {
                ty: ptr_mut_u8,
                carrier: Carrier::Baseline,
                origin: OriginId(0),
            },
            ValueDef {
                ty: usize_ty,
                carrier: Carrier::Baseline,
                origin: OriginId(0),
            },
        ]),
        blocks: mires_object::index_vec::IndexVec::from(vec![RBlock {
            params: vec![ValueId(0), ValueId(1), ValueId(2)],
            plain_ops: vec![Op {
                result: None,
                origin: OriginId(0),
                kind: OpKind::Intrinsic {
                    name: copy_name,
                    types: vec![u8_ty],
                    fallback: None,
                    args: vec![ValueId(0), ValueId(1), ValueId(2)],
                    track_caller: super::CallerLocation::None,
                },
            }],
            term: RTerm::Return(None),
        }]),
    };
    let js_dyn = lower(&f_dyn);
    assert!(js_dyn.contains("ArrayBuffer.isView("), "{js_dyn}");
    assert!(js_dyn.contains("<= 32"), "{js_dyn}");
    assert!(js_dyn.contains(".subarray("), "{js_dyn}");
    assert!(js_dyn.contains("__rt.copy_nonoverlapping("), "{js_dyn}");

    // 2. Const count 16: inline loop only, no `.subarray(`.
    let f_16 = Func {
        item: ItemId {
            definition: DefinitionId {
                crate_id: 9,
                local_hash: 11,
            },
            instantiation: 1,
        },
        sig: Signature {
            arguments: vec![ptr_const_u8, ptr_mut_u8],
            result: unit,
            abi: abi_params(2),
        },
        cells: mires_object::index_vec::IndexVec::new(),
        values: mires_object::index_vec::IndexVec::from(vec![
            ValueDef {
                ty: ptr_const_u8,
                carrier: Carrier::Baseline,
                origin: OriginId(0),
            },
            ValueDef {
                ty: ptr_mut_u8,
                carrier: Carrier::Baseline,
                origin: OriginId(0),
            },
            ValueDef {
                ty: usize_ty,
                carrier: Carrier::Baseline,
                origin: OriginId(0),
            },
        ]),
        blocks: mires_object::index_vec::IndexVec::from(vec![RBlock {
            params: vec![ValueId(0), ValueId(1)],
            plain_ops: vec![
                Op {
                    result: Some(ValueId(2)),
                    origin: OriginId(0),
                    kind: OpKind::Const(ConstTree::Scalar {
                        bits: 16,
                        width: mires_object::jir::types::IntWidth::W32,
                    }),
                },
                Op {
                    result: None,
                    origin: OriginId(0),
                    kind: OpKind::Intrinsic {
                        name: copy_name,
                        types: vec![u8_ty],
                        fallback: None,
                        args: vec![ValueId(0), ValueId(1), ValueId(2)],
                        track_caller: super::CallerLocation::None,
                    },
                },
            ],
            term: RTerm::Return(None),
        }]),
    };
    let js_16 = lower(&f_16);
    assert!(js_16.contains("ArrayBuffer.isView("), "{js_16}");
    assert!(js_16.contains("while ("), "{js_16}");
    assert!(!js_16.contains(".subarray("), "{js_16}");

    // 3. Const count 0: complete no-op.
    let mut f_0 = f_16;
    f_0.blocks[RBlockId(0)].plain_ops[0].kind = OpKind::Const(ConstTree::Scalar {
        bits: 0,
        width: mires_object::jir::types::IntWidth::W32,
    });
    let js_0 = lower(&f_0);
    assert!(!js_0.contains("copy_nonoverlapping"), "{js_0}");
    assert!(!js_0.contains("ArrayBuffer.isView"), "{js_0}");
}

#[test]
fn tier_a_inline_copy_nonoverlapping_unrolls_small_const_and_skips_release_size() {
    let mut interns = Interns::new();
    let copy_name = interns.intern_str("copy_nonoverlapping");
    let unit = TypeId(1);
    let u8_ty = TypeId(2);
    let usize_ty = TypeId(3);
    let ptr_const_u8 = TypeId(4);
    let ptr_mut_u8 = TypeId(5);
    interns
        .types
        .insert(mk_desc(1, TypeKind::Tuple(Vec::new()), 0));
    interns.types.insert(mk_desc(
        2,
        TypeKind::Integer {
            signed: false,
            width: mires_object::jir::types::IntWidth::W8,
        },
        1,
    ));
    interns.types.insert(mk_desc(
        3,
        TypeKind::Integer {
            signed: false,
            width: mires_object::jir::types::IntWidth::W32,
        },
        4,
    ));
    let mut pc = mk_desc(
        4,
        TypeKind::RawPointer {
            pointee: u8_ty,
            mutable: false,
        },
        4,
    );
    pc.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::Slot);
    interns.types.insert(pc);
    let mut pm = mk_desc(
        5,
        TypeKind::RawPointer {
            pointee: u8_ty,
            mutable: true,
        },
        4,
    );
    pm.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::Slot);
    interns.types.insert(pm);

    let heap = HeapPlan::test_unregistered().with_native_string(false);

    let lower_with = |func: &Func, profile: Profile| -> String {
        let body = Body::Function(FnBody {
            item: func.item,
            locals: mires_object::index_vec::IndexVec::new(),
            blocks: mires_object::index_vec::IndexVec::new(),
            semantic: BodySemantic::Ordinary,
            signature: func.sig.clone(),
        });
        let summary = ItemSummary::synthetic_available(JsName::from("copy_small"), None);
        let js_name = JsName::new("copy_small".to_owned());
        let opts = crate::opts::Opts::default()
            .with_optimizer(crate::opts::OptimizerConfig::on())
            .with_profile(Some(profile));
        let items = host::ItemIndex::new();
        let vtables = unsize::VtableIndex::new();
        let _plans_2 = crate::lower::WholeProgramPlans {
            items: &items,
            drop_glue: host::EMPTY_DROP_GLUE,
            vtables: &vtables,
            byte_views: ByteViewPlan::ProxyFreeElideScalar,
            heap: &heap,
            track_panic_unwind: false,
            ..crate::lower::WholeProgramPlans::default()
        };
        let input = LowerInput {
            name: &js_name,
            summary: &summary,
            body: crate::item::BodyRef::Decoded(&body),
            origins: None,
            interns: &interns,
            table: &interns.types,
            opts: &opts,
            call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
            str_repr: crate::lower::StrWireRepr::Bytes,
            origin_object: None,
            plans: &_plans_2,
            ascii: None,
        };
        verify_and_lower(&input, func)
    };

    let f_2 = Func {
        item: ItemId {
            definition: DefinitionId {
                crate_id: 9,
                local_hash: 12,
            },
            instantiation: 1,
        },
        sig: Signature {
            arguments: vec![ptr_const_u8, ptr_mut_u8],
            result: unit,
            abi: abi_params(2),
        },
        cells: mires_object::index_vec::IndexVec::new(),
        values: mires_object::index_vec::IndexVec::from(vec![
            ValueDef {
                ty: ptr_const_u8,
                carrier: Carrier::Baseline,
                origin: OriginId(0),
            },
            ValueDef {
                ty: ptr_mut_u8,
                carrier: Carrier::Baseline,
                origin: OriginId(0),
            },
            ValueDef {
                ty: usize_ty,
                carrier: Carrier::Baseline,
                origin: OriginId(0),
            },
        ]),
        blocks: mires_object::index_vec::IndexVec::from(vec![RBlock {
            params: vec![ValueId(0), ValueId(1)],
            plain_ops: vec![
                Op {
                    result: Some(ValueId(2)),
                    origin: OriginId(0),
                    kind: OpKind::Const(ConstTree::Scalar {
                        bits: 2,
                        width: mires_object::jir::types::IntWidth::W32,
                    }),
                },
                Op {
                    result: None,
                    origin: OriginId(0),
                    kind: OpKind::Intrinsic {
                        name: copy_name,
                        types: vec![u8_ty],
                        fallback: None,
                        args: vec![ValueId(0), ValueId(1), ValueId(2)],
                        track_caller: super::CallerLocation::None,
                    },
                },
            ],
            term: RTerm::Return(None),
        }]),
    };

    let js_2 = lower_with(&f_2, Profile::ReleaseSpeed);
    assert!(js_2.contains("ArrayBuffer.isView("), "{js_2}");
    assert!(js_2.contains("Array.isArray("), "{js_2}");
    assert!(!js_2.contains("while ("), "{js_2}");
    assert!(!js_2.contains(".subarray("), "{js_2}");

    let js_size = lower_with(&f_2, Profile::ReleaseSize);
    assert!(js_size.contains("__rt.copy_nonoverlapping("), "{js_size}");
    assert!(!js_size.contains("ArrayBuffer.isView("), "{js_size}");
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "self-contained MIR fixture covering load, partial store, guarded fallback, and Node execution"
)]
fn local_scalar_byte_copy_lowers_u16_load_and_partial_u64_store_and_executes_in_node() {
    use mires_jir_ssa::repr::{CellDef, CellId, Root};
    use mires_object::index_vec::IndexVec;
    use mires_object::jir::semantic::CastKind;

    let mut interns = Interns::new();
    let copy_name = interns.intern_str("copy_nonoverlapping");
    let unit = TypeId(1);
    let u8_ty = TypeId(2);
    let u16_ty = TypeId(3);
    let usize_ty = TypeId(4);
    let u64_ty = TypeId(5);
    let ptr_u8 = TypeId(6);
    let ptr_mut_u8 = TypeId(7);
    let ptr_mut_u16 = TypeId(8);
    let ptr_u64 = TypeId(9);

    interns
        .types
        .insert(mk_desc(1, TypeKind::Tuple(Vec::new()), 0));
    interns.types.insert(mk_desc(
        2,
        TypeKind::Integer {
            signed: false,
            width: mires_object::jir::types::IntWidth::W8,
        },
        1,
    ));
    interns.types.insert(mk_desc(
        3,
        TypeKind::Integer {
            signed: false,
            width: mires_object::jir::types::IntWidth::W16,
        },
        2,
    ));
    interns.types.insert(mk_desc(
        4,
        TypeKind::Integer {
            signed: false,
            width: mires_object::jir::types::IntWidth::W32,
        },
        4,
    ));
    let mut u64_desc = mk_desc(
        5,
        TypeKind::Integer {
            signed: false,
            width: mires_object::jir::types::IntWidth::W64,
        },
        8,
    );
    u64_desc.js.shape = mires_object::jir::types::JsShape::Int(IntFacts {
        signed: false,
        width: mires_object::jir::types::IntWidth::W64,
    });
    interns.types.insert(u64_desc);
    for (id, pointee, mutable) in [
        (6, u8_ty, false),
        (7, u8_ty, true),
        (8, u16_ty, true),
        (9, u64_ty, false),
    ] {
        let mut d = mk_desc(id, TypeKind::RawPointer { pointee, mutable }, 4);
        d.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::Slot);
        interns.types.insert(d);
    }

    let lower_fn = |name: &str, func: &Func, raw_byte_derefs: bool| -> String {
        let body = Body::Function(FnBody {
            item: func.item,
            locals: IndexVec::new(),
            blocks: IndexVec::new(),
            semantic: BodySemantic::Ordinary,
            signature: func.sig.clone(),
        });
        let summary = ItemSummary::synthetic_available(JsName::from(name), None);
        let js_name = JsName::new(name.to_owned());
        let opts = crate::opts::Opts::default()
            .with_optimizer(crate::opts::OptimizerConfig::on())
            .with_profile(Some(Profile::ReleaseSpeed));
        let items = host::ItemIndex::new();
        let vtables = unsize::VtableIndex::new();
        let _plans_3 = crate::lower::WholeProgramPlans {
            items: &items,
            drop_glue: host::EMPTY_DROP_GLUE,
            vtables: &vtables,
            byte_views: if raw_byte_derefs {
                ByteViewPlan::RawByteDerefs
            } else {
                ByteViewPlan::ProxyFreeElideScalar
            },
            track_panic_unwind: false,
            ..crate::lower::WholeProgramPlans::default()
        };
        let input = LowerInput {
            name: &js_name,
            summary: &summary,
            body: crate::item::BodyRef::Decoded(&body),
            origins: None,
            interns: &interns,
            table: &interns.types,
            opts: &opts,
            call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
            str_repr: crate::lower::StrWireRepr::Bytes,
            origin_object: None,
            plans: &_plans_3,
            ascii: None,
        };
        verify_and_lower(&input, func)
    };
    let vdef = |ty: TypeId| ValueDef {
        ty,
        carrier: Carrier::Baseline,
        origin: OriginId(0),
    };
    let mk_op = |result: Option<u32>, kind: OpKind| Op {
        result: result.map(ValueId),
        origin: OriginId(0),
        kind,
    };

    // 1. Local u16 LoadFromBytes (`copy_nonoverlapping(src_u8, &mut local_u16 as *mut u8, 2)`).
    let f_u16_load = Func {
        item: ItemId {
            definition: DefinitionId {
                crate_id: 9,
                local_hash: 20,
            },
            instantiation: 1,
        },
        sig: Signature {
            arguments: vec![ptr_u8],
            result: u16_ty,
            abi: abi_params(1),
        },
        cells: IndexVec::from(vec![CellDef {
            ty: u16_ty,
            origin: OriginId(0),
            boxed: true,
            preserve_identity: false,
        }]),
        values: IndexVec::from(vec![
            vdef(ptr_u8),
            vdef(u16_ty),
            vdef(ptr_mut_u16),
            vdef(ptr_mut_u8),
            vdef(usize_ty),
            vdef(u16_ty),
        ]),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![ValueId(0)],
            plain_ops: vec![
                mk_op(None, OpKind::CellAlloc(CellId(0))),
                mk_op(
                    Some(1),
                    OpKind::Const(ConstTree::Scalar {
                        bits: 0,
                        width: mires_object::jir::types::IntWidth::W16,
                    }),
                ),
                mk_op(
                    None,
                    OpKind::CellStore {
                        cell: CellId(0),
                        v: ValueId(1),
                    },
                ),
                mk_op(
                    Some(2),
                    OpKind::RawView {
                        root: Root::Cell(CellId(0)),
                        path: vec![],
                        mutable: true,
                    },
                ),
                mk_op(
                    Some(3),
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId(2),
                        from: ptr_mut_u16,
                        to: ptr_mut_u8,
                    },
                ),
                mk_op(
                    Some(4),
                    OpKind::Const(ConstTree::Scalar {
                        bits: 2,
                        width: mires_object::jir::types::IntWidth::W32,
                    }),
                ),
                mk_op(
                    None,
                    OpKind::Intrinsic {
                        name: copy_name,
                        types: vec![u8_ty],
                        fallback: None,
                        args: vec![ValueId(0), ValueId(3), ValueId(4)],
                        track_caller: super::CallerLocation::None,
                    },
                ),
                mk_op(Some(5), OpKind::CellLoad(CellId(0))),
            ],
            term: RTerm::Return(Some(ValueId(5))),
        }]),
    };
    let js_u16_fast = lower_fn("load_u16_le", &f_u16_load, false);
    assert!(
        !js_u16_fast.contains("scale_scalar") && !js_u16_fast.contains("copy_nonoverlapping"),
        "must lower inline without scale_scalar/copy_nonoverlapping: {js_u16_fast}"
    );
    let js_u16_guarded = lower_fn("load_u16_le_guarded", &f_u16_load, true);
    assert!(
        js_u16_guarded.contains("__rt.read_byte(")
            && !js_u16_guarded.contains("copy_nonoverlapping"),
        "raw_byte_derefs=true must emit guarded read_byte fallback: {js_u16_guarded}"
    );

    // 2. Partial 5-byte u64 StoreToBytes (`zmij` prefix store).
    let f_u64_store5 = Func {
        item: ItemId {
            definition: DefinitionId {
                crate_id: 9,
                local_hash: 21,
            },
            instantiation: 1,
        },
        sig: Signature {
            arguments: vec![ptr_mut_u8, u64_ty],
            result: unit,
            abi: abi_params(2),
        },
        cells: IndexVec::from(vec![CellDef {
            ty: u64_ty,
            origin: OriginId(0),
            boxed: true,
            preserve_identity: false,
        }]),
        values: IndexVec::from(vec![
            vdef(ptr_mut_u8),
            vdef(u64_ty),
            vdef(ptr_u64),
            vdef(ptr_u8),
            vdef(usize_ty),
        ]),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![ValueId(0), ValueId(1)],
            plain_ops: vec![
                mk_op(None, OpKind::CellAlloc(CellId(0))),
                mk_op(
                    None,
                    OpKind::CellStore {
                        cell: CellId(0),
                        v: ValueId(1),
                    },
                ),
                mk_op(
                    Some(2),
                    OpKind::RawView {
                        root: Root::Cell(CellId(0)),
                        path: vec![],
                        mutable: false,
                    },
                ),
                mk_op(
                    Some(3),
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId(2),
                        from: ptr_u64,
                        to: ptr_u8,
                    },
                ),
                mk_op(
                    Some(4),
                    OpKind::Const(ConstTree::Scalar {
                        bits: 5,
                        width: mires_object::jir::types::IntWidth::W32,
                    }),
                ),
                mk_op(
                    None,
                    OpKind::Intrinsic {
                        name: copy_name,
                        types: vec![u8_ty],
                        fallback: None,
                        args: vec![ValueId(3), ValueId(0), ValueId(4)],
                        track_caller: super::CallerLocation::None,
                    },
                ),
            ],
            term: RTerm::Return(None),
        }]),
    };
    let js_u64_store5 = lower_fn("store_u64_5", &f_u64_store5, false);
    assert!(
        !js_u64_store5.contains("scale_scalar") && !js_u64_store5.contains("copy_nonoverlapping"),
        "partial u64 store must lower inline: {js_u64_store5}"
    );

    let script = format!(
        "{shim}\n{js_u16_fast}\n{js_u16_guarded}\n{js_u64_store5}\n\
         const src = new Uint8Array([0x00, 0x34, 0x12, 0xfe]);\n\
         if (load_u16_le({{ $b: src, $o: 1 }}) !== 0x1234) throw new Error('load_u16_le');\n\
         if (load_u16_le_guarded({{ $b: src, $o: 1 }}) !== 0x1234) throw new Error('load_u16_le_guarded');\n\
         const dst = new Uint8Array([0xaa, 0xaa, 0xaa, 0xaa, 0xaa, 0xaa, 0xaa]);\n\
         store_u64_5({{ $b: dst, $o: 1 }}, 0x8877665544332211n);\n\
         if (dst[0] !== 0xaa || dst[1] !== 0x11 || dst[2] !== 0x22 || dst[3] !== 0x33 || dst[4] !== 0x44 || dst[5] !== 0x55 || dst[6] !== 0xaa) {{\n\
           throw new Error('store_u64_5: ' + Array.from(dst));\n\
         }}\n\
         console.log('OK');\n",
        shim = crate::runtime_shim::SHIM,
    );
    let out = test_node::run(test_node::Node::Stdin(&script)).expect("node failed");
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "OK");
}

#[test]
fn unscale_scalar_read_via_copy_u64_pair_and_write_via_move_execute_in_node() {
    use mires_object::index_vec::IndexVec;
    use mires_object::jir::semantic::CastKind;

    let mut interns = Interns::new();
    let read_name = interns.intern_str("read_via_copy");
    let write_name = interns.intern_str("write_via_move");
    let unit = TypeId(1);
    let u8_ty = TypeId(2);
    let u64_ty = TypeId(3);
    let ptr_u8 = TypeId(4);
    let ptr_mut_u8 = TypeId(5);
    let ptr_u64 = TypeId(6);
    let ptr_mut_u64 = TypeId(7);

    interns
        .types
        .insert(mk_desc(1, TypeKind::Tuple(Vec::new()), 0));
    interns.types.insert(mk_desc(
        2,
        TypeKind::Integer {
            signed: false,
            width: mires_object::jir::types::IntWidth::W8,
        },
        1,
    ));
    let mut u64_desc = mk_desc(
        3,
        TypeKind::Integer {
            signed: false,
            width: mires_object::jir::types::IntWidth::W64,
        },
        8,
    );
    u64_desc.js.shape = mires_object::jir::types::JsShape::Int(IntFacts {
        signed: false,
        width: mires_object::jir::types::IntWidth::W64,
    });
    interns.types.insert(u64_desc);
    for (id, pointee, mutable) in [
        (4, u8_ty, false),
        (5, u8_ty, true),
        (6, u64_ty, false),
        (7, u64_ty, true),
    ] {
        let mut d = mk_desc(id, TypeKind::RawPointer { pointee, mutable }, 4);
        d.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::Slot);
        interns.types.insert(d);
    }

    let lower_fn = |name: &str, func: &Func| -> String {
        let body = Body::Function(FnBody {
            item: func.item,
            locals: IndexVec::new(),
            blocks: IndexVec::new(),
            semantic: BodySemantic::Ordinary,
            signature: func.sig.clone(),
        });
        let summary = ItemSummary::synthetic_available(JsName::from(name), None);
        let js_name = JsName::new(name.to_owned());
        let opts = crate::opts::Opts::default()
            .with_optimizer(crate::opts::OptimizerConfig::on())
            .with_profile(Some(Profile::ReleaseSpeed));
        let items = host::ItemIndex::new();
        let vtables = unsize::VtableIndex::new();
        let _plans_4 = crate::lower::WholeProgramPlans {
            items: &items,
            drop_glue: host::EMPTY_DROP_GLUE,
            vtables: &vtables,
            byte_views: ByteViewPlan::ProxyFreeElideScalar,
            track_panic_unwind: false,
            ..crate::lower::WholeProgramPlans::default()
        };
        let input = LowerInput {
            name: &js_name,
            summary: &summary,
            body: crate::item::BodyRef::Decoded(&body),
            origins: None,
            interns: &interns,
            table: &interns.types,
            opts: &opts,
            call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
            str_repr: crate::lower::StrWireRepr::Bytes,
            origin_object: None,
            plans: &_plans_4,
            ascii: None,
        };
        verify_and_lower(&input, func)
    };
    let vdef = |ty: TypeId| ValueDef {
        ty,
        carrier: Carrier::Baseline,
        origin: OriginId(0),
    };
    let mk_op = |result: Option<u32>, kind: OpKind| Op {
        result: result.map(ValueId),
        origin: OriginId(0),
        kind,
    };

    let f_read = Func {
        item: ItemId {
            definition: DefinitionId {
                crate_id: 9,
                local_hash: 30,
            },
            instantiation: 1,
        },
        sig: Signature {
            arguments: vec![ptr_u8],
            result: u64_ty,
            abi: abi_params(1),
        },
        cells: IndexVec::new(),
        values: IndexVec::from(vec![vdef(ptr_u8), vdef(ptr_u64), vdef(u64_ty)]),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![ValueId(0)],
            plain_ops: vec![
                mk_op(
                    Some(1),
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId(0),
                        from: ptr_u8,
                        to: ptr_u64,
                    },
                ),
                mk_op(
                    Some(2),
                    OpKind::Intrinsic {
                        name: read_name,
                        types: vec![u64_ty],
                        fallback: None,
                        args: vec![ValueId(1)],
                        track_caller: super::CallerLocation::None,
                    },
                ),
            ],
            term: RTerm::Return(Some(ValueId(2))),
        }]),
    };
    let f_write = Func {
        item: ItemId {
            definition: DefinitionId {
                crate_id: 9,
                local_hash: 31,
            },
            instantiation: 1,
        },
        sig: Signature {
            arguments: vec![ptr_mut_u8, u64_ty],
            result: unit,
            abi: abi_params(2),
        },
        cells: IndexVec::new(),
        values: IndexVec::from(vec![vdef(ptr_mut_u8), vdef(u64_ty), vdef(ptr_mut_u64)]),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![ValueId(0), ValueId(1)],
            plain_ops: vec![
                mk_op(
                    Some(2),
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId(0),
                        from: ptr_mut_u8,
                        to: ptr_mut_u64,
                    },
                ),
                mk_op(
                    None,
                    OpKind::Intrinsic {
                        name: write_name,
                        types: vec![u64_ty],
                        fallback: None,
                        args: vec![ValueId(2), ValueId(1)],
                        track_caller: super::CallerLocation::None,
                    },
                ),
            ],
            term: RTerm::Return(None),
        }]),
    };

    let js_read = lower_fn("read_u64_unaligned", &f_read);
    let js_write = lower_fn("write_u64_unaligned", &f_write);
    assert!(
        js_read.contains("<< 24") && js_read.contains("__rt.unscale_scalar("),
        "read_via_copy must emit bitwise LE load with unscale_scalar fallback: {js_read}"
    );
    assert!(
        js_write.contains(">>> 24") && js_write.contains("__rt.unscale_scalar("),
        "write_via_move must emit bitwise LE store with unscale_scalar fallback: {js_write}"
    );

    let script = format!(
        "{shim}\n{js_read}\n{js_write}\n\
         const buf = new Uint8Array(12);\n\
         write_u64_unaligned({{ $b: buf, $o: 3 }}, 0xfedcba9876543210n);\n\
         if (read_u64_unaligned({{ $b: buf, $o: 3 }}) !== 0xfedcba9876543210n) throw new Error('roundtrip ta');\n\
         const arr = [0x10, 0x32, 0x54, 0x76, 0x98, 0xba, 0xdc, 0xfe];\n\
         if (read_u64_unaligned({{ $b: arr, $o: 0 }}) !== 0xfedcba9876543210n) throw new Error('plain arr');\n\
         const u64src = new BigUint64Array([0x0123456789abcdefn]);\n\
         const scaled = __rt.scale_scalar({{ $b: u64src, $o: 0 }}, 8, 'u64');\n\
         if (read_u64_unaligned(scaled) !== 0x0123456789abcdefn) throw new Error('scaled fallback');\n\
         console.log('OK');\n",
        shim = crate::runtime_shim::SHIM,
    );
    let out = test_node::run(test_node::Node::Stdin(&script)).expect("node failed");
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "OK");
}

fn lower_float_intrinsic_js(
    interns: &mut Interns,
    fn_name: &str,
    intr_name: &str,
    ty: TypeId,
    arity: usize,
) -> String {
    use mires_object::index_vec::IndexVec;
    let intr_str = interns.intern_str(intr_name);
    let params: Vec<ValueId> = (0..arity).map(|i| ValueId(i as u32)).collect();
    let mut values: Vec<ValueDef> = (0..arity)
        .map(|_| ValueDef {
            ty,
            carrier: Carrier::Baseline,
            origin: OriginId(0),
        })
        .collect();
    let res_id = ValueId(arity as u32);
    values.push(ValueDef {
        ty,
        carrier: Carrier::Baseline,
        origin: OriginId(0),
    });
    let func = Func {
        item: ItemId {
            definition: DefinitionId {
                crate_id: 9,
                local_hash: 100,
            },
            instantiation: 1,
        },
        sig: Signature {
            arguments: vec![ty; arity],
            result: ty,
            abi: AbiSignature {
                parameters: arity as u16,
                ..AbiSignature::default()
            },
        },
        cells: IndexVec::new(),
        values: IndexVec::from(values),
        blocks: IndexVec::from(vec![RBlock {
            params: params.clone(),
            plain_ops: vec![Op {
                result: Some(res_id),
                origin: OriginId(0),
                kind: OpKind::Intrinsic {
                    name: intr_str,
                    types: Vec::new(),
                    fallback: None,
                    args: params,
                    track_caller: super::CallerLocation::None,
                },
            }],
            term: RTerm::Return(Some(res_id)),
        }]),
    };
    let body = Body::Function(FnBody {
        item: func.item,
        locals: IndexVec::new(),
        blocks: IndexVec::new(),
        semantic: BodySemantic::Ordinary,
        signature: func.sig.clone(),
    });
    let summary = ItemSummary::synthetic_available(JsName::from(fn_name), None);
    let js_name = JsName::new(fn_name.to_owned());
    let opts = Opts::default();
    let items = host::ItemIndex::new();
    let vtables = unsize::VtableIndex::new();
    let _plans_5 = crate::lower::WholeProgramPlans {
        items: &items,
        drop_glue: host::EMPTY_DROP_GLUE,
        vtables: &vtables,
        byte_views: ByteViewPlan::default(),
        track_panic_unwind: false,
        ..crate::lower::WholeProgramPlans::default()
    };
    let input = LowerInput {
        name: &js_name,
        summary: &summary,
        body: crate::item::BodyRef::Decoded(&body),
        origins: None,
        interns,
        table: &interns.types,
        opts: &opts,
        call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
        str_repr: crate::lower::StrWireRepr::Bytes,
        origin_object: None,
        plans: &_plans_5,
        ascii: None,
    };
    verify_and_lower(&input, &func)
}

#[test]
fn ieee754_fma_intrinsics_lower_and_execute_exact_in_node() {
    let mut interns = Interns::new();
    let f64_ty = TypeId(1);
    let f32_ty = TypeId(2);
    interns.types.insert(mk_desc(
        1,
        TypeKind::Float(mires_object::jir::types::FloatWidth::F64),
        8,
    ));
    interns.types.insert(mk_desc(
        2,
        TypeKind::Float(mires_object::jir::types::FloatWidth::F32),
        4,
    ));

    let js_fma64 = lower_float_intrinsic_js(&mut interns, "t_fma64", "fmaf64", f64_ty, 3);
    let js_fmuladd64 =
        lower_float_intrinsic_js(&mut interns, "t_fmuladd64", "fmuladdf64", f64_ty, 3);
    let js_fma32 = lower_float_intrinsic_js(&mut interns, "t_fma32", "fmaf32", f32_ty, 3);
    assert!(
        js_fma64.contains("__rt.fmaf64(")
            && js_fmuladd64.contains("__rt.fmaf64(")
            && js_fma32.contains("__rt.fmaf32("),
        "expected __rt.fmaf32 / __rt.fmaf64 calls:\n{js_fma64}\n{js_fmuladd64}\n{js_fma32}"
    );

    let fma64_cases: Vec<(f64, f64, f64)> = vec![
        (f64::MAX, 2.0, -f64::MAX),
        (f64::MAX, -2.0, f64::MAX),
        (f64::MAX, f64::MAX, f64::NEG_INFINITY),
        (f64::MAX, f64::MAX, f64::INFINITY),
        (
            1.0 + f64::EPSILON,
            1.0 + f64::EPSILON,
            -((1.0 + f64::EPSILON) * (1.0 + f64::EPSILON)),
        ),
        (1.0 + f64::EPSILON, 1.0 - f64::EPSILON, -1.0),
        (-1e-200, 1e-200, 0.0),
        (1e-200, 1e-200, -0.0),
        (-0.0, 0.0, -0.0),
        (0.0, 0.0, -0.0),
        (-1.0, 1.0, 1.0),
        (1.0, 1.0, f64::from_bits(1)),
        (f64::MIN_POSITIVE, 0.5, f64::from_bits(1)),
        (f64::MIN_POSITIVE, 0.5, -f64::from_bits(1)),
        (
            f64::from_bits(0x000f_ffff_ffff_ffff),
            1.0,
            f64::from_bits(0x0000_0000_0000_0001) * 0.5,
        ),
        (f64::from_bits(1), 0.5, 0.0),
        (f64::from_bits(1), 0.5, f64::from_bits(1) * 0.25),
        (
            f64::from_bits(0x0010_0000_0000_0001),
            0.5,
            f64::from_bits(0x3ca0_0000_0000_0000) * f64::from_bits(1),
        ),
        (1.0 + f64::EPSILON, 1.0 + f64::EPSILON, 2.0_f64.powi(54)),
        (
            1.0 + f64::EPSILON,
            1.0 + f64::EPSILON,
            2.0_f64.powi(54) + 4.0,
        ),
        (
            f64::from_bits(0x3ff0_0000_0000_0001),
            f64::from_bits(0x3ff0_0000_0000_0001),
            -1.0 - 2.0 * f64::EPSILON,
        ),
        (f64::from_bits(0x0000_0000_0000_0003), 0.5, 0.0),
        (
            f64::from_bits(0x0000_0000_0000_0003),
            0.5,
            f64::from_bits(0x0000_0000_0000_0001),
        ),
        (1e308, 1e10, -1e308),
        (1e-308, 1e-20, 1e-308),
        (0.0, f64::INFINITY, 1.0),
        (f64::INFINITY, 1.0, f64::NEG_INFINITY),
        (f64::INFINITY, 1.0, f64::INFINITY),
        (f64::NAN, 1.0, 2.0),
    ];
    let mut fma64_checks = String::new();
    for (i, (a, b, c)) in fma64_cases.iter().enumerate() {
        let expected = a.mul_add(*b, *c);
        let ab = a.to_bits();
        let bb = b.to_bits();
        let cb = c.to_bits();
        let eb = expected.to_bits();
        if expected.is_nan() {
            fma64_checks.push_str(&format!(
                "if (!Number.isNaN(t_fma64(u64({:#x}, {:#x}), u64({:#x}, {:#x}), u64({:#x}, {:#x})))) throw new Error('fma64 nan {i}');\n",
                (ab >> 32) as u32,
                ab as u32,
                (bb >> 32) as u32,
                bb as u32,
                (cb >> 32) as u32,
                cb as u32,
            ));
        } else {
            fma64_checks.push_str(&format!(
                "eq64(t_fma64(u64({:#x}, {:#x}), u64({:#x}, {:#x}), u64({:#x}, {:#x})), {:#x}, {:#x}, 'fma64 #{i}');\n",
                (ab >> 32) as u32,
                ab as u32,
                (bb >> 32) as u32,
                bb as u32,
                (cb >> 32) as u32,
                cb as u32,
                (eb >> 32) as u32,
                eb as u32,
            ));
        }
    }

    let fma32_cases: Vec<(f32, f32, f32)> = vec![
        (f32::MAX, 2.0, -f32::MAX),
        (f32::MAX, f32::MAX, f32::NEG_INFINITY),
        (
            1.0 + f32::EPSILON,
            1.0 + f32::EPSILON,
            -((1.0 + f32::EPSILON) * (1.0 + f32::EPSILON)),
        ),
        (
            f32::from_bits(0x3f80_0001),
            f32::from_bits(0x3f80_0001),
            16777216.0,
        ),
        (f32::from_bits(1), 0.5, 0.0),
        (f32::from_bits(0x0080_0001), 2.0_f32.powi(-24), 0.0),
        (
            f32::from_bits(0x0000_0001),
            0.5,
            f32::from_bits(0x0000_0001) * 0.25,
        ),
        (-1e-38_f32, 1e-38_f32, 0.0),
        (-0.0_f32, 0.0_f32, -0.0_f32),
        (0.0_f32, 0.0_f32, -0.0_f32),
        (0.0_f32, f32::INFINITY, 1.0_f32),
        (f32::INFINITY, 1.0_f32, f32::NEG_INFINITY),
        (f32::NAN, 1.0_f32, 2.0_f32),
    ];
    let mut fma32_checks = String::new();
    for (i, (a, b, c)) in fma32_cases.iter().enumerate() {
        let expected = a.mul_add(*b, *c);
        if expected.is_nan() {
            fma32_checks.push_str(&format!(
                "if (!Number.isNaN(t_fma32(u32({:#x}), u32({:#x}), u32({:#x})))) throw new Error('fma32 nan {i}');\n",
                a.to_bits(),
                b.to_bits(),
                c.to_bits(),
            ));
        } else {
            fma32_checks.push_str(&format!(
                "eq32(t_fma32(u32({:#x}), u32({:#x}), u32({:#x})), {:#x}, 'fma32 #{i}');\n",
                a.to_bits(),
                b.to_bits(),
                c.to_bits(),
                expected.to_bits(),
            ));
        }
    }

    let rt_helpers = crate::runtime_shim::helper_program(&std::collections::BTreeSet::from([
        "fmaf32".to_owned(),
        "fmaf64".to_owned(),
    ]));
    let script = format!(
        "globalThis.__rt = {{}};\n{rt_helpers}\n{js_fma64}\n{js_fmuladd64}\n{js_fma32}\n\
         const _dv8 = new DataView(new ArrayBuffer(8));\n\
         const _dv4 = new DataView(new ArrayBuffer(4));\n\
         function u64(hi, lo) {{ _dv8.setUint32(0, hi, false); _dv8.setUint32(4, lo, false); return _dv8.getFloat64(0, false); }}\n\
         function u32(bits) {{ _dv4.setUint32(0, bits, false); return _dv4.getFloat32(0, false); }}\n\
         function eq64(got, ehi, elo, label) {{\n\
           _dv8.setFloat64(0, got, false);\n\
           const ghi = _dv8.getUint32(0, false), glo = _dv8.getUint32(4, false);\n\
           if (ghi !== ehi || glo !== elo) throw new Error(label + ': got ' + ghi.toString(16) + '_' + glo.toString(16) + ' want ' + ehi.toString(16) + '_' + elo.toString(16));\n\
         }}\n\
         function eq32(got, exp, label) {{\n\
           _dv4.setFloat32(0, got, false);\n\
           const g = _dv4.getUint32(0, false);\n\
           if (g !== exp) throw new Error(label + ': got ' + g.toString(16) + ' want ' + exp.toString(16));\n\
         }}\n\
         {fma64_checks}\n\
         {fma32_checks}\n\
         if (t_fmuladd64(Number.MAX_VALUE, 2, -Number.MAX_VALUE) !== Number.MAX_VALUE) throw new Error('fmuladd64');\n\
         console.log('OK');\n"
    );
    let out = test_node::run(test_node::Node::Stdin(&script)).expect("node failed");
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "OK");
}

#[test]
fn ieee754_powf_round_copysign_lower_and_execute_exact_in_node() {
    let mut interns = Interns::new();
    let f64_ty = TypeId(1);
    let f32_ty = TypeId(2);
    interns.types.insert(mk_desc(
        1,
        TypeKind::Float(mires_object::jir::types::FloatWidth::F64),
        8,
    ));
    interns.types.insert(mk_desc(
        2,
        TypeKind::Float(mires_object::jir::types::FloatWidth::F32),
        4,
    ));

    let js_pow64 = lower_float_intrinsic_js(&mut interns, "t_pow64", "powf64", f64_ty, 2);
    let js_pow32 = lower_float_intrinsic_js(&mut interns, "t_pow32", "powf32", f32_ty, 2);
    let js_rte64 =
        lower_float_intrinsic_js(&mut interns, "t_rte64", "round_ties_even_f64", f64_ty, 1);
    let js_rte32 =
        lower_float_intrinsic_js(&mut interns, "t_rte32", "round_ties_even_f32", f32_ty, 1);
    let js_cs64 = lower_float_intrinsic_js(&mut interns, "t_cs64", "copysignf64", f64_ty, 2);
    let js_cs32 = lower_float_intrinsic_js(&mut interns, "t_cs32", "copysignf32", f32_ty, 2);

    let script = format!(
        "{js_pow64}\n{js_pow32}\n{js_rte64}\n{js_rte32}\n{js_cs64}\n{js_cs32}\n\
         const _dv8 = new DataView(new ArrayBuffer(8));\n\
         const _dv4 = new DataView(new ArrayBuffer(4));\n\
         function u64(hi, lo) {{ _dv8.setUint32(0, hi, false); _dv8.setUint32(4, lo, false); return _dv8.getFloat64(0, false); }}\n\
         function u32(bits) {{ _dv4.setUint32(0, bits, false); return _dv4.getFloat32(0, false); }}\n\
         // powf special cases\n\
         if (t_pow64(NaN, 0) !== 1 || t_pow64(NaN, -0) !== 1) throw new Error('pow64 nan^0');\n\
         if (t_pow64(1, NaN) !== 1 || t_pow64(1, Infinity) !== 1 || t_pow64(1, -Infinity) !== 1) throw new Error('pow64 1^y');\n\
         if (t_pow64(-1, Infinity) !== 1 || t_pow64(-1, -Infinity) !== 1) throw new Error('pow64 (-1)^inf');\n\
         if (!Number.isNaN(t_pow64(-1, NaN))) throw new Error('pow64 (-1)^nan');\n\
         if (t_pow32(1, NaN) !== 1 || t_pow32(-1, Infinity) !== 1 || t_pow32(NaN, -0) !== 1) throw new Error('pow32');\n\
         // round_ties_even sign preservation and tie breaking\n\
         if (!Object.is(t_rte64(-0.25), -0)) throw new Error('rte64 -0.25');\n\
         if (!Object.is(t_rte64(-0.5), -0)) throw new Error('rte64 -0.5');\n\
         if (!Object.is(t_rte64(-0.0), -0)) throw new Error('rte64 -0.0');\n\
         if (!Object.is(t_rte64(0.0), 0)) throw new Error('rte64 +0.0');\n\
         if (!Object.is(t_rte64(-0.49999999999999994), -0)) throw new Error('rte64 -0.5+eps');\n\
         if (t_rte64(-1.5) !== -2 || t_rte64(-2.5) !== -2 || t_rte64(1.5) !== 2 || t_rte64(2.5) !== 2) throw new Error('rte64 ties');\n\
         if (!Object.is(t_rte32(-0.25), -0) || !Object.is(t_rte32(-0.5), -0)) throw new Error('rte32 -0');\n\
         // copysign -0.0 and -NaN\n\
         const negNan64 = u64(0xfff80000, 0);\n\
         const posNan64 = u64(0x7ff80000, 0);\n\
         if (t_cs64(1, -0) !== -1 || t_cs64(-1, 0) !== 1) throw new Error('cs64 zero');\n\
         if (t_cs64(1, negNan64) !== -1 || t_cs64(-1, posNan64) !== 1) throw new Error('cs64 nan y');\n\
         _dv8.setFloat64(0, t_cs64(posNan64, -1), false);\n\
         if ((_dv8.getUint32(0, false) & 0x80000000) === 0) throw new Error('cs64 +nan,-1');\n\
         _dv8.setFloat64(0, t_cs64(negNan64, 1), false);\n\
         if ((_dv8.getUint32(0, false) & 0x80000000) !== 0) throw new Error('cs64 -nan,+1');\n\
         const negNan32 = u32(0xffc00000);\n\
         const posNan32 = u32(0x7fc00000);\n\
         if (t_cs32(1, negNan32) !== -1 || t_cs32(-1, posNan32) !== 1) throw new Error('cs32 nan y');\n\
         _dv4.setFloat32(0, t_cs32(posNan32, -1), false);\n\
         if ((_dv4.getUint32(0, false) & 0x80000000) === 0) throw new Error('cs32 +nan,-1');\n\
         console.log('OK');\n"
    );
    let out = test_node::run(test_node::Node::Stdin(&script)).expect("node failed");
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "OK");
}

#[test]
fn assert_zero_and_uninit_valid_lower_without_declining() {
    use mires_object::index_vec::IndexVec;
    let mut interns = Interns::new();
    let unit = TypeId(1);
    let u32_ty = TypeId(2);
    let ref_u32 = TypeId(3);
    let char_ty = TypeId(4);
    let never_ty = TypeId(5);
    let nz_ty = TypeId(6);
    interns
        .types
        .insert(mk_desc(1, TypeKind::Tuple(Vec::new()), 0));
    interns.types.insert(mk_desc(
        2,
        TypeKind::Integer {
            signed: false,
            width: mires_object::jir::types::IntWidth::W32,
        },
        4,
    ));
    interns.types.insert(mk_desc(
        3,
        TypeKind::Reference {
            pointee: u32_ty,
            mutable: false,
        },
        4,
    ));
    interns.types.insert(mk_desc(4, TypeKind::Char, 4));
    interns.types.insert(mk_desc(5, TypeKind::Never, 0));
    let mut nz_desc = mk_desc(
        6,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 77,
            },
            args: vec![u32_ty],
            abi: mires_object::jir::types::NominalAbi::Rust,
            boundary: mires_object::jir::types::PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Struct {
                name: mires_object::jir::StrId(0),
                fields: mires_object::index_vec::IndexVec::new(),
                meta: mires_object::jir::types::StructMeta::default(),
            },
        },
        4,
    );
    nz_desc.name = Some(interns.intern_str("core::num::nonzero::NonZero<u32>"));
    interns.types.insert(nz_desc);

    let lower_guard = |interns: &mut Interns, intr_name: &str, ty: TypeId| -> String {
        let intr_str = interns.intern_str(intr_name);
        let func = Func {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 9,
                    local_hash: 200,
                },
                instantiation: 1,
            },
            sig: Signature {
                arguments: Vec::new(),
                result: unit,
                abi: AbiSignature::default(),
            },
            cells: IndexVec::new(),
            values: IndexVec::new(),
            blocks: IndexVec::from(vec![RBlock {
                params: Vec::new(),
                plain_ops: vec![Op {
                    result: None,
                    origin: OriginId(0),
                    kind: OpKind::Intrinsic {
                        name: intr_str,
                        types: vec![ty],
                        fallback: None,
                        args: Vec::new(),
                        track_caller: super::CallerLocation::None,
                    },
                }],
                term: RTerm::Return(None),
            }]),
        };
        let body = Body::Function(FnBody {
            item: func.item,
            locals: IndexVec::new(),
            blocks: IndexVec::new(),
            semantic: BodySemantic::Ordinary,
            signature: func.sig.clone(),
        });
        let summary = ItemSummary::synthetic_available(JsName::from("guard"), None);
        let js_name = JsName::new("guard".to_owned());
        let opts = Opts::default();
        let items = host::ItemIndex::new();
        let vtables = unsize::VtableIndex::new();
        let _plans_6 = crate::lower::WholeProgramPlans {
            items: &items,
            drop_glue: host::EMPTY_DROP_GLUE,
            vtables: &vtables,
            byte_views: ByteViewPlan::default(),
            track_panic_unwind: false,
            ..crate::lower::WholeProgramPlans::default()
        };
        let input = LowerInput {
            name: &js_name,
            summary: &summary,
            body: crate::item::BodyRef::Decoded(&body),
            origins: None,
            interns,
            table: &interns.types,
            opts: &opts,
            call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
            str_repr: crate::lower::StrWireRepr::Bytes,
            origin_object: None,
            plans: &_plans_6,
            ascii: None,
        };
        verify_and_lower(&input, &func)
    };

    assert!(!lower_guard(&mut interns, "assert_zero_valid", u32_ty).contains("js_abort"));
    assert!(!lower_guard(&mut interns, "assert_zero_valid", char_ty).contains("js_abort"));
    assert!(lower_guard(&mut interns, "assert_zero_valid", ref_u32).contains("js_abort"));
    assert!(lower_guard(&mut interns, "assert_zero_valid", never_ty).contains("js_abort"));
    assert!(lower_guard(&mut interns, "assert_zero_valid", nz_ty).contains("js_abort"));

    assert!(
        !lower_guard(&mut interns, "assert_mem_uninitialized_valid", u32_ty).contains("js_abort")
    );
    assert!(
        lower_guard(&mut interns, "assert_mem_uninitialized_valid", ref_u32).contains("js_abort")
    );
    assert!(
        lower_guard(&mut interns, "assert_mem_uninitialized_valid", char_ty).contains("js_abort")
    );
    assert!(
        lower_guard(&mut interns, "assert_mem_uninitialized_valid", never_ty).contains("js_abort")
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "self-contained MIR fixture covering direct ref, cell RawView, tuple, and fail-closed raw pointer typed_swap"
)]
fn typed_swap_bare_aggregate_emits_direct_field_swaps_and_executes_in_node() {
    use mires_jir_ssa::repr::{CellDef, CellId, Root};
    use mires_object::index_vec::IndexVec;
    use mires_object::jir::semantic::CastKind;
    use mires_object::jir::types::{FieldDescriptor, FieldKey};

    let mut interns = Interns::new();
    let swap_name = interns.intern_str("typed_swap_nonoverlapping");
    let f_a = interns.intern_str("a");
    let f_b = interns.intern_str("b");
    let f_0 = interns.intern_str("_0");

    let unit = TypeId(1);
    let u32_ty = TypeId(2);
    let pair_ty = TypeId(3);
    let ref_pair = TypeId(4);
    let ptr_pair = TypeId(5);
    let sid_ty = TypeId(6);
    let ptr_sid = TypeId(7);
    let tup_ty = TypeId(8);
    let ref_tup = TypeId(9);
    let ptr_tup = TypeId(10);

    interns
        .types
        .insert(mk_desc(1, TypeKind::Tuple(Vec::new()), 0));
    interns.types.insert(mk_desc(
        2,
        TypeKind::Integer {
            signed: false,
            width: mires_object::jir::types::IntWidth::W32,
        },
        4,
    ));

    let mut pair_desc = mk_desc(
        3,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 9,
                local_hash: 100,
            },
            args: Vec::new(),
            abi: mires_object::jir::types::NominalAbi::Rust,
            boundary: mires_object::jir::types::PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Struct {
                name: interns.intern_str("Pair"),
                fields: mires_object::index_vec::IndexVec::from(vec![
                    FieldDescriptor {
                        key: FieldKey::Name(f_a),
                        ty: u32_ty,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: FieldKey::Name(f_b),
                        ty: u32_ty,
                        offset: 4,
                    },
                ]),
                meta: mires_object::jir::types::StructMeta::default(),
            },
        },
        8,
    );
    pair_desc.js.is_indirect = true;
    pair_desc.js.needs_clone = true;
    interns.types.insert(pair_desc);

    let mut ref_pair_desc = mk_desc(
        4,
        TypeKind::Reference {
            pointee: pair_ty,
            mutable: true,
        },
        4,
    );
    ref_pair_desc.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::Thin);
    interns.types.insert(ref_pair_desc);

    let mut ptr_pair_desc = mk_desc(
        5,
        TypeKind::RawPointer {
            pointee: pair_ty,
            mutable: true,
        },
        4,
    );
    ptr_pair_desc.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::Slot);
    interns.types.insert(ptr_pair_desc);

    let mut sid_desc = mk_desc(
        6,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 9,
                local_hash: 101,
            },
            args: Vec::new(),
            abi: mires_object::jir::types::NominalAbi::Rust,
            boundary: mires_object::jir::types::PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Struct {
                name: interns.intern_str("StateID"),
                fields: mires_object::index_vec::IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Name(f_0),
                    ty: u32_ty,
                    offset: 0,
                }]),
                meta: mires_object::jir::types::StructMeta::default(),
            },
        },
        4,
    );
    sid_desc.js.is_indirect = true;
    sid_desc.js.needs_clone = true;
    interns.types.insert(sid_desc);

    let mut ptr_sid_desc = mk_desc(
        7,
        TypeKind::RawPointer {
            pointee: sid_ty,
            mutable: true,
        },
        4,
    );
    ptr_sid_desc.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::Slot);
    interns.types.insert(ptr_sid_desc);

    let mut tup_desc = mk_desc(8, TypeKind::Tuple(vec![u32_ty, u32_ty]), 8);
    tup_desc.js.is_indirect = true;
    tup_desc.js.needs_clone = true;
    interns.types.insert(tup_desc);

    let mut ref_tup_desc = mk_desc(
        9,
        TypeKind::Reference {
            pointee: tup_ty,
            mutable: true,
        },
        4,
    );
    ref_tup_desc.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::Thin);
    interns.types.insert(ref_tup_desc);

    let mut ptr_tup_desc = mk_desc(
        10,
        TypeKind::RawPointer {
            pointee: tup_ty,
            mutable: true,
        },
        4,
    );
    ptr_tup_desc.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::Slot);
    interns.types.insert(ptr_tup_desc);

    let lower_fn = |name: &str, func: &Func, bv: ByteViewPlan| -> String {
        let body = Body::Function(FnBody {
            item: func.item,
            locals: IndexVec::new(),
            blocks: IndexVec::new(),
            semantic: BodySemantic::Ordinary,
            signature: func.sig.clone(),
        });
        let summary = ItemSummary::synthetic_available(JsName::from(name), None);
        let js_name = JsName::new(name.to_owned());
        let opts = crate::opts::Opts::default()
            .with_optimizer(crate::opts::OptimizerConfig::on())
            .with_profile(Some(Profile::ReleaseSpeed));
        let items = host::ItemIndex::new();
        let vtables = unsize::VtableIndex::new();
        let heap = crate::analysis::heap::HeapPlan::default()
            .with_typed_heap_mode(crate::analysis::heap::TypedHeapMode::Unregistered)
            .with_raw_alloc_reach(crate::analysis::heap::RawAllocReach::None);
        let _plans_7 = crate::lower::WholeProgramPlans {
            items: &items,
            drop_glue: host::EMPTY_DROP_GLUE,
            vtables: &vtables,
            byte_views: bv,
            heap: &heap,
            track_panic_unwind: false,
            ..crate::lower::WholeProgramPlans::default()
        };
        let input = LowerInput {
            name: &js_name,
            summary: &summary,
            body: crate::item::BodyRef::Decoded(&body),
            origins: None,
            interns: &interns,
            table: &interns.types,
            opts: &opts,
            call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
            str_repr: crate::lower::StrWireRepr::Bytes,
            origin_object: None,
            plans: &_plans_7,
            ascii: None,
        };
        verify_and_lower(&input, func)
    };
    let vdef = |ty: TypeId| ValueDef {
        ty,
        carrier: Carrier::Baseline,
        origin: OriginId(0),
    };
    let mk_op = |result: Option<u32>, kind: OpKind| Op {
        result: result.map(ValueId),
        origin: OriginId(0),
        kind,
    };

    // 1. Direct struct swap via Cast(&mut Pair -> *mut Pair).
    let f_pair = Func {
        item: ItemId {
            definition: DefinitionId {
                crate_id: 9,
                local_hash: 40,
            },
            instantiation: 1,
        },
        sig: Signature {
            arguments: vec![ref_pair, ref_pair],
            result: unit,
            abi: abi_params(2),
        },
        cells: IndexVec::new(),
        values: IndexVec::from(vec![
            vdef(ref_pair),
            vdef(ref_pair),
            vdef(ptr_pair),
            vdef(ptr_pair),
        ]),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![ValueId(0), ValueId(1)],
            plain_ops: vec![
                mk_op(
                    Some(2),
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId(0),
                        from: ref_pair,
                        to: ptr_pair,
                    },
                ),
                mk_op(
                    Some(3),
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId(1),
                        from: ref_pair,
                        to: ptr_pair,
                    },
                ),
                mk_op(
                    None,
                    OpKind::Intrinsic {
                        name: swap_name,
                        types: vec![pair_ty],
                        fallback: None,
                        args: vec![ValueId(2), ValueId(3)],
                        track_caller: super::CallerLocation::None,
                    },
                ),
            ],
            term: RTerm::Return(None),
        }]),
    };

    // 2. Local cell RawView swap (exact `regex $e3` pattern) with `elide_scale_scalar = false`.
    let f_cell = Func {
        item: ItemId {
            definition: DefinitionId {
                crate_id: 9,
                local_hash: 41,
            },
            instantiation: 1,
        },
        sig: Signature {
            arguments: vec![u32_ty, u32_ty],
            result: u32_ty,
            abi: abi_params(2),
        },
        cells: IndexVec::from(vec![
            CellDef {
                ty: sid_ty,
                boxed: false,
                preserve_identity: false,
                origin: OriginId(0),
            },
            CellDef {
                ty: sid_ty,
                boxed: false,
                preserve_identity: false,
                origin: OriginId(0),
            },
        ]),
        values: IndexVec::from(vec![
            vdef(u32_ty),
            vdef(u32_ty),
            vdef(sid_ty),
            vdef(sid_ty),
            vdef(ptr_sid),
            vdef(ptr_sid),
            vdef(sid_ty),
            vdef(u32_ty),
        ]),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![ValueId(0), ValueId(1)],
            plain_ops: vec![
                mk_op(None, OpKind::CellAlloc(CellId(0))),
                mk_op(None, OpKind::CellAlloc(CellId(1))),
                mk_op(
                    Some(2),
                    OpKind::Aggregate {
                        ty: sid_ty,
                        variant: 0,
                        active_field: None,
                        fields: vec![ValueId(0)],
                    },
                ),
                mk_op(
                    Some(3),
                    OpKind::Aggregate {
                        ty: sid_ty,
                        variant: 0,
                        active_field: None,
                        fields: vec![ValueId(1)],
                    },
                ),
                mk_op(
                    None,
                    OpKind::CellStore {
                        cell: CellId(0),
                        v: ValueId(2),
                    },
                ),
                mk_op(
                    None,
                    OpKind::CellStore {
                        cell: CellId(1),
                        v: ValueId(3),
                    },
                ),
                mk_op(
                    Some(4),
                    OpKind::RawView {
                        root: Root::Cell(CellId(0)),
                        path: Vec::new(),
                        mutable: true,
                    },
                ),
                mk_op(
                    Some(5),
                    OpKind::RawView {
                        root: Root::Cell(CellId(1)),
                        path: Vec::new(),
                        mutable: true,
                    },
                ),
                mk_op(
                    None,
                    OpKind::Intrinsic {
                        name: swap_name,
                        types: vec![sid_ty],
                        fallback: None,
                        args: vec![ValueId(4), ValueId(5)],
                        track_caller: super::CallerLocation::None,
                    },
                ),
                mk_op(Some(6), OpKind::CellLoad(CellId(0))),
                mk_op(
                    Some(7),
                    OpKind::Field {
                        base: ValueId(6),
                        variant: None,
                        field: 0,
                    },
                ),
            ],
            term: RTerm::Return(Some(ValueId(7))),
        }]),
    };

    // 3. Direct tuple swap via Cast(&mut (u32, u32) -> *mut (u32, u32)).
    let f_tup = Func {
        item: ItemId {
            definition: DefinitionId {
                crate_id: 9,
                local_hash: 42,
            },
            instantiation: 1,
        },
        sig: Signature {
            arguments: vec![ref_tup, ref_tup],
            result: unit,
            abi: abi_params(2),
        },
        cells: IndexVec::new(),
        values: IndexVec::from(vec![
            vdef(ref_tup),
            vdef(ref_tup),
            vdef(ptr_tup),
            vdef(ptr_tup),
        ]),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![ValueId(0), ValueId(1)],
            plain_ops: vec![
                mk_op(
                    Some(2),
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId(0),
                        from: ref_tup,
                        to: ptr_tup,
                    },
                ),
                mk_op(
                    Some(3),
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId(1),
                        from: ref_tup,
                        to: ptr_tup,
                    },
                ),
                mk_op(
                    None,
                    OpKind::Intrinsic {
                        name: swap_name,
                        types: vec![tup_ty],
                        fallback: None,
                        args: vec![ValueId(2), ValueId(3)],
                        track_caller: super::CallerLocation::None,
                    },
                ),
            ],
            term: RTerm::Return(None),
        }]),
    };

    // 4. Fail-closed: arbitrary `*mut Pair` raw pointer params must keep generic `deref_write`.
    let f_raw = Func {
        item: ItemId {
            definition: DefinitionId {
                crate_id: 9,
                local_hash: 43,
            },
            instantiation: 1,
        },
        sig: Signature {
            arguments: vec![ptr_pair, ptr_pair],
            result: unit,
            abi: abi_params(2),
        },
        cells: IndexVec::new(),
        values: IndexVec::from(vec![vdef(ptr_pair), vdef(ptr_pair)]),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![ValueId(0), ValueId(1)],
            plain_ops: vec![mk_op(
                None,
                OpKind::Intrinsic {
                    name: swap_name,
                    types: vec![pair_ty],
                    fallback: None,
                    args: vec![ValueId(0), ValueId(1)],
                    track_caller: super::CallerLocation::None,
                },
            )],
            term: RTerm::Return(None),
        }]),
    };

    let clean_bv = ByteViewPlan::ProxyFreeElideScalar;
    let scaled_bv = ByteViewPlan::DirectInline;

    let js_pair = lower_fn("swap_pair", &f_pair, clean_bv);
    let js_pair_scaled = lower_fn("swap_pair_scaled", &f_pair, scaled_bv);
    let js_cell = lower_fn("swap_cell", &f_cell, scaled_bv);
    let js_tup = lower_fn("swap_tup", &f_tup, clean_bv);
    let js_raw = lower_fn("swap_raw", &f_raw, clean_bv);

    for (label, js) in [
        ("swap_pair", &js_pair),
        ("swap_pair_scaled", &js_pair_scaled),
        ("swap_tup", &js_tup),
    ] {
        assert!(
            !js.contains("__rt.box") && !js.contains("__rt._put") && !js.contains("__rt.overwrite"),
            "{label} must emit direct field swaps without box/put/overwrite:\n{js}"
        );
    }
    assert!(
        !js_cell.contains("__rt._put")
            && !js_cell.contains("__rt.overwrite")
            && !js_cell.contains("$b["),
        "swap_cell must emit direct field swaps without _put/overwrite/slot derefs:\n{js_cell}"
    );
    assert!(
        js_raw.contains("__rt._put") || js_raw.contains("$b["),
        "external raw pointer swap must fail closed to slot deref/put:\n{js_raw}"
    );

    let script = format!(
        "{shim}\n{js_pair}\n{js_pair_scaled}\n{js_cell}\n{js_tup}\n{js_raw}\n\
         const p1 = {{ a: 1, b: 2 }}, p2 = {{ a: 3, b: 4 }};\n\
         swap_pair(p1, p2);\n\
         if (p1.a !== 3 || p1.b !== 4 || p2.a !== 1 || p2.b !== 2) throw new Error('swap_pair');\n\
         swap_pair_scaled(p1, p2);\n\
         if (p1.a !== 1 || p1.b !== 2 || p2.a !== 3 || p2.b !== 4) throw new Error('swap_pair_scaled');\n\
         if (swap_cell(10, 20) !== 20) throw new Error('swap_cell');\n\
         const t1 = [7, 8], t2 = [9, 10];\n\
         swap_tup(t1, t2);\n\
         if (t1[0] !== 9 || t1[1] !== 10 || t2[0] !== 7 || t2[1] !== 8) throw new Error('swap_tup');\n\
         console.log('OK');\n",
        shim = crate::runtime_shim::SHIM,
    );
    let out = test_node::run(test_node::Node::Stdin(&script)).expect("node failed");
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "OK");
}

#[test]
fn sysroot_math_runtime_calls_lower_directly_to_es6_math() {
    let unary = [
        ("__mires_math_tan", "Math.tan(x)"),
        ("__mires_math_atan", "Math.atan(x)"),
        ("__mires_math_asin", "Math.asin(x)"),
        ("__mires_math_acos", "Math.acos(x)"),
        ("__mires_math_sinh", "Math.sinh(x)"),
        ("__mires_math_cosh", "Math.cosh(x)"),
        ("__mires_math_tanh", "Math.tanh(x)"),
        ("__mires_math_asinh", "Math.asinh(x)"),
        ("__mires_math_acosh", "Math.acosh(x)"),
        ("__mires_math_atanh", "Math.atanh(x)"),
        ("__mires_math_cbrt", "Math.cbrt(x)"),
        ("__mires_math_expm1", "Math.expm1(x)"),
        ("__mires_math_log1p", "Math.log1p(x)"),
    ];
    for (sym, expected) in unary {
        let expr = super::try_lower_math_runtime_call(sym, &[jsast::id("x")])
            .unwrap_or_else(|| panic!("expected lowering for {sym}"));
        assert_eq!(jsast::expr_to_string(&expr), expected);
        assert!(super::try_lower_math_runtime_call(sym, &[]).is_none());
        assert!(
            super::try_lower_math_runtime_call(sym, &[jsast::id("x"), jsast::id("y")]).is_none()
        );
    }
    for (sym, expected) in [
        ("__mires_math_atan2", "Math.atan2(y, x)"),
        ("__mires_math_hypot", "Math.hypot(y, x)"),
    ] {
        let expr = super::try_lower_math_runtime_call(sym, &[jsast::id("y"), jsast::id("x")])
            .unwrap_or_else(|| panic!("expected lowering for {sym}"));
        assert_eq!(jsast::expr_to_string(&expr), expected);
        assert!(super::try_lower_math_runtime_call(sym, &[jsast::id("y")]).is_none());
    }
    assert!(super::try_lower_math_runtime_call("js_now_ms", &[]).is_none());
}

#[test]
fn blk_registered_copy_nonoverlapping_and_slice_view_unwrap() {
    use mires_object::jir::semantic::CastKind;
    use mires_object::jir::types::IntWidth;

    let mut interns = Interns::new();
    let copy_name = interns.intern_str("copy_nonoverlapping");
    let u8_ty = TypeId(1);
    let usize_ty = TypeId(2);
    let unit = TypeId(3);
    let ptr_const_u8 = TypeId(4);
    let ptr_mut_u8 = TypeId(5);
    let slice_u8 = TypeId(6);
    let ref_slice_u8 = TypeId(7);

    let mk_ptr = |id: u128, pointee: TypeId, mutable: bool| {
        let mut d = mk_desc(id, TypeKind::RawPointer { pointee, mutable }, 4);
        d.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::Slot);
        d
    };
    let mut u8_desc = mk_desc(
        1,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W8,
        },
        1,
    );
    u8_desc.js.byte_element = true;
    interns.types.insert(u8_desc);
    interns.types.insert(mk_desc(
        2,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        4,
    ));
    interns
        .types
        .insert(mk_desc(3, TypeKind::Tuple(Vec::new()), 0));
    interns.types.insert(mk_ptr(4, u8_ty, false));
    interns.types.insert(mk_ptr(5, u8_ty, true));
    let mut s_desc = mk_desc(6, TypeKind::Slice(u8_ty), 0);
    s_desc.js.is_indirect = true;
    s_desc.js.needs_clone = true;
    s_desc.layout = LayoutFacts::unsized_layout(0, std::num::NonZeroU64::new(1).unwrap());
    interns.types.insert(s_desc);
    let mut rs_desc = mk_desc(
        7,
        TypeKind::Reference {
            pointee: slice_u8,
            mutable: false,
        },
        8,
    );
    rs_desc.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::FatSlice);
    interns.types.insert(rs_desc);

    let blk_heap = HeapPlan::default()
        .with_typed_heap_mode(crate::analysis::heap::TypedHeapMode::Unregistered)
        .with_raw_alloc_reach(crate::analysis::heap::RawAllocReach::General)
        .with_no_boxes();
    let lower = |func: &Func| -> String {
        let body = Body::Function(FnBody {
            item: func.item,
            locals: mires_object::index_vec::IndexVec::new(),
            blocks: mires_object::index_vec::IndexVec::new(),
            semantic: BodySemantic::Ordinary,
            signature: func.sig.clone(),
        });
        let summary = ItemSummary::synthetic_available(JsName::from("copy_blk"), None);
        let js_name = JsName::new("copy_blk".to_owned());
        let opts = crate::opts::Opts::default()
            .with_optimizer(crate::opts::OptimizerConfig::on())
            .with_profile(Some(Profile::ReleaseSpeed));
        let items = host::ItemIndex::new();
        let vtables = unsize::VtableIndex::new();
        let _plans_8 = crate::lower::WholeProgramPlans {
            items: &items,
            drop_glue: host::EMPTY_DROP_GLUE,
            vtables: &vtables,
            byte_views: ByteViewPlan::ProxyFreeElideScalar,
            heap: &blk_heap,
            track_panic_unwind: false,
            ..crate::lower::WholeProgramPlans::default()
        };
        let input = LowerInput {
            name: &js_name,
            summary: &summary,
            body: crate::item::BodyRef::Decoded(&body),
            origins: None,
            interns: &interns,
            table: &interns.types,
            opts: &opts,
            call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
            str_repr: crate::lower::StrWireRepr::Bytes,
            origin_object: None,
            plans: &_plans_8,
            ascii: None,
        };
        verify_and_lower(&input, func)
    };

    // Pass an inlined `SliceView(src, n)` -> cast `*const u8` into `copy_nonoverlapping`.
    let f = Func {
        item: ItemId {
            definition: DefinitionId {
                crate_id: 9,
                local_hash: 801,
            },
            instantiation: 1,
        },
        sig: Signature {
            arguments: vec![ptr_const_u8, ptr_mut_u8, usize_ty],
            result: unit,
            abi: abi_params(3),
        },
        cells: mires_object::index_vec::IndexVec::new(),
        values: mires_object::index_vec::IndexVec::from(vec![
            ValueDef {
                ty: ptr_const_u8,
                carrier: Carrier::Baseline,
                origin: OriginId(0),
            },
            ValueDef {
                ty: ptr_mut_u8,
                carrier: Carrier::Baseline,
                origin: OriginId(0),
            },
            ValueDef {
                ty: usize_ty,
                carrier: Carrier::Baseline,
                origin: OriginId(0),
            },
            ValueDef {
                ty: ref_slice_u8,
                carrier: Carrier::Baseline,
                origin: OriginId(0),
            },
            ValueDef {
                ty: ptr_const_u8,
                carrier: Carrier::Baseline,
                origin: OriginId(0),
            },
        ]),
        blocks: mires_object::index_vec::IndexVec::from(vec![RBlock {
            params: vec![ValueId(0), ValueId(1), ValueId(2)],
            plain_ops: vec![
                Op {
                    result: Some(ValueId(3)),
                    origin: OriginId(0),
                    kind: OpKind::SliceView {
                        ptr: ValueId(0),
                        len: ValueId(2),
                    },
                },
                Op {
                    result: Some(ValueId(4)),
                    origin: OriginId(0),
                    kind: OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId(3),
                        from: ref_slice_u8,
                        to: ptr_const_u8,
                    },
                },
                Op {
                    result: None,
                    origin: OriginId(0),
                    kind: OpKind::Intrinsic {
                        name: copy_name,
                        types: vec![u8_ty],
                        fallback: None,
                        args: vec![ValueId(4), ValueId(1), ValueId(2)],
                        track_caller: super::CallerLocation::None,
                    },
                },
            ],
            term: RTerm::Return(None),
        }]),
    };

    let js = lower(&f);
    assert!(
        js.contains("ArrayBuffer.isView(") && js.contains("__rt._blk_get("),
        "BlkRegistered copy_nonoverlapping must unlock inline TypedArray path with _blk_get guard:\n{js}"
    );
    assert!(
        js.contains("Array.isArray($t0) && Array.isArray($t2)") && !js.contains("<= 128"),
        "byte copy_nonoverlapping must include unbounded inline plain Array branch:\n{js}"
    );
    assert!(
        !js.contains("__rt.sfp("),
        "single-use 1-byte SliceView feeding copy_nonoverlapping under proxy_free must unwrap __rt.sfp:\n{js}"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end enum and field-projected RawView swap fixture with Node execution"
)]
fn bare_swap_handles_int_tag_enum_and_field_projected_raw_view_in_node() {
    use mires_object::index_vec::IndexVec;
    use mires_object::jir::semantic::CastKind;
    use mires_object::jir::types::{FieldDescriptor, FieldKey, IntWidth, VariantDescriptor};

    let mut interns = Interns::new();
    let swap_name = interns.intern_str("typed_swap_nonoverlapping");
    let u32_ty = TypeId(1);
    let unit_ty = TypeId(2);
    let enum_ty = TypeId(3);
    let ref_enum = TypeId(4);
    let ptr_enum = TypeId(5);
    let pair_ty = TypeId(6);
    let ptr_pair = TypeId(8);
    let holder_ty = TypeId(9);
    let ref_holder = TypeId(10);

    let mk_ptr = |id: u128, pointee: TypeId, mutable: bool| {
        let mut d = mk_desc(id, TypeKind::RawPointer { pointee, mutable }, 4);
        d.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::Slot);
        d
    };
    interns.types.insert(mk_desc(
        1,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        4,
    ));
    interns
        .types
        .insert(mk_desc(2, TypeKind::Tuple(Vec::new()), 0));

    let v0_name = interns.intern_str("A");
    let v1_name = interns.intern_str("B");
    let f0_name = interns.intern_str("_0");
    let f1_name = interns.intern_str("_1");
    let mut enum_desc = mk_desc(
        3,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 9,
                local_hash: 810,
            },
            args: Vec::new(),
            abi: mires_object::jir::types::NominalAbi::Rust,
            boundary: mires_object::jir::types::PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Enum {
                variants: mires_object::index_vec::IndexVec::from(vec![
                    VariantDescriptor {
                        name: v0_name,
                        logical_discr: 0,
                        fields: mires_object::index_vec::IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Name(f0_name),
                            ty: u32_ty,
                            offset: 4,
                        }]),
                    },
                    VariantDescriptor {
                        name: v1_name,
                        logical_discr: 1,
                        fields: mires_object::index_vec::IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Name(f1_name),
                            ty: u32_ty,
                            offset: 4,
                        }]),
                    },
                ]),
                tag_layout: mires_object::jir::types::EnumTagLayout::None,
                result_ok_variant: None,
                tag_key: None,
                meta: mires_object::jir::types::EnumMeta::default(),
            },
        },
        8,
    );
    enum_desc.js.is_indirect = true;
    enum_desc.js.needs_clone = true;
    enum_desc.js.shape =
        mires_object::jir::types::JsShape::Enum(mires_object::jir::types::WireEnumRepr::Tag {
            fieldless: false,
        });
    interns.types.insert(enum_desc);
    interns.types.set_specialized_enum_repr(
        enum_ty,
        mires_object::jir::types::SpecializedEnumRepr::IntTag { fieldless: false },
    );
    let mut re_desc = mk_desc(
        4,
        TypeKind::Reference {
            pointee: enum_ty,
            mutable: true,
        },
        4,
    );
    re_desc.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::Thin);
    interns.types.insert(re_desc);
    interns.types.insert(mk_ptr(5, enum_ty, true));

    let fa = interns.intern_str("a");
    let fb = interns.intern_str("b");
    let pair_name = interns.intern_str("Pair");
    let pair_fields = vec![
        FieldDescriptor {
            key: FieldKey::Name(fa),
            ty: u32_ty,
            offset: 0,
        },
        FieldDescriptor {
            key: FieldKey::Name(fb),
            ty: u32_ty,
            offset: 4,
        },
    ];
    let mut pair_desc = mk_desc(
        6,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 9,
                local_hash: 811,
            },
            args: Vec::new(),
            abi: mires_object::jir::types::NominalAbi::Rust,
            boundary: mires_object::jir::types::PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Struct {
                name: pair_name,
                fields: mires_object::index_vec::IndexVec::from(pair_fields),
                meta: mires_object::jir::types::StructMeta::default(),
            },
        },
        8,
    );
    pair_desc.js.is_indirect = true;
    pair_desc.js.needs_clone = true;
    interns.types.insert(pair_desc);
    interns.types.insert(mk_ptr(8, pair_ty, true));

    let fleft = interns.intern_str("left");
    let ftag = interns.intern_str("tag");
    let fright = interns.intern_str("right");
    let holder_name = interns.intern_str("Holder");
    let holder_fields = vec![
        FieldDescriptor {
            key: FieldKey::Name(fleft),
            ty: pair_ty,
            offset: 0,
        },
        FieldDescriptor {
            key: FieldKey::Name(ftag),
            ty: u32_ty,
            offset: 8,
        },
        FieldDescriptor {
            key: FieldKey::Name(fright),
            ty: pair_ty,
            offset: 12,
        },
    ];
    let mut holder_desc = mk_desc(
        9,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 9,
                local_hash: 812,
            },
            args: Vec::new(),
            abi: mires_object::jir::types::NominalAbi::Rust,
            boundary: mires_object::jir::types::PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Struct {
                name: holder_name,
                fields: mires_object::index_vec::IndexVec::from(holder_fields),
                meta: mires_object::jir::types::StructMeta::default(),
            },
        },
        20,
    );
    holder_desc.js.is_indirect = true;
    holder_desc.js.needs_clone = true;
    interns.types.insert(holder_desc);
    let mut rh_desc = mk_desc(
        10,
        TypeKind::Reference {
            pointee: holder_ty,
            mutable: true,
        },
        4,
    );
    rh_desc.js.shape = mires_object::jir::types::JsShape::Pointer(PointerForm::Thin);
    interns.types.insert(rh_desc);

    let vdef = |ty: TypeId| ValueDef {
        ty,
        carrier: Carrier::Baseline,
        origin: OriginId(0),
    };
    let mk_op = |result: Option<ValueId>, kind: OpKind| Op {
        result,
        origin: OriginId(0),
        kind,
    };

    let lower_fn = |name: &str, func: &Func| -> String {
        let body = Body::Function(FnBody {
            item: func.item,
            locals: IndexVec::new(),
            blocks: IndexVec::new(),
            semantic: BodySemantic::Ordinary,
            signature: func.sig.clone(),
        });
        let summary = ItemSummary::synthetic_available(JsName::from(name), None);
        let js_name = JsName::new(name.to_owned());
        let opts = crate::opts::Opts::default()
            .with_optimizer(crate::opts::OptimizerConfig::on())
            .with_profile(Some(Profile::ReleaseSpeed));
        let items = host::ItemIndex::new();
        let vtables = unsize::VtableIndex::new();
        let heap = HeapPlan::default();
        let _plans_9 = crate::lower::WholeProgramPlans {
            items: &items,
            drop_glue: host::EMPTY_DROP_GLUE,
            vtables: &vtables,
            byte_views: ByteViewPlan::ProxyFreeElideScalar,
            heap: &heap,
            track_panic_unwind: false,
            ..crate::lower::WholeProgramPlans::default()
        };
        let input = LowerInput {
            name: &js_name,
            summary: &summary,
            body: crate::item::BodyRef::Decoded(&body),
            origins: None,
            interns: &interns,
            table: &interns.types,
            opts: &opts,
            call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
            str_repr: crate::lower::StrWireRepr::Bytes,
            origin_object: None,
            plans: &_plans_9,
            ascii: None,
        };
        verify_and_lower(&input, func)
    };

    // 1. Uniform IntTag enum swap: `&mut MyEnum` -> `*mut MyEnum` -> `typed_swap_nonoverlapping`.
    let f_enum = Func {
        item: ItemId {
            definition: DefinitionId {
                crate_id: 9,
                local_hash: 820,
            },
            instantiation: 1,
        },
        sig: Signature {
            arguments: vec![ref_enum, ref_enum],
            result: unit_ty,
            abi: abi_params(2),
        },
        cells: IndexVec::new(),
        values: IndexVec::from(vec![
            vdef(ref_enum),
            vdef(ref_enum),
            vdef(ptr_enum),
            vdef(ptr_enum),
        ]),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![ValueId(0), ValueId(1)],
            plain_ops: vec![
                mk_op(
                    Some(ValueId(2)),
                    OpKind::Cast {
                        kind: CastKind::PointerCoercion,
                        v: ValueId(0),
                        from: ref_enum,
                        to: ptr_enum,
                    },
                ),
                mk_op(
                    Some(ValueId(3)),
                    OpKind::Cast {
                        kind: CastKind::PointerCoercion,
                        v: ValueId(1),
                        from: ref_enum,
                        to: ptr_enum,
                    },
                ),
                mk_op(
                    None,
                    OpKind::Intrinsic {
                        name: swap_name,
                        types: vec![enum_ty],
                        fallback: None,
                        args: vec![ValueId(2), ValueId(3)],
                        track_caller: super::CallerLocation::None,
                    },
                ),
            ],
            term: RTerm::Return(None),
        }]),
    };

    // 2. Field-projected `RawView` swap: `&raw mut h.left` and `&raw mut h.right` -> swap `Pair` fields directly!
    let f_field = Func {
        item: ItemId {
            definition: DefinitionId {
                crate_id: 9,
                local_hash: 821,
            },
            instantiation: 1,
        },
        sig: Signature {
            arguments: vec![ref_holder],
            result: unit_ty,
            abi: abi_params(1),
        },
        cells: IndexVec::new(),
        values: IndexVec::from(vec![vdef(ref_holder), vdef(ptr_pair), vdef(ptr_pair)]),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![ValueId(0)],
            plain_ops: vec![
                mk_op(
                    Some(ValueId(1)),
                    OpKind::RawView {
                        root: mires_jir_ssa::repr::Root::Value(ValueId(0)),
                        path: vec![
                            mires_jir_ssa::repr::Proj::Deref,
                            mires_jir_ssa::repr::Proj::Field {
                                field: 0,
                                ty: pair_ty,
                            },
                        ],
                        mutable: true,
                    },
                ),
                mk_op(
                    Some(ValueId(2)),
                    OpKind::RawView {
                        root: mires_jir_ssa::repr::Root::Value(ValueId(0)),
                        path: vec![
                            mires_jir_ssa::repr::Proj::Deref,
                            mires_jir_ssa::repr::Proj::Field {
                                field: 2,
                                ty: pair_ty,
                            },
                        ],
                        mutable: true,
                    },
                ),
                mk_op(
                    None,
                    OpKind::Intrinsic {
                        name: swap_name,
                        types: vec![pair_ty],
                        fallback: None,
                        args: vec![ValueId(1), ValueId(2)],
                        track_caller: super::CallerLocation::None,
                    },
                ),
            ],
            term: RTerm::Return(None),
        }]),
    };

    let js_enum = lower_fn("swap_enum", &f_enum);
    let js_field = lower_fn("swap_field", &f_field);
    assert!(
        !js_enum.contains("__rt.box")
            && !js_enum.contains("__rt._put")
            && !js_enum.contains("__rt.overwrite")
            && js_enum.contains(".TAG"),
        "IntTag enum swap must swap TAG + payload keys directly:\n{js_enum}"
    );
    assert!(
        !js_field.contains("__rt.box")
            && !js_field.contains("__rt._put")
            && !js_field.contains("__rt.overwrite"),
        "field-projected RawView swap must lower to direct field swaps without box/put/overwrite:\n{js_field}"
    );

    let script = format!(
        "{shim}\n{js_enum}\n{js_field}\n\
         const e1 = {{ TAG: 0, _0: 42, _1: undefined }}, e2 = {{ TAG: 1, _0: undefined, _1: 99 }};\n\
         swap_enum(e1, e2);\n\
         if (e1.TAG !== 1 || e1._1 !== 99 || e2.TAG !== 0 || e2._0 !== 42) throw new Error('swap_enum');\n\
         const h = {{ left: {{ a: 1, b: 2 }}, tag: 7, right: {{ a: 3, b: 4 }} }};\n\
         const origL = h.left, origR = h.right;\n\
         swap_field(h);\n\
         if (h.left !== origL || h.right !== origR || h.left.a !== 3 || h.left.b !== 4 || h.right.a !== 1 || h.right.b !== 2) throw new Error('swap_field');\n\
         console.log('OK');\n",
        shim = crate::runtime_shim::SHIM,
    );
    let out = test_node::run(test_node::Node::Stdin(&script)).expect("node failed");
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "OK");
}

fn lower_integer_min_max_pair(
    interns: &Interns,
    items: &host::ItemIndex,
    vtables: &unsize::VtableIndex,
    link_table: &std::collections::BTreeMap<JsName, crate::item::LinkItem>,
    (label, ty): (&str, TypeId),
    (op_label, op_sym): (&str, mires_object::jir::interns::StrId),
) -> (String, Option<String>) {
    use mires_object::index_vec::IndexVec;
    use mires_object::jir::semantic::{
        BasicBlock, BlockId, Call, CallSemantic, Callee, Local, LocalId, LocalRole, Operand,
        OperandKind, Place, Terminator, Unwind,
    };

    let item_id = ItemId {
        definition: DefinitionId {
            crate_id: 42,
            local_hash: (ty.0 as u64) * 10 + u64::from(op_label == "max"),
        },
        instantiation: 1,
    };
    let sig = Signature {
        arguments: vec![ty, ty],
        result: ty,
        abi: abi_params(2),
    };
    let vdef = || ValueDef {
        ty,
        carrier: Carrier::Baseline,
        origin: OriginId(0),
    };
    let func = Func {
        item: item_id,
        sig: sig.clone(),
        cells: IndexVec::new(),
        values: IndexVec::from(vec![vdef(), vdef(), vdef()]),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![ValueId(0), ValueId(1)],
            plain_ops: vec![Op {
                result: Some(ValueId(2)),
                origin: OriginId(0),
                kind: OpKind::Intrinsic {
                    name: op_sym,
                    types: vec![ty],
                    fallback: None,
                    args: vec![ValueId(0), ValueId(1)],
                    track_caller: super::CallerLocation::None,
                },
            }],
            term: RTerm::Return(Some(ValueId(2))),
        }]),
    };

    let body = Body::Function(FnBody {
        item: item_id,
        locals: IndexVec::new(),
        blocks: IndexVec::new(),
        semantic: BodySemantic::Ordinary,
        signature: sig.clone(),
    });
    let js_name = JsName::new(format!("ssa_{op_label}_{label}"));
    let summary = ItemSummary::synthetic_available(js_name.clone(), None);
    let opts = Opts::default()
        .with_optimizer(crate::opts::OptimizerConfig::on())
        .with_profile(Some(Profile::ReleaseSpeed));
    let _plans_10 = crate::lower::WholeProgramPlans {
        items,
        drop_glue: host::EMPTY_DROP_GLUE,
        vtables,
        byte_views: ByteViewPlan::ProxyFreeElideScalar,
        track_panic_unwind: false,
        ..crate::lower::WholeProgramPlans::default()
    };
    let input = LowerInput {
        name: &js_name,
        summary: &summary,
        body: crate::item::BodyRef::Decoded(&body),
        origins: None,
        interns,
        table: &interns.types,
        opts: &opts,
        call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
        str_repr: crate::lower::StrWireRepr::Bytes,
        origin_object: None,
        plans: &_plans_10,
        ascii: None,
    };
    let ssa_js = verify_and_lower(&input, &func);
    assert!(
        !ssa_js.contains("not supported"),
        "ssa_{op_label}_{label} must lower natively without zombie:\n{ssa_js}"
    );

    let place_of = |idx: u32| Place {
        local: LocalId(idx),
        projection: Vec::new(),
        ty,
    };
    let fn_body = FnBody {
        item: item_id,
        semantic: BodySemantic::Ordinary,
        signature: sig,
        locals: IndexVec::from(vec![
            Local {
                role: LocalRole::Return,
                ty,
            },
            Local {
                role: LocalRole::Argument,
                ty,
            },
            Local {
                role: LocalRole::Argument,
                ty,
            },
        ]),
        blocks: IndexVec::from(vec![
            BasicBlock {
                cleanup: false,
                statements: Vec::new(),
                terminator: Terminator::Call(Call {
                    callee: Callee::Intrinsic {
                        name: op_sym,
                        types: vec![ty],
                        fallback: None,
                    },
                    semantic: CallSemantic::Ordinary,
                    arguments: vec![
                        Operand {
                            ty,
                            kind: OperandKind::Copy(place_of(1)),
                        },
                        Operand {
                            ty,
                            kind: OperandKind::Copy(place_of(2)),
                        },
                    ],
                    destination: place_of(0),
                    target: Some(BlockId(1)),
                    unwind: Unwind::Unreachable,
                    track_caller: super::CallerLocation::None,
                }),
            },
            BasicBlock {
                cleanup: false,
                statements: Vec::new(),
                terminator: Terminator::Return,
            },
        ]),
    };
    let fd_name = JsName::new(format!("fd_{op_label}_{label}"));
    let fd_opts = Opts::default().with_fast_dev(true);
    let fd_input = crate::lower::fast_dev::FastDevInput {
        name: &fd_name,
        body: &fn_body,
        interns,
        origins: None,
        table: &interns.types,
        items,
        drop_glue: host::EMPTY_DROP_GLUE,
        opts: &fd_opts,
        str_repr: crate::lower::StrWireRepr::Bytes,
        track_panic_unwind: false,
        link_table,
    };
    let expect_fast_dev = !matches!(interns.types.int_info(ty), Some((_, 128)));
    let fd_js = match crate::lower::fast_dev::try_lower_fn(&fd_input) {
        crate::lower::fast_dev::FastDevOutcome::Emitted(fd_item) => {
            assert!(
                expect_fast_dev,
                "fast_dev unexpectedly emitted W128 integer_{op_label}<{label}>"
            );
            assert!(
                fd_item.zombies.is_empty(),
                "fast_dev {fd_name:?} emitted zombies"
            );
            Some(fd_item.js)
        }
        crate::lower::fast_dev::FastDevOutcome::Fallback => {
            assert!(
                !expect_fast_dev,
                "fast_dev should lower integer_{op_label}<{label}> directly"
            );
            None
        }
    };
    (ssa_js, fd_js)
}

#[test]
fn integer_min_max_lowers_and_executes_for_signed_and_unsigned_widths() {
    use mires_object::jir::types::IntWidth;
    use std::collections::BTreeMap;

    let mut interns = Interns::new();
    let min_name = interns.intern_str("integer_min");
    let max_name = interns.intern_str("integer_max");

    let specs: &[(&str, u128, bool, IntWidth, u64)] = &[
        ("i8", 1, true, IntWidth::W8, 1),
        ("u8", 2, false, IntWidth::W8, 1),
        ("i32", 3, true, IntWidth::W32, 4),
        ("u32", 4, false, IntWidth::W32, 4),
        ("i64", 5, true, IntWidth::W64, 8),
        ("u64", 6, false, IntWidth::W64, 8),
        ("i128", 7, true, IntWidth::W128, 16),
        ("u128", 8, false, IntWidth::W128, 16),
    ];
    for &(_, id, signed, width, size) in specs {
        interns
            .types
            .insert(mk_desc(id, TypeKind::Integer { signed, width }, size));
    }

    let items = host::ItemIndex::new();
    let vtables = unsize::VtableIndex::new();
    let link_table = BTreeMap::new();
    let mut emitted = Vec::new();
    for &(label, id, _, _, _) in specs {
        for (op_label, op_sym) in [("min", min_name), ("max", max_name)] {
            let (ssa_js, fd_js) = lower_integer_min_max_pair(
                &interns,
                &items,
                &vtables,
                &link_table,
                (label, TypeId(id)),
                (op_label, op_sym),
            );
            emitted.push(ssa_js);
            if let Some(fd) = fd_js {
                emitted.push(fd);
            }
        }
    }

    let script = format!(
        "{shim}\n{code}\n\
         const eq = (a, b, msg) => {{ if (a !== b) throw new Error(msg + ': ' + a + ' !== ' + b); }};\n\
         for (const p of ['ssa', 'fd']) {{\n\
           const f = (k) => eval(p + '_' + k);\n\
           eq(f('min_i8')(-128, 127), -128, p + ' min_i8');\n\
           eq(f('max_i8')(-128, 127), 127, p + ' max_i8');\n\
           eq(f('min_u8')(255, 0), 0, p + ' min_u8');\n\
           eq(f('max_u8')(255, 0), 255, p + ' max_u8');\n\
           eq(f('min_i32')(-2147483648, 2147483647), -2147483648, p + ' min_i32');\n\
           eq(f('max_i32')(-2147483648, 2147483647), 2147483647, p + ' max_i32');\n\
           eq(f('min_u32')(0x80000000, 1), 1, p + ' min_u32 high bit');\n\
           eq(f('max_u32')(0x80000000, 1), 0x80000000, p + ' max_u32 high bit');\n\
           eq(f('min_u32')(0xffffffff, 0x7fffffff), 0x7fffffff, p + ' min_u32 max');\n\
           eq(f('max_u32')(0xffffffff, 0x7fffffff), 0xffffffff, p + ' max_u32 max');\n\
           eq(f('min_i64')(-9223372036854775808n, 9223372036854775807n), -9223372036854775808n, p + ' min_i64');\n\
           eq(f('max_i64')(-9223372036854775808n, 9223372036854775807n), 9223372036854775807n, p + ' max_i64');\n\
           eq(f('min_i64')(-1n, 0n), -1n, p + ' min_i64 -1/0');\n\
           eq(f('max_i64')(-1n, 0n), 0n, p + ' max_i64 -1/0');\n\
           eq(f('min_i64')(0x1000000080000000n, 0x1000000000000001n), 0x1000000000000001n, p + ' min_i64 lo high-bit');\n\
           eq(f('max_i64')(0x1000000080000000n, 0x1000000000000001n), 0x1000000080000000n, p + ' max_i64 lo high-bit');\n\
           eq(f('min_u64')(0xffffffffffffffffn, 0n), 0n, p + ' min_u64');\n\
           eq(f('max_u64')(0xffffffffffffffffn, 0n), 0xffffffffffffffffn, p + ' max_u64');\n\
           eq(f('min_u64')(0x8000000000000000n, 0x7fffffffffffffffn), 0x7fffffffffffffffn, p + ' min_u64 sign bit');\n\
           eq(f('max_u64')(0x8000000000000000n, 0x7fffffffffffffffn), 0x8000000000000000n, p + ' max_u64 sign bit');\n\
         }}\n\
         eq(ssa_min_i128(-(1n << 127n), (1n << 127n) - 1n), -(1n << 127n), 'ssa min_i128');\n\
         eq(ssa_max_i128(-(1n << 127n), (1n << 127n) - 1n), (1n << 127n) - 1n, 'ssa max_i128');\n\
         eq(ssa_min_u128((1n << 128n) - 1n, 1n), 1n, 'ssa min_u128');\n\
         eq(ssa_max_u128((1n << 128n) - 1n, 1n), (1n << 128n) - 1n, 'ssa max_u128');\n\
         console.log('OK');\n",
        shim = crate::runtime_shim::SHIM,
        code = emitted.join("\n"),
    );
    let out = test_node::run(test_node::Node::Stdin(&script)).expect("node failed");
    assert!(
        out.status.success(),
        "stderr: {}\nscript:\n{script}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "OK");
}

#[test]
fn abort_immediate_lowers_to_js_abort_in_ssa_and_fast_dev() {
    use mires_object::index_vec::IndexVec;
    use mires_object::jir::semantic::{
        BasicBlock, Call, CallSemantic, Callee, Local, LocalId, LocalRole, Place, Terminator,
        Unwind,
    };
    use std::collections::BTreeMap;

    let mut interns = Interns::new();
    let abort_name = interns.intern_str("abort_immediate");
    let never = TypeId(1);
    interns.types.insert(mk_desc(1, TypeKind::Never, 0));

    let item_id = ItemId {
        definition: DefinitionId {
            crate_id: 43,
            local_hash: 1,
        },
        instantiation: 1,
    };
    let sig = Signature {
        arguments: Vec::new(),
        result: never,
        abi: abi_params(0),
    };
    let func = Func {
        item: item_id,
        sig: sig.clone(),
        cells: IndexVec::new(),
        values: IndexVec::new(),
        blocks: IndexVec::from(vec![RBlock {
            params: Vec::new(),
            plain_ops: vec![Op {
                result: None,
                origin: OriginId(0),
                kind: OpKind::Intrinsic {
                    name: abort_name,
                    types: Vec::new(),
                    fallback: None,
                    args: Vec::new(),
                    track_caller: super::CallerLocation::None,
                },
            }],
            term: RTerm::Unreachable,
        }]),
    };

    let body = Body::Function(FnBody {
        item: item_id,
        locals: IndexVec::new(),
        blocks: IndexVec::new(),
        semantic: BodySemantic::Ordinary,
        signature: sig.clone(),
    });
    let js_name = JsName::new("crash_ssa".to_owned());
    let summary = ItemSummary::synthetic_available(js_name.clone(), None);
    let opts = Opts::default();
    let items = host::ItemIndex::new();
    let vtables = unsize::VtableIndex::new();
    let _plans_11 = crate::lower::WholeProgramPlans {
        items: &items,
        drop_glue: host::EMPTY_DROP_GLUE,
        vtables: &vtables,
        byte_views: ByteViewPlan::ProxyFreeElideScalar,
        track_panic_unwind: false,
        ..crate::lower::WholeProgramPlans::default()
    };
    let input = LowerInput {
        name: &js_name,
        summary: &summary,
        body: crate::item::BodyRef::Decoded(&body),
        origins: None,
        interns: &interns,
        table: &interns.types,
        opts: &opts,
        call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
        str_repr: crate::lower::StrWireRepr::Bytes,
        origin_object: None,
        plans: &_plans_11,
        ascii: None,
    };
    let js = verify_and_lower(&input, &func);
    assert!(
        js.contains("__rt.js_abort(") && !js.contains("not supported"),
        "abort_immediate must lower to __rt.js_abort in SSA:\n{js}"
    );

    let fn_body = FnBody {
        item: item_id,
        semantic: BodySemantic::Ordinary,
        signature: sig,
        locals: IndexVec::from(vec![Local {
            role: LocalRole::Return,
            ty: never,
        }]),
        blocks: IndexVec::from(vec![BasicBlock {
            cleanup: false,
            statements: Vec::new(),
            terminator: Terminator::Call(Call {
                callee: Callee::Intrinsic {
                    name: abort_name,
                    types: Vec::new(),
                    fallback: None,
                },
                semantic: CallSemantic::Ordinary,
                arguments: Vec::new(),
                destination: Place {
                    local: LocalId(0),
                    projection: Vec::new(),
                    ty: never,
                },
                target: None,
                unwind: Unwind::Unreachable,
                track_caller: super::CallerLocation::None,
            }),
        }]),
    };
    let fd_name = JsName::new("crash_fd".to_owned());
    let fd_opts = Opts::default().with_fast_dev(true);
    let link_table = BTreeMap::new();
    let fd_input = crate::lower::fast_dev::FastDevInput {
        name: &fd_name,
        body: &fn_body,
        interns: &interns,
        origins: None,
        table: &interns.types,
        items: &items,
        drop_glue: host::EMPTY_DROP_GLUE,
        opts: &fd_opts,
        str_repr: crate::lower::StrWireRepr::Bytes,
        track_panic_unwind: false,
        link_table: &link_table,
    };
    match crate::lower::fast_dev::try_lower_fn(&fd_input) {
        crate::lower::fast_dev::FastDevOutcome::Emitted(item) => {
            assert!(
                item.js.contains("__rt.js_abort(") && item.zombies.is_empty(),
                "abort_immediate must lower to __rt.js_abort in fast_dev:\n{}",
                item.js
            );
        }
        crate::lower::fast_dev::FastDevOutcome::Fallback => {
            panic!("fast_dev should lower abort_immediate directly");
        }
    }
}
