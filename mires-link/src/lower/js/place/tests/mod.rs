mod addr_free;
mod atomic_views;
mod direct_view;
mod pod_init;
mod wrapped_drop;

use std::collections::BTreeMap;

use mires_jir_ssa::repr::{
    Carrier, Func, Op, OpKind, Proj, RBlock, RBlockId, RTerm, Root, ValueDef, ValueId,
};
use mires_jsast::jsast;
use mires_object::index_vec::IndexVec;
use mires_object::item::JsName;
use mires_object::jir::interns::Interns;
use mires_object::jir::origin::OriginId;
use mires_object::jir::semantic::{AbiSignature, CastKind, DefinitionId, ItemId, Signature};
use mires_object::jir::summary::ItemSummary;
use mires_object::jir::types::{
    FieldDescriptor, FieldKey, IntFacts, IntWidth, JsFacts, LayoutFacts, PointerForm,
    TypeDescriptor, TypeId, TypeKind,
};

use super::JsPlace;
use crate::analysis::byte_views::ByteViewPlan;
use crate::lower::js::JsCx;
use crate::plan::pod_flat::{PodFlatElem, PodFlatFieldKind, PodFlatLayout, PodFlatPlan};

const T_U8: TypeId = TypeId(101);
const T_ARR64: TypeId = TypeId(102);
const T_PF64: TypeId = TypeId(103);
const T_RAW_PF64: TypeId = TypeId(104);

pub(super) fn vdef(ty: TypeId) -> ValueDef {
    ValueDef {
        ty,
        carrier: Carrier::Baseline,
        origin: OriginId(0),
    }
}

pub(super) fn mk_op(res: Option<u32>, kind: OpKind) -> Op {
    Op {
        result: res.map(ValueId),
        origin: OriginId(0),
        kind,
    }
}

pub(super) fn plain_js(peeled: TypeId, is_indirect: bool) -> JsFacts {
    JsFacts {
        is_indirect,
        needs_clone: is_indirect,
        crosses_transparent_union: false,
        transparent: None,
        peeled,
        byte_element: false,
        shape: mires_object::jir::types::JsShape::Plain,
        is_freeze: false,
    }
}

pub(super) fn lower_release_func(
    name: &str,
    func: &Func,
    interns: &Interns,
    opts: &crate::opts::Opts,
    heap: &crate::analysis::heap::HeapPlan,
) -> String {
    use crate::lower::js::{host, unsize};
    use crate::lower::LowerInput;
    use mires_object::jir::semantic::{Body, BodySemantic, FnBody};

    let body = Body::Function(FnBody {
        item: func.item,
        locals: IndexVec::new(),
        blocks: IndexVec::new(),
        semantic: BodySemantic::Ordinary,
        signature: func.sig.clone(),
    });
    let summary = ItemSummary::synthetic_available(JsName::from(name), None);
    let js_name = JsName::new(name.to_owned());
    let items = host::ItemIndex::new();
    let vtables = unsize::VtableIndex::new();
    let _plans_1 = crate::lower::WholeProgramPlans {
        items: &items,
        drop_glue: host::EMPTY_DROP_GLUE,
        vtables: &vtables,
        byte_views: ByteViewPlan::RawByteDerefs,
        heap,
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
        opts,
        call_retargets: crate::lower::EMPTY_CALL_RETARGETS,
        str_repr: crate::lower::StrWireRepr::Bytes,
        origin_object: None,
        plans: &_plans_1,
        ascii: None,
    };
    let verified = func
        .clone()
        .into_verified::<crate::jir::repr::AnyStage>(input.table)
        .expect("valid test func");
    jsast::stmt_to_string(
        &crate::lower::lower_func_probe(&input, &verified)
            .expect("lower")
            .decl,
    )
}

fn pod_flat_window_fixture() -> (Interns, PodFlatPlan, Func) {
    let mut interns = Interns::new();
    let sym_pf = interns.intern_str("Block64");
    let sym_bytes = interns.intern_str("bytes");

    let mk_basic = |id: TypeId, kind: TypeKind, size: u64, is_indirect: bool| {
        let int = match &kind {
            TypeKind::Integer { signed, width } => Some(IntFacts {
                signed: *signed,
                width: *width,
            }),
            _ => None,
        };
        let pointer_form = matches!(kind, TypeKind::RawPointer { .. }).then_some(PointerForm::Slot);
        TypeDescriptor {
            id,
            name: None,
            kind,
            layout: LayoutFacts::sized(size, std::num::NonZeroU64::new(size.clamp(1, 4)).unwrap()),
            js: JsFacts {
                is_indirect,
                needs_clone: is_indirect,
                crosses_transparent_union: false,
                transparent: None,
                peeled: id,
                byte_element: matches!(
                    int,
                    Some(IntFacts {
                        width: IntWidth::W8,
                        ..
                    })
                ),
                shape: if let Some(__v) = int {
                    mires_object::jir::types::JsShape::Int(__v)
                } else if let Some(__v) = pointer_form {
                    mires_object::jir::types::JsShape::Pointer(__v)
                } else {
                    mires_object::jir::types::JsShape::Plain
                },
                is_freeze: false,
            },
        }
    };

    interns.intern_type(mk_basic(
        T_U8,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W8,
        },
        1,
        false,
    ));
    interns.intern_type(mk_basic(
        T_ARR64,
        TypeKind::Array {
            element: T_U8,
            length: 64,
        },
        64,
        true,
    ));
    let pf_fields = vec![FieldDescriptor {
        key: FieldKey::Name(sym_bytes),
        ty: T_ARR64,
        offset: 0,
    }];
    let pf_desc = mk_basic(
        T_PF64,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 9,
                local_hash: 103,
            },
            args: Vec::new(),
            abi: mires_object::jir::types::NominalAbi::Rust,
            boundary: mires_object::jir::types::PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Struct {
                name: sym_pf,
                fields: mires_object::index_vec::IndexVec::from(pf_fields),
                meta: mires_object::jir::types::StructMeta::default(),
            },
        },
        64,
        true,
    );
    interns.intern_type(pf_desc);
    interns.intern_type(mk_basic(
        T_RAW_PF64,
        TypeKind::RawPointer {
            pointee: T_PF64,
            mutable: true,
        },
        4,
        false,
    ));

    let mut layouts = BTreeMap::new();
    layouts.insert(
        T_PF64,
        PodFlatLayout {
            elem: PodFlatElem::U8,
            len: 64,
            depth: 2,
            fields: vec![PodFlatFieldKind::SubBytes {
                offset: 0,
                len: 64,
                ty: T_ARR64,
            }],
            nested_pod_flat: Vec::new(),
        },
    );
    let pod_flat = PodFlatPlan::from_layouts(layouts);

    let func = Func {
        item: ItemId {
            definition: DefinitionId {
                crate_id: 9,
                local_hash: 777,
            },
            instantiation: 0,
        },
        sig: Signature {
            arguments: vec![T_RAW_PF64, T_PF64],
            result: T_PF64,
            abi: AbiSignature::default(),
        },
        cells: IndexVec::new(),
        values: IndexVec::from(vec![vdef(T_RAW_PF64), vdef(T_PF64), vdef(T_PF64)]),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![ValueId(0), ValueId(1)],
            plain_ops: vec![
                Op::value(ValueId(2), OriginId(0), OpKind::Deref(ValueId(0))),
                Op::effect(
                    OriginId(0),
                    OpKind::StoreThrough {
                        ptr: ValueId(0),
                        v: ValueId(1),
                    },
                ),
            ],
            term: RTerm::Return(Some(ValueId(2))),
        }]),
    };
    (interns, pod_flat, func)
}

#[test]
fn pod_flat_window_deref_and_store_through_inline_guarded_slice_and_set() {
    let (interns, pod_flat, func) = pod_flat_window_fixture();

    let opts_on = crate::opts::Opts::default().with_optimizer(crate::opts::OptimizerConfig::on());
    let opts_off = crate::opts::Opts::default();
    let summary = ItemSummary::synthetic_available(JsName::from("pod_flat_place_rw"), None);

    let lower_ops =
        |opts: &crate::opts::Opts, byte_views: ByteViewPlan| -> (String, String, String) {
            let plan = crate::lower::fuse::plan_raw(&func, None, &interns.types, &interns, opts);
            let _plans_1 = crate::lower::WholeProgramPlans {
                byte_views,
                pod_flat: Some(&pod_flat),
                ..crate::lower::WholeProgramPlans::default()
            };
            let mut cx = JsCx::for_test(
                &func,
                &plan,
                &interns.types,
                &interns,
                opts,
                &summary,
                crate::lower::js::TestLowerConfig {
                    plans: &_plans_1,
                    ..crate::lower::js::TestLowerConfig::default()
                },
            );
            let deref_js: String = cx
                .op_stmts(&func.blocks[RBlockId(0)].plain_ops[0])
                .expect("deref")
                .iter()
                .map(jsast::stmt_to_string)
                .collect::<Vec<_>>()
                .join("\n");
            let store_js: String = cx
                .op_stmts(&func.blocks[RBlockId(0)].plain_ops[1])
                .expect("store")
                .iter()
                .map(jsast::stmt_to_string)
                .collect::<Vec<_>>()
                .join("\n");
            let p_name = plan.names[&ValueId(0)].clone();
            (p_name, deref_js, store_js)
        };

    // 1. Optimized + proxy-free: guarded `.slice()` read + `.set()` write fast paths.
    let (p, deref_fast, store_fast) = lower_ops(&opts_on, ByteViewPlan::DirectInline);
    assert!(
        deref_fast.contains(&format!(
            "ArrayBuffer.isView({p}.$b) && {p}.$b.constructor === Uint8Array"
        )) && deref_fast.contains(&format!("{p}.$b.slice({p}.$o, {p}.$o + 64)"))
            && deref_fast.contains(&format!("new Uint8Array(__rt.read_array({p}, 64))")),
        "PodFlat JsPlace::Array Deref must emit guarded TA slice fast path:\n{deref_fast}"
    );
    assert!(
        store_fast.contains(&format!(
            "ArrayBuffer.isView({p}.$b) && {p}.$b.constructor === Uint8Array"
        )) && store_fast.contains(&format!("{p}.$b.set("))
            && store_fast.contains("__rt.write_array("),
        "PodFlat JsPlace::Array StoreThrough must emit guarded TA set fast path:\n{store_fast}"
    );

    // 2. Non-trivial pointer expression is materialized once on `read_place`.
    let plan_on = crate::lower::fuse::plan_raw(&func, None, &interns.types, &interns, &opts_on);
    let _plans_2 = crate::lower::WholeProgramPlans {
        byte_views: ByteViewPlan::DirectInline,
        pod_flat: Some(&pod_flat),
        ..crate::lower::WholeProgramPlans::default()
    };
    let mut cx = JsCx::for_test(
        &func,
        &plan_on,
        &interns.types,
        &interns,
        &opts_on,
        &summary,
        crate::lower::js::TestLowerConfig {
            plans: &_plans_2,
            ..crate::lower::js::TestLowerConfig::default()
        },
    );
    let call_ptr = jsast::call(jsast::id("get_ptr"), vec![]);
    let expr = cx.read_place(&JsPlace::Array {
        pointer: call_ptr,
        element: T_U8,
        length: 64,
        pod_flat: Some(PodFlatElem::U8),
    });
    let expr_js = jsast::expr_to_string(&expr);
    assert_eq!(
        expr_js.matches("get_ptr()").count(),
        1,
        "non-trivial pointer must be evaluated exactly once:\n{expr_js}"
    );
    assert!(expr_js.contains(".$b.slice("), "{expr_js}");

    // 3. Fail-closed under `RawByteDerefs` and unoptimized builds.
    for (opts, bv) in [
        (&opts_on, ByteViewPlan::RawByteDerefs),
        (&opts_off, ByteViewPlan::DirectInline),
    ] {
        let (_, deref_slow, store_slow) = lower_ops(opts, bv);
        assert!(
            !deref_slow.contains(".$b.slice(") && deref_slow.contains("__rt.read_array("),
            "must fall back to bare read_array:\n{deref_slow}"
        );
        assert!(
            !store_slow.contains(".$b.set(") && store_slow.contains("__rt.write_array("),
            "must fall back to bare write_array:\n{store_slow}"
        );
    }
}

fn addr_observing_test_interns() -> Interns {
    let mut interns = Interns::new();
    let sym_s = interns.intern_str("Big");
    let sym_a = interns.intern_str("a");
    let sym_b = interns.intern_str("b");
    let sym_c = interns.intern_str("c");
    let sym_d = interns.intern_str("d");

    const T_U32: TypeId = TypeId(201);
    const T_U64: TypeId = TypeId(202);
    const T_USIZE: TypeId = TypeId(203);
    const T_BIG: TypeId = TypeId(204);
    const T_REF_BIG: TypeId = TypeId(205);
    const T_REF_U32: TypeId = TypeId(206);
    const T_ARR_BIG: TypeId = TypeId(207);
    const T_REF_ARR: TypeId = TypeId(208);

    let mk = |id: TypeId, kind: TypeKind, size: u64, is_indirect: bool, pf: Option<PointerForm>| {
        let int = match &kind {
            TypeKind::Integer { signed, width } => Some(IntFacts {
                signed: *signed,
                width: *width,
            }),
            _ => None,
        };
        TypeDescriptor {
            id,
            name: None,
            kind,
            layout: LayoutFacts::sized(size, std::num::NonZeroU64::new(size.clamp(1, 8)).unwrap()),
            js: JsFacts {
                is_indirect,
                needs_clone: is_indirect,
                crosses_transparent_union: false,
                transparent: None,
                peeled: id,
                byte_element: false,
                shape: if let Some(__v) = int {
                    mires_object::jir::types::JsShape::Int(__v)
                } else if let Some(__v) = pf {
                    mires_object::jir::types::JsShape::Pointer(__v)
                } else {
                    mires_object::jir::types::JsShape::Plain
                },
                is_freeze: false,
            },
        }
    };

    interns.intern_type(mk(
        T_U32,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        4,
        false,
        None,
    ));
    interns.intern_type(mk(
        T_U64,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W64,
        },
        8,
        false,
        None,
    ));
    interns.intern_type(mk(
        T_USIZE,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        4,
        false,
        None,
    ));
    let fields = vec![
        FieldDescriptor {
            key: FieldKey::Name(sym_a),
            ty: T_U32,
            offset: 0,
        },
        FieldDescriptor {
            key: FieldKey::Name(sym_b),
            ty: T_U32,
            offset: 4,
        },
        FieldDescriptor {
            key: FieldKey::Name(sym_c),
            ty: T_U64,
            offset: 8,
        },
        FieldDescriptor {
            key: FieldKey::Name(sym_d),
            ty: T_U32,
            offset: 16,
        },
    ];
    let big_desc = mk(
        T_BIG,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 9,
                local_hash: 204,
            },
            args: Vec::new(),
            abi: mires_object::jir::types::NominalAbi::Rust,
            boundary: mires_object::jir::types::PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Struct {
                name: sym_s,
                fields: mires_object::index_vec::IndexVec::from(fields),
                meta: mires_object::jir::types::StructMeta::default(),
            },
        },
        24,
        true,
        None,
    );
    interns.intern_type(big_desc);
    interns.intern_type(mk(
        T_REF_BIG,
        TypeKind::Reference {
            pointee: T_BIG,
            mutable: false,
        },
        4,
        false,
        Some(PointerForm::Thin),
    ));
    interns.intern_type(mk(
        T_REF_U32,
        TypeKind::Reference {
            pointee: T_U32,
            mutable: false,
        },
        4,
        false,
        Some(PointerForm::Slot),
    ));
    interns.intern_type(mk(
        T_ARR_BIG,
        TypeKind::Array {
            element: T_BIG,
            length: 3,
        },
        72,
        true,
        None,
    ));
    interns.intern_type(mk(
        T_REF_ARR,
        TypeKind::Reference {
            pointee: T_ARR_BIG,
            mutable: false,
        },
        4,
        false,
        Some(PointerForm::Thin),
    ));
    interns
}

#[test]
fn addr_observing_field_and_array_views_attach_offsets_and_track_while_local_deref_stays_plain() {
    const T_U32: TypeId = TypeId(201);
    const T_USIZE: TypeId = TypeId(203);
    const T_REF_BIG: TypeId = TypeId(205);
    const T_REF_U32: TypeId = TypeId(206);
    const T_REF_ARR: TypeId = TypeId(208);

    let interns = addr_observing_test_interns();

    let path_d = vec![
        Proj::Deref,
        Proj::Field {
            field: 3,
            ty: T_U32,
        },
    ];
    let path_b = vec![
        Proj::Deref,
        Proj::Field {
            field: 1,
            ty: T_U32,
        },
    ];
    let path_elem1 = vec![
        Proj::Deref,
        Proj::ConstantIndex {
            offset: 1,
            min_length: 3,
            from_end: false,
        },
    ];

    // v1 = &(*s).d -> PtrToInt (addr observed: must attach `$bo: 16, $ps: 24`)
    // v3 = &(*s).b -> Deref only (local deref: must stay plain without `$bo`)
    // v5 = &(*arr)[1] -> PtrToInt (addr observed: must emit `__rt._track_elem(..., 1, 24)`)
    let func = Func {
        item: ItemId {
            definition: DefinitionId {
                crate_id: 9,
                local_hash: 778,
            },
            instantiation: 0,
        },
        sig: Signature {
            arguments: vec![T_REF_BIG, T_REF_ARR],
            result: T_USIZE,
            abi: AbiSignature::default(),
        },
        cells: IndexVec::new(),
        values: IndexVec::from(vec![
            vdef(T_REF_BIG),
            vdef(T_REF_ARR),
            vdef(T_REF_U32),
            vdef(T_USIZE),
            vdef(T_REF_U32),
            vdef(T_U32),
            vdef(T_REF_BIG),
            vdef(T_USIZE),
        ]),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![ValueId(0), ValueId(1)],
            plain_ops: vec![
                Op::value(
                    ValueId(2),
                    OriginId(0),
                    OpKind::BorrowView {
                        root: Root::Value(ValueId(0)),
                        path: path_d.clone(),
                        mutable: false,
                    },
                ),
                Op::value(
                    ValueId(3),
                    OriginId(0),
                    OpKind::Cast {
                        kind: CastKind::PointerExposeProvenance,
                        v: ValueId(2),
                        from: T_REF_U32,
                        to: T_USIZE,
                    },
                ),
                Op::value(
                    ValueId(4),
                    OriginId(0),
                    OpKind::BorrowView {
                        root: Root::Value(ValueId(0)),
                        path: path_b.clone(),
                        mutable: false,
                    },
                ),
                Op::value(ValueId(5), OriginId(0), OpKind::Deref(ValueId(4))),
                Op::value(
                    ValueId(6),
                    OriginId(0),
                    OpKind::BorrowView {
                        root: Root::Value(ValueId(1)),
                        path: path_elem1.clone(),
                        mutable: false,
                    },
                ),
                Op::value(
                    ValueId(7),
                    OriginId(0),
                    OpKind::Cast {
                        kind: CastKind::PointerExposeProvenance,
                        v: ValueId(6),
                        from: T_REF_BIG,
                        to: T_USIZE,
                    },
                ),
            ],
            term: RTerm::Return(Some(ValueId(3))),
        }]),
    };

    let opts = crate::opts::Opts::default();
    let summary = ItemSummary::synthetic_available(JsName::from("addr_meta_test"), None);
    let plan = crate::lower::fuse::plan_raw(&func, None, &interns.types, &interns, &opts);
    let mut cx = JsCx::for_test(
        &func,
        &plan,
        &interns.types,
        &interns,
        &opts,
        &summary,
        crate::lower::js::TestLowerConfig::default(),
    );

    let d_js = jsast::expr_to_string(
        &cx.borrow_view(&Root::Value(ValueId(0)), &path_d, false)
            .expect("borrow d"),
    );
    assert!(
        d_js.contains("$bo: 16") && d_js.contains("$ps: 24"),
        "addr-observing field borrow must carry $bo and $ps: {d_js}"
    );

    let b_js = jsast::expr_to_string(
        &cx.borrow_view(&Root::Value(ValueId(0)), &path_b, false)
            .expect("borrow b"),
    );
    assert!(
        !b_js.contains("$bo") && !b_js.contains("$ps"),
        "local-deref-only field borrow must stay plain: {b_js}"
    );

    let elem_js = jsast::expr_to_string(
        &cx.borrow_view(&Root::Value(ValueId(1)), &path_elem1, false)
            .expect("borrow elem 1"),
    );
    assert!(
        elem_js.contains("__rt._track_elem(") && elem_js.contains(", 1, 24)"),
        "addr-observing indirect array borrow must emit _track_elem: {elem_js}"
    );
}
