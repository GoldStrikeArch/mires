use std::num::NonZeroU64;

use mires_jir_ssa::repr::{Func, Op, OpKind, Proj, RBlock, RCallee, RTerm, Root, ValueId};
use mires_jsast::jsast;
use mires_object::index_vec::IndexVec;
use mires_object::item::JsName;
use mires_object::jir::interns::{Interns, StrId};
use mires_object::jir::origin::{CallerLocation, OriginId};
use mires_object::jir::semantic::{
    AbiSignature, CallSemantic, CastKind, DefinitionId, ItemId, Signature,
};
use mires_object::jir::summary::ItemSummary;
use mires_object::jir::types::{
    FieldDescriptor, FieldKey, IntFacts, IntWidth, JsFacts, LayoutFacts, PointerForm,
    TypeDescriptor, TypeId, TypeKind,
};

use super::vdef;
use crate::lower::js::JsCx;

const T_UNIT: TypeId = TypeId(1);
const T_U32: TypeId = TypeId(2);
const T_USIZE: TypeId = TypeId(3);
const T_INNER: TypeId = TypeId(4);
const T_OUTER: TypeId = TypeId(5);
const T_REF_INNER: TypeId = TypeId(6);
const T_REF_OUTER: TypeId = TypeId(7);

struct AddrFreeSyms {
    no_ret: StrId,
    may_ret: StrId,
    unknown: StrId,
}

fn addr_free_interns() -> (Interns, AddrFreeSyms) {
    let mut interns = Interns::default();
    let s_inner = interns.intern_str("Inner");
    let s_outer = interns.intern_str("Outer");
    let s_a = interns.intern_str("a");
    let s_pad = interns.intern_str("pad");
    let s_inner_f = interns.intern_str("inner");
    let syms = AddrFreeSyms {
        no_ret: interns.intern_str("safe_no_ret"),
        may_ret: interns.intern_str("safe_may_ret"),
        unknown: interns.intern_str("unknown_callee"),
    };

    let desc = |id, kind: TypeKind, size: u64, align: u64, indirect, ptr_form| {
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
            layout: LayoutFacts::sized(size, NonZeroU64::new(align.max(1)).unwrap()),
            js: JsFacts {
                is_indirect: indirect,
                needs_clone: false,
                crosses_transparent_union: false,
                transparent: None,
                peeled: id,
                byte_element: false,
                shape: if let Some(__v) = int {
                    mires_object::jir::types::JsShape::Int(__v)
                } else if let Some(__v) = ptr_form {
                    mires_object::jir::types::JsShape::Pointer(__v)
                } else {
                    mires_object::jir::types::JsShape::Plain
                },
                is_freeze: false,
            },
        }
    };
    interns
        .types
        .insert(desc(T_UNIT, TypeKind::Tuple(Vec::new()), 0, 1, false, None));
    interns.types.insert(desc(
        T_U32,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        4,
        4,
        false,
        None,
    ));
    interns.types.insert(desc(
        T_USIZE,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        4,
        4,
        false,
        None,
    ));
    let inner_fields = vec![FieldDescriptor {
        key: FieldKey::Name(s_a),
        ty: T_U32,
        offset: 0,
    }];
    let inner_desc = desc(
        T_INNER,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 9,
                local_hash: 801,
            },
            args: Vec::new(),
            abi: mires_object::jir::types::NominalAbi::Rust,
            boundary: mires_object::jir::types::PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Struct {
                name: s_inner,
                fields: mires_object::index_vec::IndexVec::from(inner_fields),
                meta: mires_object::jir::types::StructMeta::default(),
            },
        },
        8,
        4,
        true,
        None,
    );
    interns.types.insert(inner_desc);
    let outer_fields = vec![
        FieldDescriptor {
            key: FieldKey::Name(s_pad),
            ty: T_U32,
            offset: 0,
        },
        FieldDescriptor {
            key: FieldKey::Name(s_inner_f),
            ty: T_INNER,
            offset: 8,
        },
    ];
    let outer_desc = desc(
        T_OUTER,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 9,
                local_hash: 802,
            },
            args: Vec::new(),
            abi: mires_object::jir::types::NominalAbi::Rust,
            boundary: mires_object::jir::types::PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Struct {
                name: s_outer,
                fields: mires_object::index_vec::IndexVec::from(outer_fields),
                meta: mires_object::jir::types::StructMeta::default(),
            },
        },
        16,
        4,
        true,
        None,
    );
    interns.types.insert(outer_desc);
    interns.types.insert(desc(
        T_REF_INNER,
        TypeKind::Reference {
            pointee: T_INNER,
            mutable: false,
        },
        4,
        4,
        false,
        Some(PointerForm::Slot),
    ));
    interns.types.insert(desc(
        T_REF_OUTER,
        TypeKind::Reference {
            pointee: T_OUTER,
            mutable: false,
        },
        4,
        4,
        false,
        Some(PointerForm::Slot),
    ));

    (interns, syms)
}

fn addr_free_func(syms: &AddrFreeSyms, path_inner: &[Proj]) -> Func {
    let direct = |h, link_name| RCallee::Direct {
        item: ItemId {
            definition: DefinitionId {
                crate_id: 9,
                local_hash: h,
            },
            instantiation: 0,
        },
        link_name,
    };

    // v1 = &(*outer).inner -> safe_no_ret(v1)                       => elide _track_field
    // v2 = &(*outer).inner -> safe_may_ret(v2) -> v3 -> Deref(v3)   => elide _track_field
    // v5 = &(*outer).inner -> safe_may_ret(v5) -> v6 -> PtrToInt    => MUST emit _track_field
    // v8 = &(*outer).inner -> unknown_callee(v8)                    => MUST emit _track_field
    Func {
        item: ItemId {
            definition: DefinitionId {
                crate_id: 9,
                local_hash: 800,
            },
            instantiation: 0,
        },
        sig: Signature {
            arguments: vec![T_REF_OUTER],
            result: T_USIZE,
            abi: AbiSignature::default(),
        },
        cells: IndexVec::new(),
        values: IndexVec::from(vec![
            vdef(T_REF_OUTER), // v0
            vdef(T_REF_INNER), // v1
            vdef(T_REF_INNER), // v2
            vdef(T_REF_INNER), // v3
            vdef(T_INNER),     // v4
            vdef(T_REF_INNER), // v5
            vdef(T_REF_INNER), // v6
            vdef(T_USIZE),     // v7
            vdef(T_REF_INNER), // v8
        ]),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![ValueId(0)],
            plain_ops: vec![
                Op::value(
                    ValueId(1),
                    OriginId(0),
                    OpKind::BorrowView {
                        root: Root::Value(ValueId(0)),
                        path: path_inner.to_vec(),
                        mutable: false,
                    },
                ),
                Op::effect(
                    OriginId(0),
                    OpKind::Call {
                        callee: direct(810, syms.no_ret),
                        args: vec![ValueId(1)],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                ),
                Op::value(
                    ValueId(2),
                    OriginId(0),
                    OpKind::BorrowView {
                        root: Root::Value(ValueId(0)),
                        path: path_inner.to_vec(),
                        mutable: false,
                    },
                ),
                Op::value(
                    ValueId(3),
                    OriginId(0),
                    OpKind::Call {
                        callee: direct(811, syms.may_ret),
                        args: vec![ValueId(2)],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                ),
                Op::value(ValueId(4), OriginId(0), OpKind::Deref(ValueId(3))),
                Op::value(
                    ValueId(5),
                    OriginId(0),
                    OpKind::BorrowView {
                        root: Root::Value(ValueId(0)),
                        path: path_inner.to_vec(),
                        mutable: false,
                    },
                ),
                Op::value(
                    ValueId(6),
                    OriginId(0),
                    OpKind::Call {
                        callee: direct(811, syms.may_ret),
                        args: vec![ValueId(5)],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                ),
                Op::value(
                    ValueId(7),
                    OriginId(0),
                    OpKind::Cast {
                        kind: CastKind::PointerExposeProvenance,
                        v: ValueId(6),
                        from: T_REF_INNER,
                        to: T_USIZE,
                    },
                ),
                Op::value(
                    ValueId(8),
                    OriginId(0),
                    OpKind::BorrowView {
                        root: Root::Value(ValueId(0)),
                        path: path_inner.to_vec(),
                        mutable: false,
                    },
                ),
                Op::effect(
                    OriginId(0),
                    OpKind::Call {
                        callee: direct(812, syms.unknown),
                        args: vec![ValueId(8)],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                ),
            ],
            term: RTerm::Return(Some(ValueId(7))),
        }]),
    }
}

#[test]
fn borrow_view_for_respects_addr_free_ref_params_and_tracks_may_ret_ptr_to_int() {
    let (interns, syms) = addr_free_interns();
    let path_inner = vec![
        Proj::Deref,
        Proj::Field {
            field: 1,
            ty: T_INNER,
        },
    ];
    let func = addr_free_func(&syms, &path_inner);

    let mut addr_free = crate::analysis::heap::AddrFreeRefParams::empty();
    addr_free
        .no_addr_no_ret
        .insert(JsName::from("safe_no_ret"), 1);
    addr_free
        .no_addr_may_ret
        .insert(JsName::from("safe_may_ret"), 1);
    let heap = crate::analysis::heap::HeapPlan::default().with_addr_free_ref_params(addr_free);

    let opts = crate::opts::Opts::default();
    let summary = ItemSummary::synthetic_available(JsName::from("addr_free_borrow_test"), None);
    let plan = crate::lower::fuse::plan_raw(&func, None, &interns.types, &interns, &opts);
    let _plans_1 = crate::lower::WholeProgramPlans {
        heap: &heap,
        ..crate::lower::WholeProgramPlans::default()
    };
    let mut cx = JsCx::for_test(
        &func,
        &plan,
        &interns.types,
        &interns,
        &opts,
        &summary,
        crate::lower::js::TestLowerConfig {
            plans: &_plans_1,
            ..crate::lower::js::TestLowerConfig::default()
        },
    );

    let render = |cx: &mut JsCx<'_>, v| {
        jsast::expr_to_string(
            &cx.borrow_view_for(Some(v), &Root::Value(ValueId(0)), &path_inner, false)
                .expect("borrow_view_for"),
        )
    };

    let js_no_ret = render(&mut cx, ValueId(1));
    assert!(
        !js_no_ret.contains("__rt._track_field("),
        "NoAddrNoRet callee must elide _track_field: {js_no_ret}"
    );
    let js_may_ret_ok = render(&mut cx, ValueId(2));
    assert!(
        !js_may_ret_ok.contains("__rt._track_field("),
        "NoAddrMayRet callee with local-deref-only return must elide _track_field: {js_may_ret_ok}"
    );
    let js_may_ret_obs = render(&mut cx, ValueId(5));
    assert!(
        js_may_ret_obs.contains("__rt._track_field("),
        "NoAddrMayRet callee whose return feeds PtrToInt must keep _track_field: {js_may_ret_obs}"
    );
    let js_unknown = render(&mut cx, ValueId(8));
    assert!(
        js_unknown.contains("__rt._track_field("),
        "unverified callee must fail closed and emit _track_field: {js_unknown}"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "multi-case lowering test covering field-sensitive addr_free and constant split-ref slot keys"
)]
fn local_borrow_field_sensitive_tuple_and_const_split_slot_key() {
    use mires_jir_ssa::repr::{BlockTarget, FuncBuilder, SwitchCase};
    use mires_object::jir::types::{AdtKind, JsShape, NominalAbi, PinnedBoundary, StructMeta};

    const T_BOOL: TypeId = TypeId(8);
    const T_MUT_U32: TypeId = TypeId(9);
    const T_CURSOR: TypeId = TypeId(10);
    const T_MUT_CURSOR: TypeId = TypeId(11);
    const T_PAIR_TUP: TypeId = TypeId(12);
    const T_RAW_INNER: TypeId = TypeId(13);

    let (mut interns, _syms) = addr_free_interns();
    let s_cursor = interns.intern_str("Cursor");
    let s_x = interns.intern_str("x");
    let s_y = interns.intern_str("y");

    interns.types.insert(TypeDescriptor {
        id: T_BOOL,
        name: None,
        kind: TypeKind::Bool,
        layout: LayoutFacts::sized(1, NonZeroU64::new(1).expect("align")),
        js: JsFacts::plain(T_BOOL),
    });
    interns.types.insert(TypeDescriptor {
        id: T_MUT_U32,
        name: None,
        kind: TypeKind::Reference {
            pointee: T_U32,
            mutable: true,
        },
        layout: LayoutFacts::sized(4, NonZeroU64::new(4).expect("align")),
        js: JsFacts {
            shape: JsShape::Pointer(PointerForm::Slot),
            ..JsFacts::plain(T_MUT_U32)
        },
    });
    interns.types.insert(TypeDescriptor {
        id: T_CURSOR,
        name: Some(s_cursor),
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 9,
                local_hash: 850,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_cursor,
                fields: IndexVec::from(vec![
                    FieldDescriptor {
                        key: FieldKey::Name(s_x),
                        ty: T_U32,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: FieldKey::Name(s_y),
                        ty: T_U32,
                        offset: 4,
                    },
                ]),
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(8, NonZeroU64::new(4).expect("align")),
        js: JsFacts {
            is_indirect: true,
            needs_clone: true,
            ..JsFacts::plain(T_CURSOR)
        },
    });
    interns.types.insert(TypeDescriptor {
        id: T_MUT_CURSOR,
        name: None,
        kind: TypeKind::Reference {
            pointee: T_CURSOR,
            mutable: true,
        },
        layout: LayoutFacts::sized(4, NonZeroU64::new(4).expect("align")),
        js: JsFacts {
            shape: JsShape::Pointer(PointerForm::Thin),
            ..JsFacts::plain(T_MUT_CURSOR)
        },
    });
    interns.types.insert(TypeDescriptor {
        id: T_PAIR_TUP,
        name: None,
        kind: TypeKind::Tuple(vec![T_REF_INNER, T_REF_INNER]),
        layout: LayoutFacts::sized(8, NonZeroU64::new(4).expect("align")),
        js: JsFacts {
            is_indirect: true,
            shape: JsShape::PositionalFields(IndexVec::from(vec![
                FieldDescriptor {
                    key: FieldKey::Index(0),
                    ty: T_REF_INNER,
                    offset: 0,
                },
                FieldDescriptor {
                    key: FieldKey::Index(1),
                    ty: T_REF_INNER,
                    offset: 4,
                },
            ])),
            ..JsFacts::plain(T_PAIR_TUP)
        },
    });
    interns.types.insert(TypeDescriptor {
        id: T_RAW_INNER,
        name: None,
        kind: TypeKind::RawPointer {
            pointee: T_INNER,
            mutable: false,
        },
        layout: LayoutFacts::sized(4, NonZeroU64::new(4).expect("align")),
        js: JsFacts {
            shape: JsShape::Pointer(PointerForm::Slot),
            ..JsFacts::plain(T_RAW_INNER)
        },
    });

    // 1. Field-sensitive local BorrowView: `(&outer.inner, &outer.inner)` where tuple field 0
    //    feeds `PointerExposeProvenance` and tuple field 1 is only dereferenced -> `v_safe`
    //    must elide `_track_field` while `v_obs` MUST keep `_track_field`!
    let path_inner = vec![
        Proj::Deref,
        Proj::Field {
            field: 1,
            ty: T_INNER,
        },
    ];
    let (fn_tup, p_outer, v_obs, v_safe) = {
        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 9,
                    local_hash: 851,
                },
                instantiation: 0,
            },
            Signature {
                arguments: vec![T_REF_OUTER],
                result: T_USIZE,
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
            },
        );
        let e = FuncBuilder::ENTRY;
        let p_outer = b.param(T_REF_OUTER, OriginId(0));
        let v_obs = b.op(
            e,
            OpKind::BorrowView {
                root: Root::Value(p_outer),
                path: path_inner.clone(),
                mutable: false,
            },
            T_REF_INNER,
            OriginId(0),
        );
        let v_safe = b.op(
            e,
            OpKind::BorrowView {
                root: Root::Value(p_outer),
                path: path_inner.clone(),
                mutable: false,
            },
            T_REF_INNER,
            OriginId(0),
        );
        let tup = b.op(
            e,
            OpKind::Aggregate {
                ty: T_PAIR_TUP,
                variant: 0,
                active_field: None,
                fields: vec![v_obs, v_safe],
            },
            T_PAIR_TUP,
            OriginId(0),
        );
        let f0 = b.op(
            e,
            OpKind::Field {
                base: tup,
                variant: None,
                field: 0,
            },
            T_REF_INNER,
            OriginId(0),
        );
        let f1 = b.op(
            e,
            OpKind::Field {
                base: tup,
                variant: None,
                field: 1,
            },
            T_REF_INNER,
            OriginId(0),
        );
        let _d1 = b.op(e, OpKind::Deref(f1), T_INNER, OriginId(0));
        let r0 = b.op(
            e,
            OpKind::Cast {
                kind: CastKind::PointerCoercion,
                v: f0,
                from: T_REF_INNER,
                to: T_RAW_INNER,
            },
            T_RAW_INNER,
            OriginId(0),
        );
        let addr = b.op(
            e,
            OpKind::Cast {
                kind: CastKind::PointerExposeProvenance,
                v: r0,
                from: T_RAW_INNER,
                to: T_USIZE,
            },
            T_USIZE,
            OriginId(0),
        );
        b.terminate(e, RTerm::Return(Some(addr)));
        (b.finish(), p_outer, v_obs, v_safe)
    };

    let heap = crate::analysis::heap::HeapPlan::default();
    let opts = crate::opts::Opts::default();
    let summary = ItemSummary::synthetic_available(JsName::from("field_sens_local"), None);
    let plan = crate::lower::fuse::plan_raw(&fn_tup, None, &interns.types, &interns, &opts);
    let plans = crate::lower::WholeProgramPlans {
        heap: &heap,
        ..crate::lower::WholeProgramPlans::default()
    };
    let mut cx = JsCx::for_test(
        &fn_tup,
        &plan,
        &interns.types,
        &interns,
        &opts,
        &summary,
        crate::lower::js::TestLowerConfig {
            plans: &plans,
            ..crate::lower::js::TestLowerConfig::default()
        },
    );
    let js_safe = jsast::expr_to_string(
        &cx.borrow_view_for(Some(v_safe), &Root::Value(p_outer), &path_inner, false)
            .expect("safe tuple sibling"),
    );
    let js_obs = jsast::expr_to_string(
        &cx.borrow_view_for(Some(v_obs), &Root::Value(p_outer), &path_inner, false)
            .expect("observed tuple sibling"),
    );
    assert!(
        !js_safe.contains("__rt._track_field("),
        "field-sensitive local tuple borrow must elide _track_field on read-only sibling: {js_safe}"
    );
    assert!(
        js_obs.contains("__rt._track_field("),
        "addr-observed tuple sibling MUST keep _track_field: {js_obs}"
    );

    // 2. Constant-prop split physical-slot key `l[q]` -> `l.x`:
    //    - Positive: `BlockParam` phi across a loop merging `&mut cursor.x` (entry) and itself
    //      (back-edge) lowers `walk_place(&Root::Value(phi), &[Proj::Deref])` to `JsPlace::Field`
    //      (`l.x` / `l.x = v`) instead of computed `l[q]`.
    //    - Negative: `BlockParam` phi merging `&mut cursor.x` and `&mut cursor.y` MUST fail closed
    //      and keep `l[q]`!
    let lower_phi_deref = |mixed_keys: bool| -> (String, String) {
        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 9,
                    local_hash: 852,
                },
                instantiation: 0,
            },
            Signature {
                arguments: vec![T_MUT_CURSOR, T_BOOL, T_U32],
                result: T_U32,
                abi: AbiSignature {
                    parameters: 3,
                    ..AbiSignature::default()
                },
            },
        );
        let e = FuncBuilder::ENTRY;
        let p_cur = b.param(T_MUT_CURSOR, OriginId(0));
        let p_flag = b.param(T_BOOL, OriginId(0));
        let p_val = b.param(T_U32, OriginId(0));
        let bb_left = b.block();
        let bb_right = b.block();
        let bb_join = b.block();
        let phi_slot = b.block_param(bb_join, T_MUT_U32, OriginId(0));

        b.terminate(
            e,
            RTerm::Switch {
                scrut: p_flag,
                scrut_ty: T_BOOL,
                cases: vec![SwitchCase {
                    value: 0,
                    target: BlockTarget {
                        block: bb_right,
                        args: vec![],
                    },
                }],
                default: BlockTarget {
                    block: bb_left,
                    args: vec![],
                },
            },
        );
        let vx = b.op(
            bb_left,
            OpKind::BorrowView {
                root: Root::Value(p_cur),
                path: vec![
                    Proj::Deref,
                    Proj::Field {
                        field: 0,
                        ty: T_U32,
                    },
                ],
                mutable: true,
            },
            T_MUT_U32,
            OriginId(0),
        );
        b.terminate(
            bb_left,
            RTerm::Goto(BlockTarget {
                block: bb_join,
                args: vec![vx],
            }),
        );
        let right_field = if mixed_keys { 1 } else { 0 };
        let v_other = b.op(
            bb_right,
            OpKind::BorrowView {
                root: Root::Value(p_cur),
                path: vec![
                    Proj::Deref,
                    Proj::Field {
                        field: right_field,
                        ty: T_U32,
                    },
                ],
                mutable: true,
            },
            T_MUT_U32,
            OriginId(0),
        );
        b.terminate(
            bb_right,
            RTerm::Goto(BlockTarget {
                block: bb_join,
                args: vec![v_other],
            }),
        );
        let loaded = b.op(bb_join, OpKind::Deref(phi_slot), T_U32, OriginId(0));
        b.effect(
            bb_join,
            OpKind::StoreThrough {
                ptr: phi_slot,
                v: p_val,
            },
            OriginId(0),
        );
        b.terminate(bb_join, RTerm::Return(Some(loaded)));
        let func = b.finish();

        let plan = crate::lower::fuse::plan_raw(&func, None, &interns.types, &interns, &opts);
        let mut cx = JsCx::for_test(
            &func,
            &plan,
            &interns.types,
            &interns,
            &opts,
            &summary,
            crate::lower::js::TestLowerConfig {
                plans: &plans,
                ..crate::lower::js::TestLowerConfig::default()
            },
        );
        // Simulate `plan.physical_slots` binding `{ $b: l, $o: q }` on `phi_slot`.
        cx.bind_expr(
            phi_slot,
            mires_jsast::ptr::slot(jsast::id("l"), jsast::id("q")),
        );
        let walk = cx
            .walk_place(&Root::Value(phi_slot), &[Proj::Deref])
            .expect("walk deref");
        let read_js = jsast::expr_to_string(&cx.read_place(&walk.place));
        let write_stmts = cx
            .write_place(walk.place, walk.ty, jsast::num(42.0))
            .expect("write deref");
        let write_js = jsast::program_to_string(&write_stmts);
        (read_js, write_js)
    };

    let (same_read, same_write) = lower_phi_deref(false);
    assert_eq!(
        same_read, "l.x",
        "constant-key split physical slot must read as l.x instead of l[q]"
    );
    assert!(
        same_write.contains("l.x = 42"),
        "constant-key split physical slot must write as l.x = 42 instead of l[q]: {same_write}"
    );

    let (mixed_read, mixed_write) = lower_phi_deref(true);
    assert_eq!(
        mixed_read, "l[q]",
        "conflicting branch keys (.x vs .y) MUST fail closed to l[q]"
    );
    assert!(
        mixed_write.contains("l[q] = 42"),
        "conflicting branch keys (.x vs .y) MUST fail closed on write: {mixed_write}"
    );
}
