use std::collections::{BTreeMap, BTreeSet};

use mires_jir_ssa::repr::{Func, Op, OpKind, Proj, RBlock, RTerm, Root, ValueId};
use mires_jsast::jsast;
use mires_object::index_vec::IndexVec;
use mires_object::jir::interns::StrId;
use mires_object::jir::origin::OriginId;
use mires_object::jir::semantic::{
    AbiSignature, DefinitionId, DirectItemRef, DropGlue, ItemId, Signature,
};
use mires_object::jir::types::{
    FieldDescriptor, FieldKey, IntFacts, IntWidth, JsFacts, LayoutFacts, PointerForm,
    TypeDescriptor, TypeId, TypeKind,
};
use mires_object::jir::Interns;

use super::vdef;
use crate::analysis::byte_views::ByteViewPlan;
use crate::analysis::heap::addr_free::{
    AddrFreeRefParams as RawAddrFreeRefParams, DEEP_PARAM0_SLOT,
};
use crate::analysis::heap::{AddrFreeRefParams, HeapPlan, TrackedSet};
use crate::item::JsName;
use crate::jir::summary::ItemSummary;
use crate::lower::js::JsCx;

const T_U32: TypeId = TypeId(0);
const T_INNER: TypeId = TypeId(1);
const T_OUTER: TypeId = TypeId(2);
const T_RAW_OUTER: TypeId = TypeId(3);
const T_REF_INNER: TypeId = TypeId(4);
const T_GUARD: TypeId = TypeId(5);
const T_UNIT: TypeId = TypeId(6);

const INNER_DEF: DefinitionId = DefinitionId {
    crate_id: 7,
    local_hash: 101,
};
const OUTER_DEF: DefinitionId = DefinitionId {
    crate_id: 7,
    local_hash: 102,
};
const GUARD_DEF: DefinitionId = DefinitionId {
    crate_id: 7,
    local_hash: 103,
};

struct WrappedDropFixture {
    interns: Interns,
    s_data: StrId,
    s_safe_drop: StrId,
    s_evil_drop: StrId,
}

fn wrapped_drop_fixture() -> WrappedDropFixture {
    let mut interns = Interns::default();
    let s_inner = interns.intern_str("Inner");
    let s_outer = interns.intern_str("Outer");
    let s_guard = interns.intern_str("Guard");
    let s_x = interns.intern_str("x");
    let s_head = interns.intern_str("head");
    let s_field_inner = interns.intern_str("inner");
    let s_ref = interns.intern_str("r");
    let s_data = interns.intern_str("data");
    let s_safe_drop = interns.intern_str("guard$safe_drop");
    let s_evil_drop = interns.intern_str("guard$evil_drop");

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
    let inner_fields = vec![FieldDescriptor {
        key: FieldKey::Name(s_x),
        ty: T_U32,
        offset: 0,
    }];
    let inner_d = mk(
        T_INNER,
        TypeKind::Adt {
            def: INNER_DEF,
            args: Vec::new(),
            abi: mires_object::jir::types::NominalAbi::Rust,
            boundary: mires_object::jir::types::PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Struct {
                name: s_inner,
                fields: mires_object::index_vec::IndexVec::from(inner_fields),
                meta: mires_object::jir::types::StructMeta::default(),
            },
        },
        4,
        true,
        None,
    );
    interns.intern_type(inner_d);

    let outer_fields = vec![
        FieldDescriptor {
            key: FieldKey::Name(s_head),
            ty: T_U32,
            offset: 0,
        },
        FieldDescriptor {
            key: FieldKey::Name(s_field_inner),
            ty: T_INNER,
            offset: 4,
        },
    ];
    let outer_d = mk(
        T_OUTER,
        TypeKind::Adt {
            def: OUTER_DEF,
            args: Vec::new(),
            abi: mires_object::jir::types::NominalAbi::Rust,
            boundary: mires_object::jir::types::PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Struct {
                name: s_outer,
                fields: mires_object::index_vec::IndexVec::from(outer_fields),
                meta: mires_object::jir::types::StructMeta::default(),
            },
        },
        8,
        true,
        None,
    );
    interns.intern_type(outer_d);

    interns.intern_type(mk(
        T_RAW_OUTER,
        TypeKind::RawPointer {
            pointee: T_OUTER,
            mutable: true,
        },
        4,
        false,
        Some(PointerForm::Slot),
    ));
    interns.intern_type(mk(
        T_REF_INNER,
        TypeKind::Reference {
            pointee: T_INNER,
            mutable: false,
        },
        4,
        false,
        Some(PointerForm::Thin),
    ));
    let guard_fields = vec![FieldDescriptor {
        key: FieldKey::Name(s_ref),
        ty: T_REF_INNER,
        offset: 0,
    }];
    let guard_d = mk(
        T_GUARD,
        TypeKind::Adt {
            def: GUARD_DEF,
            args: Vec::new(),
            abi: mires_object::jir::types::NominalAbi::Rust,
            boundary: mires_object::jir::types::PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Struct {
                name: s_guard,
                fields: mires_object::index_vec::IndexVec::from(guard_fields),
                meta: mires_object::jir::types::StructMeta::default(),
            },
        },
        4,
        true,
        None,
    );
    interns.intern_type(guard_d);
    interns.intern_type(mk(T_UNIT, TypeKind::Tuple(Vec::new()), 0, false, None));

    WrappedDropFixture {
        interns,
        s_data,
        s_safe_drop,
        s_evil_drop,
    }
}

fn build_guard_drop_fn(drop_sym: StrId) -> Func {
    // 1. WrappedInAgg Drop(Direct): `let r = &(*p).inner; let g = Guard { r }; drop(g);`
    Func {
        item: ItemId {
            definition: DefinitionId {
                crate_id: 7,
                local_hash: 200,
            },
            instantiation: 0,
        },
        sig: Signature {
            arguments: vec![T_RAW_OUTER],
            result: T_UNIT,
            abi: AbiSignature::default(),
        },
        values: IndexVec::from(vec![vdef(T_RAW_OUTER), vdef(T_REF_INNER), vdef(T_GUARD)]),
        cells: IndexVec::new(),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![ValueId(0)],
            plain_ops: vec![
                Op::value(
                    ValueId(1),
                    OriginId(0),
                    OpKind::BorrowView {
                        root: Root::Value(ValueId(0)),
                        path: vec![
                            Proj::Deref,
                            Proj::Field {
                                field: 1,
                                ty: T_INNER,
                            },
                        ],
                        mutable: false,
                    },
                ),
                Op::value(
                    ValueId(2),
                    OriginId(0),
                    OpKind::Aggregate {
                        ty: T_GUARD,
                        variant: 0,
                        active_field: None,
                        fields: vec![ValueId(1)],
                    },
                ),
                Op::effect(
                    OriginId(0),
                    OpKind::Drop {
                        root: Root::Value(ValueId(2)),
                        path: Vec::new(),
                        glue: DropGlue::Direct(DirectItemRef {
                            item: ItemId {
                                definition: DefinitionId {
                                    crate_id: 7,
                                    local_hash: 201,
                                },
                                instantiation: 0,
                            },
                            link_name: drop_sym,
                        }),
                    },
                ),
            ],
            term: RTerm::Return(None),
        }]),
    }
}

fn assert_tail_place_dynamic_gating(
    cx_evil: &mut JsCx<'_>,
    func_evil: &Func,
    plan_evil: &crate::lower::plan::Plan,
    interns: &Interns,
    opts: &crate::opts::Opts,
    summary: &ItemSummary,
    s_data: StrId,
) {
    let (p_no_track, _, _) = cx_evil.tail_place_dynamic(
        jsast::id("rec"),
        FieldKey::Name(s_data),
        16,
        jsast::id("meta"),
        Some(jsast::id("rp")),
        false,
    );
    let js_no_track = jsast::expr_to_string(&cx_evil.read_place(&p_no_track));
    assert!(
        !js_no_track.contains("_boxes")
            && !js_no_track.contains("_track_field")
            && !js_no_track.contains("$bo"),
        "tail_place_dynamic with track_addr=false must elide _boxes, _track_field, and $bo: {js_no_track}"
    );

    let heap_no_boxes = HeapPlan::default().with_no_boxes();
    let _plans_1 = crate::lower::WholeProgramPlans {
        heap: &heap_no_boxes,
        ..crate::lower::WholeProgramPlans::default()
    };
    let mut cx_no_boxes = JsCx::for_test(
        func_evil,
        plan_evil,
        &interns.types,
        interns,
        opts,
        summary,
        crate::lower::js::TestLowerConfig {
            plans: &_plans_1,
            ..crate::lower::js::TestLowerConfig::default()
        },
    );
    let (p_no_boxes, _, _) = cx_no_boxes.tail_place_dynamic(
        jsast::id("rec"),
        FieldKey::Name(s_data),
        16,
        jsast::id("meta"),
        Some(jsast::id("rp")),
        true,
    );
    let js_no_boxes = jsast::expr_to_string(&cx_no_boxes.read_place(&p_no_boxes));
    assert!(
        !js_no_boxes.contains("_boxes") && !js_no_boxes.contains("_track_field"),
        "tail_place_dynamic with any_boxed=false must elide _boxes and _track_field: {js_no_boxes}"
    );

    let (p_tracked, _, _) = cx_evil.tail_place_dynamic(
        jsast::id("rec"),
        FieldKey::Name(s_data),
        16,
        jsast::id("meta"),
        Some(jsast::id("rp")),
        true,
    );
    let js_tracked = jsast::expr_to_string(&cx_evil.read_place(&p_tracked));
    assert!(
        js_tracked.contains("__rt._track_field(")
            && js_tracked.contains("_boxes.has(")
            && !js_tracked.contains("$f: 1"),
        "tail_place_dynamic with track_addr && any_boxed must route !$d through _track_field without fresh fslot allocs: {js_tracked}"
    );
}

#[test]
fn wrapped_in_agg_drop_parent_slot_track_field_and_tail_place_dynamic() {
    let fix = wrapped_drop_fixture();
    let mut no_addr_no_ret = BTreeMap::new();
    // `safe_drop` is proven address-free for BOTH param 0 and deep param 0 (slot 63).
    no_addr_no_ret.insert(
        JsName::from("guard$safe_drop"),
        (1u64 << 0) | (1u64 << DEEP_PARAM0_SLOT),
    );
    // `evil_drop` is ONLY address-free for direct param 0, NOT deep param 0!
    no_addr_no_ret.insert(JsName::from("guard$evil_drop"), 1u64 << 0);
    let addr_free = AddrFreeRefParams::from(RawAddrFreeRefParams {
        no_addr_no_ret,
        no_addr_may_ret: BTreeMap::new(),
    });

    let opts = crate::opts::Opts::for_profile(mires_object::opts::Profile::ReleaseSpeed);
    let summary = ItemSummary::synthetic_available(JsName::from("place_track_test"), None);
    let path_inner = vec![
        Proj::Deref,
        Proj::Field {
            field: 1,
            ty: T_INNER,
        },
    ];

    // Case 1a: `Inner` IS boxed, `safe_drop` is in `DEEP_PARAM0_SLOT` ->
    // `view_may_observe_addr == false` -> elides `_track_field`.
    let heap_inner_boxed = HeapPlan::default()
        .with_boxed_defs(TrackedSet::Exact(BTreeSet::from([INNER_DEF])))
        .with_boxed_non_adt_keys(TrackedSet::empty())
        .with_addr_free_ref_params(addr_free.clone());
    let func_safe = build_guard_drop_fn(fix.s_safe_drop);
    let plan_safe =
        crate::lower::fuse::plan_raw(&func_safe, None, &fix.interns.types, &fix.interns, &opts);
    let _plans_2 = crate::lower::WholeProgramPlans {
        heap: &heap_inner_boxed,
        byte_views: ByteViewPlan::RawByteDerefs,
        ..crate::lower::WholeProgramPlans::default()
    };
    let mut cx_safe = JsCx::for_test(
        &func_safe,
        &plan_safe,
        &fix.interns.types,
        &fix.interns,
        &opts,
        &summary,
        crate::lower::js::TestLowerConfig {
            plans: &_plans_2,
            ..crate::lower::js::TestLowerConfig::default()
        },
    );
    let js_safe = jsast::expr_to_string(
        &cx_safe
            .borrow_view_for(
                Some(ValueId(1)),
                &Root::Value(ValueId(0)),
                &path_inner,
                false,
            )
            .expect("safe guard borrow"),
    );
    assert!(
        !js_safe.contains("__rt._track_field("),
        "WrappedInAgg Drop(Direct) with DEEP_PARAM0_SLOT must elide _track_field: {js_safe}"
    );

    // Case 1b: `Inner` IS boxed, `evil_drop` lacks `DEEP_PARAM0_SLOT` ->
    // MUST fail closed and keep `_track_field(..., parent_slot)`!
    let func_evil = build_guard_drop_fn(fix.s_evil_drop);
    let plan_evil =
        crate::lower::fuse::plan_raw(&func_evil, None, &fix.interns.types, &fix.interns, &opts);
    let _plans_3 = crate::lower::WholeProgramPlans {
        heap: &heap_inner_boxed,
        byte_views: ByteViewPlan::RawByteDerefs,
        ..crate::lower::WholeProgramPlans::default()
    };
    let mut cx_evil = JsCx::for_test(
        &func_evil,
        &plan_evil,
        &fix.interns.types,
        &fix.interns,
        &opts,
        &summary,
        crate::lower::js::TestLowerConfig {
            plans: &_plans_3,
            ..crate::lower::js::TestLowerConfig::default()
        },
    );
    let js_evil = jsast::expr_to_string(
        &cx_evil
            .borrow_view_for(
                Some(ValueId(1)),
                &Root::Value(ValueId(0)),
                &path_inner,
                false,
            )
            .expect("evil guard borrow"),
    );
    assert!(
        js_evil.contains("__rt._track_field("),
        "WrappedInAgg Drop(Direct) without DEEP_PARAM0_SLOT must fail closed and keep _track_field: {js_evil}"
    );

    // Case 2: `parent_slot.is_some()` (`&(*p).inner`) with `!ty_needs_field_box_tracking(Inner)`
    // (even when `Outer` IS boxed and `evil_drop` makes `track_addr = true`!) ->
    // must NOT emit `_track_field`.
    let heap_only_outer_boxed = HeapPlan::default()
        .with_boxed_defs(TrackedSet::Exact(BTreeSet::from([OUTER_DEF])))
        .with_boxed_non_adt_keys(TrackedSet::empty())
        .with_addr_free_ref_params(addr_free);
    let _plans_4 = crate::lower::WholeProgramPlans {
        heap: &heap_only_outer_boxed,
        byte_views: ByteViewPlan::RawByteDerefs,
        ..crate::lower::WholeProgramPlans::default()
    };
    let mut cx_untracked_inner = JsCx::for_test(
        &func_evil,
        &plan_evil,
        &fix.interns.types,
        &fix.interns,
        &opts,
        &summary,
        crate::lower::js::TestLowerConfig {
            plans: &_plans_4,
            ..crate::lower::js::TestLowerConfig::default()
        },
    );
    let js_untracked = jsast::expr_to_string(
        &cx_untracked_inner
            .borrow_view_for(
                Some(ValueId(1)),
                &Root::Value(ValueId(0)),
                &path_inner,
                false,
            )
            .expect("untracked inner borrow"),
    );
    assert!(
        !js_untracked.contains("__rt._track_field("),
        "parent_slot.is_some() with !ty_needs_field_box_tracking(Inner) must elide _track_field: {js_untracked}"
    );

    // Case 3: `tail_place_dynamic` gating (`!track_addr`, `!any_boxed`, and `any_boxed`).
    assert_tail_place_dynamic_gating(
        &mut cx_evil,
        &func_evil,
        &plan_evil,
        &fix.interns,
        &opts,
        &summary,
        fix.s_data,
    );
}
