use std::num::NonZeroU64;

use mires_jir_ssa::repr::{Func, Op, OpKind, Proj, RBlock, RTerm, Root, ValueId};
use mires_jsast::jsast;
use mires_object::index_vec::IndexVec;
use mires_object::item::JsName;
use mires_object::jir::interns::{Interns, StrId};
use mires_object::jir::origin::{CallerLocation, OriginId};
use mires_object::jir::semantic::{
    AbiSignature, CastKind, ConstTree, DefinitionId, ItemId, Signature,
};
use mires_object::jir::summary::ItemSummary;
use mires_object::jir::types::{
    FieldDescriptor, FieldKey, IntFacts, IntWidth, JsFacts, LayoutFacts, PointerForm,
    TransparentField, TypeDescriptor, TypeId, TypeKind,
};
use mires_object::opts::{Opts, Profile};

use super::{lower_release_func, mk_op, plain_js, vdef};
use crate::analysis::byte_views::ByteViewPlan;
use crate::analysis::heap::HeapPlan;
use crate::lower::js::JsCx;

fn atomic_u8_fixture() -> (Interns, Func, Vec<Proj>) {
    const T_U32: TypeId = TypeId(0);
    const T_U8: TypeId = TypeId(1);
    const T_MUTEX: TypeId = TypeId(2);
    const T_RAW_MUTEX: TypeId = TypeId(3);
    const T_RAW_U8: TypeId = TypeId(4);
    const T_BOOL: TypeId = TypeId(5);
    const T_PAIR: TypeId = TypeId(6);

    let mut interns = Interns::default();
    let s_mutex = interns.intern_str("MutexLike");
    let s_data = interns.intern_str("data");
    let s_state = interns.intern_str("state");
    let s_cxchg = interns.intern_str("atomic_cxchgweak_acquire_relaxed");
    let s_load = interns.intern_str("atomic_load_relaxed");

    let mk = |id: TypeId, kind: TypeKind, size: u64, is_indirect: bool, pf: Option<PointerForm>| {
        let int = match &kind {
            TypeKind::Integer { signed, width } => Some(IntFacts {
                signed: *signed,
                width: *width,
            }),
            _ => None,
        };
        let byte_element = size == 1
            && matches!(
                kind,
                TypeKind::Integer {
                    width: IntWidth::W8,
                    ..
                }
            );
        TypeDescriptor {
            id,
            name: None,
            kind,
            layout: LayoutFacts::sized(size, NonZeroU64::new(size.clamp(1, 8)).unwrap()),
            js: JsFacts {
                is_indirect,
                needs_clone: is_indirect,
                crosses_transparent_union: false,
                transparent: None,
                peeled: id,
                byte_element,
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
        T_U8,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W8,
        },
        1,
        false,
        None,
    ));
    let mutex_fields = vec![
        FieldDescriptor {
            key: FieldKey::Name(s_data),
            ty: T_U32,
            offset: 0,
        },
        FieldDescriptor {
            key: FieldKey::Name(s_state),
            ty: T_U8,
            offset: 4,
        },
    ];
    let mutex_d = mk(
        T_MUTEX,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 9,
                local_hash: 2,
            },
            args: vec![],
            abi: mires_object::jir::types::NominalAbi::Rust,
            boundary: mires_object::jir::types::PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Struct {
                name: s_mutex,
                fields: mires_object::index_vec::IndexVec::from(mutex_fields),
                meta: mires_object::jir::types::StructMeta::default(),
            },
        },
        8,
        true,
        None,
    );
    interns.intern_type(mutex_d);
    interns.intern_type(mk(
        T_RAW_MUTEX,
        TypeKind::RawPointer {
            mutable: true,
            pointee: T_MUTEX,
        },
        4,
        false,
        Some(PointerForm::Slot),
    ));
    interns.intern_type(mk(
        T_RAW_U8,
        TypeKind::RawPointer {
            mutable: true,
            pointee: T_U8,
        },
        4,
        false,
        Some(PointerForm::Slot),
    ));
    interns.intern_type(mk(T_BOOL, TypeKind::Bool, 1, false, None));
    interns.intern_type(mk(
        T_PAIR,
        TypeKind::Tuple(vec![T_U8, T_BOOL]),
        2,
        true,
        None,
    ));

    let path_state = vec![Proj::Deref, Proj::Field { field: 1, ty: T_U8 }];
    let func = Func {
        item: ItemId {
            definition: DefinitionId {
                crate_id: 9,
                local_hash: 910,
            },
            instantiation: 0,
        },
        sig: Signature {
            arguments: vec![T_RAW_MUTEX],
            result: T_U8,
            abi: AbiSignature::default(),
        },
        values: IndexVec::from(vec![
            vdef(T_RAW_MUTEX), // v0: *mut MutexLike
            vdef(T_RAW_U8),    // v1: &raw mut (*v0).state (atomic only!)
            vdef(T_U8),        // v2: 0u8
            vdef(T_U8),        // v3: 1u8
            vdef(T_PAIR),      // v4: atomic_cxchgweak(v1, 0, 1)
            vdef(T_RAW_U8),    // v5: &raw mut (*v0).state (atomic load only!)
            vdef(T_U8),        // v6: atomic_load(v5)
        ]),
        cells: IndexVec::new(),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![ValueId(0)],
            plain_ops: vec![
                Op::value(
                    ValueId(1),
                    OriginId(0),
                    OpKind::RawView {
                        root: Root::Value(ValueId(0)),
                        path: path_state.clone(),
                        mutable: true,
                    },
                ),
                Op::value(
                    ValueId(2),
                    OriginId(0),
                    OpKind::Const(ConstTree::Scalar {
                        bits: 0,
                        width: mires_object::jir::types::IntWidth::W8,
                    }),
                ),
                Op::value(
                    ValueId(3),
                    OriginId(0),
                    OpKind::Const(ConstTree::Scalar {
                        bits: 1,
                        width: mires_object::jir::types::IntWidth::W8,
                    }),
                ),
                Op::value(
                    ValueId(4),
                    OriginId(0),
                    OpKind::Intrinsic {
                        name: s_cxchg,
                        types: vec![T_U8],
                        args: vec![ValueId(1), ValueId(2), ValueId(3)],
                        fallback: None,
                        track_caller: CallerLocation::None,
                    },
                ),
                Op::value(
                    ValueId(5),
                    OriginId(0),
                    OpKind::RawView {
                        root: Root::Value(ValueId(0)),
                        path: path_state.clone(),
                        mutable: false,
                    },
                ),
                Op::value(
                    ValueId(6),
                    OriginId(0),
                    OpKind::Intrinsic {
                        name: s_load,
                        types: vec![T_U8],
                        args: vec![ValueId(5)],
                        fallback: None,
                        track_caller: CallerLocation::None,
                    },
                ),
            ],
            term: RTerm::Return(Some(ValueId(6))),
        }]),
    };

    (interns, func, path_state)
}

#[test]
fn atomic_u8_field_raw_view_elides_field_ptr_under_raw_byte_derefs() {
    let (interns, func, path_state) = atomic_u8_fixture();

    let opts = Opts::for_profile(Profile::ReleaseSpeed);
    let summary = ItemSummary::synthetic_available(JsName::from("atomic_u8_field_test"), None);
    let plan = crate::lower::fuse::plan_raw(&func, None, &interns.types, &interns, &opts);
    let _plans_1 = crate::lower::WholeProgramPlans {
        byte_views: ByteViewPlan::RawByteDerefs,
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

    let js_cxchg = jsast::expr_to_string(
        &cx.raw_view_for(
            Some(ValueId(1)),
            &Root::Value(ValueId(0)),
            &path_state,
            true,
        )
        .expect("raw_view_for atomic cxchg"),
    );
    assert!(
        !js_cxchg.contains("__rt.field_ptr(") && js_cxchg.contains("$o: \"state\""),
        "atomic-only u8 field raw view must elide field_ptr under RawByteDerefs: {js_cxchg}"
    );

    let js_load = jsast::expr_to_string(
        &cx.raw_view_for(
            Some(ValueId(5)),
            &Root::Value(ValueId(0)),
            &path_state,
            false,
        )
        .expect("raw_view_for atomic load"),
    );
    assert!(
        !js_load.contains("__rt.field_ptr(") && js_load.contains("$o: \"state\""),
        "atomic-only u8 field load raw view must elide field_ptr: {js_load}"
    );
}

const AU_USIZE: TypeId = TypeId(1);
const AU_UNIT: TypeId = TypeId(2);
const AU_ALIGN4: TypeId = TypeId(3);
const AU_UC_ALIGN4: TypeId = TypeId(4);
const AU_ATOMIC: TypeId = TypeId(5);
const AU_ARC: TypeId = TypeId(6);
const AU_REF_ATOMIC: TypeId = TypeId(7);
const AU_PTR_ARC: TypeId = TypeId(8);
const AU_PTR_UC: TypeId = TypeId(9);
const AU_PTR_ALIGN4: TypeId = TypeId(10);
const AU_PTR_USIZE: TypeId = TypeId(11);
const AU_MU_ATOMIC: TypeId = TypeId(12);
const AU_PTR_MU_ATOMIC: TypeId = TypeId(13);

struct AtomicUnboxFixture {
    interns: Interns,
    s_xsub: StrId,
    s_store: StrId,
    opts: Opts,
    heap: HeapPlan,
}

fn atomic_unbox_fixture() -> AtomicUnboxFixture {
    let mut interns = Interns::new();
    let s_align = interns.intern_str("Align4");
    let s_uc = interns.intern_str("UnsafeCell");
    let s_atomic = interns.intern_str("AtomicUsize");
    let s_arc = interns.intern_str("ArcInner");
    let s_mu = interns.intern_str("MaybeUninit");
    let s_v = interns.intern_str("v");
    let s_strong = interns.intern_str("strong");
    let s_weak = interns.intern_str("weak");
    let s_xsub = interns.intern_str("atomic_xsub_release");
    let s_store = interns.intern_str("atomic_store_release");

    let sized = |sz: u64, al: u64| LayoutFacts::sized(sz, NonZeroU64::new(al).unwrap());
    interns.intern_type(TypeDescriptor {
        id: AU_USIZE,
        name: None,
        kind: TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        layout: sized(4, 4),
        js: JsFacts {
            shape: mires_object::jir::types::JsShape::Int(IntFacts {
                signed: false,
                width: IntWidth::W32,
            }),
            ..plain_js(AU_USIZE, false)
        },
    });
    interns.intern_type(TypeDescriptor {
        id: AU_UNIT,
        name: None,
        kind: TypeKind::Tuple(Vec::new()),
        layout: LayoutFacts::zst(),
        js: plain_js(AU_UNIT, false),
    });

    let align_fields = vec![FieldDescriptor {
        key: FieldKey::Index(0),
        ty: AU_USIZE,
        offset: 0,
    }];
    interns.intern_type(TypeDescriptor {
        id: AU_ALIGN4,
        name: Some(s_align),
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 1,
            },
            args: vec![AU_USIZE],
            abi: mires_object::jir::types::NominalAbi::Rust,
            boundary: mires_object::jir::types::PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Struct {
                name: s_align,
                fields: mires_object::index_vec::IndexVec::from(align_fields),
                meta: mires_object::jir::types::StructMeta::default(),
            },
        },
        layout: sized(4, 4),
        js: JsFacts {
            shape: mires_object::jir::types::JsShape::Plain,
            ..plain_js(AU_ALIGN4, true)
        },
    });

    interns.intern_type(TypeDescriptor {
        id: AU_UC_ALIGN4,
        name: Some(s_uc),
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 2,
            },
            args: vec![AU_ALIGN4],
            abi: mires_object::jir::types::NominalAbi::Rust,
            boundary: mires_object::jir::types::PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Struct {
                name: s_uc,
                fields: mires_object::index_vec::IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Transparent,
                    ty: AU_ALIGN4,
                    offset: 0,
                }]),
                meta: mires_object::jir::types::StructMeta::default(),
            },
        },
        layout: sized(4, 4),
        js: JsFacts {
            transparent: Some(TransparentField {
                field: mires_object::jir::types::FieldIdx(0),
                ty: AU_ALIGN4,
            }),
            ..plain_js(AU_ALIGN4, true)
        },
    });

    let atomic_fields = vec![FieldDescriptor {
        key: FieldKey::Name(s_v),
        ty: AU_UC_ALIGN4,
        offset: 0,
    }];
    interns.intern_type(TypeDescriptor {
        id: AU_ATOMIC,
        name: Some(s_atomic),
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 3,
            },
            args: Vec::new(),
            abi: mires_object::jir::types::NominalAbi::Rust,
            boundary: mires_object::jir::types::PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Struct {
                name: s_atomic,
                fields: mires_object::index_vec::IndexVec::from(atomic_fields),
                meta: mires_object::jir::types::StructMeta::default(),
            },
        },
        layout: sized(4, 4),
        js: JsFacts {
            shape: mires_object::jir::types::JsShape::Plain,
            ..plain_js(AU_ATOMIC, true)
        },
    });

    let arc_fields = vec![
        FieldDescriptor {
            key: FieldKey::Name(s_strong),
            ty: AU_ATOMIC,
            offset: 0,
        },
        FieldDescriptor {
            key: FieldKey::Name(s_weak),
            ty: AU_ATOMIC,
            offset: 4,
        },
    ];
    interns.intern_type(TypeDescriptor {
        id: AU_ARC,
        name: Some(s_arc),
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 4,
            },
            args: Vec::new(),
            abi: mires_object::jir::types::NominalAbi::Rust,
            boundary: mires_object::jir::types::PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Struct {
                name: s_arc,
                fields: mires_object::index_vec::IndexVec::from(arc_fields),
                meta: mires_object::jir::types::StructMeta::default(),
            },
        },
        layout: sized(8, 4),
        js: JsFacts {
            shape: mires_object::jir::types::JsShape::Plain,
            ..plain_js(AU_ARC, true)
        },
    });

    interns.intern_type(TypeDescriptor {
        id: AU_MU_ATOMIC,
        name: Some(s_mu),
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 5,
            },
            args: vec![AU_ATOMIC],
            abi: mires_object::jir::types::NominalAbi::Rust,
            boundary: mires_object::jir::types::PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Union {
                name: s_mu,
                fields: mires_object::index_vec::IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Transparent,
                    ty: AU_ATOMIC,
                    offset: 0,
                }]),
                opaque: false,
            },
        },
        layout: sized(4, 4),
        js: JsFacts {
            crosses_transparent_union: true,
            transparent: Some(TransparentField {
                field: mires_object::jir::types::FieldIdx(0),
                ty: AU_ATOMIC,
            }),
            ..plain_js(AU_ATOMIC, true)
        },
    });

    intern_atomic_unbox_ptrs(&mut interns);

    AtomicUnboxFixture {
        interns,
        s_xsub,
        s_store,
        opts: Opts::for_profile(Profile::ReleaseSpeed),
        heap: HeapPlan::default(),
    }
}

fn intern_atomic_unbox_ptrs(interns: &mut Interns) {
    let sized = |sz: u64, al: u64| LayoutFacts::sized(sz, NonZeroU64::new(al).unwrap());
    for (id, kind, pf) in [
        (
            AU_REF_ATOMIC,
            TypeKind::Reference {
                pointee: AU_ATOMIC,
                mutable: false,
            },
            PointerForm::Thin,
        ),
        (
            AU_PTR_ARC,
            TypeKind::RawPointer {
                pointee: AU_ARC,
                mutable: true,
            },
            PointerForm::Slot,
        ),
        (
            AU_PTR_UC,
            TypeKind::RawPointer {
                pointee: AU_UC_ALIGN4,
                mutable: true,
            },
            PointerForm::Slot,
        ),
        (
            AU_PTR_ALIGN4,
            TypeKind::RawPointer {
                pointee: AU_ALIGN4,
                mutable: true,
            },
            PointerForm::Slot,
        ),
        (
            AU_PTR_USIZE,
            TypeKind::RawPointer {
                pointee: AU_USIZE,
                mutable: true,
            },
            PointerForm::Slot,
        ),
        (
            AU_PTR_MU_ATOMIC,
            TypeKind::RawPointer {
                pointee: AU_MU_ATOMIC,
                mutable: true,
            },
            PointerForm::Slot,
        ),
    ] {
        interns.intern_type(TypeDescriptor {
            id,
            name: None,
            kind,
            layout: sized(4, 4),
            js: JsFacts {
                shape: mires_object::jir::types::JsShape::Pointer(pf),
                ..plain_js(id, false)
            },
        });
    }
}

struct AtomicCase {
    name: &'static str,
    arg_ty: TypeId,
    path: Vec<Proj>,
    intr_name: StrId,
    is_store: bool,
    extra_use: bool,
}

fn lower_atomic_case(fix: &AtomicUnboxFixture, case: AtomicCase) -> String {
    let mut values = vec![
        vdef(case.arg_ty),   // 0: ptr/ref
        vdef(AU_USIZE),      // 1: val
        vdef(AU_PTR_UC),     // 2: RawView
        vdef(AU_PTR_ALIGN4), // 3: Cast(UnsafeCell -> Align4)
        vdef(AU_PTR_USIZE),  // 4: Cast(Align4 -> usize)
    ];
    let mut ops = vec![
        mk_op(
            Some(2),
            OpKind::RawView {
                root: Root::Value(ValueId(0)),
                path: case.path,
                mutable: true,
            },
        ),
        mk_op(
            Some(3),
            OpKind::Cast {
                kind: CastKind::PtrToPtr,
                v: ValueId(2),
                from: AU_PTR_UC,
                to: AU_PTR_ALIGN4,
            },
        ),
        mk_op(
            Some(4),
            OpKind::Cast {
                kind: CastKind::PtrToPtr,
                v: ValueId(3),
                from: AU_PTR_ALIGN4,
                to: AU_PTR_USIZE,
            },
        ),
    ];
    if case.extra_use {
        values.push(vdef(AU_PTR_ALIGN4)); // 5: duplicate cast making RawView multi-use
        ops.push(mk_op(
            Some(5),
            OpKind::Cast {
                kind: CastKind::PtrToPtr,
                v: ValueId(2),
                from: AU_PTR_UC,
                to: AU_PTR_ALIGN4,
            },
        ));
    }
    let ret_val = if case.is_store {
        ops.push(mk_op(
            None,
            OpKind::Intrinsic {
                name: case.intr_name,
                types: vec![AU_USIZE],
                fallback: None,
                args: vec![ValueId(4), ValueId(1)],
                track_caller: CallerLocation::None,
            },
        ));
        None
    } else {
        let r_idx = values.len() as u32;
        values.push(vdef(AU_USIZE));
        ops.push(mk_op(
            Some(r_idx),
            OpKind::Intrinsic {
                name: case.intr_name,
                types: vec![AU_USIZE],
                fallback: None,
                args: vec![ValueId(4), ValueId(1)],
                track_caller: CallerLocation::None,
            },
        ));
        Some(ValueId(r_idx))
    };
    let func = Func {
        item: ItemId {
            definition: DefinitionId {
                crate_id: 7,
                local_hash: 1,
            },
            instantiation: 0,
        },
        sig: Signature {
            arguments: vec![case.arg_ty, AU_USIZE],
            result: if case.is_store { AU_UNIT } else { AU_USIZE },
            abi: AbiSignature {
                parameters: 2,
                ..AbiSignature::default()
            },
        },
        cells: IndexVec::new(),
        values: IndexVec::from(values),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![ValueId(0), ValueId(1)],
            plain_ops: ops,
            term: RTerm::Return(ret_val),
        }]),
    };
    lower_release_func(case.name, &func, &fix.interns, &fix.opts, &fix.heap)
}

#[test]
fn raw_view_atomic_single_field_unboxing_positive_and_fail_closed() {
    let fix = atomic_unbox_fixture();

    // Positive 1: `&AtomicUsize` -> `(*self).v` -> `atomic_store_release` (safe Reference root!)
    let js_ref_store = lower_atomic_case(
        &fix,
        AtomicCase {
            name: "atomic_ref_store",
            arg_ty: AU_REF_ATOMIC,
            path: vec![
                Proj::Deref,
                Proj::Field {
                    field: 0,
                    ty: AU_UC_ALIGN4,
                },
            ],
            intr_name: fix.s_store,
            is_store: true,
            extra_use: false,
        },
    );
    assert!(
        !js_ref_store.contains("_track_field")
            && !js_ref_store.contains("pod_elem_view")
            && !js_ref_store.contains("$bo")
            && !js_ref_store.contains("$pr")
            && !js_ref_store.contains("typeof")
            && !js_ref_store.contains("__rt.box(")
            && js_ref_store.contains("[0]"),
        "&AtomicUsize store must lower directly to .v[0] without tracking, checks, or proxies:\n{js_ref_store}"
    );

    // Positive 2: `*mut ArcInner` -> `(*ptr).weak.v` -> `atomic_xsub_release` (RMW on raw ptr!)
    let js_arc_sub = lower_atomic_case(
        &fix,
        AtomicCase {
            name: "weak_drop_sub",
            arg_ty: AU_PTR_ARC,
            path: vec![
                Proj::Deref,
                Proj::Field {
                    field: 1,
                    ty: AU_ATOMIC,
                },
                Proj::Field {
                    field: 0,
                    ty: AU_UC_ALIGN4,
                },
            ],
            intr_name: fix.s_xsub,
            is_store: false,
            extra_use: false,
        },
    );
    assert!(
        !js_arc_sub.contains("_track_field")
            && !js_arc_sub.contains("pod_elem_view")
            && !js_arc_sub.contains("$bo")
            && !js_arc_sub.contains("$pr")
            && !js_arc_sub.contains("typeof")
            && !js_arc_sub.contains("__rt.box(")
            && js_arc_sub.contains("[0]"),
        "(*arc_inner).weak.v RMW atomic_xsub must lower directly to .weak.v[0]:\n{js_arc_sub}"
    );

    // Negative 1: `*mut ArcInner` -> `(*ptr).weak.v` -> pure `atomic_store_release` on raw ptr
    // MUST fail closed (could initialize an uninit allocation shell).
    let js_raw_store = lower_atomic_case(
        &fix,
        AtomicCase {
            name: "raw_arc_store",
            arg_ty: AU_PTR_ARC,
            path: vec![
                Proj::Deref,
                Proj::Field {
                    field: 1,
                    ty: AU_ATOMIC,
                },
                Proj::Field {
                    field: 0,
                    ty: AU_UC_ALIGN4,
                },
            ],
            intr_name: fix.s_store,
            is_store: true,
            extra_use: false,
        },
    );
    assert!(
        js_raw_store.contains("typeof") && js_raw_store.contains("$f: 1"),
        "pure atomic_store through raw pointer MUST fail closed and retain is_obj + owned_field_slot fallback:\n{js_raw_store}"
    );

    // Negative 2: `*mut MaybeUninit<AtomicUsize>` path crosses transparent union -> MUST fail closed!
    let js_mu_sub = lower_atomic_case(
        &fix,
        AtomicCase {
            name: "mu_sub",
            arg_ty: AU_PTR_MU_ATOMIC,
            path: vec![
                Proj::Deref,
                Proj::Field {
                    field: 0,
                    ty: AU_UC_ALIGN4,
                },
            ],
            intr_name: fix.s_xsub,
            is_store: false,
            extra_use: false,
        },
    );
    assert!(
        js_mu_sub.contains("typeof"),
        "RawView crossing MaybeUninit transparent union MUST fail closed:\n{js_mu_sub}"
    );

    // Negative 3: multi-use `RawView` -> MUST fail closed (never emit runtime `__rt.box`)!
    let js_multi = lower_atomic_case(
        &fix,
        AtomicCase {
            name: "multi_use_atomic",
            arg_ty: AU_REF_ATOMIC,
            path: vec![
                Proj::Deref,
                Proj::Field {
                    field: 0,
                    ty: AU_UC_ALIGN4,
                },
            ],
            intr_name: fix.s_xsub,
            is_store: false,
            extra_use: true,
        },
    );
    assert!(
        !js_multi.contains("__rt.box("),
        "multi-use RawView MUST NOT emit runtime __rt.box:\n{js_multi}"
    );
}
