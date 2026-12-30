use super::boxes::{scan_func_for_boxes, BoxScanAcc};
use super::*;
use mires_jir_ssa::repr::{
    BlockTarget, Carrier, Func, Op, RBlock, RBlockId, RCallee, RTerm, Root, ValueDef, ValueId,
};
use mires_object::index_vec::IndexVec;
use mires_object::jir::origin::{CallerLocation, OriginId};
use mires_object::jir::semantic::{
    AbiSignature, BinaryOp, Body, BodySemantic, ConstTree, DefinitionId, FnBody, ItemId, Signature,
    StandardOperation,
};
use mires_object::jir::types::{
    AdtKind, DropKind, EnumMeta, EnumTagLayout, FieldDescriptor, FieldIdx, FieldKey, HeapAllocator,
    IntFacts, IntWidth, JsFacts, JsShape, LayoutFacts, NominalAbi, PinnedBoundary, PointerForm,
    SpecializedEnumRepr, StructBoundaryKind, StructCandidate, StructMeta, TypeDescriptor,
    VariantDescriptor, VariantIdx, WireEnumRepr,
};
use mires_object::object::Linkage;

use crate::item::LinkJir;
use crate::opts::Profile;

fn make_desc(id: u128, kind: TypeKind, size: u64, is_indirect: bool) -> TypeDescriptor {
    let id = TypeId(id);
    let mut js = JsFacts::plain(id);
    js.is_indirect = is_indirect;
    js.needs_clone = is_indirect;
    if let TypeKind::Integer { signed, width } = kind {
        js.shape = JsShape::Int(IntFacts { signed, width });
    }
    TypeDescriptor {
        id,
        name: None,
        kind,
        layout: LayoutFacts::sized(size, std::num::NonZeroU64::new(size.max(1)).unwrap()),
        js,
    }
}

fn make_item(
    name: &str,
    debug_path: &str,
    kind: ItemKind,
    root: bool,
    provider: AllocatorProvider,
    interns: Option<Interns>,
    semantic: BodySemantic,
) -> LinkItem {
    let linkage = if root {
        Linkage::rooted(name.into())
    } else {
        Linkage::internal()
    };
    let jir = if let Some(interns) = interns {
        let body = Body::Function(FnBody {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 1,
                },
                instantiation: 1,
            },
            locals: IndexVec::new(),
            blocks: IndexVec::new(),
            semantic,
            signature: Signature {
                arguments: Vec::new(),
                result: TypeId(1),
                abi: AbiSignature::default(),
            },
        });
        let summary = crate::jir::summary::ItemSummary::synthetic_available(
            JsName::from(name),
            Some(body.item()),
        )
        .with_kind(kind)
        .with_linkage(linkage.clone());
        LinkJir::from_decoded(
            summary,
            body,
            crate::jir::origin::OriginTable::empty(crate::jir::interns::StrId(0)),
            std::sync::Arc::new(interns),
        )
    } else {
        LinkJir::default()
    };
    LinkItem {
        name: JsName::new(name.to_owned()),
        kind,
        crate_name: "test".to_owned(),
        debug_path: debug_path.to_owned(),
        js: String::new(),
        refs: BTreeSet::new(),
        zombies: Vec::new(),
        linkage,
        synthesized: None,
        map: Default::default(),
        dts: None,
        optimization: Default::default(),
        allocator_provider: provider,
        jir,
    }
}

fn empty_func(item_id: u64, ops: Vec<Op>, values: Vec<ValueDef>) -> Func {
    Func {
        item: ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: item_id,
            },
            instantiation: 1,
        },
        sig: Signature {
            arguments: Vec::new(),
            result: TypeId(1),
            abi: AbiSignature::default(),
        },
        cells: IndexVec::new(),
        values: IndexVec::from(values),
        blocks: IndexVec::from(vec![RBlock {
            params: Vec::new(),
            plain_ops: ops,
            term: RTerm::Return(None),
        }]),
    }
}

#[test]
fn typed_heap_plan_gates_profile_allocator_and_two_colour_rc_reachability() {
    let mut interns = Interns::new();
    let hook_sym = interns.intern_str("alloc$alloc$mires_typed_alloc$h1");
    let rc_sym = interns.intern_str("alloc$rc$allocate_for_layout$h2");
    let raw_alloc_sym = interns.intern_str("_RNvCs1_7___rustc12___rust_alloc");

    let unit_ty = TypeId(1);
    interns
        .types
        .insert(make_desc(1, TypeKind::Tuple(Vec::new()), 0, false));

    // Root calls typed-heap hook (skipped under Tier A) AND `alloc::rc::allocate_for_layout`
    // (RC-coloured), which calls `__rust_alloc`.
    let root_func = empty_func(
        1,
        vec![
            Op {
                result: None,
                origin: OriginId(0),
                kind: OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 2,
                                local_hash: 10,
                            },
                            instantiation: 1,
                        },
                        link_name: hook_sym,
                    },
                    args: Vec::new(),
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::TypedAlloc),
                },
            },
            Op {
                result: None,
                origin: OriginId(0),
                kind: OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 2,
                                local_hash: 11,
                            },
                            instantiation: 1,
                        },
                        link_name: rc_sym,
                    },
                    args: Vec::new(),
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
            },
        ],
        vec![ValueDef {
            ty: unit_ty,
            origin: OriginId(0),
            carrier: Carrier::Baseline,
        }],
    );
    let rc_func = empty_func(
        2,
        vec![Op {
            result: None,
            origin: OriginId(0),
            kind: OpKind::Call {
                callee: RCallee::Foreign {
                    definition: DefinitionId {
                        crate_id: 3,
                        local_hash: 1,
                    },
                    symbol: raw_alloc_sym,
                },
                args: Vec::new(),
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
        }],
        Vec::new(),
    );
    let hook_func = empty_func(
        3,
        vec![Op {
            result: None,
            origin: OriginId(0),
            kind: OpKind::Call {
                callee: RCallee::Foreign {
                    definition: DefinitionId {
                        crate_id: 3,
                        local_hash: 1,
                    },
                    symbol: raw_alloc_sym,
                },
                args: Vec::new(),
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
        }],
        Vec::new(),
    );

    let mut table = BTreeMap::new();
    let root_name = JsName::new("entry".to_owned());
    let rc_name = JsName::new("alloc$rc$allocate_for_layout$h2".to_owned());
    let hook_name = JsName::new("alloc$alloc$mires_typed_alloc$h1".to_owned());
    let alloc_name = JsName::new("_RNvCs1_7___rustc12___rust_alloc".to_owned());

    table.insert(
        root_name.clone(),
        make_item(
            "entry",
            "app::entry",
            ItemKind::Fn,
            true,
            AllocatorProvider::Default,
            Some(interns.clone()),
            BodySemantic::Ordinary,
        ),
    );
    table.insert(
        rc_name.clone(),
        make_item(
            "alloc$rc$allocate_for_layout$h2",
            "alloc::rc::Rc::allocate_for_layout",
            ItemKind::Fn,
            false,
            AllocatorProvider::Default,
            Some(interns.clone()),
            BodySemantic::Ordinary,
        ),
    );
    table.insert(
        hook_name.clone(),
        make_item(
            "alloc$alloc$mires_typed_alloc$h1",
            "alloc::alloc::mires_typed_alloc",
            ItemKind::Fn,
            false,
            AllocatorProvider::Default,
            Some(interns),
            BodySemantic::Standard(StandardOperation::TypedAlloc),
        ),
    );
    table.insert(
        alloc_name,
        make_item(
            "_RNvCs1_7___rustc12___rust_alloc",
            "__rustc::__rust_alloc",
            ItemKind::Alloc,
            false,
            AllocatorProvider::Default,
            None,
            BodySemantic::Ordinary,
        ),
    );

    let mut funcs = BTreeMap::new();
    funcs.insert(root_name, Ok(root_func));
    funcs.insert(rc_name, Ok(rc_func));
    funcs.insert(hook_name, Ok(hook_func));

    let native = BTreeMap::new();
    let bv_clean = ByteViewPlan::proxy_free_elide_scalar();
    let speed_opts = crate::opts::Opts::default()
        .with_optimized()
        .with_profile(Some(Profile::ReleaseSpeed));
    let plan = analyze_reachable(&table, &funcs, &native, &speed_opts, bv_clean);
    assert!(plan.typed_heap_enabled());
    assert!(plan.raw_alloc_reachable());
    assert!(
        !plan.non_rc_raw_alloc_reachable(),
        "RC-only raw alloc must leave non_rc_raw_alloc_reachable false"
    );
    assert!(!plan.any_boxed());

    // ReleaseSize also uses Gen-2 universal Tier A when optimized; OptimizerMode::Off disables
    // Tier A even if a release profile is set (`js-profile=release-speed js-opt=off`).
    let size_opts = crate::opts::Opts::default()
        .with_optimized()
        .with_profile(Some(Profile::ReleaseSize));
    let size_plan = analyze_reachable(&table, &funcs, &native, &size_opts, bv_clean);
    assert!(size_plan.typed_heap_enabled());
    assert!(!size_plan.non_rc_raw_alloc_reachable());

    let dev_opts = crate::opts::Opts::default().with_profile(Some(Profile::Dev));
    let dev_plan = analyze_reachable(&table, &funcs, &native, &dev_opts, bv_clean);
    assert!(!dev_plan.typed_heap_enabled());
    assert!(dev_plan.non_rc_raw_alloc_reachable());

    let opt_off_speed_opts = crate::opts::Opts::default().with_profile(Some(Profile::ReleaseSpeed));
    let opt_off_plan = analyze_reachable(&table, &funcs, &native, &opt_off_speed_opts, bv_clean);
    assert!(!opt_off_plan.typed_heap_enabled());
    assert!(opt_off_plan.non_rc_raw_alloc_reachable());

    // Scalar byte views / raw_byte_derefs WITHOUT Tier-A-incompatible byte-to-non-scalar
    // retypes keep Tier A enabled when optimized.
    let bv_dirty = ByteViewPlan::RawByteDerefs;
    let dirty_plan = analyze_reachable(&table, &funcs, &native, &speed_opts, bv_dirty);
    assert!(dirty_plan.typed_heap_enabled());
    assert!(dirty_plan.native_vec_enabled());
}

#[test]
fn box_tracking_distinguishes_raw_viewed_adt_from_plain_adt_and_array() {
    let mut interns = Interns::new();
    let x_key = interns.intern_str("x");
    let u32_ty = TypeId(10);
    interns.types.insert(make_desc(
        10,
        TypeKind::Integer {
            signed: false,
            width: mires_object::jir::types::IntWidth::W32,
        },
        4,
        false,
    ));

    let def_boxed = DefinitionId {
        crate_id: 9,
        local_hash: 1,
    };
    let def_plain = DefinitionId {
        crate_id: 9,
        local_hash: 2,
    };
    let boxed_adt = TypeId(20);
    let plain_adt = TypeId(21);
    let arr_ty = TypeId(22);
    let raw_boxed_ty = TypeId(30);
    let raw_arr_ty = TypeId(31);

    let field = FieldDescriptor {
        key: FieldKey::Name(x_key),
        ty: u32_ty,
        offset: 0,
    };
    interns.types.insert(make_desc(
        20,
        TypeKind::Adt {
            def: def_boxed,
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: x_key,
                fields: IndexVec::from(vec![field.clone()]),
                meta: StructMeta::default(),
            },
        },
        4,
        true,
    ));
    interns.types.insert(make_desc(
        21,
        TypeKind::Adt {
            def: def_plain,
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: x_key,
                fields: IndexVec::from(vec![field]),
                meta: StructMeta::default(),
            },
        },
        4,
        true,
    ));
    interns.types.insert(make_desc(
        22,
        TypeKind::Array {
            element: u32_ty,
            length: 2,
        },
        8,
        true,
    ));
    let mut rp_boxed = make_desc(
        30,
        TypeKind::RawPointer {
            pointee: boxed_adt,
            mutable: false,
        },
        4,
        false,
    );
    rp_boxed.js.shape = JsShape::Pointer(PointerForm::Slot);
    interns.types.insert(rp_boxed);
    let mut rp_arr = make_desc(
        31,
        TypeKind::RawPointer {
            pointee: arr_ty,
            mutable: false,
        },
        4,
        false,
    );
    rp_arr.js.shape = JsShape::Pointer(PointerForm::Slot);
    interns.types.insert(rp_arr);

    let func = empty_func(
        1,
        vec![
            Op {
                result: Some(ValueId(0)),
                origin: OriginId(0),
                kind: OpKind::RawView {
                    root: Root::Value(ValueId(2)),
                    path: Vec::new(),
                    mutable: false,
                },
            },
            Op {
                result: Some(ValueId(1)),
                origin: OriginId(0),
                kind: OpKind::RawView {
                    root: Root::Value(ValueId(3)),
                    path: Vec::new(),
                    mutable: false,
                },
            },
        ],
        vec![
            ValueDef {
                ty: raw_boxed_ty,
                origin: OriginId(0),
                carrier: Carrier::Baseline,
            },
            ValueDef {
                ty: raw_arr_ty,
                origin: OriginId(0),
                carrier: Carrier::Baseline,
            },
            ValueDef {
                ty: boxed_adt,
                origin: OriginId(0),
                carrier: Carrier::Baseline,
            },
            ValueDef {
                ty: arr_ty,
                origin: OriginId(0),
                carrier: Carrier::Baseline,
            },
        ],
    );

    let mut acc = BoxScanAcc::default();
    scan_func_for_boxes(&func, &interns.types, &interns, false, &mut acc);
    let plan = HeapPlan {
        typed_heap_mode: TypedHeapMode::Unregistered,
        flags: HeapPlanFlags::empty(),
        raw_alloc_reach: RawAllocReach::None,
        boxed_defs: TrackedSet::from_parts(acc.boxed.all_adts_boxed, acc.boxed.boxed_defs),
        boxed_non_adt_keys: TrackedSet::from_parts(
            acc.boxed.all_non_adt_boxed,
            acc.boxed.boxed_non_adt_keys,
        ),
        raw_field_projected_defs: acc.raw_field_projected.boxed_defs,
        raw_field_projected_non_adt_keys: acc.raw_field_projected.boxed_non_adt_keys,
        slot_mutated_boxed_defs: BTreeSet::new(),
        smi_u32_fields: BTreeSet::new(),
        split_i64_fields: BTreeSet::new(),
        packed_arr_vec_types: BTreeSet::new(),
        smi_arr_vec_types: BTreeSet::new(),
        bare_arr_vec_types: BTreeSet::new(),
        unboxed_box_types: BTreeSet::new(),
        identity_free_array_params: BTreeMap::new(),
        addr_free_ref_params: AddrFreeRefParams::default(),
        unsize_vtables: BTreeMap::new(),
        std_crate_ids: BTreeSet::new(),
        observed_zst_fields: TrackedSet::empty(),
        world2_mode: World2Mode::Off,
        ext: Some(std::sync::Arc::new(HeapPlanExt::default())),
    };
    assert!(plan.needs_box_tracking(&interns.types, boxed_adt));
    assert!(!plan.needs_box_tracking(&interns.types, plain_adt));
    assert!(
        plan.boxed_non_adt_keys.is_empty(),
        "TypeKind::Array is not a _boxes slot pointee"
    );
}

#[test]
fn raw_view_on_boxed_cell_or_raw_ptr_does_not_mark_boxed_and_tuple_keys_isolate() {
    let mut interns = Interns::default();
    let u32_ty = TypeId(10);
    let u64_ty = TypeId(11);
    interns.types.insert(make_desc(
        10,
        TypeKind::Integer {
            signed: false,
            width: mires_object::jir::types::IntWidth::W32,
        },
        4,
        false,
    ));
    interns.types.insert(make_desc(
        11,
        TypeKind::Integer {
            signed: false,
            width: mires_object::jir::types::IntWidth::W64,
        },
        8,
        false,
    ));
    let x_key = interns.intern_str("x");
    let adt_def = DefinitionId {
        crate_id: 9,
        local_hash: 77,
    };
    let adt_ty = TypeId(20);
    interns.types.insert(make_desc(
        20,
        TypeKind::Adt {
            def: adt_def,
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: x_key,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Name(x_key),
                    ty: u32_ty,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
        },
        4,
        true,
    ));
    let mut raw_adt = make_desc(
        21,
        TypeKind::RawPointer {
            pointee: adt_ty,
            mutable: true,
        },
        4,
        false,
    );
    raw_adt.js.shape = JsShape::Pointer(PointerForm::Slot);
    interns.types.insert(raw_adt);
    let raw_adt_ty = TypeId(21);

    let tup_a = TypeId(30);
    let tup_b = TypeId(31);
    interns.types.insert(make_desc(
        30,
        TypeKind::Tuple(vec![u32_ty, u32_ty]),
        8,
        true,
    ));
    interns.types.insert(make_desc(
        31,
        TypeKind::Tuple(vec![u64_ty, u32_ty]),
        16,
        true,
    ));
    let mut raw_tup_a = make_desc(
        32,
        TypeKind::RawPointer {
            pointee: tup_a,
            mutable: false,
        },
        4,
        false,
    );
    raw_tup_a.js.shape = JsShape::Pointer(PointerForm::Slot);
    interns.types.insert(raw_tup_a);

    // 1. RawView on a boxed cell or deref of a raw slot pointer must NOT mark `adt_ty`.
    let mut func = empty_func(
        2,
        vec![
            Op {
                result: Some(ValueId(0)),
                origin: OriginId(0),
                kind: OpKind::RawView {
                    root: Root::Cell(mires_jir_ssa::repr::CellId(0)),
                    path: Vec::new(),
                    mutable: true,
                },
            },
            Op {
                result: Some(ValueId(1)),
                origin: OriginId(0),
                kind: OpKind::RawView {
                    root: Root::Value(ValueId(0)),
                    path: vec![Proj::Deref],
                    mutable: true,
                },
            },
            // 2. RawView on bare SSA `tup_a` marks ONLY `tup_a`'s structural key, not `tup_b`.
            Op {
                result: Some(ValueId(2)),
                origin: OriginId(0),
                kind: OpKind::RawView {
                    root: Root::Value(ValueId(3)),
                    path: Vec::new(),
                    mutable: false,
                },
            },
        ],
        vec![
            ValueDef {
                ty: raw_adt_ty,
                origin: OriginId(0),
                carrier: Carrier::Baseline,
            },
            ValueDef {
                ty: raw_adt_ty,
                origin: OriginId(0),
                carrier: Carrier::Baseline,
            },
            ValueDef {
                ty: TypeId(32),
                origin: OriginId(0),
                carrier: Carrier::Baseline,
            },
            ValueDef {
                ty: tup_a,
                origin: OriginId(0),
                carrier: Carrier::Baseline,
            },
        ],
    );
    func.cells.push(mires_jir_ssa::repr::CellDef {
        ty: adt_ty,
        boxed: true,
        preserve_identity: false,
        origin: OriginId(0),
    });

    let mut acc = BoxScanAcc::default();
    scan_func_for_boxes(&func, &interns.types, &interns, false, &mut acc);
    let plan = HeapPlan {
        typed_heap_mode: TypedHeapMode::Unregistered,
        flags: HeapPlanFlags::empty(),
        raw_alloc_reach: RawAllocReach::None,
        boxed_defs: TrackedSet::from_parts(acc.boxed.all_adts_boxed, acc.boxed.boxed_defs),
        boxed_non_adt_keys: TrackedSet::from_parts(
            acc.boxed.all_non_adt_boxed,
            acc.boxed.boxed_non_adt_keys,
        ),
        raw_field_projected_defs: acc.raw_field_projected.boxed_defs,
        raw_field_projected_non_adt_keys: acc.raw_field_projected.boxed_non_adt_keys,
        slot_mutated_boxed_defs: BTreeSet::new(),
        smi_u32_fields: BTreeSet::new(),
        split_i64_fields: BTreeSet::new(),
        packed_arr_vec_types: BTreeSet::new(),
        smi_arr_vec_types: BTreeSet::new(),
        bare_arr_vec_types: BTreeSet::new(),
        unboxed_box_types: BTreeSet::new(),
        identity_free_array_params: BTreeMap::new(),
        addr_free_ref_params: AddrFreeRefParams::default(),
        unsize_vtables: BTreeMap::new(),
        std_crate_ids: BTreeSet::new(),
        observed_zst_fields: TrackedSet::empty(),
        world2_mode: World2Mode::Off,
        ext: Some(std::sync::Arc::new(HeapPlanExt::default())),
    };
    assert!(
        !plan.needs_box_tracking(&interns.types, adt_ty),
        "boxed cell and raw pointer deref RawViews never call __rt.box"
    );
    assert!(plan.needs_box_tracking(&interns.types, tup_a));
    assert!(
        !plan.needs_box_tracking(&interns.types, tup_b),
        "distinct tuple shapes must stay isolated in boxed_non_adt_keys"
    );
}

#[test]
fn packed_arr_vec_analysis_admits_clean_obj_vec_and_disqualifies_raw_cap_len_const() {
    let mut interns = Interns::new();
    let len_key = interns.intern_str("len");
    let x_key = interns.intern_str("x");
    let hook_sym = interns.intern_str("alloc$vec$mires_vec_hook$h1");

    let unit_ty = TypeId(1);
    let u32_ty = TypeId(2);
    let usize_ty = TypeId(3);
    let bool_ty = TypeId(4);
    interns
        .types
        .insert(make_desc(1, TypeKind::Tuple(Vec::new()), 0, false));
    interns.types.insert(make_desc(
        2,
        TypeKind::Integer {
            signed: false,
            width: mires_object::jir::types::IntWidth::W32,
        },
        4,
        false,
    ));
    interns.types.insert(make_desc(
        3,
        TypeKind::Integer {
            signed: false,
            width: mires_object::jir::types::IntWidth::W32,
        },
        4,
        false,
    ));
    interns.types.insert(make_desc(4, TypeKind::Bool, 1, false));

    let mk_obj = |interns: &mut Interns, id: u128, hash: u64| {
        interns.types.insert(make_desc(
            id,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 7,
                    local_hash: hash,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: x_key,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(x_key),
                        ty: u32_ty,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            8,
            true,
        ));
        TypeId(id)
    };
    let obj_clean = mk_obj(&mut interns, 10, 1);
    let obj_cap = mk_obj(&mut interns, 11, 2);
    let obj_ptr = mk_obj(&mut interns, 12, 3);
    let obj_setlen = mk_obj(&mut interns, 13, 4);
    let obj_const = mk_obj(&mut interns, 14, 5);

    let mk_vec = |interns: &mut Interns, vec_id: u128, ref_id: u128, elem: TypeId| {
        let mut desc = make_desc(
            vec_id,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 100,
                },
                args: vec![elem],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: len_key,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(len_key),
                        ty: usize_ty,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            12,
            true,
        );
        desc.struct_meta_mut().unwrap().candidate = StructCandidate::Vec(HeapAllocator::Global);
        interns.types.insert(desc);
        let mut rdesc = make_desc(
            ref_id,
            TypeKind::Reference {
                pointee: TypeId(vec_id),
                mutable: true,
            },
            4,
            false,
        );
        rdesc.js.shape = JsShape::Pointer(PointerForm::Thin);
        interns.types.insert(rdesc);
        (TypeId(vec_id), TypeId(ref_id))
    };

    let (vec_clean, ref_clean) = mk_vec(&mut interns, 20, 30, obj_clean);
    let (vec_cap, ref_cap) = mk_vec(&mut interns, 21, 31, obj_cap);
    let (vec_ptr, ref_ptr) = mk_vec(&mut interns, 22, 32, obj_ptr);
    let (vec_setlen, _ref_setlen) = mk_vec(&mut interns, 23, 33, obj_setlen);
    let (vec_const, _ref_const) = mk_vec(&mut interns, 24, 34, obj_const);
    let (vec_u32, _ref_u32) = mk_vec(&mut interns, 25, 35, u32_ty);
    let (vec_zst, _ref_zst) = mk_vec(&mut interns, 26, 36, unit_ty);

    let call_std = |res: Option<ValueId>, op: StandardOperation, args: Vec<ValueId>| Op {
        result: res,
        origin: OriginId(0),
        kind: OpKind::Call {
            callee: RCallee::Direct {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id: 2,
                        local_hash: 50,
                    },
                    instantiation: 1,
                },
                link_name: hook_sym,
            },
            args,
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Standard(op),
        },
    };

    // Values:
    // 0: vec_clean, 1: ref_clean, 2: obj_clean, 3: vec_cap, 4: ref_cap,
    // 5: vec_ptr, 6: ref_ptr, 7: vec_setlen, 8: usize_ty, 9: vec_const,
    // 10: vec_u32, 11: vec_zst, 12: bool_ty
    let values = vec![
        ValueDef {
            ty: vec_clean,
            origin: OriginId(0),
            carrier: Carrier::Baseline,
        },
        ValueDef {
            ty: ref_clean,
            origin: OriginId(0),
            carrier: Carrier::Baseline,
        },
        ValueDef {
            ty: obj_clean,
            origin: OriginId(0),
            carrier: Carrier::Baseline,
        },
        ValueDef {
            ty: vec_cap,
            origin: OriginId(0),
            carrier: Carrier::Baseline,
        },
        ValueDef {
            ty: ref_cap,
            origin: OriginId(0),
            carrier: Carrier::Baseline,
        },
        ValueDef {
            ty: vec_ptr,
            origin: OriginId(0),
            carrier: Carrier::Baseline,
        },
        ValueDef {
            ty: ref_ptr,
            origin: OriginId(0),
            carrier: Carrier::Baseline,
        },
        ValueDef {
            ty: vec_setlen,
            origin: OriginId(0),
            carrier: Carrier::Baseline,
        },
        ValueDef {
            ty: usize_ty,
            origin: OriginId(0),
            carrier: Carrier::Baseline,
        },
        ValueDef {
            ty: vec_const,
            origin: OriginId(0),
            carrier: Carrier::Baseline,
        },
        ValueDef {
            ty: vec_u32,
            origin: OriginId(0),
            carrier: Carrier::Baseline,
        },
        ValueDef {
            ty: vec_zst,
            origin: OriginId(0),
            carrier: Carrier::Baseline,
        },
        ValueDef {
            ty: bool_ty,
            origin: OriginId(0),
            carrier: Carrier::Baseline,
        },
    ];

    let ops = vec![
        // Clean vec: new, push, reserve, shrink_to -> stays packed!
        call_std(Some(ValueId(0)), StandardOperation::NativeVecNew, vec![]),
        call_std(
            None,
            StandardOperation::NativeVecPush,
            vec![ValueId(1), ValueId(2)],
        ),
        call_std(
            Some(ValueId(12)),
            StandardOperation::NativeVecTryReserve,
            vec![ValueId(1), ValueId(8), ValueId(8)],
        ),
        call_std(
            None,
            StandardOperation::NativeVecShrinkTo,
            vec![ValueId(1), ValueId(8)],
        ),
        // Cap-observed vec: disqualified
        call_std(Some(ValueId(3)), StandardOperation::NativeVecNew, vec![]),
        call_std(
            Some(ValueId(8)),
            StandardOperation::NativeVecCapacity,
            vec![ValueId(4)],
        ),
        // AsMutPtr vec: disqualified
        call_std(Some(ValueId(5)), StandardOperation::NativeVecNew, vec![]),
        call_std(None, StandardOperation::NativeVecAsMutPtr, vec![ValueId(6)]),
        // SetField(.len) vec: disqualified
        call_std(Some(ValueId(7)), StandardOperation::NativeVecNew, vec![]),
        Op {
            result: None,
            origin: OriginId(0),
            kind: OpKind::SetField {
                base: ValueId(7),
                variant: None,
                field: 0,
                v: ValueId(8),
            },
        },
        // Const vec: disqualified
        call_std(Some(ValueId(9)), StandardOperation::NativeVecNew, vec![]),
        Op {
            result: Some(ValueId(9)),
            origin: OriginId(0),
            kind: OpKind::Const(ConstTree::Unit),
        },
        // TypedArray & ZST vecs: never in packed_arr_vec_types
        call_std(Some(ValueId(10)), StandardOperation::NativeVecNew, vec![]),
        call_std(Some(ValueId(11)), StandardOperation::NativeVecNew, vec![]),
    ];

    let root_func = empty_func(1, ops, values);
    let mut table = BTreeMap::new();
    let root_name = JsName::new("entry".to_owned());
    table.insert(
        root_name.clone(),
        make_item(
            "entry",
            "app::entry",
            ItemKind::Fn,
            true,
            AllocatorProvider::Default,
            Some(interns.clone()),
            BodySemantic::Ordinary,
        ),
    );
    let mut funcs = BTreeMap::new();
    funcs.insert(root_name, Ok(root_func));

    let plan = analyze_reachable(
        &table,
        &funcs,
        &BTreeMap::new(),
        &crate::opts::Opts::default()
            .with_optimized()
            .with_profile(Some(Profile::ReleaseSpeed)),
        ByteViewPlan::proxy_free_elide_scalar(),
    );
    assert!(plan.native_vec_enabled());
    assert!(plan.is_packed_arr_vec(&interns.types, vec_clean));
    assert!(!plan.is_packed_arr_vec(&interns.types, vec_cap));
    assert!(!plan.is_packed_arr_vec(&interns.types, vec_ptr));
    assert!(!plan.is_packed_arr_vec(&interns.types, vec_setlen));
    assert!(!plan.is_packed_arr_vec(&interns.types, vec_const));
    assert!(!plan.is_packed_arr_vec(&interns.types, vec_u32));
    assert!(!plan.is_packed_arr_vec(&interns.types, vec_zst));
}

#[test]
fn non_rc_raw_dealloc_disables_typed_heap_for_unified_box_contract() {
    let mut interns = Interns::new();
    let hook_sym = interns.intern_str("alloc$alloc$mires_typed_alloc$h1");
    let user_sym = interns.intern_str("app$manual_dealloc$h2");
    let raw_dealloc_sym = interns.intern_str("_RNvCs1_7___rustc14___rust_dealloc");

    let unit_ty = TypeId(1);
    interns
        .types
        .insert(make_desc(1, TypeKind::Tuple(Vec::new()), 0, false));

    let root_func = empty_func(
        1,
        vec![
            Op {
                result: None,
                origin: OriginId(0),
                kind: OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 2,
                                local_hash: 10,
                            },
                            instantiation: 1,
                        },
                        link_name: hook_sym,
                    },
                    args: Vec::new(),
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::TypedAlloc),
                },
            },
            Op {
                result: None,
                origin: OriginId(0),
                kind: OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 1,
                                local_hash: 11,
                            },
                            instantiation: 1,
                        },
                        link_name: user_sym,
                    },
                    args: Vec::new(),
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
            },
        ],
        vec![ValueDef {
            ty: unit_ty,
            origin: OriginId(0),
            carrier: Carrier::Baseline,
        }],
    );
    let user_func = empty_func(
        2,
        vec![Op {
            result: None,
            origin: OriginId(0),
            kind: OpKind::Call {
                callee: RCallee::Foreign {
                    definition: DefinitionId {
                        crate_id: 3,
                        local_hash: 2,
                    },
                    symbol: raw_dealloc_sym,
                },
                args: Vec::new(),
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
        }],
        Vec::new(),
    );
    let hook_func = empty_func(3, Vec::new(), Vec::new());

    let mut table = BTreeMap::new();
    let root_name = JsName::new("entry".to_owned());
    let user_name = JsName::new("app$manual_dealloc$h2".to_owned());
    let hook_name = JsName::new("alloc$alloc$mires_typed_alloc$h1".to_owned());
    let dealloc_name = JsName::new("_RNvCs1_7___rustc14___rust_dealloc".to_owned());
    table.insert(
        root_name.clone(),
        make_item(
            "entry",
            "app::entry",
            ItemKind::Fn,
            true,
            AllocatorProvider::Default,
            Some(interns.clone()),
            BodySemantic::Ordinary,
        ),
    );
    table.insert(
        user_name.clone(),
        make_item(
            "app$manual_dealloc$h2",
            "app::manual_dealloc",
            ItemKind::Fn,
            false,
            AllocatorProvider::Default,
            Some(interns.clone()),
            BodySemantic::Ordinary,
        ),
    );
    table.insert(
        hook_name.clone(),
        make_item(
            "alloc$alloc$mires_typed_alloc$h1",
            "alloc::alloc::mires_typed_alloc",
            ItemKind::Fn,
            false,
            AllocatorProvider::Default,
            Some(interns),
            BodySemantic::Standard(StandardOperation::TypedAlloc),
        ),
    );
    table.insert(
        dealloc_name,
        make_item(
            "_RNvCs1_7___rustc14___rust_dealloc",
            "__rustc::__rust_dealloc",
            ItemKind::Alloc,
            false,
            AllocatorProvider::Default,
            None,
            BodySemantic::Ordinary,
        ),
    );

    let mut funcs = BTreeMap::new();
    funcs.insert(root_name, Ok(root_func));
    funcs.insert(user_name, Ok(user_func));
    funcs.insert(hook_name, Ok(hook_func));

    let bv_clean = ByteViewPlan::proxy_free_elide_scalar();
    let speed_opts = crate::opts::Opts::default()
        .with_optimized()
        .with_profile(Some(Profile::ReleaseSpeed));
    let plan = analyze_reachable(&table, &funcs, &BTreeMap::new(), &speed_opts, bv_clean);
    assert!(plan.non_rc_raw_alloc_reachable());
    assert!(
        !plan.typed_heap_enabled(),
        "non-RC raw dealloc must keep Box/RawVec on the unified _blocks heap"
    );
}

#[test]
fn scan_func_for_boxes_marks_raw_view_containers_and_raw_zst_erasure() {
    let mut interns = Interns::new();
    let u32_ty = TypeId(10);
    let inner_ty = TypeId(11);
    let outer_ty = TypeId(12);
    let raw_outer_ty = TypeId(13);
    let raw_inner_ty = TypeId(14);
    let unit_ty = TypeId(15);
    let raw_unit_ty = TypeId(16);
    let erased_ty = TypeId(17);
    let raw_erased_ty = TypeId(18);
    let transparent_ty = TypeId(19);
    let raw_transparent_ty = TypeId(20);

    let inner_def = DefinitionId {
        crate_id: 7,
        local_hash: 1,
    };
    let outer_def = DefinitionId {
        crate_id: 7,
        local_hash: 2,
    };
    let erased_def = DefinitionId {
        crate_id: 7,
        local_hash: 3,
    };
    let transparent_def = DefinitionId {
        crate_id: 7,
        local_hash: 4,
    };

    let f_x = interns.intern_str("x");
    let f_d = interns.intern_str("d");
    interns.types.insert(make_desc(
        u32_ty.0,
        TypeKind::Integer {
            signed: false,
            width: mires_object::jir::types::IntWidth::W32,
        },
        4,
        false,
    ));
    let make_adt = |id: TypeId, def: DefinitionId, name_key, field_key: FieldKey, fty: TypeId| {
        make_desc(
            id.0,
            TypeKind::Adt {
                def,
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: name_key,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: field_key,
                        ty: fty,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            4,
            true,
        )
    };
    interns.types.insert(make_adt(
        inner_ty,
        inner_def,
        f_x,
        FieldKey::Name(f_x),
        u32_ty,
    ));
    interns.types.insert(make_adt(
        outer_ty,
        outer_def,
        f_d,
        FieldKey::Name(f_d),
        inner_ty,
    ));
    interns.types.insert(make_adt(
        erased_ty,
        erased_def,
        f_x,
        FieldKey::Name(f_x),
        u32_ty,
    ));
    interns.types.insert(make_adt(
        transparent_ty,
        transparent_def,
        f_x,
        FieldKey::Transparent,
        u32_ty,
    ));
    interns
        .types
        .insert(make_desc(unit_ty.0, TypeKind::Tuple(Vec::new()), 0, false));
    for (id, pt) in [
        (raw_outer_ty, outer_ty),
        (raw_inner_ty, inner_ty),
        (raw_unit_ty, unit_ty),
        (raw_erased_ty, erased_ty),
        (raw_transparent_ty, transparent_ty),
    ] {
        let mut d = make_desc(
            id.0,
            TypeKind::RawPointer {
                pointee: pt,
                mutable: true,
            },
            4,
            false,
        );
        d.js.shape = JsShape::Pointer(PointerForm::Slot);
        interns.types.insert(d);
    }

    let mut values = IndexVec::new();
    let v_outer = values.push(ValueDef {
        ty: raw_outer_ty,
        origin: OriginId(0),
        carrier: Carrier::Baseline,
    });
    let v_erased = values.push(ValueDef {
        ty: raw_erased_ty,
        origin: OriginId(0),
        carrier: Carrier::Baseline,
    });
    let v_trans = values.push(ValueDef {
        ty: raw_transparent_ty,
        origin: OriginId(0),
        carrier: Carrier::Baseline,
    });
    let v_raw_d = values.push(ValueDef {
        ty: raw_inner_ty,
        origin: OriginId(0),
        carrier: Carrier::Baseline,
    });
    let v_cast_unit = values.push(ValueDef {
        ty: raw_unit_ty,
        origin: OriginId(0),
        carrier: Carrier::Baseline,
    });
    let v_raw_trans = values.push(ValueDef {
        ty: raw_unit_ty,
        origin: OriginId(0),
        carrier: Carrier::Baseline,
    });

    let ops = vec![
        Op {
            result: Some(v_raw_d),
            origin: OriginId(0),
            kind: OpKind::RawView {
                root: Root::Value(v_outer),
                path: vec![
                    Proj::Deref,
                    Proj::Field {
                        field: 0,
                        ty: inner_ty,
                    },
                ],
                mutable: false,
            },
        },
        Op {
            result: Some(v_cast_unit),
            origin: OriginId(0),
            kind: OpKind::Cast {
                kind: CastKind::PtrToPtr,
                v: v_erased,
                from: raw_erased_ty,
                to: raw_unit_ty,
            },
        },
        Op {
            result: Some(v_raw_trans),
            origin: OriginId(0),
            kind: OpKind::RawView {
                root: Root::Value(v_trans),
                path: vec![
                    Proj::Deref,
                    Proj::Field {
                        field: 0,
                        ty: u32_ty,
                    },
                ],
                mutable: false,
            },
        },
    ];
    let func = empty_func(99, ops, values.into_iter().collect());

    let mut acc = BoxScanAcc::default();
    scan_func_for_boxes(&func, &interns.types, &interns, false, &mut acc);

    assert!(
        acc.raw_field_projected.boxed_defs.contains(&outer_def)
            && !acc.boxed.boxed_defs.contains(&outer_def),
        "RawView projecting non-transparent field must mark container Outer for in-place overwrite without _boxes tracking"
    );
    assert!(
        acc.boxed.boxed_defs.contains(&erased_def),
        "PtrToPtr from *mut Erased to *mut () must mark Erased as boxed"
    );
    assert!(
        !acc.boxed.boxed_defs.contains(&transparent_def)
            && !acc
                .raw_field_projected
                .boxed_defs
                .contains(&transparent_def),
        "RawView projecting transparent wrapper field must not mark Transparent"
    );

    let mut drop_acc = BoxScanAcc::default();
    scan_func_for_boxes(&func, &interns.types, &interns, true, &mut drop_acc);
    assert!(
        !drop_acc.raw_field_projected.boxed_defs.contains(&outer_def),
        "DropGlue field RawViews must not force in-place overwrite on ordinary structs"
    );
}

fn make_ptr_desc(id: u128, pointee: TypeId, raw: bool, mutable: bool) -> TypeDescriptor {
    let kind = if raw {
        TypeKind::RawPointer { pointee, mutable }
    } else {
        TypeKind::Reference { pointee, mutable }
    };
    let mut d = make_desc(id, kind, 4, false);
    d.js.shape = JsShape::Pointer(if raw {
        PointerForm::Slot
    } else {
        PointerForm::Thin
    });
    d
}

#[test]
fn byte_views_without_byte_retype_keep_tier_a_and_merge_copy_one_boxed() {
    let mut interns = Interns::new();
    let u8_ty = TypeId(1);
    let u32_ty = TypeId(2);
    let pair_ty = TypeId(3);
    let ref_pair_ty = TypeId(4);
    let ptr_pair_ty = TypeId(5);
    let ptr_u8_ty = TypeId(6);
    let ptr_u32_ty = TypeId(7);
    let unit_ty = TypeId(8);
    let pair_def = DefinitionId {
        crate_id: 9,
        local_hash: 10,
    };
    let a_key = interns.intern_str("a");
    let b_key = interns.intern_str("b");
    let read_via_copy_sym = interns.intern_str("read_via_copy");
    interns.types.insert(make_desc(
        1,
        TypeKind::Integer {
            signed: false,
            width: mires_object::jir::types::IntWidth::W8,
        },
        1,
        false,
    ));
    interns.types.insert(make_desc(
        2,
        TypeKind::Integer {
            signed: false,
            width: mires_object::jir::types::IntWidth::W32,
        },
        4,
        false,
    ));
    interns.types.insert(make_desc(
        3,
        TypeKind::Adt {
            def: pair_def,
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Struct {
                name: a_key,
                fields: IndexVec::from(vec![
                    FieldDescriptor {
                        key: FieldKey::Name(a_key),
                        ty: u32_ty,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: FieldKey::Name(b_key),
                        ty: u32_ty,
                        offset: 4,
                    },
                ]),
                meta: StructMeta::default(),
            },
        },
        8,
        true,
    ));
    interns
        .types
        .insert(make_ptr_desc(4, pair_ty, false, false));
    interns.types.insert(make_ptr_desc(5, pair_ty, true, false));
    interns.types.insert(make_ptr_desc(6, u8_ty, true, false));
    interns.types.insert(make_ptr_desc(7, u32_ty, true, false));
    interns
        .types
        .insert(make_desc(8, TypeKind::Tuple(Vec::new()), 0, false));

    // Cast `&Pair -> *const Pair` used only in `read_via_copy` (goes into `copy_one_boxed`),
    // plus `*const u8 -> *const u32` (`unscale_scalar`, natively supported on Tier A).
    let mut func = empty_func(
        1,
        vec![
            Op {
                result: Some(ValueId(2)),
                origin: OriginId(0),
                kind: OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: ValueId(0),
                    from: ref_pair_ty,
                    to: ptr_pair_ty,
                },
            },
            Op {
                result: Some(ValueId(3)),
                origin: OriginId(0),
                kind: OpKind::Intrinsic {
                    name: read_via_copy_sym,
                    types: vec![pair_ty],
                    args: vec![ValueId(2)],
                    track_caller: CallerLocation::None,
                    fallback: None,
                },
            },
            Op {
                result: Some(ValueId(4)),
                origin: OriginId(0),
                kind: OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: ValueId(1),
                    from: ptr_u8_ty,
                    to: ptr_u32_ty,
                },
            },
        ],
        vec![
            ValueDef {
                ty: ref_pair_ty,
                origin: OriginId(0),
                carrier: Carrier::Baseline,
            },
            ValueDef {
                ty: ptr_u8_ty,
                origin: OriginId(0),
                carrier: Carrier::Baseline,
            },
            ValueDef {
                ty: ptr_pair_ty,
                origin: OriginId(0),
                carrier: Carrier::Baseline,
            },
            ValueDef {
                ty: pair_ty,
                origin: OriginId(0),
                carrier: Carrier::Baseline,
            },
            ValueDef {
                ty: ptr_u32_ty,
                origin: OriginId(0),
                carrier: Carrier::Baseline,
            },
        ],
    );
    *func.params_mut() = vec![ValueId(0), ValueId(1)];
    let _ = unit_ty;

    let root_name = JsName::new("entry".to_owned());
    let mut table = BTreeMap::new();
    table.insert(
        root_name.clone(),
        make_item(
            "entry",
            "app::entry",
            ItemKind::Fn,
            true,
            AllocatorProvider::Default,
            Some(interns),
            BodySemantic::Ordinary,
        ),
    );
    let mut funcs = BTreeMap::new();
    funcs.insert(root_name, Ok(func));

    let speed_opts = crate::opts::Opts::default()
        .with_optimized()
        .with_profile(Some(Profile::ReleaseSpeed));
    let bv_clean = ByteViewPlan::proxy_free_elide_scalar();
    let clean_plan = analyze_reachable(&table, &funcs, &BTreeMap::new(), &speed_opts, bv_clean);
    assert!(clean_plan.typed_heap_enabled());
    assert!(clean_plan.native_vec_enabled());
    assert!(clean_plan.native_string_enabled());
    assert!(
        !clean_plan.boxed_defs.contains(&pair_def),
        "clean byte views elide copy_one_boxed"
    );

    let bv_scalar = ByteViewPlan::direct_inline();
    let scalar_plan = analyze_reachable(&table, &funcs, &BTreeMap::new(), &speed_opts, bv_scalar);
    assert!(
        scalar_plan.typed_heap_enabled()
            && scalar_plan.native_vec_enabled()
            && scalar_plan.native_string_enabled(),
        "!elide_scale_scalar without byte-to-non-scalar retypes must keep Tier A / native_vec / native_string ON"
    );
    assert!(
        scalar_plan.boxed_defs.contains(&pair_def),
        "copy_one_boxed must merge into boxed_defs when !elide_scale_scalar (lockstep with is_direct_ref_copy_cast)"
    );
}

#[test]
fn unverified_byte_to_non_scalar_retype_disables_tier_a_fail_closed() {
    let mut interns = Interns::new();
    let u8_ty = TypeId(1);
    let u32_ty = TypeId(2);
    let pair_ty = TypeId(3);
    let byte_struct_ty = TypeId(4);
    let bool_ty = TypeId(5);
    let ptr_u8_ty = TypeId(6);
    let ptr_pair_ty = TypeId(7);
    let ptr_byte_struct_ty = TypeId(8);
    let ptr_bool_ty = TypeId(9);
    let a_key = interns.intern_str("a");
    let b_key = interns.intern_str("b");
    interns.types.insert(make_desc(
        1,
        TypeKind::Integer {
            signed: false,
            width: mires_object::jir::types::IntWidth::W8,
        },
        1,
        false,
    ));
    interns.types.insert(make_desc(
        2,
        TypeKind::Integer {
            signed: false,
            width: mires_object::jir::types::IntWidth::W32,
        },
        4,
        false,
    ));
    interns.types.insert(make_desc(
        3,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 9,
                local_hash: 20,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Struct {
                name: a_key,
                fields: IndexVec::from(vec![
                    FieldDescriptor {
                        key: FieldKey::Name(a_key),
                        ty: u32_ty,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: FieldKey::Name(b_key),
                        ty: u32_ty,
                        offset: 4,
                    },
                ]),
                meta: StructMeta::default(),
            },
        },
        8,
        true,
    ));
    interns.types.insert(make_desc(
        4,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 9,
                local_hash: 21,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Struct {
                name: a_key,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Name(a_key),
                    ty: u8_ty,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
        },
        1,
        true,
    ));
    interns.types.insert(make_desc(5, TypeKind::Bool, 1, false));
    interns.types.insert(make_ptr_desc(6, u8_ty, true, true));
    interns.types.insert(make_ptr_desc(7, pair_ty, true, true));
    interns
        .types
        .insert(make_ptr_desc(8, byte_struct_ty, true, true));
    interns.types.insert(make_ptr_desc(9, bool_ty, true, true));

    let speed_opts = crate::opts::Opts::default()
        .with_optimized()
        .with_profile(Some(Profile::ReleaseSpeed));
    let bv_raw = ByteViewPlan::RawByteDerefs;

    for (label, target_ptr_ty) in [
        ("*mut u8 -> *mut Pair (unscale)", ptr_pair_ty),
        (
            "*mut u8 -> *mut ByteStruct (unscale_1_ind)",
            ptr_byte_struct_ty,
        ),
        ("*mut u8 -> *mut bool (retype)", ptr_bool_ty),
    ] {
        let mut func = empty_func(
            1,
            vec![Op {
                result: Some(ValueId(1)),
                origin: OriginId(0),
                kind: OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: ValueId(0),
                    from: ptr_u8_ty,
                    to: target_ptr_ty,
                },
            }],
            vec![
                ValueDef {
                    ty: ptr_u8_ty,
                    origin: OriginId(0),
                    carrier: Carrier::Baseline,
                },
                ValueDef {
                    ty: target_ptr_ty,
                    origin: OriginId(0),
                    carrier: Carrier::Baseline,
                },
            ],
        );
        *func.params_mut() = vec![ValueId(0)];
        let root_name = JsName::new("entry".to_owned());
        let mut table = BTreeMap::new();
        table.insert(
            root_name.clone(),
            make_item(
                "entry",
                "app::entry",
                ItemKind::Fn,
                true,
                AllocatorProvider::Default,
                Some(interns.clone()),
                BodySemantic::Ordinary,
            ),
        );
        let mut funcs = BTreeMap::new();
        funcs.insert(root_name, Ok(func));

        let plan = analyze_reachable(&table, &funcs, &BTreeMap::new(), &speed_opts, bv_raw);
        assert!(
            !plan.typed_heap_enabled() && !plan.native_vec_enabled(),
            "{label} on arbitrary param pointer must fail closed"
        );
    }
}

#[derive(Clone, Copy)]
enum RawTableScenario {
    Isolated,
    PoisonedWrite,
    WithVecFromRawParts,
    TransmuteForge,
}

fn run_raw_table_scenario(scenario: RawTableScenario, bv: ByteViewPlan) -> HeapPlan {
    let mut interns = Interns::new();
    let u8_ty = TypeId(1);
    let u32_ty = TypeId(2);
    let ptr_u8_ty = TypeId(3);
    let raw_table_ty = TypeId(4);
    let fake_table_ty = TypeId(5);
    let entry_ty = TypeId(6);
    let ptr_entry_ty = TypeId(7);
    let unit_ty = TypeId(8);
    let raw_table_def = DefinitionId {
        crate_id: 9,
        local_hash: 30,
    };
    let fake_table_def = DefinitionId {
        crate_id: 9,
        local_hash: 31,
    };
    let entry_def = DefinitionId {
        crate_id: 9,
        local_hash: 32,
    };
    let mask_key = interns.intern_str("mask");
    let ctrl_key = interns.intern_str("ctrl");
    let k_key = interns.intern_str("k");
    let v_key = interns.intern_str("v");
    let alloc_sym = interns.intern_str("_RNvCs1_7___rustc12___rust_alloc");
    let dealloc_sym = interns.intern_str("_RNvCs1_7___rustc14___rust_dealloc");
    let do_alloc_sym = interns.intern_str("app$do_alloc$h2");
    let from_raw_sym = interns.intern_str("alloc$vec$mires_vec_from_raw_parts$h3");

    interns.types.insert(make_desc(
        1,
        TypeKind::Integer {
            signed: false,
            width: mires_object::jir::types::IntWidth::W8,
        },
        1,
        false,
    ));
    interns.types.insert(make_desc(
        2,
        TypeKind::Integer {
            signed: false,
            width: mires_object::jir::types::IntWidth::W32,
        },
        4,
        false,
    ));
    interns.types.insert(make_ptr_desc(3, u8_ty, true, true));
    let make_table_desc = |id: u128, def: DefinitionId| {
        make_desc(
            id,
            TypeKind::Adt {
                def,
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: mask_key,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(mask_key),
                            ty: u32_ty,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(ctrl_key),
                            ty: ptr_u8_ty,
                            offset: 4,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            8,
            true,
        )
    };
    interns.types.insert(make_table_desc(4, raw_table_def));
    interns.types.insert(make_table_desc(5, fake_table_def));
    interns.types.insert(make_desc(
        6,
        TypeKind::Adt {
            def: entry_def,
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Struct {
                name: k_key,
                fields: IndexVec::from(vec![
                    FieldDescriptor {
                        key: FieldKey::Name(k_key),
                        ty: u32_ty,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: FieldKey::Name(v_key),
                        ty: u32_ty,
                        offset: 4,
                    },
                ]),
                meta: StructMeta::default(),
            },
        },
        8,
        true,
    ));
    interns.types.insert(make_ptr_desc(7, entry_ty, true, true));
    interns
        .types
        .insert(make_desc(8, TypeKind::Tuple(Vec::new()), 0, false));

    // Helper `do_alloc` calls `__rust_alloc` and returns its raw pointer.
    let mut do_alloc_fn = empty_func(
        2,
        vec![Op {
            result: Some(ValueId(0)),
            origin: OriginId(0),
            kind: OpKind::Call {
                callee: RCallee::Foreign {
                    definition: DefinitionId {
                        crate_id: 3,
                        local_hash: 1,
                    },
                    symbol: alloc_sym,
                },
                args: Vec::new(),
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
        }],
        vec![ValueDef {
            ty: ptr_u8_ty,
            origin: OriginId(0),
            carrier: Carrier::Baseline,
        }],
    );
    do_alloc_fn.blocks[RBlockId(0)].term = RTerm::Return(Some(ValueId(0)));

    // Entry: builds `RawTable { mask: 0, ctrl }`, reads `t.ctrl`, casts to `*mut Entry`
    // (`unscale`), and frees via `__rust_dealloc(t.ctrl)`.
    let mut ops = vec![
        Op {
            result: Some(ValueId(1)),
            origin: OriginId(0),
            kind: OpKind::Const(ConstTree::Scalar {
                bits: 7,
                width: IntWidth::W32,
            }),
        },
        Op {
            result: Some(ValueId(2)),
            origin: OriginId(0),
            kind: OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 9,
                            local_hash: 2,
                        },
                        instantiation: 1,
                    },
                    link_name: do_alloc_sym,
                },
                args: Vec::new(),
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
        },
    ];
    let ctrl_val = match scenario {
        RawTableScenario::PoisonedWrite => ValueId(0),
        _ => ValueId(2),
    };
    ops.push(Op {
        result: Some(ValueId(3)),
        origin: OriginId(0),
        kind: OpKind::Aggregate {
            ty: raw_table_ty,
            variant: 0,
            active_field: None,
            fields: vec![ValueId(1), ctrl_val],
        },
    });
    ops.push(Op {
        result: Some(ValueId(4)),
        origin: OriginId(0),
        kind: OpKind::Field {
            base: ValueId(3),
            variant: None,
            field: 1,
        },
    });
    ops.push(Op {
        result: Some(ValueId(5)),
        origin: OriginId(0),
        kind: OpKind::Cast {
            kind: CastKind::PtrToPtr,
            v: ValueId(4),
            from: ptr_u8_ty,
            to: ptr_entry_ty,
        },
    });
    ops.push(Op {
        result: None,
        origin: OriginId(0),
        kind: OpKind::Call {
            callee: RCallee::Foreign {
                definition: DefinitionId {
                    crate_id: 3,
                    local_hash: 2,
                },
                symbol: dealloc_sym,
            },
            args: vec![ValueId(4)],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        },
    });

    let mut values = vec![
        ValueDef {
            ty: ptr_u8_ty,
            origin: OriginId(0),
            carrier: Carrier::Baseline,
        },
        ValueDef {
            ty: u32_ty,
            origin: OriginId(0),
            carrier: Carrier::Baseline,
        },
        ValueDef {
            ty: ptr_u8_ty,
            origin: OriginId(0),
            carrier: Carrier::Baseline,
        },
        ValueDef {
            ty: raw_table_ty,
            origin: OriginId(0),
            carrier: Carrier::Baseline,
        },
        ValueDef {
            ty: ptr_u8_ty,
            origin: OriginId(0),
            carrier: Carrier::Baseline,
        },
        ValueDef {
            ty: ptr_entry_ty,
            origin: OriginId(0),
            carrier: Carrier::Baseline,
        },
    ];
    if matches!(scenario, RawTableScenario::WithVecFromRawParts) {
        ops.push(Op {
            result: Some(ValueId(6)),
            origin: OriginId(0),
            kind: OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 2,
                            local_hash: 3,
                        },
                        instantiation: 1,
                    },
                    link_name: from_raw_sym,
                },
                args: Vec::new(),
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::NativeVecFromRawParts),
            },
        });
        values.push(ValueDef {
            ty: unit_ty,
            origin: OriginId(0),
            carrier: Carrier::Baseline,
        });
    } else if matches!(scenario, RawTableScenario::TransmuteForge) {
        ops.push(Op {
            result: Some(ValueId(6)),
            origin: OriginId(0),
            kind: OpKind::Aggregate {
                ty: fake_table_ty,
                variant: 0,
                active_field: None,
                fields: vec![ValueId(1), ValueId(0)],
            },
        });
        ops.push(Op {
            result: Some(ValueId(7)),
            origin: OriginId(0),
            kind: OpKind::Cast {
                kind: CastKind::Transmute,
                v: ValueId(6),
                from: fake_table_ty,
                to: raw_table_ty,
            },
        });
        values.push(ValueDef {
            ty: fake_table_ty,
            origin: OriginId(0),
            carrier: Carrier::Baseline,
        });
        values.push(ValueDef {
            ty: raw_table_ty,
            origin: OriginId(0),
            carrier: Carrier::Baseline,
        });
    }
    let mut entry_fn = empty_func(1, ops, values);
    *entry_fn.params_mut() = vec![ValueId(0)];

    let entry_name = JsName::new("entry".to_owned());
    let do_alloc_name = JsName::new("app$do_alloc$h2".to_owned());
    let alloc_name = JsName::new("_RNvCs1_7___rustc12___rust_alloc".to_owned());
    let dealloc_name = JsName::new("_RNvCs1_7___rustc14___rust_dealloc".to_owned());
    let mut table = BTreeMap::new();
    table.insert(
        entry_name.clone(),
        make_item(
            "entry",
            "app::entry",
            ItemKind::Fn,
            true,
            AllocatorProvider::Default,
            Some(interns.clone()),
            BodySemantic::Ordinary,
        ),
    );
    table.insert(
        do_alloc_name.clone(),
        make_item(
            "app$do_alloc$h2",
            "app::do_alloc",
            ItemKind::Fn,
            false,
            AllocatorProvider::Default,
            Some(interns),
            BodySemantic::Ordinary,
        ),
    );
    table.insert(
        alloc_name,
        make_item(
            "_RNvCs1_7___rustc12___rust_alloc",
            "__rustc::__rust_alloc",
            ItemKind::Alloc,
            false,
            AllocatorProvider::Default,
            None,
            BodySemantic::Ordinary,
        ),
    );
    table.insert(
        dealloc_name,
        make_item(
            "_RNvCs1_7___rustc14___rust_dealloc",
            "__rustc::__rust_dealloc",
            ItemKind::Alloc,
            false,
            AllocatorProvider::Default,
            None,
            BodySemantic::Ordinary,
        ),
    );
    let mut funcs = BTreeMap::new();
    funcs.insert(entry_name, Ok(entry_fn));
    funcs.insert(do_alloc_name, Ok(do_alloc_fn));

    let speed_opts = crate::opts::Opts::default()
        .with_optimized()
        .with_profile(Some(Profile::ReleaseSpeed));
    analyze_reachable(&table, &funcs, &BTreeMap::new(), &speed_opts, bv)
}

#[test]
fn isolated_raw_alloc_adt_unlocks_tier_a_and_fails_closed_on_violations() {
    let bv_raw = ByteViewPlan::RawByteDerefs;
    let bv_clean = ByteViewPlan::proxy_free_elide_scalar();

    // Self-contained raw-alloc ADT (like `hashbrown::RawTableInner`): isolated!
    let iso = run_raw_table_scenario(RawTableScenario::Isolated, bv_raw);
    assert!(
        iso.raw_alloc_reachable(),
        "raw_alloc_reachable must stay true so Box::drop uses t_dealloc_maybe"
    );
    assert!(
        !iso.non_rc_raw_alloc_reachable(),
        "isolated raw-alloc ADT must clear non_rc_raw_alloc_reachable"
    );
    assert!(
        iso.typed_heap_enabled() && iso.native_vec_enabled() && iso.native_string_enabled(),
        "isolated raw-alloc ADT must keep typed_heap, native_vec, and native_string ON"
    );

    // Violation A: writing an arbitrary pointer into the ADT's raw-alloc field fails closed.
    let poisoned = run_raw_table_scenario(RawTableScenario::PoisonedWrite, bv_raw);
    assert!(poisoned.non_rc_raw_alloc_reachable());
    assert!(!poisoned.typed_heap_enabled() && !poisoned.native_vec_enabled());

    // Violation B: `Vec::from_raw_parts` alongside non-RC raw alloc fails closed.
    let from_raw = run_raw_table_scenario(RawTableScenario::WithVecFromRawParts, bv_raw);
    assert!(from_raw.non_rc_raw_alloc_reachable());
    assert!(!from_raw.typed_heap_enabled() && !from_raw.native_vec_enabled());

    // Violation C: transmuting a forged struct into the raw-alloc ADT fails closed.
    let forged = run_raw_table_scenario(RawTableScenario::TransmuteForge, bv_raw);
    assert!(forged.non_rc_raw_alloc_reachable());
    assert!(!forged.typed_heap_enabled() && !forged.native_vec_enabled());

    // Isolated raw-alloc ADT even with `!raw_byte_derefs` (Catch-22 fixed!): unlocks Tier A
    // (`Unregistered`), `native_vec`, and `native_string`, while setting
    // `isolated_raw_alloc_needs_byte_slice_ref` so functions touching raw allocs keep the barrier.
    let no_bv = run_raw_table_scenario(RawTableScenario::Isolated, bv_clean);
    assert!(
        !no_bv.non_rc_raw_alloc_reachable(),
        "isolated raw-alloc ADT without raw_byte_derefs must NOT be poisoned by the old Catch-22"
    );
    assert!(
        no_bv.typed_heap_enabled() && no_bv.native_vec_enabled() && no_bv.native_string_enabled()
    );
    assert!(
        no_bv.isolated_raw_alloc_needs_byte_slice_ref(),
        "isolated raw alloc without raw_byte_derefs must flag isolated_raw_alloc_needs_byte_slice_ref"
    );
    assert!(
        !iso.isolated_raw_alloc_needs_byte_slice_ref(),
        "when raw_byte_derefs is already true, isolated_raw_alloc_needs_byte_slice_ref stays false"
    );
}

#[test]
fn native_string_decouples_from_typed_heap_and_fails_closed_on_vec_conversions() {
    let run_case = |extra_op: Option<StandardOperation>| -> HeapPlan {
        let mut interns = Interns::new();
        let unit_ty = TypeId(1);
        interns
            .types
            .insert(make_desc(1, TypeKind::Tuple(Vec::new()), 0, false));
        let dealloc_sym = interns.intern_str("_RNvCs1_7___rustc14___rust_dealloc");
        let hook_sym = interns.intern_str("alloc$string$hook$h5");

        let mut ops = vec![Op {
            result: None,
            origin: OriginId(0),
            kind: OpKind::Call {
                callee: RCallee::Foreign {
                    definition: DefinitionId {
                        crate_id: 3,
                        local_hash: 2,
                    },
                    symbol: dealloc_sym,
                },
                args: Vec::new(),
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
        }];
        let mut values = Vec::new();
        if let Some(std_op) = extra_op {
            ops.push(Op {
                result: Some(ValueId(0)),
                origin: OriginId(0),
                kind: OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 2,
                                local_hash: 5,
                            },
                            instantiation: 1,
                        },
                        link_name: hook_sym,
                    },
                    args: Vec::new(),
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(std_op),
                },
            });
            values.push(ValueDef {
                ty: unit_ty,
                origin: OriginId(0),
                carrier: Carrier::Baseline,
            });
        }
        let entry_fn = empty_func(1, ops, values);
        let entry_name = JsName::new("entry".to_owned());
        let dealloc_name = JsName::new("_RNvCs1_7___rustc14___rust_dealloc".to_owned());
        let mut table = BTreeMap::new();
        table.insert(
            entry_name.clone(),
            make_item(
                "entry",
                "app::entry",
                ItemKind::Fn,
                true,
                AllocatorProvider::Default,
                Some(interns),
                BodySemantic::Ordinary,
            ),
        );
        table.insert(
            dealloc_name,
            make_item(
                "_RNvCs1_7___rustc14___rust_dealloc",
                "__rustc::__rust_dealloc",
                ItemKind::Alloc,
                false,
                AllocatorProvider::Default,
                None,
                BodySemantic::Ordinary,
            ),
        );
        let mut funcs = BTreeMap::new();
        funcs.insert(entry_name, Ok(entry_fn));
        let speed_opts = crate::opts::Opts::default()
            .with_optimized()
            .with_profile(Some(Profile::ReleaseSpeed));
        analyze_reachable(
            &table,
            &funcs,
            &BTreeMap::new(),
            &speed_opts,
            ByteViewPlan::proxy_free_elide_scalar(),
        )
    };

    let decoupled = run_case(None);
    assert!(!decoupled.typed_heap_enabled() && !decoupled.native_vec_enabled());
    assert!(
        decoupled.native_string_enabled(),
        "native_string stays ON when typed_heap/native_vec are off and no String<->Vec conversion is reached"
    );

    let into_bytes = run_case(Some(StandardOperation::NativeStrIntoBytes));
    assert!(!into_bytes.typed_heap_enabled() && !into_bytes.native_vec_enabled());
    assert!(
        into_bytes.native_string_enabled(),
        "NativeStrIntoBytes stays compatible with _blocks via _blk_alloc in nstr_into_vec"
    );

    let from_vec = run_case(Some(StandardOperation::NativeStrFromVec));
    assert!(!from_vec.typed_heap_enabled() && !from_vec.native_vec_enabled());
    assert!(
        from_vec.native_string_enabled(),
        "NativeStrFromVec resolves numeric raw-alloc pointers via __rt.resolve_addr"
    );

    // Fail-closed check: direct internal `.vec` access on `String` MUST still disable native_string.
    let mut interns = Interns::new();
    let unit_ty = TypeId(1);
    let u8_ty = TypeId(2);
    let vec_ty = TypeId(3);
    let str_ty = TypeId(4);
    let vec_field = interns.intern_str("vec");
    let str_name = interns.intern_str("String");
    let vec_name = interns.intern_str("Vec");
    let dealloc_sym = interns.intern_str("_RNvCs1_7___rustc14___rust_dealloc");
    interns
        .types
        .insert(make_desc(1, TypeKind::Tuple(Vec::new()), 0, false));
    interns.types.insert(make_desc(
        2,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W8,
        },
        1,
        false,
    ));
    let mut vec_desc = make_desc(
        3,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 10,
            },
            args: vec![u8_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: vec_name,
                fields: IndexVec::new(),
                meta: StructMeta::default(),
            },
        },
        12,
        true,
    );
    vec_desc.struct_meta_mut().unwrap().candidate = StructCandidate::Vec(HeapAllocator::Unknown);
    interns.types.insert(vec_desc);
    let mut str_desc = make_desc(
        4,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 11,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: str_name,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Name(vec_field),
                    ty: vec_ty,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
        },
        12,
        true,
    );
    str_desc.struct_meta_mut().unwrap().candidate = StructCandidate::String;
    interns.types.insert(str_desc);

    let mut internal_fn = empty_func(
        9,
        vec![
            Op {
                result: None,
                origin: OriginId(0),
                kind: OpKind::Call {
                    callee: RCallee::Foreign {
                        definition: DefinitionId {
                            crate_id: 3,
                            local_hash: 2,
                        },
                        symbol: dealloc_sym,
                    },
                    args: Vec::new(),
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
            },
            Op {
                result: Some(ValueId(1)),
                origin: OriginId(0),
                kind: OpKind::Field {
                    base: ValueId(0),
                    variant: None,
                    field: 0,
                },
            },
        ],
        vec![
            ValueDef {
                ty: str_ty,
                origin: OriginId(0),
                carrier: Carrier::Baseline,
            },
            ValueDef {
                ty: vec_ty,
                origin: OriginId(0),
                carrier: Carrier::Baseline,
            },
        ],
    );
    *internal_fn.params_mut() = vec![ValueId(0)];
    internal_fn.sig.arguments = vec![str_ty];
    internal_fn.sig.result = unit_ty;

    let entry_name = JsName::new("entry".to_owned());
    let dealloc_name = JsName::new("_RNvCs1_7___rustc14___rust_dealloc".to_owned());
    let mut table = BTreeMap::new();
    table.insert(
        entry_name.clone(),
        make_item(
            "entry",
            "app::entry",
            ItemKind::Fn,
            true,
            AllocatorProvider::Default,
            Some(interns),
            BodySemantic::Ordinary,
        ),
    );
    table.insert(
        dealloc_name,
        make_item(
            "_RNvCs1_7___rustc14___rust_dealloc",
            "__rustc::__rust_dealloc",
            ItemKind::Alloc,
            false,
            AllocatorProvider::Default,
            None,
            BodySemantic::Ordinary,
        ),
    );
    let mut funcs = BTreeMap::new();
    funcs.insert(entry_name, Ok(internal_fn));
    let speed_opts = crate::opts::Opts::default()
        .with_optimized()
        .with_profile(Some(Profile::ReleaseSpeed));
    let accessed = analyze_reachable(
        &table,
        &funcs,
        &BTreeMap::new(),
        &speed_opts,
        ByteViewPlan::proxy_free_elide_scalar(),
    );
    assert!(
        !accessed.native_string_enabled(),
        "direct String.vec field access must still disable native_string"
    );
}

#[test]
fn ty_effectively_needs_drop_preserves_erased_newtype_and_zst_field_drops() {
    use mires_object::jir::types::TransparentField;

    let mut interns = Interns::default();
    let v_name = interns.intern_str("V");
    let table = &mut interns.types;
    let u32_ty = TypeId(1);
    let raw_ptr_ty = TypeId(2);
    let str_ty = TypeId(3);
    let box_dyn_ty = TypeId(4);
    let vec_box_dyn_ty = TypeId(5);
    let zst_drop_ty = TypeId(6);
    let wrap_zst_drop_ty = TypeId(7);
    let vec_wrap_zst_ty = TypeId(8);
    let wrap_str_ty = TypeId(9);
    let vec_wrap_str_ty = TypeId(10);
    let manually_drop_box_ty = TypeId(11);
    let vec_manually_drop_ty = TypeId(12);

    table.insert(make_desc(
        1,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        4,
        false,
    ));
    table.insert(make_ptr_desc(2, u32_ty, true, false));

    let mut str_desc = make_desc(
        3,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 10,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: mires_object::jir::StrId(0),
                fields: IndexVec::new(),
                meta: StructMeta::default(),
            },
        },
        12,
        true,
    );
    str_desc.layout.drop = DropKind::Structural;
    str_desc.struct_meta_mut().unwrap().candidate = StructCandidate::String;
    table.insert(str_desc);

    // Newtype-erased `Box<dyn Trait>`: outer `needs_drop`/`has_own_drop` are true, while
    // `js.peeled` points to `raw_ptr_ty` (`needs_drop == false`).
    let mut box_desc = make_desc(
        4,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 11,
            },
            args: vec![u32_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: v_name,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Index(0),
                    ty: raw_ptr_ty,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
        },
        8,
        false,
    );
    box_desc.layout.drop = DropKind::Own;
    box_desc.js.peeled = raw_ptr_ty;
    box_desc.js.transparent = Some(TransparentField {
        field: FieldIdx(0),
        ty: raw_ptr_ty,
    });
    table.insert(box_desc);

    // ZST with `impl Drop`.
    let mut zst_desc = make_desc(
        6,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 12,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: v_name,
                fields: IndexVec::new(),
                meta: StructMeta::default(),
            },
        },
        0,
        false,
    );
    zst_desc.layout.drop = DropKind::Own;
    table.insert(zst_desc);

    // Transparent wrapper `{ x: u32, _z: ZstDrop }` with no own `Drop` impl.
    let mut wrap_zst = make_desc(
        7,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 13,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: v_name,
                fields: IndexVec::from(vec![
                    FieldDescriptor {
                        key: FieldKey::Index(0),
                        ty: u32_ty,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: FieldKey::Index(1),
                        ty: zst_drop_ty,
                        offset: 0,
                    },
                ]),
                meta: StructMeta::default(),
            },
        },
        4,
        false,
    );
    wrap_zst.layout.drop = DropKind::Structural;
    wrap_zst.js.peeled = u32_ty;
    wrap_zst.js.transparent = Some(TransparentField {
        field: FieldIdx(0),
        ty: u32_ty,
    });
    table.insert(wrap_zst);

    // Transparent wrapper `struct WrapStr(String)` with no own `Drop` impl.
    let mut wrap_str = make_desc(
        9,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 14,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: v_name,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Index(0),
                    ty: str_ty,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
        },
        12,
        true,
    );
    wrap_str.layout.drop = DropKind::Structural;
    wrap_str.js.peeled = str_ty;
    wrap_str.js.transparent = Some(TransparentField {
        field: FieldIdx(0),
        ty: str_ty,
    });
    table.insert(wrap_str);

    // `ManuallyDrop<Box<dyn Trait>>` has `needs_drop == false`.
    let mut md_desc = make_desc(
        11,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 15,
            },
            args: vec![box_dyn_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: v_name,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Index(0),
                    ty: box_dyn_ty,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
        },
        8,
        false,
    );
    md_desc.layout.drop = DropKind::None;
    md_desc.js.peeled = raw_ptr_ty;
    md_desc.js.transparent = Some(TransparentField {
        field: FieldIdx(0),
        ty: box_dyn_ty,
    });
    table.insert(md_desc);

    for (vec_id, elem_ty) in [
        (vec_box_dyn_ty, box_dyn_ty),
        (vec_wrap_zst_ty, wrap_zst_drop_ty),
        (vec_wrap_str_ty, wrap_str_ty),
        (vec_manually_drop_ty, manually_drop_box_ty),
    ] {
        let mut v = make_desc(
            vec_id.0,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 20,
                },
                args: vec![elem_ty],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: mires_object::jir::StrId(0),
                    fields: IndexVec::new(),
                    meta: StructMeta::default(),
                },
            },
            12,
            true,
        );
        v.layout.drop = DropKind::Own;
        v.struct_meta_mut().unwrap().candidate = StructCandidate::Vec(HeapAllocator::Global);
        table.insert(v);
    }

    assert!(
        ty_effectively_needs_drop(table, vec_box_dyn_ty, true, true),
        "Vec<Box<dyn Trait>> must keep drop glue when Box<dyn Trait> is newtype-erased"
    );
    assert!(
        ty_effectively_needs_drop(table, vec_wrap_zst_ty, true, true),
        "Vec<WrapZstDrop> must keep drop glue when transparent wrapper has a Drop ZST field"
    );
    assert!(
        !ty_effectively_needs_drop(table, vec_wrap_str_ty, true, true),
        "Vec<WrapStr> stays a no-op under native_string when wrapper has no own/ZST Drop"
    );
    assert!(
        ty_effectively_needs_drop(table, vec_wrap_str_ty, false, true),
        "Vec<WrapStr> still needs drop when native_string is disabled"
    );
    assert!(
        !ty_effectively_needs_drop(table, vec_manually_drop_ty, true, true),
        "Vec<ManuallyDrop<Box<dyn Trait>>> needs no drop"
    );
}

#[test]
fn decoupled_fat_str_preserves_native_string_only_when_string_prov_unobserved() {
    let mut interns = Interns::new();
    interns
        .types
        .insert(make_desc(1, TypeKind::Tuple(Vec::new()), 0, false));
    let root_func = empty_func(1, Vec::new(), Vec::new());
    let root_item = make_item(
        "root",
        "user::root",
        ItemKind::Fn,
        true,
        AllocatorProvider::Default,
        Some(interns),
        BodySemantic::Ordinary,
    );
    let mut table = BTreeMap::new();
    let mut funcs = BTreeMap::new();
    table.insert(JsName::new("root".into()), root_item);
    funcs.insert(JsName::new("root".into()), Ok(root_func));

    let opts = crate::opts::Opts::default()
        .with_optimized()
        .with_profile(Some(Profile::ReleaseSpeed));
    let bv = ByteViewPlan::default();

    let decoupled =
        analyze_reachable_with_str_prov(&table, &funcs, &BTreeMap::new(), &opts, bv, true, false);
    assert!(decoupled.fat_str());
    assert!(
        decoupled.native_string_enabled(),
        "fat_str=true with unobserved String provenance must keep native_string enabled"
    );

    let observed =
        analyze_reachable_with_str_prov(&table, &funcs, &BTreeMap::new(), &opts, bv, true, true);
    assert!(observed.fat_str());
    assert!(
        !observed.native_string_enabled(),
        "observed String provenance must fail closed and disable native_string"
    );
}

#[test]
fn dyn_unsized_zst_erasure_and_plain_box_only_soundness_and_fail_closed() {
    let build_analysis = |mode: &str| -> HeapAnalysis {
        let mut interns = Interns::new();
        let unit_ty = TypeId(1);
        let usize_ty = TypeId(2);
        let s_def = DefinitionId {
            crate_id: 9,
            local_hash: 101,
        };
        let map_def = DefinitionId {
            crate_id: 9,
            local_hash: 102,
        };
        let s_ty = TypeId(10);
        let ref_s_ty = TypeId(11);
        let ptr_s_ty = TypeId(12);
        let ptr_unit_ty = TypeId(13);
        let map_ty = TypeId(20);
        let ref_map_ty = TypeId(21);
        let ptr_map_ty = TypeId(22);
        let dyn_ty = TypeId(30);
        let ref_dyn_ty = TypeId(31);
        let ptr_dyn_ty = TypeId(32);

        interns
            .types
            .insert(make_desc(1, TypeKind::Tuple(Vec::new()), 0, false));
        interns.types.insert(make_desc(
            2,
            TypeKind::Integer {
                signed: false,
                width: mires_object::jir::types::IntWidth::W32,
            },
            4,
            false,
        ));
        let s_vname = interns.intern_str("StrObj");
        interns.types.insert(make_desc(
            10,
            TypeKind::Adt {
                def: s_def,
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: s_vname,
                    fields: IndexVec::new(),
                    meta: StructMeta::default(),
                },
            },
            12,
            true,
        ));
        interns.types.insert(make_ptr_desc(11, s_ty, false, false));
        interns.types.insert(make_ptr_desc(12, s_ty, true, false));
        interns
            .types
            .insert(make_ptr_desc(13, unit_ty, true, false));

        let map_kind = if mode == "enum_boxed" {
            AdtKind::Enum {
                variants: IndexVec::from(vec![
                    VariantDescriptor {
                        name: interns.intern_str("A"),
                        fields: IndexVec::new(),
                        logical_discr: 0,
                    },
                    VariantDescriptor {
                        name: interns.intern_str("B"),
                        fields: IndexVec::new(),
                        logical_discr: 1,
                    },
                ]),
                tag_layout: EnumTagLayout::None,
                result_ok_variant: None,
                tag_key: None,
                meta: EnumMeta::default(),
            }
        } else {
            AdtKind::Struct {
                name: interns.intern_str("Map"),
                fields: IndexVec::new(),
                meta: StructMeta::default(),
            }
        };
        interns.types.insert(make_desc(
            20,
            TypeKind::Adt {
                def: map_def,
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: map_kind,
            },
            16,
            true,
        ));
        interns.types.insert(make_ptr_desc(21, map_ty, false, true));
        interns.types.insert(make_ptr_desc(22, map_ty, true, true));

        let mut dyn_desc = make_desc(
            30,
            TypeKind::Dynamic {
                principal: None,
                auto: Vec::new(),
            },
            0,
            false,
        );
        dyn_desc.layout = LayoutFacts::unknown(false);
        interns.types.insert(dyn_desc);
        let mut ref_dyn = make_ptr_desc(31, dyn_ty, false, false);
        ref_dyn.js.shape = JsShape::Pointer(PointerForm::FatDyn);
        interns.types.insert(ref_dyn);
        let mut ptr_dyn = make_ptr_desc(32, dyn_ty, true, false);
        ptr_dyn.js.shape = JsShape::Pointer(PointerForm::FatDyn);
        interns.types.insert(ptr_dyn);

        let mk_op = |res: Option<u32>, kind: OpKind| Op {
            result: res.map(ValueId),
            origin: OriginId(0),
            kind,
        };
        let vdef = |ty: TypeId| ValueDef {
            ty,
            origin: OriginId(0),
            carrier: Carrier::Baseline,
        };

        let values = vec![
            vdef(ref_s_ty),    // 0: &StrObj
            vdef(ref_map_ty),  // 1: &mut Map
            vdef(ptr_unit_ty), // 2: external *const ()
            vdef(ptr_s_ty),    // 3: *const StrObj (2-step ZST erasure)
            vdef(ptr_unit_ty), // 4: *const () erased from &StrObj
            vdef(ptr_map_ty),  // 5: *mut Map (DormantMutRef)
            vdef(ref_dyn_ty),  // 6: &dyn Trait
            vdef(ptr_dyn_ty),  // 7: *const dyn Trait
            vdef(map_ty),      // 8: Map deref
            vdef(usize_ty),    // 9: bool/usize result
        ];
        let mut ops = vec![
            // 2-step `&StrObj -> *const StrObj -> *const ()` (`Argument::new_display` pattern)
            mk_op(
                Some(3),
                OpKind::Cast {
                    kind: CastKind::PointerCoercion,
                    v: ValueId(0),
                    from: ref_s_ty,
                    to: ptr_s_ty,
                },
            ),
            mk_op(
                Some(4),
                OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: ValueId(3),
                    from: ptr_s_ty,
                    to: ptr_unit_ty,
                },
            ),
            // `&mut Map -> *mut Map` + read-only deref (`DormantMutRef` pattern)
            mk_op(
                Some(5),
                OpKind::Cast {
                    kind: CastKind::PointerCoercion,
                    v: ValueId(1),
                    from: ref_map_ty,
                    to: ptr_map_ty,
                },
            ),
            mk_op(Some(8), OpKind::Deref(ValueId(5))),
            // `&StrObj -> &dyn Trait` (no unref unless `mode == "dyn_unref"`)
            mk_op(
                Some(6),
                OpKind::Cast {
                    kind: CastKind::PointerCoercion,
                    v: ValueId(0),
                    from: ref_s_ty,
                    to: ref_dyn_ty,
                },
            ),
        ];
        match mode {
            "clean" | "enum_boxed" => {}
            "zst_cmp" => {
                ops.push(mk_op(
                    Some(9),
                    OpKind::Binary {
                        op: BinaryOp::Eq,
                        l: ValueId(2),
                        r: ValueId(4),
                        ty: ptr_unit_ty,
                    },
                ));
            }
            "dyn_unref" => {
                ops.push(mk_op(
                    Some(7),
                    OpKind::Cast {
                        kind: CastKind::PointerCoercion,
                        v: ValueId(6),
                        from: ref_dyn_ty,
                        to: ptr_dyn_ty,
                    },
                ));
            }
            "store_through" => {
                ops.push(mk_op(
                    None,
                    OpKind::StoreThrough {
                        ptr: ValueId(5),
                        v: ValueId(8),
                    },
                ));
            }
            "ptr_eq" => {
                ops.push(mk_op(
                    Some(9),
                    OpKind::Binary {
                        op: BinaryOp::Eq,
                        l: ValueId(5),
                        r: ValueId(5),
                        ty: ptr_map_ty,
                    },
                ));
            }
            _ => unreachable!(),
        }
        let mut root_func = empty_func(1, ops, values);
        *root_func.params_mut() = vec![ValueId(0), ValueId(1), ValueId(2)];
        root_func.sig.arguments = vec![ref_s_ty, ref_map_ty, ptr_unit_ty];
        root_func.sig.result = ptr_map_ty;
        root_func.blocks[RBlockId(0)].term = RTerm::Return(Some(ValueId(5)));

        let root_item = make_item(
            "root",
            "user::root",
            ItemKind::Fn,
            true,
            AllocatorProvider::Default,
            Some(interns),
            BodySemantic::Ordinary,
        );
        let mut table = BTreeMap::new();
        let mut funcs = BTreeMap::new();
        table.insert(JsName::new("root".into()), root_item);
        funcs.insert(JsName::new("root".into()), Ok(root_func));

        let opts = crate::opts::Opts::default()
            .with_optimized()
            .with_profile(Some(Profile::ReleaseSpeed));
        analyze_reachable_with_str_prov_ex(
            &table,
            &funcs,
            &BTreeMap::new(),
            &opts,
            ByteViewPlan::proxy_free_elide_scalar(),
            false,
            false,
        )
    };

    let clean = build_analysis("clean");
    assert!(
        clean.plain_box_only && !clean.plan.any_boxed() && clean.plan.boxed_defs.is_empty(),
        "clean ZST ref-erasure + read-only DormantMutRef struct + unref-free dyn must enable plain_box_only"
    );

    let zst_cmp = build_analysis("zst_cmp");
    assert!(
        !zst_cmp.plain_box_only && zst_cmp.plan.any_boxed(),
        "comparing *const () must fail closed and retain ZST-erased refs in boxed_defs"
    );

    let dyn_unref = build_analysis("dyn_unref");
    assert!(
        !dyn_unref.plain_box_only && dyn_unref.plan.any_boxed(),
        "coercing &dyn Trait -> *const dyn Trait (unref) must fail closed"
    );

    let store = build_analysis("store_through");
    assert!(
        !store.plain_box_only && store.plan.any_boxed(),
        "StoreThrough on *mut Map must require WeakMap box tracking"
    );

    let ptr_eq = build_analysis("ptr_eq");
    assert!(
        !ptr_eq.plain_box_only && ptr_eq.plan.any_boxed(),
        "pointer equality on *mut Map must require WeakMap box tracking"
    );

    let enum_boxed = build_analysis("enum_boxed");
    assert!(
        !enum_boxed.plain_box_only && enum_boxed.plan.any_boxed(),
        "multi-variant enum raw box must fail closed and keep WeakMap tracking"
    );
}

#[test]
fn field_slot_borrow_of_indirect_enum_marks_container_boxed_when_addr_observed() {
    // Mirrors `slab::Slab::key_of` (`MIRES-ECO-025`): borrowing a direct non-ZST field
    // (`&entry.Occupied._0`, producing `{ $b: entry, $o: "_0" }`) from an indirect `Entry<T>`
    // and later exposing its address via `PointerExposeProvenance` (`*const T as usize`) must
    // keep `Entry` in `boxed_defs` / `needs_weakmap_box`, even when `Entry<()>` is NullNiche.
    let run_case = |expose_addr: bool, use_str_payload: bool| -> HeapAnalysis {
        let mut interns = Interns::new();
        let i32_ty = TypeId(1);
        let usize_ty = TypeId(2);
        let str_ty = TypeId(3);
        let ref_str_ty = TypeId(4);
        let payload_ty = if use_str_payload { ref_str_ty } else { i32_ty };
        let entry_def = DefinitionId {
            crate_id: 9,
            local_hash: 205,
        };
        let entry_ty = TypeId(10);
        let ref_entry_ty = TypeId(11);
        let ref_payload_ty = TypeId(12);
        let ptr_payload_ty = TypeId(13);

        interns.types.insert(make_desc(
            1,
            TypeKind::Integer {
                signed: true,
                width: mires_object::jir::types::IntWidth::W32,
            },
            4,
            false,
        ));
        interns.types.insert(make_desc(
            2,
            TypeKind::Integer {
                signed: false,
                width: mires_object::jir::types::IntWidth::W32,
            },
            4,
            false,
        ));
        let mut str_desc = make_desc(3, TypeKind::Str, 0, false);
        str_desc.layout = LayoutFacts::unsized_layout(0, std::num::NonZeroU64::MIN);
        interns.types.insert(str_desc);
        interns.types.insert(make_ptr_desc(4, str_ty, false, false));

        let v_vacant = interns.intern_str("Vacant");
        let v_occupied = interns.intern_str("Occupied");
        let mut entry_desc = make_desc(
            10,
            TypeKind::Adt {
                def: entry_def,
                args: vec![payload_ty],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Enum {
                    variants: IndexVec::from(vec![
                        VariantDescriptor {
                            name: v_vacant,
                            fields: IndexVec::from(vec![FieldDescriptor {
                                key: FieldKey::Index(0),
                                ty: usize_ty,
                                offset: 4,
                            }]),
                            logical_discr: 0,
                        },
                        VariantDescriptor {
                            name: v_occupied,
                            fields: IndexVec::from(vec![FieldDescriptor {
                                key: FieldKey::Index(0),
                                ty: payload_ty,
                                offset: 4,
                            }]),
                            logical_discr: 1,
                        },
                    ]),
                    tag_layout: EnumTagLayout::None,
                    result_ok_variant: None,
                    tag_key: None,
                    meta: EnumMeta::default(),
                },
            },
            8,
            true,
        );
        entry_desc.js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
        interns.types.insert(entry_desc);
        interns
            .types
            .set_specialized_enum_repr(entry_ty, SpecializedEnumRepr::IntTag { fieldless: false });
        interns
            .types
            .insert(make_ptr_desc(11, entry_ty, false, false));
        interns
            .types
            .insert(make_ptr_desc(12, payload_ty, false, false));
        interns
            .types
            .insert(make_ptr_desc(13, payload_ty, true, false));

        let mk_op = |res: Option<u32>, kind: OpKind| Op {
            result: res.map(ValueId),
            origin: OriginId(0),
            kind,
        };
        let mk_val = |ty: TypeId| ValueDef {
            ty,
            origin: OriginId(0),
            carrier: Carrier::Baseline,
        };

        let mut values = vec![
            mk_val(ref_entry_ty),
            mk_val(ref_payload_ty),
            mk_val(ptr_payload_ty),
            mk_val(usize_ty),
        ];
        let mut ops = vec![
            mk_op(
                Some(1),
                OpKind::BorrowView {
                    root: Root::Value(ValueId(0)),
                    path: vec![
                        Proj::Deref,
                        Proj::Downcast { variant: 1 },
                        Proj::Field {
                            field: 0,
                            ty: payload_ty,
                        },
                    ],
                    mutable: false,
                },
            ),
            mk_op(
                Some(2),
                OpKind::Cast {
                    kind: CastKind::PointerCoercion,
                    v: ValueId(1),
                    from: ref_payload_ty,
                    to: ptr_payload_ty,
                },
            ),
        ];
        if expose_addr {
            ops.push(mk_op(
                Some(3),
                OpKind::Cast {
                    kind: CastKind::PointerExposeProvenance,
                    v: ValueId(2),
                    from: ptr_payload_ty,
                    to: usize_ty,
                },
            ));
        } else {
            values.pop();
        }
        let mut root_func = empty_func(1, ops, values);
        *root_func.params_mut() = vec![ValueId(0)];
        root_func.sig.arguments = vec![ref_entry_ty];
        root_func.sig.result = if expose_addr {
            usize_ty
        } else {
            ref_payload_ty
        };
        root_func.blocks[RBlockId(0)].term =
            RTerm::Return(Some(if expose_addr { ValueId(3) } else { ValueId(1) }));

        let root_item = make_item(
            "root",
            "user::root",
            ItemKind::Fn,
            true,
            AllocatorProvider::Default,
            Some(interns),
            BodySemantic::Ordinary,
        );
        let mut table = BTreeMap::new();
        let mut funcs = BTreeMap::new();
        table.insert(JsName::new("root".into()), root_item);
        funcs.insert(JsName::new("root".into()), Ok(root_func));

        let opts = crate::opts::Opts::default()
            .with_optimized()
            .with_profile(Some(Profile::ReleaseSpeed));
        analyze_reachable_with_str_prov_ex(
            &table,
            &funcs,
            &BTreeMap::new(),
            &opts,
            ByteViewPlan::proxy_free_elide_scalar(),
            false,
            false,
        )
    };

    let entry_def = DefinitionId {
        crate_id: 9,
        local_hash: 205,
    };
    let i32_exposed = run_case(true, false);
    assert!(
        i32_exposed.plan.boxed_defs.contains(&entry_def),
        "exposing address of borrowed &i32 field must keep Entry in boxed_defs"
    );
    let str_exposed = run_case(true, true);
    assert!(
        str_exposed.plan.boxed_defs.contains(&entry_def),
        "exposing address of borrowed &&str field must keep Entry in boxed_defs"
    );
    let unobserved = run_case(false, false);
    assert!(
        !unobserved.plan.boxed_defs.contains(&entry_def),
        "borrowing &i32 field without observing pointer address must NOT poison boxed_defs"
    );
}

#[test]
fn zst_field_borrow_only_boxes_container_when_raw_zst_addr_observed() {
    let zst_def = DefinitionId {
        crate_id: 9,
        local_hash: 301,
    };
    let entry_def = DefinitionId {
        crate_id: 9,
        local_hash: 302,
    };
    let run_case = |observe_via_raw_deref: bool| {
        let mut interns = Interns::new();
        let usize_ty = TypeId(1);
        let zst_ty = TypeId(2);
        let entry_ty = TypeId(10);
        let ref_entry_ty = TypeId(11);
        let ref_zst_ty = TypeId(12);
        let ptr_zst_ty = TypeId(13);

        interns.types.insert(make_desc(
            1,
            TypeKind::Integer {
                signed: false,
                width: mires_object::jir::types::IntWidth::W64,
            },
            8,
            false,
        ));
        let z_name = interns.intern_str("ZstMarker");
        let zst_desc = make_desc(
            2,
            TypeKind::Adt {
                def: zst_def,
                args: vec![],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: z_name,
                    fields: IndexVec::new(),
                    meta: StructMeta::default(),
                },
            },
            0,
            false,
        );
        interns.types.insert(zst_desc);

        let v_vacant = interns.intern_str("Vacant");
        let v_tag = interns.intern_str("Tag");
        let mut entry_desc = make_desc(
            10,
            TypeKind::Adt {
                def: entry_def,
                args: vec![],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Enum {
                    variants: IndexVec::from(vec![
                        VariantDescriptor {
                            name: v_vacant,
                            fields: IndexVec::from(vec![FieldDescriptor {
                                key: FieldKey::Index(0),
                                ty: usize_ty,
                                offset: 8,
                            }]),
                            logical_discr: 0,
                        },
                        VariantDescriptor {
                            name: v_tag,
                            fields: IndexVec::from(vec![FieldDescriptor {
                                key: FieldKey::Index(0),
                                ty: zst_ty,
                                offset: 0,
                            }]),
                            logical_discr: 1,
                        },
                    ]),
                    tag_layout: EnumTagLayout::None,
                    result_ok_variant: None,
                    tag_key: None,
                    meta: EnumMeta::default(),
                },
            },
            16,
            true,
        );
        entry_desc.js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
        interns.types.insert(entry_desc);
        interns
            .types
            .set_specialized_enum_repr(entry_ty, SpecializedEnumRepr::IntTag { fieldless: false });
        interns
            .types
            .insert(make_ptr_desc(11, entry_ty, false, false));
        interns
            .types
            .insert(make_ptr_desc(12, zst_ty, false, false));
        interns.types.insert(make_ptr_desc(13, zst_ty, true, false));

        let mk_op = |res: Option<u32>, kind: OpKind| Op {
            result: res.map(ValueId),
            origin: OriginId(0),
            kind,
        };
        let mk_val = |ty: TypeId| ValueDef {
            ty,
            origin: OriginId(0),
            carrier: Carrier::Baseline,
        };

        let mut values = vec![
            mk_val(ref_entry_ty),
            mk_val(ref_zst_ty),
            mk_val(ptr_zst_ty),
            mk_val(usize_ty),
        ];
        let mut ops = vec![mk_op(
            Some(1),
            OpKind::BorrowView {
                root: Root::Value(ValueId(0)),
                path: vec![
                    Proj::Deref,
                    Proj::Downcast { variant: 1 },
                    Proj::Field {
                        field: 0,
                        ty: zst_ty,
                    },
                ],
                mutable: false,
            },
        )];
        if observe_via_raw_deref {
            ops.push(mk_op(
                Some(2),
                OpKind::RawView {
                    root: Root::Value(ValueId(1)),
                    path: vec![Proj::Deref],
                    mutable: false,
                },
            ));
            ops.push(mk_op(
                Some(3),
                OpKind::Cast {
                    kind: CastKind::PointerExposeProvenance,
                    v: ValueId(2),
                    from: ptr_zst_ty,
                    to: usize_ty,
                },
            ));
        } else {
            values.truncate(2);
        }
        let mut root_func = empty_func(1, ops, values);
        *root_func.params_mut() = vec![ValueId(0)];
        root_func.sig.arguments = vec![ref_entry_ty];
        root_func.sig.result = if observe_via_raw_deref {
            usize_ty
        } else {
            ref_zst_ty
        };
        root_func.blocks[RBlockId(0)].term = RTerm::Return(Some(if observe_via_raw_deref {
            ValueId(3)
        } else {
            ValueId(1)
        }));

        let types_copy = interns.types.clone();
        let root_item = make_item(
            "root",
            "user::root",
            ItemKind::Fn,
            true,
            AllocatorProvider::Default,
            Some(interns),
            BodySemantic::Ordinary,
        );
        let mut table = BTreeMap::new();
        let mut funcs = BTreeMap::new();
        table.insert(JsName::new("root".into()), root_item);
        funcs.insert(JsName::new("root".into()), Ok(root_func));

        let opts = crate::opts::Opts::default()
            .with_optimized()
            .with_profile(Some(Profile::ReleaseSpeed));
        let analysis = analyze_reachable_with_str_prov_ex(
            &table,
            &funcs,
            &BTreeMap::new(),
            &opts,
            ByteViewPlan::proxy_free_elide_scalar(),
            false,
            false,
        );
        (analysis, types_copy, zst_ty)
    };

    let (unobserved, types_u, zst_ty_u) = run_case(false);
    assert!(
        !unobserved.plan.boxed_defs.contains(&entry_def),
        "borrowing &ZstMarker without raw pointer observation must NOT box container"
    );
    assert!(
        !unobserved.plan.zst_field_needs_addr(&types_u, zst_ty_u),
        "unobserved ZstMarker must NOT request __rt.box in place.rs::step_field"
    );

    let (observed, types_o, zst_ty_o) = run_case(true);
    assert!(
        observed.plan.boxed_defs.contains(&entry_def),
        "RawView [Deref] + expose provenance on &ZstMarker must mark enclosing enum boxed"
    );
    assert!(
        observed.plan.zst_field_needs_addr(&types_o, zst_ty_o),
        "observed ZstMarker must preserve container address in place.rs::step_field"
    );
}

#[test]
fn peeled_typed_array_kind_accepts_safe_wrappers_and_rejects_unsafe_ones() {
    use mires_object::jir::interns::StrId;
    use mires_object::jir::types::{
        EnumRepr, FieldDescriptor, FieldKey, IntFacts, JsFacts, LayoutFacts, PinnedBoundary,
        TransparentField, VariantDescriptor,
    };

    let base_js = JsFacts::plain;

    let mut interns = Interns::new();
    let s_f0 = interns.intern_str("_0");
    let s_a = interns.intern_str("A");
    let s_b = interns.intern_str("B");
    let s_unsafe_cell = interns.intern_str("UnsafeCell");
    let s_sync_unsafe = interns.intern_str("SyncUnsafeCell");
    let s_opaque_cell = interns.intern_str("std::cell::UnsafeCell<u32>");

    let mk_prim = |id: u32, kind: TypeKind, size: u64| {
        let mut js = base_js(TypeId(id as u128));
        if let TypeKind::Integer { signed, width } = kind {
            js.shape = JsShape::Int(IntFacts { signed, width });
        }
        TypeDescriptor {
            id: TypeId(id as u128),
            name: None,
            kind,
            layout: LayoutFacts::sized(size, std::num::NonZeroU64::new(size).unwrap()),
            js,
        }
    };

    let t_u8 = TypeId(1);
    let t_u16 = TypeId(2);
    let t_u32 = TypeId(3);
    let t_i32 = TypeId(4);
    let t_f32 = TypeId(5);
    let t_f64 = TypeId(6);
    let t_u64 = TypeId(7);
    let t_char = TypeId(8);
    let t_pattern = TypeId(9);
    let t_small_idx = TypeId(10);
    let t_state_id = TypeId(11);
    let t_nonmax = TypeId(12);
    let t_num_i16 = TypeId(13);
    let t_num_u64 = TypeId(14);
    let t_inttag_u8 = TypeId(15);
    let t_inttag_nonzero = TypeId(16);
    let t_inttag_payload = TypeId(17);
    let t_null_niche = TypeId(18);
    let t_host = TypeId(19);
    let t_boundary_kind = TypeId(20);
    let t_candidate = TypeId(21);
    let t_maybe_uninit = TypeId(22);
    let t_unsafe_cell = TypeId(23);
    let t_sync_unsafe_cell = TypeId(24);
    let t_empty_variants_cell = TypeId(25);
    let t_needs_drop = TypeId(26);
    let t_own_drop = TypeId(27);
    let t_misaligned = TypeId(28);
    let t_wrong_size = TypeId(29);
    let t_wrap_unsafe_cell = TypeId(30);

    interns.types.insert(mk_prim(
        1,
        TypeKind::Integer {
            signed: false,
            width: mires_object::jir::types::IntWidth::W8,
        },
        1,
    ));
    interns.types.insert(mk_prim(
        2,
        TypeKind::Integer {
            signed: false,
            width: mires_object::jir::types::IntWidth::W16,
        },
        2,
    ));
    interns.types.insert(mk_prim(
        3,
        TypeKind::Integer {
            signed: false,
            width: mires_object::jir::types::IntWidth::W32,
        },
        4,
    ));
    interns.types.insert(mk_prim(
        4,
        TypeKind::Integer {
            signed: true,
            width: mires_object::jir::types::IntWidth::W32,
        },
        4,
    ));
    interns.types.insert(mk_prim(
        5,
        TypeKind::Float(mires_object::jir::types::FloatWidth::F32),
        4,
    ));
    interns.types.insert(mk_prim(
        6,
        TypeKind::Float(mires_object::jir::types::FloatWidth::F64),
        8,
    ));
    interns.types.insert(mk_prim(
        7,
        TypeKind::Integer {
            signed: false,
            width: mires_object::jir::types::IntWidth::W64,
        },
        8,
    ));
    interns.types.insert(mk_prim(8, TypeKind::Char, 4));
    interns
        .types
        .insert(mk_prim(9, TypeKind::Pattern(t_u32), 4));

    let mk_wrap =
        |id: TypeId, inner: TypeId, peeled: TypeId, vname: StrId, size: u64, align: u64| {
            TypeDescriptor {
                id,
                name: Some(vname),
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 1,
                        local_hash: id.0 as u64,
                    },
                    args: Vec::new(),
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: mires_object::jir::types::AdtKind::Struct {
                        name: vname,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Transparent,
                            ty: inner,
                            offset: 0,
                        }]),
                        meta: StructMeta::default(),
                    },
                },
                layout: LayoutFacts::sized(size, std::num::NonZeroU64::new(align).unwrap()),
                js: {
                    let mut js = base_js(peeled);
                    js.transparent = Some(TransparentField {
                        field: FieldIdx(0),
                        ty: inner,
                    });
                    js
                },
            }
        };

    interns
        .types
        .insert(mk_wrap(t_small_idx, t_u32, t_u32, s_a, 4, 4));
    interns
        .types
        .insert(mk_wrap(t_state_id, t_small_idx, t_u32, s_a, 4, 4));
    interns
        .types
        .insert(mk_wrap(t_nonmax, t_pattern, t_u32, s_a, 4, 4));

    let insert_enum = |interns: &mut Interns,
                       id: TypeId,
                       size: u64,
                       repr: EnumRepr,
                       tags: &[i128],
                       payload: bool| {
        let variants: IndexVec<VariantIdx, VariantDescriptor> = tags
            .iter()
            .enumerate()
            .map(|(i, &logical)| VariantDescriptor {
                name: if i == 0 { s_a } else { s_b },
                fields: if payload && i == 1 {
                    IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_f0),
                        ty: t_u32,
                        offset: 4,
                    }])
                } else {
                    IndexVec::new()
                },
                logical_discr: logical,
            })
            .collect();
        let (wire_repr, spec_repr) = match repr {
            EnumRepr::Wire(w) => (w, None),
            EnumRepr::Specialized(s) => {
                let fieldless = matches!(s, SpecializedEnumRepr::IntTag { fieldless: true });
                (WireEnumRepr::Tag { fieldless }, Some(s))
            }
        };
        let tag_width = IntWidth::from_bytes(size as u8).unwrap_or(IntWidth::W8);
        interns.types.insert(TypeDescriptor {
            id,
            name: Some(s_a),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: id.0 as u64,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Enum {
                    variants,
                    tag_layout: EnumTagLayout::Direct(tag_width),
                    result_ok_variant: None,
                    tag_key: None,
                    meta: EnumMeta::default(),
                },
            },
            layout: LayoutFacts::sized(size, std::num::NonZeroU64::new(size).unwrap()),
            js: {
                let mut js = base_js(id);
                js.shape = JsShape::Enum(wire_repr);
                js
            },
        });
        if let Some(spec) = spec_repr {
            interns.types.set_specialized_enum_repr(id, spec);
        }
    };

    insert_enum(
        &mut interns,
        t_num_i16,
        2,
        EnumRepr::Wire(WireEnumRepr::Number {
            width: IntWidth::W16,
            signed: true,
        }),
        &[0, 1],
        false,
    );
    insert_enum(
        &mut interns,
        t_num_u64,
        8,
        EnumRepr::Wire(WireEnumRepr::Number {
            width: IntWidth::W64,
            signed: false,
        }),
        &[0, 1],
        false,
    );
    insert_enum(
        &mut interns,
        t_inttag_u8,
        1,
        EnumRepr::Specialized(SpecializedEnumRepr::IntTag { fieldless: true }),
        &[0, 1],
        false,
    );
    // Variant 0 has logical/physical tag 1, variant 1 has 0 -> zeroed bytes map to variant 1!
    insert_enum(
        &mut interns,
        t_inttag_nonzero,
        1,
        EnumRepr::Specialized(SpecializedEnumRepr::IntTag { fieldless: true }),
        &[1, 0],
        false,
    );
    insert_enum(
        &mut interns,
        t_inttag_payload,
        8,
        EnumRepr::Specialized(SpecializedEnumRepr::IntTag { fieldless: false }),
        &[0, 1],
        true,
    );
    insert_enum(
        &mut interns,
        t_null_niche,
        4,
        EnumRepr::Specialized(SpecializedEnumRepr::NullNiche {
            none_variant: VariantIdx(0),
            some_variant: VariantIdx(1),
        }),
        &[0, 1],
        true,
    );

    let mut d_host = mk_wrap(t_host, t_u32, t_u32, s_a, 4, 4);
    if let TypeKind::Adt { boundary, .. } = &mut d_host.kind {
        *boundary = PinnedBoundary::Host;
    }
    interns.types.insert(d_host);

    let mut d_bk = mk_wrap(t_boundary_kind, t_u32, t_u32, s_a, 4, 4);
    d_bk.struct_meta_mut().unwrap().boundary_kind = StructBoundaryKind::String;
    interns.types.insert(d_bk);

    let mut d_cand = mk_wrap(t_candidate, t_u32, t_u32, s_a, 4, 4);
    d_cand.struct_meta_mut().unwrap().candidate = StructCandidate::Vec(HeapAllocator::Global);
    interns.types.insert(d_cand);

    let mut d_mu = mk_wrap(t_maybe_uninit, t_u32, t_u32, s_a, 4, 4);
    d_mu.js.crosses_transparent_union = true;
    interns.types.insert(d_mu);

    interns
        .types
        .insert(mk_wrap(t_unsafe_cell, t_u32, t_u32, s_unsafe_cell, 4, 4));
    interns.types.insert(mk_wrap(
        t_sync_unsafe_cell,
        t_u32,
        t_u32,
        s_sync_unsafe,
        4,
        4,
    ));
    let mut d_empty_cell = mk_wrap(t_empty_variants_cell, t_u32, t_u32, s_opaque_cell, 4, 4);
    if let TypeKind::Adt { kind, .. } = &mut d_empty_cell.kind {
        *kind = AdtKind::Opaque;
    }
    interns.types.insert(d_empty_cell);
    interns
        .types
        .insert(mk_wrap(t_wrap_unsafe_cell, t_unsafe_cell, t_u32, s_a, 4, 4));

    let mut d_nd = mk_wrap(t_needs_drop, t_u32, t_u32, s_a, 4, 4);
    d_nd.layout.drop = DropKind::Structural;
    interns.types.insert(d_nd);

    let mut d_od = mk_wrap(t_own_drop, t_u32, t_u32, s_a, 4, 4);
    d_od.layout.drop = DropKind::Own;
    interns.types.insert(d_od);

    // Over-aligned `#[repr(align(16))] struct Aligned(u32)` -> size=16, align=16 != 4.
    interns
        .types
        .insert(mk_wrap(t_misaligned, t_u32, t_u32, s_a, 4, 16));
    interns
        .types
        .insert(mk_wrap(t_wrong_size, t_u32, t_u32, s_a, 8, 4));

    // Positive cases:
    assert_eq!(
        peeled_typed_array_kind(&interns.types, &interns, t_u8),
        Some((0, 1))
    );
    assert_eq!(
        peeled_typed_array_kind(&interns.types, &interns, t_u16),
        Some((2, 2))
    );
    assert_eq!(
        peeled_typed_array_kind(&interns.types, &interns, t_u32),
        Some((4, 4))
    );
    assert_eq!(
        peeled_typed_array_kind(&interns.types, &interns, t_i32),
        Some((5, 4))
    );
    assert_eq!(
        peeled_typed_array_kind(&interns.types, &interns, t_f32),
        Some((6, 4))
    );
    assert_eq!(
        peeled_typed_array_kind(&interns.types, &interns, t_f64),
        Some((7, 8))
    );
    assert_eq!(
        peeled_typed_array_kind(&interns.types, &interns, t_char),
        Some((4, 4))
    );
    assert_eq!(
        peeled_typed_array_kind(&interns.types, &interns, t_pattern),
        Some((4, 4))
    );
    assert_eq!(
        peeled_typed_array_kind(&interns.types, &interns, t_small_idx),
        Some((4, 4))
    );
    assert_eq!(
        peeled_typed_array_kind(&interns.types, &interns, t_state_id),
        Some((4, 4))
    );
    assert_eq!(
        peeled_typed_array_kind(&interns.types, &interns, t_nonmax),
        Some((4, 4))
    );
    assert_eq!(
        peeled_typed_array_kind(&interns.types, &interns, t_num_i16),
        Some((3, 2))
    );
    assert_eq!(
        peeled_typed_array_kind(&interns.types, &interns, t_inttag_u8),
        Some((0, 1))
    );
    assert_eq!(
        peeled_typed_array_kind(&interns.types, &interns, t_inttag_nonzero),
        Some((0, 1))
    );

    // Zeroed soundness checks:
    assert!(ta_zero_is_numeric_zero(&interns.types, &interns, t_u32));
    assert!(ta_zero_is_numeric_zero(&interns.types, &interns, t_char));
    assert!(ta_zero_is_numeric_zero(
        &interns.types,
        &interns,
        t_state_id
    ));
    assert!(ta_zero_is_numeric_zero(&interns.types, &interns, t_num_i16));
    assert!(ta_zero_is_numeric_zero(
        &interns.types,
        &interns,
        t_inttag_u8
    ));
    assert!(
        !ta_zero_is_numeric_zero(&interns.types, &interns, t_inttag_nonzero),
        "fieldless IntTag whose zero-byte variant is index 1 must NOT use bare zeroed TypedArray"
    );

    // Negative / fail-closed cases:
    for (label, ty) in [
        ("u64", t_u64),
        ("64-bit EnumRepr::Number", t_num_u64),
        ("payload IntTag", t_inttag_payload),
        ("NullNiche", t_null_niche),
        ("PinnedBoundary::Host", t_host),
        ("BoundaryKind != None", t_boundary_kind),
        ("RepresentationCandidate != None", t_candidate),
        ("MaybeUninit / crosses_transparent_union", t_maybe_uninit),
        ("UnsafeCell", t_unsafe_cell),
        ("SyncUnsafeCell", t_sync_unsafe_cell),
        ("empty-variants UnsafeCell", t_empty_variants_cell),
        ("wrapper around UnsafeCell", t_wrap_unsafe_cell),
        ("needs_drop", t_needs_drop),
        ("has_own_drop", t_own_drop),
        ("misaligned align != bytes", t_misaligned),
        ("mismatched size != bytes", t_wrong_size),
    ] {
        assert_eq!(
            peeled_typed_array_kind(&interns.types, &interns, ty),
            None,
            "{label} must be rejected by peeled_typed_array_kind"
        );
    }
}

#[test]
fn slice_elem_raw_ptr_does_not_poison_unrelated_struct_with_same_scalar_field() {
    #[derive(Clone, Copy)]
    enum Mode {
        SliceOnlyWithEscapedBorrow,
        UnrelatedParamCastWithLocalDeref,
        ParamCastWithEscapedBorrow,
    }
    let run_case = |mode: Mode| {
        let mut interns = Interns::default();
        let u8_ty = TypeId(1);
        let slice_u8_ty = TypeId(2);
        let ref_slice_u8_ty = TypeId(3);
        let ref_u8_ty = TypeId(4);
        let ptr_u8_ty = TypeId(5);
        let usize_ty = TypeId(6);
        let change_ty = TypeId(7);
        let ref_change_ty = TypeId(8);
        let pair_ty = TypeId(9);
        interns.types.insert(make_desc(
            1,
            TypeKind::Integer {
                signed: false,
                width: mires_object::jir::types::IntWidth::W8,
            },
            1,
            false,
        ));
        let mut slice_desc = make_desc(2, TypeKind::Slice(u8_ty), 0, true);
        slice_desc.layout = LayoutFacts::unsized_layout(0, std::num::NonZeroU64::MIN);
        interns.types.insert(slice_desc);
        interns
            .types
            .insert(make_ptr_desc(3, slice_u8_ty, false, false));
        interns.types.insert(make_ptr_desc(4, u8_ty, false, false));
        interns.types.insert(make_ptr_desc(5, u8_ty, true, false));
        interns.types.insert(make_desc(
            6,
            TypeKind::Integer {
                signed: false,
                width: mires_object::jir::types::IntWidth::W32,
            },
            4,
            false,
        ));
        let change_def = DefinitionId {
            crate_id: 90,
            local_hash: 9001,
        };
        let c_name = interns.intern_str("Change");
        let k_name = interns.intern_str("kind");
        let cnt_name = interns.intern_str("count");
        interns.types.insert(make_desc(
            7,
            TypeKind::Adt {
                def: change_def,
                args: vec![],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: mires_object::jir::types::AdtKind::Struct {
                    name: c_name,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(k_name),
                            ty: u8_ty,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(cnt_name),
                            ty: usize_ty,
                            offset: 4,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            8,
            true,
        ));
        interns
            .types
            .insert(make_ptr_desc(8, change_ty, false, false));
        interns.types.insert(make_desc(
            9,
            TypeKind::Tuple(vec![ref_u8_ty, usize_ty]),
            8,
            true,
        ));

        let mk_op = |res: Option<u32>, kind: OpKind| Op {
            result: res.map(ValueId),
            origin: OriginId(0),
            kind,
        };
        let mk_val = |ty: TypeId| ValueDef {
            ty,
            origin: OriginId(0),
            carrier: Carrier::Baseline,
        };

        let mut ops = vec![mk_op(
            Some(3),
            OpKind::BorrowView {
                root: Root::Value(ValueId(0)),
                path: vec![
                    Proj::Deref,
                    Proj::Field {
                        field: 0,
                        ty: u8_ty,
                    },
                ],
                mutable: false,
            },
        )];
        let mut values = vec![
            mk_val(ref_change_ty),
            mk_val(ref_slice_u8_ty),
            mk_val(ref_u8_ty),
            mk_val(ref_u8_ty),
            mk_val(ptr_u8_ty),
            mk_val(usize_ty),
        ];
        match mode {
            Mode::SliceOnlyWithEscapedBorrow => {
                values.push(mk_val(pair_ty));
                ops.push(mk_op(
                    Some(4),
                    OpKind::RawView {
                        root: Root::Value(ValueId(1)),
                        path: vec![
                            Proj::Deref,
                            Proj::ConstantIndex {
                                offset: 0,
                                min_length: 1,
                                from_end: false,
                            },
                        ],
                        mutable: false,
                    },
                ));
                ops.push(mk_op(
                    Some(5),
                    OpKind::Cast {
                        kind: CastKind::PointerExposeProvenance,
                        v: ValueId(4),
                        from: ptr_u8_ty,
                        to: usize_ty,
                    },
                ));
                ops.push(mk_op(
                    Some(6),
                    OpKind::Aggregate {
                        ty: pair_ty,
                        variant: 0,
                        active_field: None,
                        fields: vec![ValueId(3), ValueId(5)],
                    },
                ));
            }
            Mode::UnrelatedParamCastWithLocalDeref => {
                values.push(mk_val(u8_ty));
                ops.push(mk_op(Some(6), OpKind::Deref(ValueId(3))));
                ops.push(mk_op(
                    Some(4),
                    OpKind::Cast {
                        kind: CastKind::PointerCoercion,
                        v: ValueId(2),
                        from: ref_u8_ty,
                        to: ptr_u8_ty,
                    },
                ));
                ops.push(mk_op(
                    Some(5),
                    OpKind::Cast {
                        kind: CastKind::PointerExposeProvenance,
                        v: ValueId(4),
                        from: ptr_u8_ty,
                        to: usize_ty,
                    },
                ));
            }
            Mode::ParamCastWithEscapedBorrow => {
                values.push(mk_val(pair_ty));
                ops.push(mk_op(
                    Some(4),
                    OpKind::Cast {
                        kind: CastKind::PointerCoercion,
                        v: ValueId(2),
                        from: ref_u8_ty,
                        to: ptr_u8_ty,
                    },
                ));
                ops.push(mk_op(
                    Some(5),
                    OpKind::Cast {
                        kind: CastKind::PointerExposeProvenance,
                        v: ValueId(4),
                        from: ptr_u8_ty,
                        to: usize_ty,
                    },
                ));
                ops.push(mk_op(
                    Some(6),
                    OpKind::Aggregate {
                        ty: pair_ty,
                        variant: 0,
                        active_field: None,
                        fields: vec![ValueId(3), ValueId(5)],
                    },
                ));
            }
        }
        let mut root_func = empty_func(1, ops, values);
        *root_func.params_mut() = vec![ValueId(0), ValueId(1), ValueId(2)];
        root_func.sig.arguments = vec![ref_change_ty, ref_slice_u8_ty, ref_u8_ty];
        root_func.sig.result = usize_ty;
        root_func.blocks[RBlockId(0)].term = RTerm::Return(Some(ValueId(5)));

        let root_item = make_item(
            "root",
            "user::root",
            ItemKind::Fn,
            true,
            AllocatorProvider::Default,
            Some(interns),
            BodySemantic::Ordinary,
        );
        let mut table = BTreeMap::new();
        let mut funcs = BTreeMap::new();
        table.insert(JsName::new("root".into()), root_item);
        funcs.insert(JsName::new("root".into()), Ok(root_func));
        let opts = crate::opts::Opts::default()
            .with_optimized()
            .with_profile(Some(Profile::ReleaseSpeed));
        (
            analyze_reachable_with_str_prov_ex(
                &table,
                &funcs,
                &BTreeMap::new(),
                &opts,
                ByteViewPlan::proxy_free_elide_scalar(),
                false,
                false,
            ),
            change_def,
        )
    };

    let (slice_only, change_def) = run_case(Mode::SliceOnlyWithEscapedBorrow);
    assert!(
        !slice_only.plan.boxed_defs.contains(&change_def),
        "&raw const slice[0] address observation must NOT poison unrelated struct with a u8 field"
    );
    let (local_only, change_def_local) = run_case(Mode::UnrelatedParamCastWithLocalDeref);
    assert!(
        !local_only.plan.boxed_defs.contains(&change_def_local),
        "non-escaping &change.kind (only dereferenced) must stay unboxed despite unrelated &u8 -> *const u8"
    );
    let (param_cast, change_def2) = run_case(Mode::ParamCastWithEscapedBorrow);
    assert!(
        param_cast.plan.boxed_defs.contains(&change_def2),
        "escaping &change.kind alongside opaque &u8 -> *const u8 address observation MUST keep struct boxed"
    );
}

#[test]
fn ptr_prov_exact_convergence_exceeds_eight_block_param_hops() {
    let run_case = |from_raw_alloc: bool| -> HeapPlan {
        let mut interns = Interns::new();
        let u8_ty = TypeId(1);
        let ptr_u8_ty = TypeId(2);
        let unit_ty = TypeId(3);
        interns.types.insert(make_desc(
            1,
            TypeKind::Integer {
                signed: false,
                width: mires_object::jir::types::IntWidth::W8,
            },
            1,
            false,
        ));
        interns.types.insert(make_ptr_desc(2, u8_ty, true, true));
        interns
            .types
            .insert(make_desc(3, TypeKind::Tuple(Vec::new()), 0, false));
        let alloc_sym = interns.intern_str("_RNvCs1_7___rustc12___rust_alloc");
        let dealloc_sym = interns.intern_str("_RNvCs1_7___rustc14___rust_dealloc");

        const HOPS: usize = 12;
        let vdef = |ty| ValueDef {
            ty,
            origin: OriginId(0),
            carrier: Carrier::Baseline,
        };
        let mut values = vec![vdef(ptr_u8_ty)]; // v0: entry param or alloc result
        let mut blocks: IndexVec<RBlockId, RBlock> = IndexVec::new();

        // bb0: seed value and jump to bb(HOPS) (reverse block numbering to stress propagation).
        let entry_ops = if from_raw_alloc {
            vec![Op {
                result: Some(ValueId(0)),
                origin: OriginId(0),
                kind: OpKind::Call {
                    callee: RCallee::Foreign {
                        definition: DefinitionId {
                            crate_id: 3,
                            local_hash: 1,
                        },
                        symbol: alloc_sym,
                    },
                    args: Vec::new(),
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
            }]
        } else {
            Vec::new()
        };
        blocks.push(RBlock {
            params: if from_raw_alloc {
                Vec::new()
            } else {
                vec![ValueId(0)]
            },
            plain_ops: entry_ops,
            term: RTerm::Goto(BlockTarget::new(RBlockId(HOPS as u32), vec![ValueId(0)])),
        });

        // bb1..=bb(HOPS): chain `bb(HOPS) -> bb(HOPS-1) -> ... -> bb1` via block params & Copy.
        for b in 1..=HOPS {
            let param_v = ValueId(values.len() as u32);
            values.push(vdef(ptr_u8_ty));
            let copy_v = ValueId(values.len() as u32);
            values.push(vdef(ptr_u8_ty));
            let mut ops = vec![Op {
                result: Some(copy_v),
                origin: OriginId(0),
                kind: OpKind::Copy(param_v),
            }];
            let term = if b == 1 {
                ops.push(Op {
                    result: None,
                    origin: OriginId(0),
                    kind: OpKind::Call {
                        callee: RCallee::Foreign {
                            definition: DefinitionId {
                                crate_id: 3,
                                local_hash: 2,
                            },
                            symbol: dealloc_sym,
                        },
                        args: vec![copy_v],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                });
                RTerm::Return(None)
            } else {
                RTerm::Goto(BlockTarget::new(RBlockId((b - 1) as u32), vec![copy_v]))
            };
            blocks.push(RBlock {
                params: vec![param_v],
                plain_ops: ops,
                term,
            });
        }

        let func = Func {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 9,
                    local_hash: 77,
                },
                instantiation: 1,
            },
            sig: Signature {
                abi: AbiSignature::default(),
                arguments: if from_raw_alloc {
                    Vec::new()
                } else {
                    vec![ptr_u8_ty]
                },
                result: unit_ty,
            },
            cells: IndexVec::new(),
            values: values.into_iter().collect(),
            blocks,
        };

        let entry_name = JsName::new("entry".to_owned());
        let alloc_name = JsName::new("_RNvCs1_7___rustc12___rust_alloc".to_owned());
        let dealloc_name = JsName::new("_RNvCs1_7___rustc14___rust_dealloc".to_owned());
        let mut table = BTreeMap::new();
        table.insert(
            entry_name.clone(),
            make_item(
                "entry",
                "app::entry",
                ItemKind::Fn,
                true,
                AllocatorProvider::Default,
                Some(interns),
                BodySemantic::Ordinary,
            ),
        );
        table.insert(
            alloc_name,
            make_item(
                "_RNvCs1_7___rustc12___rust_alloc",
                "__rustc::__rust_alloc",
                ItemKind::Alloc,
                false,
                AllocatorProvider::Default,
                None,
                BodySemantic::Ordinary,
            ),
        );
        table.insert(
            dealloc_name,
            make_item(
                "_RNvCs1_7___rustc14___rust_dealloc",
                "__rustc::__rust_dealloc",
                ItemKind::Alloc,
                false,
                AllocatorProvider::Default,
                None,
                BodySemantic::Ordinary,
            ),
        );
        let mut funcs = BTreeMap::new();
        funcs.insert(entry_name, Ok(func));
        let opts = crate::opts::Opts::default()
            .with_optimized()
            .with_profile(Some(Profile::ReleaseSpeed));
        analyze_reachable(
            &table,
            &funcs,
            &BTreeMap::new(),
            &opts,
            ByteViewPlan::RawByteDerefs,
        )
    };

    let clean = run_case(true);
    assert!(
        clean.typed_heap_enabled() && !clean.non_rc_raw_alloc_reachable(),
        "12-hop raw-alloc chain to __rust_dealloc must converge and keep Tier A enabled"
    );

    let unverified = run_case(false);
    assert!(
        !unverified.typed_heap_enabled() && unverified.non_rc_raw_alloc_reachable(),
        "12-hop external parameter chain to __rust_dealloc must converge and fail closed"
    );
}

#[test]
fn flow_sensitive_field_slot_containers_positive_and_adversarial_soundness() {
    use mires_jir_ssa::repr::{CellDef, CellId, SwitchCase};

    #[derive(Clone, Copy, Debug)]
    enum Case {
        // Positive (must stay UNBOXED despite unrelated `memchr_like(&u8)` casting `&u8 -> *const u8 -> usize`):
        DirectReadWriteAndReborrow,
        SafeLeafAndRecursiveCallee,
        IdentityHelperToDerefOnly,
        SafeNonAddressTakenCell,
        ChainedFieldNonEscaping,
        // Adversarial (must be BOXED):
        DirectCastToRaw,
        PassedToRawCastingCallee,
        MutuallyRecursiveSccToRawCast,
        IdentityHelperToRawCast,
        EscapeViaAggregate,
        EscapeViaReturn,
        PhiBlockArgLoopToRawCast,
        AddressTakenCellEscape,
        SliceViewEscape,
        RawViewOnFieldRef,
        ForeignCallEscape,
        IndirectCallEscape,
        ChainedFieldCastToRaw,
    }

    let run = |case: Case| -> (HeapAnalysis, DefinitionId, DefinitionId) {
        let mut interns = Interns::default();
        let u8_ty = TypeId(1);
        let usize_ty = TypeId(2);
        let bool_ty = TypeId(3);
        let ref_u8_ty = TypeId(4);
        let ref_mut_u8_ty = TypeId(5);
        let ptr_u8_ty = TypeId(6);
        let slice_u8_ty = TypeId(7);
        let ref_slice_u8_ty = TypeId(8);
        let node_ty = TypeId(9);
        let ref_node_ty = TypeId(10);
        let ref_mut_node_ty = TypeId(11);
        let outer_ty = TypeId(12);
        let ref_outer_ty = TypeId(13);
        let pair_ty = TypeId(14);
        let fn_ptr_ty = TypeId(15);
        let ref_ref_u8_ty = TypeId(16);

        let node_def = DefinitionId {
            crate_id: 91,
            local_hash: 1001,
        };
        let outer_def = DefinitionId {
            crate_id: 91,
            local_hash: 1002,
        };

        interns.types.insert(make_desc(
            1,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W8,
            },
            1,
            false,
        ));
        interns.types.insert(make_desc(
            2,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            4,
            false,
        ));
        interns.types.insert(make_desc(3, TypeKind::Bool, 1, false));
        interns.types.insert(make_ptr_desc(4, u8_ty, false, false));
        interns.types.insert(make_ptr_desc(5, u8_ty, false, true));
        interns.types.insert(make_ptr_desc(6, u8_ty, true, false));
        let mut slice_desc = make_desc(7, TypeKind::Slice(u8_ty), 0, true);
        slice_desc.layout = LayoutFacts::unsized_layout(0, std::num::NonZeroU64::MIN);
        interns.types.insert(slice_desc);
        interns
            .types
            .insert(make_ptr_desc(8, slice_u8_ty, false, false));

        let s_node = interns.intern_str("Node");
        let s_tag = interns.intern_str("tag");
        let s_cnt = interns.intern_str("cnt");
        let s_outer = interns.intern_str("Outer");
        let s_inner = interns.intern_str("inner");
        interns.types.insert(make_desc(
            9,
            TypeKind::Adt {
                def: node_def,
                args: vec![],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_node,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(s_tag),
                            ty: u8_ty,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_cnt),
                            ty: usize_ty,
                            offset: 4,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            8,
            true,
        ));
        interns
            .types
            .insert(make_ptr_desc(10, node_ty, false, false));
        interns
            .types
            .insert(make_ptr_desc(11, node_ty, false, true));
        interns.types.insert(make_desc(
            12,
            TypeKind::Adt {
                def: outer_def,
                args: vec![],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_outer,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_inner),
                        ty: node_ty,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            8,
            true,
        ));
        interns
            .types
            .insert(make_ptr_desc(13, outer_ty, false, false));
        interns.types.insert(make_desc(
            14,
            TypeKind::Tuple(vec![ref_u8_ty, usize_ty]),
            8,
            true,
        ));
        interns.types.insert(make_desc(
            15,
            TypeKind::FnPtr {
                sig: mires_object::jir::interns::SigId(0),
            },
            4,
            false,
        ));
        interns
            .types
            .insert(make_ptr_desc(16, ref_u8_ty, false, false));

        let sym_memchr = interns.intern_str("util$memchr_like");
        let sym_safe_leaf = interns.intern_str("util$safe_leaf");
        let sym_safe_rec = interns.intern_str("util$safe_rec");
        let sym_id_ref = interns.intern_str("util$id_ref");
        let sym_raw_callee = interns.intern_str("util$raw_callee");
        let sym_scc_a = interns.intern_str("util$scc_a");
        let sym_scc_b = interns.intern_str("util$scc_b");
        let sym_borrow_ret = interns.intern_str("util$borrow_ret");
        let sym_foreign = interns.intern_str("ext_observe_ref");

        let mk_op = |res: Option<u32>, kind: OpKind| Op {
            result: res.map(ValueId),
            origin: OriginId(0),
            kind,
        };
        let mk_val = |ty: TypeId| ValueDef {
            ty,
            origin: OriginId(0),
            carrier: Carrier::Baseline,
        };
        let direct_callee = |hash: u64, link_name| RCallee::Direct {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 91,
                    local_hash: hash,
                },
                instantiation: 1,
            },
            link_name,
        };

        // Unrelated function present in EVERY test case: casts an arbitrary `&u8` param to
        // `*const u8` and exposes its provenance as `usize` (globally populates both
        // `ref_to_raw_slot_ptrs[u8]` and `observed_slot_ptrs[u8]`).
        let mut memchr_fn = empty_func(
            20,
            vec![
                mk_op(
                    Some(1),
                    OpKind::Cast {
                        kind: CastKind::PointerCoercion,
                        v: ValueId(0),
                        from: ref_u8_ty,
                        to: ptr_u8_ty,
                    },
                ),
                mk_op(
                    Some(2),
                    OpKind::Cast {
                        kind: CastKind::PointerExposeProvenance,
                        v: ValueId(1),
                        from: ptr_u8_ty,
                        to: usize_ty,
                    },
                ),
            ],
            vec![mk_val(ref_u8_ty), mk_val(ptr_u8_ty), mk_val(usize_ty)],
        );
        *memchr_fn.params_mut() = vec![ValueId(0)];
        memchr_fn.sig.arguments = vec![ref_u8_ty];
        memchr_fn.sig.result = usize_ty;
        memchr_fn.blocks[RBlockId(0)].term = RTerm::Return(Some(ValueId(2)));

        // Safe leaf: `fn safe_leaf(x: &u8) -> u8 { *x }`
        let mut safe_leaf_fn = empty_func(
            21,
            vec![mk_op(Some(1), OpKind::Deref(ValueId(0)))],
            vec![mk_val(ref_u8_ty), mk_val(u8_ty)],
        );
        *safe_leaf_fn.params_mut() = vec![ValueId(0)];
        safe_leaf_fn.sig.arguments = vec![ref_u8_ty];
        safe_leaf_fn.sig.result = u8_ty;
        safe_leaf_fn.blocks[RBlockId(0)].term = RTerm::Return(Some(ValueId(1)));

        // Safe recursive callee: `fn safe_rec(x: &u8, c: bool) -> u8 { if c { *x } else { safe_rec(x, true) } }`
        let safe_rec_fn = Func {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 91,
                    local_hash: 22,
                },
                instantiation: 1,
            },
            sig: Signature {
                arguments: vec![ref_u8_ty, bool_ty],
                result: u8_ty,
                abi: AbiSignature::default(),
            },
            cells: IndexVec::new(),
            values: IndexVec::from(vec![
                mk_val(ref_u8_ty),
                mk_val(bool_ty),
                mk_val(u8_ty),
                mk_val(u8_ty),
            ]),
            blocks: IndexVec::from(vec![
                RBlock {
                    params: vec![ValueId(0), ValueId(1)],
                    plain_ops: vec![],
                    term: RTerm::Switch {
                        scrut: ValueId(1),
                        scrut_ty: bool_ty,
                        cases: vec![SwitchCase::bare(0, RBlockId(2))],
                        default: BlockTarget::bare(RBlockId(1)),
                    },
                },
                RBlock {
                    params: vec![],
                    plain_ops: vec![mk_op(Some(2), OpKind::Deref(ValueId(0)))],
                    term: RTerm::Return(Some(ValueId(2))),
                },
                RBlock {
                    params: vec![],
                    plain_ops: vec![mk_op(
                        Some(3),
                        OpKind::Call {
                            callee: direct_callee(22, sym_safe_rec),
                            args: vec![ValueId(0), ValueId(1)],
                            track_caller: CallerLocation::None,
                            semantic: CallSemantic::Ordinary,
                        },
                    )],
                    term: RTerm::Return(Some(ValueId(3))),
                },
            ]),
        };

        // Identity helper: `fn id_ref(x: &u8) -> &u8 { x }`
        let mut id_ref_fn = empty_func(23, vec![], vec![mk_val(ref_u8_ty)]);
        *id_ref_fn.params_mut() = vec![ValueId(0)];
        id_ref_fn.sig.arguments = vec![ref_u8_ty];
        id_ref_fn.sig.result = ref_u8_ty;
        id_ref_fn.blocks[RBlockId(0)].term = RTerm::Return(Some(ValueId(0)));

        // Unsafe raw-casting callee: `fn raw_callee(x: &u8) -> usize { x as *const u8 as usize }`
        let mut raw_callee_fn = memchr_fn.clone();
        raw_callee_fn.item.definition.local_hash = 24;

        // Mutually recursive SCC: `scc_a(x)` calls `scc_b(x)`, `scc_b(x)` calls `scc_a(x)` or `raw_callee(x)`.
        let mut scc_a_fn = empty_func(
            25,
            vec![mk_op(
                Some(2),
                OpKind::Call {
                    callee: direct_callee(26, sym_scc_b),
                    args: vec![ValueId(0), ValueId(1)],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
            )],
            vec![mk_val(ref_u8_ty), mk_val(bool_ty), mk_val(usize_ty)],
        );
        *scc_a_fn.params_mut() = vec![ValueId(0), ValueId(1)];
        scc_a_fn.sig.arguments = vec![ref_u8_ty, bool_ty];
        scc_a_fn.sig.result = usize_ty;
        scc_a_fn.blocks[RBlockId(0)].term = RTerm::Return(Some(ValueId(2)));

        let scc_b_fn = Func {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 91,
                    local_hash: 26,
                },
                instantiation: 1,
            },
            sig: Signature {
                arguments: vec![ref_u8_ty, bool_ty],
                result: usize_ty,
                abi: AbiSignature::default(),
            },
            cells: IndexVec::new(),
            values: IndexVec::from(vec![
                mk_val(ref_u8_ty),
                mk_val(bool_ty),
                mk_val(usize_ty),
                mk_val(usize_ty),
            ]),
            blocks: IndexVec::from(vec![
                RBlock {
                    params: vec![ValueId(0), ValueId(1)],
                    plain_ops: vec![],
                    term: RTerm::Switch {
                        scrut: ValueId(1),
                        scrut_ty: bool_ty,
                        cases: vec![SwitchCase::bare(0, RBlockId(2))],
                        default: BlockTarget::bare(RBlockId(1)),
                    },
                },
                RBlock {
                    params: vec![],
                    plain_ops: vec![mk_op(
                        Some(2),
                        OpKind::Call {
                            callee: direct_callee(24, sym_raw_callee),
                            args: vec![ValueId(0)],
                            track_caller: CallerLocation::None,
                            semantic: CallSemantic::Ordinary,
                        },
                    )],
                    term: RTerm::Return(Some(ValueId(2))),
                },
                RBlock {
                    params: vec![],
                    plain_ops: vec![mk_op(
                        Some(3),
                        OpKind::Call {
                            callee: direct_callee(25, sym_scc_a),
                            args: vec![ValueId(0), ValueId(1)],
                            track_caller: CallerLocation::None,
                            semantic: CallSemantic::Ordinary,
                        },
                    )],
                    term: RTerm::Return(Some(ValueId(3))),
                },
            ]),
        };

        // Helper returning `&node.tag`: `fn borrow_ret(n: &Node) -> &u8 { &n.tag }`
        let mut borrow_ret_fn = empty_func(
            27,
            vec![mk_op(
                Some(1),
                OpKind::BorrowView {
                    root: Root::Value(ValueId(0)),
                    path: vec![
                        Proj::Deref,
                        Proj::Field {
                            field: 0,
                            ty: u8_ty,
                        },
                    ],
                    mutable: false,
                },
            )],
            vec![mk_val(ref_node_ty), mk_val(ref_u8_ty)],
        );
        *borrow_ret_fn.params_mut() = vec![ValueId(0)];
        borrow_ret_fn.sig.arguments = vec![ref_node_ty];
        borrow_ret_fn.sig.result = ref_u8_ty;
        borrow_ret_fn.blocks[RBlockId(0)].term = RTerm::Return(Some(ValueId(1)));

        // Root params:
        // v0: &mut Node, v1: &Node, v2: &u8 (unrelated), v3: bool, v4: &Outer, v5: fn(&u8) -> u8
        let mut root_vals = vec![
            mk_val(ref_mut_node_ty),
            mk_val(ref_node_ty),
            mk_val(ref_u8_ty),
            mk_val(bool_ty),
            mk_val(ref_outer_ty),
            mk_val(fn_ptr_ty),
            mk_val(usize_ty), // v6 = memchr_like(v2)
        ];
        let mut root_ops = vec![mk_op(
            Some(6),
            OpKind::Call {
                callee: direct_callee(20, sym_memchr),
                args: vec![ValueId(2)],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
        )];
        let mut root_cells: IndexVec<CellId, CellDef> = IndexVec::new();
        let mut extra_blocks: Vec<RBlock> = Vec::new();
        let mut entry_term = RTerm::Return(Some(ValueId(6)));

        let push_val = |vals: &mut Vec<ValueDef>, ty: TypeId| -> ValueId {
            let id = ValueId(vals.len() as u32);
            vals.push(mk_val(ty));
            id
        };

        let borrow_node_tag = |ops: &mut Vec<Op>, vals: &mut Vec<ValueDef>, mutable: bool| {
            let v = push_val(vals, if mutable { ref_mut_u8_ty } else { ref_u8_ty });
            ops.push(mk_op(
                Some(v.0),
                OpKind::BorrowView {
                    root: Root::Value(if mutable { ValueId(0) } else { ValueId(1) }),
                    path: vec![
                        Proj::Deref,
                        Proj::Field {
                            field: 0,
                            ty: u8_ty,
                        },
                    ],
                    mutable,
                },
            ));
            v
        };

        match case {
            Case::DirectReadWriteAndReborrow => {
                let r_mut = borrow_node_tag(&mut root_ops, &mut root_vals, true);
                let reborrow = push_val(&mut root_vals, ref_mut_u8_ty);
                let c7 = push_val(&mut root_vals, u8_ty);
                let r_imm = push_val(&mut root_vals, ref_u8_ty);
                let loaded = push_val(&mut root_vals, u8_ty);
                root_ops.extend([
                    mk_op(
                        Some(reborrow.0),
                        OpKind::BorrowView {
                            root: Root::Value(r_mut),
                            path: vec![Proj::Deref],
                            mutable: true,
                        },
                    ),
                    mk_op(
                        Some(c7.0),
                        OpKind::Const(ConstTree::Scalar {
                            bits: 7,
                            width: IntWidth::W8,
                        }),
                    ),
                    mk_op(
                        None,
                        OpKind::StoreThrough {
                            ptr: reborrow,
                            v: c7,
                        },
                    ),
                    mk_op(
                        Some(r_imm.0),
                        OpKind::Cast {
                            kind: CastKind::PointerCoercion,
                            v: reborrow,
                            from: ref_mut_u8_ty,
                            to: ref_u8_ty,
                        },
                    ),
                    mk_op(Some(loaded.0), OpKind::Deref(r_imm)),
                ]);
            }
            Case::SafeLeafAndRecursiveCallee => {
                let r = borrow_node_tag(&mut root_ops, &mut root_vals, false);
                let a = push_val(&mut root_vals, u8_ty);
                let b = push_val(&mut root_vals, u8_ty);
                root_ops.extend([
                    mk_op(
                        Some(a.0),
                        OpKind::Call {
                            callee: direct_callee(21, sym_safe_leaf),
                            args: vec![r],
                            track_caller: CallerLocation::None,
                            semantic: CallSemantic::Ordinary,
                        },
                    ),
                    mk_op(
                        Some(b.0),
                        OpKind::Call {
                            callee: direct_callee(22, sym_safe_rec),
                            args: vec![r, ValueId(3)],
                            track_caller: CallerLocation::None,
                            semantic: CallSemantic::Ordinary,
                        },
                    ),
                ]);
            }
            Case::IdentityHelperToDerefOnly => {
                let r = borrow_node_tag(&mut root_ops, &mut root_vals, false);
                let r2 = push_val(&mut root_vals, ref_u8_ty);
                let loaded = push_val(&mut root_vals, u8_ty);
                root_ops.extend([
                    mk_op(
                        Some(r2.0),
                        OpKind::Call {
                            callee: direct_callee(23, sym_id_ref),
                            args: vec![r],
                            track_caller: CallerLocation::None,
                            semantic: CallSemantic::Ordinary,
                        },
                    ),
                    mk_op(Some(loaded.0), OpKind::Deref(r2)),
                ]);
            }
            Case::SafeNonAddressTakenCell => {
                let r = borrow_node_tag(&mut root_ops, &mut root_vals, false);
                root_cells.push(CellDef {
                    ty: ref_u8_ty,
                    boxed: false,
                    preserve_identity: false,
                    origin: OriginId(0),
                });
                let loaded_ref = push_val(&mut root_vals, ref_u8_ty);
                let val = push_val(&mut root_vals, u8_ty);
                root_ops.extend([
                    mk_op(None, OpKind::CellAlloc(CellId(0))),
                    mk_op(
                        None,
                        OpKind::CellStore {
                            cell: CellId(0),
                            v: r,
                        },
                    ),
                    mk_op(Some(loaded_ref.0), OpKind::CellLoad(CellId(0))),
                    mk_op(Some(val.0), OpKind::Deref(loaded_ref)),
                ]);
            }
            Case::ChainedFieldNonEscaping => {
                let r = push_val(&mut root_vals, ref_u8_ty);
                let v = push_val(&mut root_vals, u8_ty);
                root_ops.extend([
                    mk_op(
                        Some(r.0),
                        OpKind::BorrowView {
                            root: Root::Value(ValueId(4)),
                            path: vec![
                                Proj::Deref,
                                Proj::Field {
                                    field: 0,
                                    ty: node_ty,
                                },
                                Proj::Field {
                                    field: 0,
                                    ty: u8_ty,
                                },
                            ],
                            mutable: false,
                        },
                    ),
                    mk_op(Some(v.0), OpKind::Deref(r)),
                ]);
            }
            Case::DirectCastToRaw => {
                let r = borrow_node_tag(&mut root_ops, &mut root_vals, false);
                let p = push_val(&mut root_vals, ptr_u8_ty);
                root_ops.push(mk_op(
                    Some(p.0),
                    OpKind::Cast {
                        kind: CastKind::PointerCoercion,
                        v: r,
                        from: ref_u8_ty,
                        to: ptr_u8_ty,
                    },
                ));
            }
            Case::PassedToRawCastingCallee => {
                let r = borrow_node_tag(&mut root_ops, &mut root_vals, false);
                let addr = push_val(&mut root_vals, usize_ty);
                root_ops.push(mk_op(
                    Some(addr.0),
                    OpKind::Call {
                        callee: direct_callee(24, sym_raw_callee),
                        args: vec![r],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                ));
            }
            Case::MutuallyRecursiveSccToRawCast => {
                let r = borrow_node_tag(&mut root_ops, &mut root_vals, false);
                let addr = push_val(&mut root_vals, usize_ty);
                root_ops.push(mk_op(
                    Some(addr.0),
                    OpKind::Call {
                        callee: direct_callee(25, sym_scc_a),
                        args: vec![r, ValueId(3)],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                ));
            }
            Case::IdentityHelperToRawCast => {
                let r = borrow_node_tag(&mut root_ops, &mut root_vals, false);
                let r2 = push_val(&mut root_vals, ref_u8_ty);
                let p = push_val(&mut root_vals, ptr_u8_ty);
                root_ops.extend([
                    mk_op(
                        Some(r2.0),
                        OpKind::Call {
                            callee: direct_callee(23, sym_id_ref),
                            args: vec![r],
                            track_caller: CallerLocation::None,
                            semantic: CallSemantic::Ordinary,
                        },
                    ),
                    mk_op(
                        Some(p.0),
                        OpKind::Cast {
                            kind: CastKind::PointerCoercion,
                            v: r2,
                            from: ref_u8_ty,
                            to: ptr_u8_ty,
                        },
                    ),
                ]);
            }
            Case::EscapeViaAggregate => {
                let r = borrow_node_tag(&mut root_ops, &mut root_vals, false);
                let tup = push_val(&mut root_vals, pair_ty);
                root_ops.push(mk_op(
                    Some(tup.0),
                    OpKind::Aggregate {
                        ty: pair_ty,
                        variant: 0,
                        active_field: None,
                        fields: vec![r, ValueId(6)],
                    },
                ));
            }
            Case::EscapeViaReturn => {
                let r = push_val(&mut root_vals, ref_u8_ty);
                let loaded = push_val(&mut root_vals, u8_ty);
                root_ops.extend([
                    mk_op(
                        Some(r.0),
                        OpKind::Call {
                            callee: direct_callee(27, sym_borrow_ret),
                            args: vec![ValueId(1)],
                            track_caller: CallerLocation::None,
                            semantic: CallSemantic::Ordinary,
                        },
                    ),
                    mk_op(Some(loaded.0), OpKind::Deref(r)),
                ]);
            }
            Case::PhiBlockArgLoopToRawCast => {
                let r = borrow_node_tag(&mut root_ops, &mut root_vals, false);
                let phi_p = push_val(&mut root_vals, ref_u8_ty);
                let raw_p = push_val(&mut root_vals, ptr_u8_ty);
                entry_term = RTerm::Goto(BlockTarget::new(RBlockId(1), vec![r]));
                extra_blocks.push(RBlock {
                    params: vec![phi_p],
                    plain_ops: vec![mk_op(
                        Some(raw_p.0),
                        OpKind::Cast {
                            kind: CastKind::PointerCoercion,
                            v: phi_p,
                            from: ref_u8_ty,
                            to: ptr_u8_ty,
                        },
                    )],
                    term: RTerm::Switch {
                        scrut: ValueId(3),
                        scrut_ty: bool_ty,
                        cases: vec![SwitchCase::new(
                            0,
                            BlockTarget::new(RBlockId(1), vec![phi_p]),
                        )],
                        default: BlockTarget::bare(RBlockId(2)),
                    },
                });
                extra_blocks.push(RBlock {
                    params: vec![],
                    plain_ops: vec![],
                    term: RTerm::Return(Some(ValueId(6))),
                });
            }
            Case::AddressTakenCellEscape => {
                let r = borrow_node_tag(&mut root_ops, &mut root_vals, false);
                root_cells.push(CellDef {
                    ty: ref_u8_ty,
                    boxed: true,
                    preserve_identity: false,
                    origin: OriginId(0),
                });
                let cell_ref = push_val(&mut root_vals, ref_ref_u8_ty);
                root_ops.extend([
                    mk_op(None, OpKind::CellAlloc(CellId(0))),
                    mk_op(
                        None,
                        OpKind::CellStore {
                            cell: CellId(0),
                            v: r,
                        },
                    ),
                    mk_op(
                        Some(cell_ref.0),
                        OpKind::BorrowView {
                            root: Root::Cell(CellId(0)),
                            path: vec![],
                            mutable: false,
                        },
                    ),
                ]);
            }
            Case::SliceViewEscape => {
                let r = borrow_node_tag(&mut root_ops, &mut root_vals, false);
                let one = push_val(&mut root_vals, usize_ty);
                let sl = push_val(&mut root_vals, ref_slice_u8_ty);
                root_ops.extend([
                    mk_op(
                        Some(one.0),
                        OpKind::Const(ConstTree::Scalar {
                            bits: 1,
                            width: IntWidth::W32,
                        }),
                    ),
                    mk_op(Some(sl.0), OpKind::SliceView { ptr: r, len: one }),
                ]);
            }
            Case::RawViewOnFieldRef => {
                let r = borrow_node_tag(&mut root_ops, &mut root_vals, false);
                let p = push_val(&mut root_vals, ptr_u8_ty);
                root_ops.push(mk_op(
                    Some(p.0),
                    OpKind::RawView {
                        root: Root::Value(r),
                        path: vec![Proj::Deref],
                        mutable: false,
                    },
                ));
            }
            Case::ForeignCallEscape => {
                let r = borrow_node_tag(&mut root_ops, &mut root_vals, false);
                root_ops.push(mk_op(
                    None,
                    OpKind::Call {
                        callee: RCallee::Foreign {
                            definition: DefinitionId {
                                crate_id: 99,
                                local_hash: 1,
                            },
                            symbol: sym_foreign,
                        },
                        args: vec![r],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                ));
            }
            Case::IndirectCallEscape => {
                let r = borrow_node_tag(&mut root_ops, &mut root_vals, false);
                let res = push_val(&mut root_vals, u8_ty);
                root_ops.push(mk_op(
                    Some(res.0),
                    OpKind::Call {
                        callee: RCallee::Indirect {
                            function: ValueId(5),
                            signature: fn_ptr_ty,
                        },
                        args: vec![r],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                ));
            }
            Case::ChainedFieldCastToRaw => {
                let r = push_val(&mut root_vals, ref_u8_ty);
                let p = push_val(&mut root_vals, ptr_u8_ty);
                root_ops.extend([
                    mk_op(
                        Some(r.0),
                        OpKind::BorrowView {
                            root: Root::Value(ValueId(4)),
                            path: vec![
                                Proj::Deref,
                                Proj::Field {
                                    field: 0,
                                    ty: node_ty,
                                },
                                Proj::Field {
                                    field: 0,
                                    ty: u8_ty,
                                },
                            ],
                            mutable: false,
                        },
                    ),
                    mk_op(
                        Some(p.0),
                        OpKind::Cast {
                            kind: CastKind::PointerCoercion,
                            v: r,
                            from: ref_u8_ty,
                            to: ptr_u8_ty,
                        },
                    ),
                ]);
            }
        }

        let mut blocks = vec![RBlock {
            params: vec![
                ValueId(0),
                ValueId(1),
                ValueId(2),
                ValueId(3),
                ValueId(4),
                ValueId(5),
            ],
            plain_ops: root_ops,
            term: entry_term,
        }];
        blocks.extend(extra_blocks);

        let root_func = Func {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 91,
                    local_hash: 1,
                },
                instantiation: 1,
            },
            sig: Signature {
                arguments: vec![
                    ref_mut_node_ty,
                    ref_node_ty,
                    ref_u8_ty,
                    bool_ty,
                    ref_outer_ty,
                    fn_ptr_ty,
                ],
                result: usize_ty,
                abi: AbiSignature::default(),
            },
            cells: root_cells,
            values: IndexVec::from(root_vals),
            blocks: IndexVec::from(blocks),
        };

        let mut table = BTreeMap::new();
        let mut funcs = BTreeMap::new();
        let add_fn = |table: &mut BTreeMap<JsName, LinkItem>,
                      funcs: &mut BTreeMap<JsName, Result<Func, Decline>>,
                      name: &str,
                      dp: &str,
                      is_root: bool,
                      f: Func| {
            let js = JsName::new(name.to_owned());
            table.insert(
                js.clone(),
                make_item(
                    name,
                    dp,
                    ItemKind::Fn,
                    is_root,
                    AllocatorProvider::Default,
                    Some(interns.clone()),
                    BodySemantic::Ordinary,
                ),
            );
            funcs.insert(js, Ok(f));
        };
        add_fn(
            &mut table,
            &mut funcs,
            "root",
            "user::root",
            true,
            root_func,
        );
        add_fn(
            &mut table,
            &mut funcs,
            "util$memchr_like",
            "util::memchr_like",
            false,
            memchr_fn,
        );
        add_fn(
            &mut table,
            &mut funcs,
            "util$safe_leaf",
            "util::safe_leaf",
            false,
            safe_leaf_fn,
        );
        add_fn(
            &mut table,
            &mut funcs,
            "util$safe_rec",
            "util::safe_rec",
            false,
            safe_rec_fn,
        );
        add_fn(
            &mut table,
            &mut funcs,
            "util$id_ref",
            "util::id_ref",
            false,
            id_ref_fn,
        );
        add_fn(
            &mut table,
            &mut funcs,
            "util$raw_callee",
            "util::raw_callee",
            false,
            raw_callee_fn,
        );
        add_fn(
            &mut table,
            &mut funcs,
            "util$scc_a",
            "util::scc_a",
            false,
            scc_a_fn,
        );
        add_fn(
            &mut table,
            &mut funcs,
            "util$scc_b",
            "util::scc_b",
            false,
            scc_b_fn,
        );
        add_fn(
            &mut table,
            &mut funcs,
            "util$borrow_ret",
            "util::borrow_ret",
            false,
            borrow_ret_fn,
        );

        let opts = crate::opts::Opts::default()
            .with_optimized()
            .with_profile(Some(Profile::ReleaseSpeed));
        let analysis = analyze_reachable_with_str_prov_ex(
            &table,
            &funcs,
            &BTreeMap::new(),
            &opts,
            ByteViewPlan::proxy_free_elide_scalar(),
            false,
            false,
        );
        (analysis, node_def, outer_def)
    };

    // Positive cases: container MUST stay unboxed even though `util::memchr_like` casts
    // `&u8 -> *const u8` and observes its address.
    for case in [
        Case::DirectReadWriteAndReborrow,
        Case::SafeLeafAndRecursiveCallee,
        Case::IdentityHelperToDerefOnly,
        Case::SafeNonAddressTakenCell,
        Case::ChainedFieldNonEscaping,
    ] {
        let (analysis, node_def, outer_def) = run(case);
        assert!(
            !analysis.plan.boxed_defs.contains(&node_def)
                && !analysis.plan.boxed_defs.contains(&outer_def),
            "positive case {case:?} must keep Node/Outer unboxed, got boxed_defs={:?}",
            analysis.plan.boxed_defs
        );
    }

    // Adversarial cases: container MUST be boxed!
    for case in [
        Case::DirectCastToRaw,
        Case::PassedToRawCastingCallee,
        Case::MutuallyRecursiveSccToRawCast,
        Case::IdentityHelperToRawCast,
        Case::EscapeViaAggregate,
        Case::EscapeViaReturn,
        Case::PhiBlockArgLoopToRawCast,
        Case::AddressTakenCellEscape,
        Case::SliceViewEscape,
        Case::RawViewOnFieldRef,
        Case::ForeignCallEscape,
        Case::IndirectCallEscape,
    ] {
        let (analysis, node_def, _) = run(case);
        assert!(
            analysis.plan.boxed_defs.contains(&node_def),
            "adversarial case {case:?} MUST keep Node boxed, got boxed_defs={:?}",
            analysis.plan.boxed_defs
        );
    }

    // Chained field-of-field `&outer.inner.tag` cast to raw MUST box BOTH `Outer` and `Inner` (`Node`).
    let (chained_raw, node_def, outer_def) = run(Case::ChainedFieldCastToRaw);
    assert!(
        chained_raw.plan.boxed_defs.contains(&node_def)
            && chained_raw.plan.boxed_defs.contains(&outer_def),
        "chained BorrowView(&outer.inner.tag) cast to raw MUST box both Outer and Node, got {:?}",
        chained_raw.plan.boxed_defs
    );
}

#[test]
fn windowed_chunk_slice_params_fixpoint_and_adversarial_escapes() {
    use mires_jir_ssa::repr::{CellDef, CellId};
    use mires_object::jir::semantic::UnaryOp;

    let mut interns = Interns::new();
    let u8_ty = TypeId(1);
    let usize_ty = TypeId(2);
    let unit_ty = TypeId(3);
    let arr64_ty = TypeId(4);
    let slice_arr64_ty = TypeId(5);
    let ref_slice_arr64_ty = TypeId(6);
    let raw_arr64_ty = TypeId(7);
    let ref_arr64_ty = TypeId(8);
    let bool_ty = TypeId(9);

    interns.types.insert(make_desc(
        1,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W8,
        },
        1,
        false,
    ));
    interns.types.insert(make_desc(
        2,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        4,
        false,
    ));
    interns
        .types
        .insert(make_desc(3, TypeKind::Tuple(Vec::new()), 0, false));
    interns.types.insert(make_desc(
        4,
        TypeKind::Array {
            element: u8_ty,
            length: 64,
        },
        64,
        true,
    ));
    let mut slice_desc = make_desc(5, TypeKind::Slice(arr64_ty), 0, true);
    slice_desc.layout = LayoutFacts::unsized_layout(0, std::num::NonZeroU64::new(1).unwrap());
    interns.types.insert(slice_desc);
    interns.types.insert(make_desc(
        6,
        TypeKind::Reference {
            pointee: slice_arr64_ty,
            mutable: false,
        },
        8,
        false,
    ));
    interns.types.insert(make_desc(
        7,
        TypeKind::RawPointer {
            pointee: arr64_ty,
            mutable: false,
        },
        4,
        false,
    ));
    interns.types.insert(make_desc(
        8,
        TypeKind::Reference {
            pointee: arr64_ty,
            mutable: false,
        },
        4,
        false,
    ));
    interns.types.insert(make_desc(9, TypeKind::Bool, 1, false));

    let sym_leaf = interns.intern_str("sha2$compress_leaf");
    let sym_chain = interns.intern_str("sha2$update_chain");
    let sym_rec = interns.intern_str("sha2$rec_pass");
    let sym_cell_ok = interns.intern_str("sha2$cell_ok");
    let sym_bad_index = interns.intern_str("sha2$bad_index");
    let sym_bad_subslice = interns.intern_str("sha2$bad_subslice");
    let sym_bad_return = interns.intern_str("sha2$bad_return");
    let sym_bad_transmute = interns.intern_str("sha2$bad_transmute");
    let sym_bad_addr_cell = interns.intern_str("sha2$bad_addr_cell");
    let sym_bad_caller = interns.intern_str("sha2$bad_caller");
    let sym_exported = interns.intern_str("sha2$exported_fn");
    let sym_slice_sort = interns.intern_str("sha2$slice_sort_fn");

    let vd = |ty: TypeId| ValueDef {
        ty,
        origin: OriginId(0),
        carrier: Carrier::Baseline,
    };
    let mk_op = |result: Option<u32>, kind: OpKind| Op {
        result: result.map(ValueId),
        origin: OriginId(0),
        kind,
    };
    let mk_item_id = |h: u64| ItemId {
        definition: DefinitionId {
            crate_id: 7,
            local_hash: h,
        },
        instantiation: 1,
    };
    let mk_call = |h: u64, link_name, args: Vec<ValueId>| OpKind::Call {
        callee: RCallee::Direct {
            item: mk_item_id(h),
            link_name,
        },
        args,
        track_caller: CallerLocation::None,
        semantic: CallSemantic::Ordinary,
    };

    // 1. Safe leaf: `fn compress_leaf(state: usize, blocks: &[[u8; 64]])` using PtrMetadata +
    //    Cast(*const [u8; 64]) + Offset + Eq + BorrowView([Deref]).
    let leaf_fn = Func {
        item: mk_item_id(1),
        sig: Signature {
            arguments: vec![usize_ty, ref_slice_arr64_ty],
            result: unit_ty,
            abi: AbiSignature::default(),
        },
        cells: IndexVec::new(),
        values: IndexVec::from(vec![
            vd(usize_ty),           // 0: state
            vd(ref_slice_arr64_ty), // 1: blocks
            vd(usize_ty),           // 2: len
            vd(raw_arr64_ty),       // 3: ptr
            vd(raw_arr64_ty),       // 4: end
            vd(bool_ty),            // 5: ptr == end
            vd(ref_arr64_ty),       // 6: &*ptr
        ]),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![ValueId(0), ValueId(1)],
            plain_ops: vec![
                mk_op(
                    Some(2),
                    OpKind::Unary {
                        op: UnaryOp::PtrMetadata,
                        v: ValueId(1),
                        ty: usize_ty,
                    },
                ),
                mk_op(
                    Some(3),
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId(1),
                        from: ref_slice_arr64_ty,
                        to: raw_arr64_ty,
                    },
                ),
                mk_op(
                    Some(4),
                    OpKind::Binary {
                        op: BinaryOp::Offset,
                        l: ValueId(3),
                        r: ValueId(2),
                        ty: raw_arr64_ty,
                    },
                ),
                mk_op(
                    Some(5),
                    OpKind::Binary {
                        op: BinaryOp::Eq,
                        l: ValueId(3),
                        r: ValueId(4),
                        ty: bool_ty,
                    },
                ),
                mk_op(
                    Some(6),
                    OpKind::BorrowView {
                        root: Root::Value(ValueId(3)),
                        path: vec![Proj::Deref],
                        mutable: false,
                    },
                ),
            ],
            term: RTerm::Return(None),
        }]),
    };

    // 2. Safe 2-level caller: `update_chain(state, blocks)` forwards `blocks` to `compress_leaf`.
    let chain_fn = Func {
        item: mk_item_id(2),
        sig: Signature {
            arguments: vec![usize_ty, ref_slice_arr64_ty],
            result: unit_ty,
            abi: AbiSignature::default(),
        },
        cells: IndexVec::new(),
        values: IndexVec::from(vec![vd(usize_ty), vd(ref_slice_arr64_ty)]),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![ValueId(0), ValueId(1)],
            plain_ops: vec![mk_op(
                None,
                mk_call(1, sym_leaf, vec![ValueId(0), ValueId(1)]),
            )],
            term: RTerm::Return(None),
        }]),
    };

    // 3. Safe self-recursive pass-through (greatest fixpoint must keep bit 0 set).
    let rec_fn = Func {
        item: mk_item_id(3),
        sig: Signature {
            arguments: vec![ref_slice_arr64_ty],
            result: unit_ty,
            abi: AbiSignature::default(),
        },
        cells: IndexVec::new(),
        values: IndexVec::from(vec![vd(ref_slice_arr64_ty)]),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![ValueId(0)],
            plain_ops: vec![mk_op(None, mk_call(3, sym_rec, vec![ValueId(0)]))],
            term: RTerm::Return(None),
        }]),
    };

    // 4. Safe non-address-taken cell roundtrip (`CellStore` + `CellLoad` -> `PtrMetadata`).
    let cell_ok_fn = Func {
        item: mk_item_id(4),
        sig: Signature {
            arguments: vec![ref_slice_arr64_ty],
            result: usize_ty,
            abi: AbiSignature::default(),
        },
        cells: IndexVec::from(vec![CellDef {
            ty: ref_slice_arr64_ty,
            origin: OriginId(0),
            boxed: false,
            preserve_identity: false,
        }]),
        values: IndexVec::from(vec![
            vd(ref_slice_arr64_ty),
            vd(ref_slice_arr64_ty),
            vd(usize_ty),
        ]),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![ValueId(0)],
            plain_ops: vec![
                mk_op(None, OpKind::CellAlloc(CellId(0))),
                mk_op(
                    None,
                    OpKind::CellStore {
                        cell: CellId(0),
                        v: ValueId(0),
                    },
                ),
                mk_op(Some(1), OpKind::CellLoad(CellId(0))),
                mk_op(
                    Some(2),
                    OpKind::Unary {
                        op: UnaryOp::PtrMetadata,
                        v: ValueId(1),
                        ty: usize_ty,
                    },
                ),
            ],
            term: RTerm::Return(Some(ValueId(2))),
        }]),
    };

    // Adversarial 1: `Proj::Index` on `&[[u8; 64]]`.
    let bad_index_fn = Func {
        item: mk_item_id(10),
        sig: Signature {
            arguments: vec![ref_slice_arr64_ty, usize_ty],
            result: unit_ty,
            abi: AbiSignature::default(),
        },
        cells: IndexVec::new(),
        values: IndexVec::from(vec![vd(ref_slice_arr64_ty), vd(usize_ty), vd(ref_arr64_ty)]),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![ValueId(0), ValueId(1)],
            plain_ops: vec![mk_op(
                Some(2),
                OpKind::BorrowView {
                    root: Root::Value(ValueId(0)),
                    path: vec![Proj::Deref, Proj::Index(ValueId(1))],
                    mutable: false,
                },
            )],
            term: RTerm::Return(None),
        }]),
    };

    // Adversarial 2: `Proj::Subslice` on `&[[u8; 64]]`.
    let bad_subslice_fn = Func {
        item: mk_item_id(11),
        sig: Signature {
            arguments: vec![ref_slice_arr64_ty],
            result: unit_ty,
            abi: AbiSignature::default(),
        },
        cells: IndexVec::new(),
        values: IndexVec::from(vec![vd(ref_slice_arr64_ty), vd(ref_slice_arr64_ty)]),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![ValueId(0)],
            plain_ops: vec![mk_op(
                Some(1),
                OpKind::BorrowView {
                    root: Root::Value(ValueId(0)),
                    path: vec![
                        Proj::Deref,
                        Proj::Subslice {
                            from: 1,
                            to: 0,
                            from_end: true,
                        },
                    ],
                    mutable: false,
                },
            )],
            term: RTerm::Return(None),
        }]),
    };

    // Adversarial 3: `Return` of chunk slice.
    let bad_return_fn = Func {
        item: mk_item_id(12),
        sig: Signature {
            arguments: vec![ref_slice_arr64_ty],
            result: ref_slice_arr64_ty,
            abi: AbiSignature::default(),
        },
        cells: IndexVec::new(),
        values: IndexVec::from(vec![vd(ref_slice_arr64_ty)]),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![ValueId(0)],
            plain_ops: Vec::new(),
            term: RTerm::Return(Some(ValueId(0))),
        }]),
    };

    // Adversarial 4: `CastKind::Transmute`.
    let bad_transmute_fn = Func {
        item: mk_item_id(13),
        sig: Signature {
            arguments: vec![ref_slice_arr64_ty],
            result: unit_ty,
            abi: AbiSignature::default(),
        },
        cells: IndexVec::new(),
        values: IndexVec::from(vec![vd(ref_slice_arr64_ty), vd(raw_arr64_ty)]),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![ValueId(0)],
            plain_ops: vec![mk_op(
                Some(1),
                OpKind::Cast {
                    kind: CastKind::Transmute,
                    v: ValueId(0),
                    from: ref_slice_arr64_ty,
                    to: raw_arr64_ty,
                },
            )],
            term: RTerm::Return(None),
        }]),
    };

    // Adversarial 5: address-taken cell (`BorrowView(Root::Cell(0))`).
    let bad_addr_cell_fn = Func {
        item: mk_item_id(14),
        sig: Signature {
            arguments: vec![ref_slice_arr64_ty],
            result: unit_ty,
            abi: AbiSignature::default(),
        },
        cells: IndexVec::from(vec![CellDef {
            ty: ref_slice_arr64_ty,
            origin: OriginId(0),
            boxed: false,
            preserve_identity: false,
        }]),
        values: IndexVec::from(vec![vd(ref_slice_arr64_ty), vd(ref_slice_arr64_ty)]),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![ValueId(0)],
            plain_ops: vec![
                mk_op(None, OpKind::CellAlloc(CellId(0))),
                mk_op(
                    None,
                    OpKind::CellStore {
                        cell: CellId(0),
                        v: ValueId(0),
                    },
                ),
                mk_op(
                    Some(1),
                    OpKind::BorrowView {
                        root: Root::Cell(CellId(0)),
                        path: Vec::new(),
                        mutable: false,
                    },
                ),
            ],
            term: RTerm::Return(None),
        }]),
    };

    // Adversarial 6: caller forwarding to `bad_index` must also be cleared by fixpoint.
    let bad_caller_fn = Func {
        item: mk_item_id(15),
        sig: Signature {
            arguments: vec![ref_slice_arr64_ty, usize_ty],
            result: unit_ty,
            abi: AbiSignature::default(),
        },
        cells: IndexVec::new(),
        values: IndexVec::from(vec![vd(ref_slice_arr64_ty), vd(usize_ty)]),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![ValueId(0), ValueId(1)],
            plain_ops: vec![mk_op(
                None,
                mk_call(10, sym_bad_index, vec![ValueId(0), ValueId(1)]),
            )],
            term: RTerm::Return(None),
        }]),
    };

    // Root calling every candidate so all are reachable.
    let root_fn = Func {
        item: mk_item_id(99),
        sig: Signature {
            arguments: vec![usize_ty, ref_slice_arr64_ty],
            result: unit_ty,
            abi: AbiSignature::default(),
        },
        cells: IndexVec::new(),
        values: IndexVec::from(vec![vd(usize_ty), vd(ref_slice_arr64_ty)]),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![ValueId(0), ValueId(1)],
            plain_ops: vec![
                mk_op(None, mk_call(2, sym_chain, vec![ValueId(0), ValueId(1)])),
                mk_op(None, mk_call(3, sym_rec, vec![ValueId(1)])),
                mk_op(None, mk_call(4, sym_cell_ok, vec![ValueId(1)])),
                mk_op(
                    None,
                    mk_call(15, sym_bad_caller, vec![ValueId(1), ValueId(0)]),
                ),
                mk_op(None, mk_call(11, sym_bad_subslice, vec![ValueId(1)])),
                mk_op(None, mk_call(12, sym_bad_return, vec![ValueId(1)])),
                mk_op(None, mk_call(13, sym_bad_transmute, vec![ValueId(1)])),
                mk_op(None, mk_call(14, sym_bad_addr_cell, vec![ValueId(1)])),
                mk_op(
                    None,
                    mk_call(16, sym_exported, vec![ValueId(0), ValueId(1)]),
                ),
                mk_op(
                    None,
                    mk_call(17, sym_slice_sort, vec![ValueId(0), ValueId(1)]),
                ),
            ],
            term: RTerm::Return(None),
        }]),
    };

    let mut table = BTreeMap::new();
    let mut funcs = BTreeMap::new();
    let add = |table: &mut BTreeMap<JsName, LinkItem>,
               funcs: &mut BTreeMap<JsName, Result<Func, Decline>>,
               name: &str,
               linkage: Linkage,
               semantic: BodySemantic,
               f: Func| {
        let mut item = make_item(
            name,
            name,
            ItemKind::Fn,
            linkage.is_root(),
            AllocatorProvider::Default,
            Some(interns.clone()),
            semantic,
        );
        item.linkage = linkage;
        let js = JsName::new(name.to_owned());
        table.insert(js.clone(), item);
        funcs.insert(js, Ok(f));
    };

    add(
        &mut table,
        &mut funcs,
        "root",
        Linkage::rooted("root".into()),
        BodySemantic::Ordinary,
        root_fn,
    );
    add(
        &mut table,
        &mut funcs,
        "sha2$compress_leaf",
        Linkage::internal(),
        BodySemantic::Ordinary,
        leaf_fn.clone(),
    );
    add(
        &mut table,
        &mut funcs,
        "sha2$update_chain",
        Linkage::internal(),
        BodySemantic::Ordinary,
        chain_fn,
    );
    add(
        &mut table,
        &mut funcs,
        "sha2$rec_pass",
        Linkage::internal(),
        BodySemantic::Ordinary,
        rec_fn,
    );
    add(
        &mut table,
        &mut funcs,
        "sha2$cell_ok",
        Linkage::internal(),
        BodySemantic::Ordinary,
        cell_ok_fn,
    );
    add(
        &mut table,
        &mut funcs,
        "sha2$bad_index",
        Linkage::internal(),
        BodySemantic::Ordinary,
        bad_index_fn,
    );
    add(
        &mut table,
        &mut funcs,
        "sha2$bad_subslice",
        Linkage::internal(),
        BodySemantic::Ordinary,
        bad_subslice_fn,
    );
    add(
        &mut table,
        &mut funcs,
        "sha2$bad_return",
        Linkage::internal(),
        BodySemantic::Ordinary,
        bad_return_fn,
    );
    add(
        &mut table,
        &mut funcs,
        "sha2$bad_transmute",
        Linkage::internal(),
        BodySemantic::Ordinary,
        bad_transmute_fn,
    );
    add(
        &mut table,
        &mut funcs,
        "sha2$bad_addr_cell",
        Linkage::internal(),
        BodySemantic::Ordinary,
        bad_addr_cell_fn,
    );
    add(
        &mut table,
        &mut funcs,
        "sha2$bad_caller",
        Linkage::internal(),
        BodySemantic::Ordinary,
        bad_caller_fn,
    );
    add(
        &mut table,
        &mut funcs,
        "sha2$exported_fn",
        Linkage::exported("sha2_exported".into()),
        BodySemantic::Ordinary,
        leaf_fn.clone(),
    );
    add(
        &mut table,
        &mut funcs,
        "sha2$slice_sort_fn",
        Linkage::internal(),
        BodySemantic::Standard(StandardOperation::SliceSort),
        leaf_fn,
    );

    let opts = crate::opts::Opts::default()
        .with_optimized()
        .with_profile(Some(Profile::ReleaseSpeed));
    let analysis = analyze_reachable_with_str_prov_ex(
        &table,
        &funcs,
        &BTreeMap::new(),
        &opts,
        ByteViewPlan::proxy_free_elide_scalar(),
        false,
        false,
    );
    let win = &analysis.windowed_chunk_slice_params;
    assert_eq!(win.get("sha2$compress_leaf").copied(), Some(1u64 << 1));
    assert_eq!(win.get("sha2$update_chain").copied(), Some(1u64 << 1));
    assert_eq!(win.get("sha2$rec_pass").copied(), Some(1u64 << 0));
    assert_eq!(win.get("sha2$cell_ok").copied(), Some(1u64 << 0));
    for bad in [
        "sha2$bad_index",
        "sha2$bad_subslice",
        "sha2$bad_return",
        "sha2$bad_transmute",
        "sha2$bad_addr_cell",
        "sha2$bad_caller",
        "sha2$exported_fn",
        "sha2$slice_sort_fn",
    ] {
        assert_eq!(
            win.get(bad).copied(),
            None,
            "unsafe/excluded function `{bad}` MUST NOT appear in windowed_chunk_slice_params: {win:?}"
        );
    }
}

#[test]
fn has_int_to_ptr_elides_dangling_and_flags_exposed_provenance_transmute_union_and_fallback() {
    #[derive(Clone, Copy, Debug)]
    enum Scenario {
        DanglingAndMaybeUninitOnly,
        DynamicExposedProvenance,
        LargeConstExposedProvenance,
        IntToPtrTransmute,
        IntPtrUnionRead,
        FallbackFn,
    }

    let run = |scenario: Scenario| -> bool {
        let mut interns = Interns::new();
        let u8_ty = TypeId(1);
        let usize_ty = TypeId(2);
        let unit_ty = TypeId(3);
        let mut_u8_ty = TypeId(4);
        let maybe_uninit_ptr_ty = TypeId(5);
        let int_ptr_union_ty = TypeId(6);

        let k_uninit = interns.intern_str("uninit");
        let k_val = interns.intern_str("value");
        let k_u = interns.intern_str("u");
        let k_p = interns.intern_str("p");
        let sym_fallback = interns.intern_str("opaque$fallback");

        interns.types.insert(make_desc(
            1,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W8,
            },
            1,
            false,
        ));
        interns.types.insert(make_desc(
            2,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            4,
            false,
        ));
        interns
            .types
            .insert(make_desc(3, TypeKind::Tuple(Vec::new()), 0, false));
        interns.types.insert(make_desc(
            4,
            TypeKind::RawPointer {
                pointee: u8_ty,
                mutable: true,
            },
            4,
            false,
        ));
        interns.types.insert(make_desc(
            5,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 50,
                },
                args: vec![mut_u8_ty],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Union {
                    name: k_uninit,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(k_uninit),
                            ty: unit_ty,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(k_val),
                            ty: mut_u8_ty,
                            offset: 0,
                        },
                    ]),
                    opaque: false,
                },
            },
            4,
            false,
        ));
        interns.types.insert(make_desc(
            6,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 51,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Union {
                    name: k_u,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(k_u),
                            ty: usize_ty,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(k_p),
                            ty: mut_u8_ty,
                            offset: 0,
                        },
                    ]),
                    opaque: false,
                },
            },
            4,
            false,
        ));

        let vd = |ty: TypeId| ValueDef {
            ty,
            origin: OriginId(0),
            carrier: Carrier::Baseline,
        };
        let mk_op = |result: Option<u32>, kind: OpKind| Op {
            result: result.map(ValueId),
            origin: OriginId(0),
            kind,
        };

        let mut values = vec![
            vd(usize_ty),            // 0: dynamic addr
            vd(maybe_uninit_ptr_ty), // 1: MaybeUninit<*mut u8>
            vd(int_ptr_union_ty),    // 2: union { u: usize, p: *mut u8 }
            vd(usize_ty),            // 3: const 1
            vd(mut_u8_ty),           // 4: result ptr
        ];
        let mut ops = vec![
            mk_op(
                Some(3),
                OpKind::Const(ConstTree::Scalar {
                    bits: 1,
                    width: IntWidth::W32,
                }),
            ),
            // NonNull::dangling() (`1 as *mut u8`): small const < 4096 must NOT trigger.
            mk_op(
                Some(4),
                OpKind::Cast {
                    kind: CastKind::PointerWithExposedProvenance,
                    v: ValueId(3),
                    from: usize_ty,
                    to: mut_u8_ty,
                },
            ),
            // MaybeUninit<*mut u8> union read has only ZST `()` sibling, must NOT trigger.
            mk_op(
                Some(4),
                OpKind::Field {
                    base: ValueId(1),
                    variant: None,
                    field: 1,
                },
            ),
        ];
        match scenario {
            Scenario::DanglingAndMaybeUninitOnly => {}
            Scenario::DynamicExposedProvenance => {
                ops.push(mk_op(
                    Some(4),
                    OpKind::Cast {
                        kind: CastKind::PointerWithExposedProvenance,
                        v: ValueId(0),
                        from: usize_ty,
                        to: mut_u8_ty,
                    },
                ));
            }
            Scenario::LargeConstExposedProvenance => {
                values.push(vd(usize_ty)); // 5: const 8192
                ops.push(mk_op(
                    Some(5),
                    OpKind::Const(ConstTree::Scalar {
                        bits: 8192,
                        width: IntWidth::W32,
                    }),
                ));
                ops.push(mk_op(
                    Some(4),
                    OpKind::Cast {
                        kind: CastKind::PointerWithExposedProvenance,
                        v: ValueId(5),
                        from: usize_ty,
                        to: mut_u8_ty,
                    },
                ));
            }
            Scenario::IntToPtrTransmute => {
                ops.push(mk_op(
                    Some(4),
                    OpKind::Cast {
                        kind: CastKind::Transmute,
                        v: ValueId(0),
                        from: usize_ty,
                        to: mut_u8_ty,
                    },
                ));
            }
            Scenario::IntPtrUnionRead => {
                ops.push(mk_op(
                    Some(4),
                    OpKind::Field {
                        base: ValueId(2),
                        variant: None,
                        field: 1,
                    },
                ));
            }
            Scenario::FallbackFn => {
                ops.push(mk_op(
                    None,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: ItemId {
                                definition: DefinitionId {
                                    crate_id: 2,
                                    local_hash: 99,
                                },
                                instantiation: 1,
                            },
                            link_name: sym_fallback,
                        },
                        args: Vec::new(),
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                ));
            }
        }

        let root_fn = Func {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 1,
                },
                instantiation: 1,
            },
            sig: Signature {
                arguments: vec![usize_ty, maybe_uninit_ptr_ty, int_ptr_union_ty],
                result: unit_ty,
                abi: AbiSignature::default(),
            },
            cells: IndexVec::new(),
            values: IndexVec::from(values),
            blocks: IndexVec::from(vec![RBlock {
                params: vec![ValueId(0), ValueId(1), ValueId(2)],
                plain_ops: ops,
                term: RTerm::Return(None),
            }]),
        };

        let mut table = BTreeMap::new();
        let mut funcs = BTreeMap::new();
        table.insert(
            JsName::new("root".to_owned()),
            make_item(
                "root",
                "user::root",
                ItemKind::Fn,
                true,
                AllocatorProvider::Default,
                Some(interns),
                BodySemantic::Ordinary,
            ),
        );
        funcs.insert(JsName::new("root".to_owned()), Ok(root_fn));
        if matches!(scenario, Scenario::FallbackFn) {
            table.insert(
                JsName::new("opaque$fallback".to_owned()),
                make_item(
                    "opaque$fallback",
                    "opaque::fallback",
                    ItemKind::Fn,
                    false,
                    AllocatorProvider::Default,
                    None,
                    BodySemantic::Ordinary,
                ),
            );
        }

        let opts = crate::opts::Opts::default()
            .with_optimized()
            .with_profile(Some(Profile::ReleaseSpeed));
        analyze_reachable_with_str_prov_ex(
            &table,
            &funcs,
            &BTreeMap::new(),
            &opts,
            ByteViewPlan::proxy_free_elide_scalar(),
            false,
            false,
        )
        .has_int_to_ptr
    };

    assert!(
        !run(Scenario::DanglingAndMaybeUninitOnly),
        "NonNull::dangling (<4096) and MaybeUninit<*mut u8> must keep has_int_to_ptr = false"
    );
    for bad in [
        Scenario::DynamicExposedProvenance,
        Scenario::LargeConstExposedProvenance,
        Scenario::IntToPtrTransmute,
        Scenario::IntPtrUnionRead,
        Scenario::FallbackFn,
    ] {
        assert!(
            run(bad),
            "scenario {bad:?} MUST conservatively set has_int_to_ptr = true"
        );
    }
}

#[test]
fn has_int_to_ptr_flags_int_ptr_to_ptr_casts_while_excluding_u8_alloc_and_unit_erasure() {
    use mires_jir_ssa::repr::FuncBuilder;
    use mires_object::jir::types::{SigAbi, SigDescriptor};

    let mut interns = Interns::new();
    let unit_ty = TypeId(1);
    let u8_ty = TypeId(2);
    let usize_ty = TypeId(3);
    let i32_ty = TypeId(4);
    let fn_sig = interns.intern_sig(SigDescriptor {
        inputs: vec![],
        output: i32_ty,
        abi: SigAbi::Rust,
        track_caller: false,
        unwind: true,
    });
    let fn_ptr_ty = TypeId(5);
    let raw_i32_ty = TypeId(6);
    let raw_u8_ty = TypeId(7);
    let raw_unit_ty = TypeId(8);
    let raw_usize_ty = TypeId(9);
    let raw_fn_ptr_ty = TypeId(10);
    let raw_raw_i32_ty = TypeId(11);
    let slice_usize_ty = TypeId(12);
    let slice_fn_ptr_ty = TypeId(13);
    let raw_slice_usize_ty = TypeId(14);
    let raw_slice_fn_ptr_ty = TypeId(15);

    let mk_int = |id: TypeId, width: IntWidth, signed: bool| {
        let size = match width {
            IntWidth::W8 => 1,
            IntWidth::W16 => 2,
            IntWidth::W32 => 4,
            IntWidth::W64 => 8,
            IntWidth::W128 => 16,
        };
        make_desc(id.0, TypeKind::Integer { signed, width }, size, false)
    };
    let mk_raw_ptr = |id: TypeId, pointee: TypeId, mutable: bool| {
        let mut d = make_desc(id.0, TypeKind::RawPointer { pointee, mutable }, 4, false);
        d.js.shape = JsShape::Pointer(PointerForm::Slot);
        d
    };
    let mk_unsized = |id: TypeId, kind: TypeKind| {
        let mut d = make_desc(id.0, kind, 0, true);
        d.layout = LayoutFacts::unknown(false);
        d
    };

    interns.intern_type(make_desc(unit_ty.0, TypeKind::Tuple(vec![]), 0, false));
    interns.intern_type(mk_int(u8_ty, IntWidth::W8, false));
    interns.intern_type(mk_int(usize_ty, IntWidth::W32, false));
    interns.intern_type(mk_int(i32_ty, IntWidth::W32, true));
    interns.intern_type(make_desc(
        fn_ptr_ty.0,
        TypeKind::FnPtr { sig: fn_sig },
        4,
        false,
    ));
    interns.intern_type(mk_raw_ptr(raw_i32_ty, i32_ty, false));
    interns.intern_type(mk_raw_ptr(raw_u8_ty, u8_ty, true));
    interns.intern_type(mk_raw_ptr(raw_unit_ty, unit_ty, false));
    interns.intern_type(mk_raw_ptr(raw_usize_ty, usize_ty, false));
    interns.intern_type(mk_raw_ptr(raw_fn_ptr_ty, fn_ptr_ty, false));
    interns.intern_type(mk_raw_ptr(raw_raw_i32_ty, raw_i32_ty, false));
    interns.intern_type(mk_unsized(slice_usize_ty, TypeKind::Slice(usize_ty)));
    interns.intern_type(mk_unsized(slice_fn_ptr_ty, TypeKind::Slice(fn_ptr_ty)));
    let mut d_rs_u = mk_raw_ptr(raw_slice_usize_ty, slice_usize_ty, false);
    d_rs_u.js.shape = JsShape::Pointer(PointerForm::FatSlice);
    interns.intern_type(d_rs_u);
    let mut d_rs_f = mk_raw_ptr(raw_slice_fn_ptr_ty, slice_fn_ptr_ty, false);
    d_rs_f.js.shape = JsShape::Pointer(PointerForm::FatSlice);
    interns.intern_type(d_rs_f);

    let check = |from: TypeId, to: TypeId| -> bool {
        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 9,
                    local_hash: 77,
                },
                instantiation: 1,
            },
            Signature {
                arguments: vec![from],
                result: to,
                abi: AbiSignature::default(),
            },
        );
        let p = b.param(from, OriginId(0));
        let out = b.op(
            FuncBuilder::ENTRY,
            OpKind::Cast {
                kind: CastKind::PtrToPtr,
                v: p,
                from,
                to,
            },
            to,
            OriginId(0),
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(out)));
        super::scan_func_for_int_to_ptr(&b.finish(), &interns.types, &interns)
    };

    // Must set `has_int_to_ptr = true`: forging pointers/fn-ptrs from multi-byte integers.
    assert!(check(raw_usize_ty, raw_fn_ptr_ty));
    assert!(check(raw_usize_ty, raw_raw_i32_ty));
    assert!(check(raw_slice_usize_ty, raw_slice_fn_ptr_ty));

    // Must keep `has_int_to_ptr = false`: raw byte allocations, ZST un-erasure, and ptr -> int reads.
    assert!(!check(raw_u8_ty, raw_raw_i32_ty));
    assert!(!check(raw_u8_ty, raw_fn_ptr_ty));
    assert!(!check(raw_unit_ty, raw_raw_i32_ty));
    assert!(!check(raw_raw_i32_ty, raw_usize_ty));
    assert!(!check(raw_fn_ptr_ty, raw_usize_ty));
}

#[test]
fn has_int_to_ptr_checks_composite_and_union_pointer_offsets_precisely() {
    use mires_jir_ssa::repr::FuncBuilder;
    use mires_object::jir::types::{FieldDescriptor, FieldKey, SigAbi, SigDescriptor};

    let mut interns = Interns::new();
    let i32_ty = TypeId(1);
    let usize_ty = TypeId(2);
    let fn_sig = interns.intern_sig(SigDescriptor {
        inputs: vec![],
        output: i32_ty,
        abi: SigAbi::Rust,
        track_caller: false,
        unwind: true,
    });
    let fn_ptr_ty = TypeId(3);
    let raw_i32_ty = TypeId(4);
    let tup_int_ptr = TypeId(5);
    let tup_fn_ptr = TypeId(6);
    let tup_ptr_int = TypeId(7);
    let fn_union_ty = TypeId(8);
    let raw_tup_int_ptr = TypeId(9);
    let raw_tup_fn_ptr = TypeId(10);
    let raw_tup_ptr_int = TypeId(11);
    let raw_fn_union = TypeId(12);
    let raw_fn_ptr = TypeId(13);
    let raw_raw_i32 = TypeId(14);
    let tup_ptr_fn = TypeId(15);
    let raw_tup_ptr_fn = TypeId(16);

    let mk_raw = |id: TypeId, pointee: TypeId| {
        let mut d = make_desc(
            id.0,
            TypeKind::RawPointer {
                pointee,
                mutable: false,
            },
            4,
            false,
        );
        d.js.shape = JsShape::Pointer(PointerForm::Slot);
        d
    };
    let mk_tup = |id: TypeId, a: TypeId, b: TypeId| {
        let mut d = make_desc(id.0, TypeKind::Tuple(vec![a, b]), 8, true);
        d.js.shape = JsShape::PositionalFields(IndexVec::from(vec![
            FieldDescriptor {
                key: FieldKey::Index(0),
                ty: a,
                offset: 0,
            },
            FieldDescriptor {
                key: FieldKey::Index(1),
                ty: b,
                offset: 4,
            },
        ]));
        d
    };

    interns.intern_type(make_desc(
        i32_ty.0,
        TypeKind::Integer {
            signed: true,
            width: IntWidth::W32,
        },
        4,
        false,
    ));
    interns.intern_type(make_desc(
        usize_ty.0,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        4,
        false,
    ));
    interns.intern_type(make_desc(
        fn_ptr_ty.0,
        TypeKind::FnPtr { sig: fn_sig },
        4,
        false,
    ));
    interns.intern_type(mk_raw(raw_i32_ty, i32_ty));
    interns.intern_type(mk_tup(tup_int_ptr, usize_ty, raw_i32_ty));
    interns.intern_type(mk_tup(tup_fn_ptr, fn_ptr_ty, raw_i32_ty));
    interns.intern_type(mk_tup(tup_ptr_int, raw_i32_ty, usize_ty));
    let k_addr = interns.intern_str("addr");
    let k_fn = interns.intern_str("f");
    let k_union_name = interns.intern_str("FnUnion");
    interns.intern_type(make_desc(
        fn_union_ty.0,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 9,
                local_hash: 99,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Union {
                name: k_union_name,
                fields: IndexVec::from(vec![
                    FieldDescriptor {
                        key: FieldKey::Name(k_addr),
                        ty: usize_ty,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: FieldKey::Name(k_fn),
                        ty: fn_ptr_ty,
                        offset: 0,
                    },
                ]),
                opaque: false,
            },
        },
        4,
        true,
    ));
    interns.intern_type(mk_raw(raw_tup_int_ptr, tup_int_ptr));
    interns.intern_type(mk_raw(raw_tup_fn_ptr, tup_fn_ptr));
    interns.intern_type(mk_raw(raw_tup_ptr_int, tup_ptr_int));
    interns.intern_type(mk_raw(raw_fn_union, fn_union_ty));
    interns.intern_type(mk_raw(raw_fn_ptr, fn_ptr_ty));
    interns.intern_type(mk_raw(raw_raw_i32, raw_i32_ty));
    interns.intern_type(mk_tup(tup_ptr_fn, raw_i32_ty, fn_ptr_ty));
    interns.intern_type(mk_raw(raw_tup_ptr_fn, tup_ptr_fn));

    let check_cast = |kind: CastKind, from: TypeId, to: TypeId| -> bool {
        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 9,
                    local_hash: 78,
                },
                instantiation: 1,
            },
            Signature {
                arguments: vec![from],
                result: to,
                abi: AbiSignature::default(),
            },
        );
        let p = b.param(from, OriginId(0));
        let out = b.op(
            FuncBuilder::ENTRY,
            OpKind::Cast {
                kind,
                v: p,
                from,
                to,
            },
            to,
            OriginId(0),
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(out)));
        super::scan_func_for_int_to_ptr(&b.finish(), &interns.types, &interns)
    };

    // Composite / union casts placing non-pointer bytes into a pointer slot MUST flag `has_int_to_ptr`.
    assert!(check_cast(
        CastKind::PtrToPtr,
        raw_tup_int_ptr,
        raw_tup_fn_ptr
    ));
    assert!(check_cast(CastKind::PtrToPtr, raw_fn_union, raw_fn_ptr));
    assert!(check_cast(CastKind::Transmute, tup_int_ptr, tup_fn_ptr));

    // Upcasting a narrower prefix pointer into a larger composite that adds a pointer/fn field
    // at an offset beyond the source size (`*const *const i32 -> *const (*const i32, fn())`)
    // MUST flag `has_int_to_ptr`, while adding a non-pointer field stays clean.
    assert!(check_cast(CastKind::PtrToPtr, raw_raw_i32, raw_tup_ptr_fn));
    assert!(!check_cast(
        CastKind::PtrToPtr,
        raw_raw_i32,
        raw_tup_ptr_int
    ));

    // Pointer-preserving prefix / same-offset pointer casts MUST stay clean (preserve Tier-A).
    assert!(!check_cast(
        CastKind::PtrToPtr,
        raw_tup_ptr_int,
        raw_raw_i32
    ));
    assert!(!check_cast(
        CastKind::PtrToPtr,
        raw_tup_fn_ptr,
        raw_tup_ptr_int
    ));
    assert!(!check_cast(CastKind::Transmute, tup_fn_ptr, tup_ptr_int));
}

#[test]
fn windowed_chunk_slice_params_accepts_pointer_preserving_transmute_and_rejects_bad_transmute() {
    let mut interns = Interns::new();
    let u8_ty = TypeId(1);
    let usize_ty = TypeId(2);
    let arr64_ty = TypeId(3);
    let slice_arr64_ty = TypeId(4);
    let ref_slice_arr64_ty = TypeId(5);
    let ptr_slice_arr64_ty = TypeId(6);
    let ptr_arr64_ty = TypeId(7);
    let mut_ptr_arr64_ty = TypeId(8);
    let ref_arr64_ty = TypeId(9);
    let slice_u8_ty = TypeId(10);
    let ref_slice_u8_ty = TypeId(11);
    let unit_ty = TypeId(12);

    interns.types.insert(make_desc(
        1,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W8,
        },
        1,
        false,
    ));
    interns.types.insert(make_desc(
        2,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        4,
        false,
    ));
    interns.types.insert(make_desc(
        3,
        TypeKind::Array {
            element: u8_ty,
            length: 64,
        },
        64,
        false,
    ));
    interns
        .types
        .insert(make_desc(4, TypeKind::Slice(arr64_ty), 0, false));
    interns
        .types
        .insert(make_ptr_desc(5, slice_arr64_ty, false, false));
    interns
        .types
        .insert(make_ptr_desc(6, slice_arr64_ty, true, false));
    interns
        .types
        .insert(make_ptr_desc(7, arr64_ty, true, false));
    interns.types.insert(make_ptr_desc(8, arr64_ty, true, true));
    interns
        .types
        .insert(make_ptr_desc(9, arr64_ty, false, false));
    interns
        .types
        .insert(make_desc(10, TypeKind::Slice(u8_ty), 0, false));
    interns
        .types
        .insert(make_ptr_desc(11, slice_u8_ty, false, false));
    interns
        .types
        .insert(make_desc(12, TypeKind::Tuple(Vec::new()), 0, false));

    let sym_ok = interns.intern_str("iter$transmute_ok");
    let sym_bad_slice = interns.intern_str("iter$bad_slice_transmute");
    let sym_bad_elem = interns.intern_str("iter$bad_elem_transmute");

    let vd = |ty: TypeId| ValueDef {
        ty,
        origin: OriginId(0),
        carrier: Carrier::Baseline,
    };
    let mk_op = |result: Option<u32>, kind: OpKind| Op {
        result: result.map(ValueId),
        origin: OriginId(0),
        kind,
    };

    // Positive: `slice::Iter`-style transmute chain:
    // `&[[u8; 64]] -> *const [[u8; 64]]` (Transmute) -> `*const [u8; 64]` (PtrToPtr)
    // -> `*mut [u8; 64]` (Transmute) -> `Offset(+1)` -> `&[u8; 64]` (Transmute).
    let mut ok_fn = empty_func(
        10,
        vec![
            mk_op(
                Some(1),
                OpKind::Cast {
                    kind: CastKind::Transmute,
                    v: ValueId(0),
                    from: ref_slice_arr64_ty,
                    to: ptr_slice_arr64_ty,
                },
            ),
            mk_op(
                Some(2),
                OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: ValueId(1),
                    from: ptr_slice_arr64_ty,
                    to: ptr_arr64_ty,
                },
            ),
            mk_op(
                Some(3),
                OpKind::Cast {
                    kind: CastKind::Transmute,
                    v: ValueId(2),
                    from: ptr_arr64_ty,
                    to: mut_ptr_arr64_ty,
                },
            ),
            mk_op(
                Some(4),
                OpKind::Const(ConstTree::Scalar {
                    bits: 1,
                    width: IntWidth::W32,
                }),
            ),
            mk_op(
                Some(5),
                OpKind::Binary {
                    op: BinaryOp::Offset,
                    l: ValueId(3),
                    r: ValueId(4),
                    ty: mut_ptr_arr64_ty,
                },
            ),
            mk_op(
                Some(6),
                OpKind::Cast {
                    kind: CastKind::Transmute,
                    v: ValueId(5),
                    from: mut_ptr_arr64_ty,
                    to: ref_arr64_ty,
                },
            ),
        ],
        vec![
            vd(ref_slice_arr64_ty),
            vd(ptr_slice_arr64_ty),
            vd(ptr_arr64_ty),
            vd(mut_ptr_arr64_ty),
            vd(usize_ty),
            vd(mut_ptr_arr64_ty),
            vd(ref_arr64_ty),
        ],
    );
    *ok_fn.params_mut() = vec![ValueId(0)];
    ok_fn.sig.arguments = vec![ref_slice_arr64_ty];

    // Adversarial 1: Transmuting `&[[u8; 64]] -> &[u8]` must be rejected.
    let mut bad_slice_fn = empty_func(
        11,
        vec![mk_op(
            Some(1),
            OpKind::Cast {
                kind: CastKind::Transmute,
                v: ValueId(0),
                from: ref_slice_arr64_ty,
                to: ref_slice_u8_ty,
            },
        )],
        vec![vd(ref_slice_arr64_ty), vd(ref_slice_u8_ty)],
    );
    *bad_slice_fn.params_mut() = vec![ValueId(0)];
    bad_slice_fn.sig.arguments = vec![ref_slice_arr64_ty];

    // Adversarial 2: Transmuting elem `*const [u8; 64] -> usize` must be rejected.
    let mut bad_elem_fn = empty_func(
        12,
        vec![
            mk_op(
                Some(1),
                OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: ValueId(0),
                    from: ref_slice_arr64_ty,
                    to: ptr_arr64_ty,
                },
            ),
            mk_op(
                Some(2),
                OpKind::Cast {
                    kind: CastKind::Transmute,
                    v: ValueId(1),
                    from: ptr_arr64_ty,
                    to: usize_ty,
                },
            ),
        ],
        vec![vd(ref_slice_arr64_ty), vd(ptr_arr64_ty), vd(usize_ty)],
    );
    *bad_elem_fn.params_mut() = vec![ValueId(0)];
    bad_elem_fn.sig.arguments = vec![ref_slice_arr64_ty];

    let call_direct = |hash, sym| Op {
        result: None,
        origin: OriginId(0),
        kind: OpKind::Call {
            callee: RCallee::Direct {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id: 9,
                        local_hash: hash,
                    },
                    instantiation: 1,
                },
                link_name: sym,
            },
            args: vec![ValueId(0)],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        },
    };
    let mut entry_fn = empty_func(
        1,
        vec![
            call_direct(10, sym_ok),
            call_direct(11, sym_bad_slice),
            call_direct(12, sym_bad_elem),
        ],
        vec![vd(ref_slice_arr64_ty), vd(unit_ty)],
    );
    *entry_fn.params_mut() = vec![ValueId(0)];
    entry_fn.sig.arguments = vec![ref_slice_arr64_ty];

    let mut table = BTreeMap::new();
    let mut funcs = BTreeMap::new();
    for (name, dp, root, f) in [
        ("entry", "app::entry", true, entry_fn),
        ("iter$transmute_ok", "iter::transmute_ok", false, ok_fn),
        (
            "iter$bad_slice_transmute",
            "iter::bad_slice_transmute",
            false,
            bad_slice_fn,
        ),
        (
            "iter$bad_elem_transmute",
            "iter::bad_elem_transmute",
            false,
            bad_elem_fn,
        ),
    ] {
        let js = JsName::new(name.to_owned());
        table.insert(
            js.clone(),
            make_item(
                name,
                dp,
                ItemKind::Fn,
                root,
                AllocatorProvider::Default,
                Some(interns.clone()),
                BodySemantic::Ordinary,
            ),
        );
        funcs.insert(js, Ok(f));
    }

    let opts = crate::opts::Opts::default()
        .with_optimized()
        .with_profile(Some(Profile::ReleaseSpeed));
    let analysis = analyze_reachable_with_str_prov_ex(
        &table,
        &funcs,
        &BTreeMap::new(),
        &opts,
        ByteViewPlan::proxy_free_elide_scalar(),
        false,
        false,
    );
    let win = &analysis.windowed_chunk_slice_params;
    assert_eq!(
        win.get("iter$transmute_ok").copied(),
        Some(1u64 << 0),
        "pointer-preserving Transmute in slice::Iter loop must qualify: {win:?}"
    );
    assert_eq!(
        win.get("iter$bad_slice_transmute").copied(),
        None,
        "slice Transmute to mismatched pointee must stay rejected: {win:?}"
    );
    assert_eq!(
        win.get("iter$bad_elem_transmute").copied(),
        None,
        "non-pointer elem Transmute to usize must stay rejected: {win:?}"
    );
}

#[test]
fn typed_heap_mode_classifies_off_blk_registered_and_unregistered_soundly() {
    #[derive(Clone, Copy)]
    enum Case {
        CleanOptimized,
        UnisolatedRawAllocCleanBv,
        UnisolatedRawAllocDev,
        UnisolatedRawAllocCustomAlloc,
        UnisolatedRawAllocWithRawByteDerefs,
        UnisolatedRawAllocWithTierAByteRetype,
    }

    let run = |case: Case| -> HeapAnalysis {
        let mut interns = Interns::new();
        let u8_ty = TypeId(1);
        let bool_ty = TypeId(2);
        let ptr_u8_ty = TypeId(3);
        let ptr_bool_ty = TypeId(4);
        let dealloc_sym = interns.intern_str("_RNvCs1_7___rustc14___rust_dealloc");

        interns.types.insert(make_desc(
            1,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W8,
            },
            1,
            false,
        ));
        interns.types.insert(make_desc(2, TypeKind::Bool, 1, false));
        interns.types.insert(make_ptr_desc(3, u8_ty, true, true));
        interns.types.insert(make_ptr_desc(4, bool_ty, true, true));

        let mut ops = Vec::new();
        let mut vals = vec![
            ValueDef {
                ty: ptr_u8_ty,
                origin: OriginId(0),
                carrier: Carrier::Baseline,
            },
            ValueDef {
                ty: ptr_u8_ty,
                origin: OriginId(0),
                carrier: Carrier::Baseline,
            },
            ValueDef {
                ty: ptr_bool_ty,
                origin: OriginId(0),
                carrier: Carrier::Baseline,
            },
        ];
        if !matches!(case, Case::CleanOptimized) {
            // Unisolated raw `__rust_dealloc` on an external parameter forces
            // `eff_non_rc_raw_alloc == true`.
            ops.push(Op {
                result: None,
                origin: OriginId(0),
                kind: OpKind::Call {
                    callee: RCallee::Foreign {
                        definition: DefinitionId {
                            crate_id: 3,
                            local_hash: 2,
                        },
                        symbol: dealloc_sym,
                    },
                    args: vec![ValueId(0)],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
            });
        }
        if matches!(case, Case::UnisolatedRawAllocWithTierAByteRetype) {
            // Cast an untrusted parameter `*mut u8 -> *mut bool` (`__rt.retype`), forcing
            // `byte_buf_retyped_on_tier_a == true` even when `eff_non_rc_raw_alloc` is true.
            ops.push(Op {
                result: Some(ValueId(2)),
                origin: OriginId(0),
                kind: OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: ValueId(0),
                    from: ptr_u8_ty,
                    to: ptr_bool_ty,
                },
            });
        } else {
            vals.pop();
        }
        let mut entry_fn = empty_func(1, ops, vals);
        *entry_fn.params_mut() = vec![ValueId(0)];

        let provider = match case {
            Case::UnisolatedRawAllocCustomAlloc => AllocatorProvider::Custom,
            _ => AllocatorProvider::Default,
        };
        let mut table = BTreeMap::new();
        table.insert(
            JsName::new("entry".to_owned()),
            make_item(
                "entry",
                "app::entry",
                ItemKind::Fn,
                true,
                provider,
                Some(interns),
                BodySemantic::Ordinary,
            ),
        );
        table.insert(
            JsName::new("_RNvCs1_7___rustc14___rust_dealloc".to_owned()),
            make_item(
                "_RNvCs1_7___rustc14___rust_dealloc",
                "__rustc::__rust_dealloc",
                ItemKind::Alloc,
                false,
                provider,
                None,
                BodySemantic::Ordinary,
            ),
        );
        let mut funcs = BTreeMap::new();
        funcs.insert(JsName::new("entry".to_owned()), Ok(entry_fn));

        let opts = match case {
            Case::UnisolatedRawAllocDev => {
                crate::opts::Opts::default().with_profile(Some(Profile::Dev))
            }
            _ => crate::opts::Opts::default()
                .with_optimized()
                .with_profile(Some(Profile::ReleaseSpeed)),
        };
        let bv = match case {
            Case::UnisolatedRawAllocWithRawByteDerefs => ByteViewPlan::RawByteDerefs,
            _ => ByteViewPlan::proxy_free_elide_scalar(),
        };
        analyze_reachable_with_str_prov_ex(
            &table,
            &funcs,
            &BTreeMap::new(),
            &opts,
            bv,
            false,
            false,
        )
    };

    let clean = run(Case::CleanOptimized);
    assert_eq!(clean.typed_heap_mode, TypedHeapMode::Unregistered);
    assert_eq!(clean.plan.typed_heap_mode, TypedHeapMode::Unregistered);
    assert_eq!(clean.plan.typed_heap_mode(), TypedHeapMode::Unregistered);
    assert!(clean.plan.typed_heap_enabled());
    assert!(clean.plan.is_unregistered_typed_heap());
    assert!(clean.plan.has_typed_heap());
    assert!(!clean.plan.is_blk_registered_typed_heap());

    let blk = run(Case::UnisolatedRawAllocCleanBv);
    assert_eq!(blk.typed_heap_mode, TypedHeapMode::BlkRegistered);
    assert_eq!(blk.plan.typed_heap_mode, TypedHeapMode::BlkRegistered);
    assert_eq!(blk.plan.typed_heap_mode(), TypedHeapMode::BlkRegistered);
    assert!(!blk.plan.typed_heap_enabled());
    assert!(blk.plan.non_rc_raw_alloc_reachable());
    assert!(blk.plan.has_typed_heap());
    assert!(blk.plan.is_blk_registered_typed_heap());
    assert!(!blk.plan.is_unregistered_typed_heap());

    for (case, label) in [
        (Case::UnisolatedRawAllocDev, "dev"),
        (Case::UnisolatedRawAllocCustomAlloc, "custom alloc"),
        (Case::UnisolatedRawAllocWithRawByteDerefs, "raw byte derefs"),
        (
            Case::UnisolatedRawAllocWithTierAByteRetype,
            "Tier-A byte retype cast must keep BlkRegistered Off even under ProxyFree",
        ),
    ] {
        let out = run(case);
        assert_eq!(out.typed_heap_mode, TypedHeapMode::Off, "{label}");
        assert_eq!(out.plan.typed_heap_mode, TypedHeapMode::Off, "{label}");
        assert_eq!(out.plan.typed_heap_mode(), TypedHeapMode::Off, "{label}");
        assert!(!out.plan.has_typed_heap(), "{label}");
        assert!(!out.plan.is_blk_registered_typed_heap(), "{label}");
        assert!(!out.plan.is_unregistered_typed_heap(), "{label}");
    }

    // Verify HeapPlan typed-heap predicates derive strictly from `TypedHeapMode`.
    let blk_plan = HeapPlan::default()
        .with_typed_heap_mode(TypedHeapMode::BlkRegistered)
        .with_raw_alloc_reach(RawAllocReach::General);
    assert_eq!(blk_plan.typed_heap_mode(), TypedHeapMode::BlkRegistered);
    assert!(!blk_plan.typed_heap_enabled());
    assert!(blk_plan.has_typed_heap());
    assert!(blk_plan.is_blk_registered_typed_heap());
    assert!(!blk_plan.is_unregistered_typed_heap());

    let unreg_plan = HeapPlan::default().with_typed_heap_mode(TypedHeapMode::Unregistered);
    assert_eq!(unreg_plan.typed_heap_mode(), TypedHeapMode::Unregistered);
    assert!(unreg_plan.typed_heap_enabled());
    assert!(unreg_plan.has_typed_heap());
    assert!(!unreg_plan.is_blk_registered_typed_heap());
    assert!(unreg_plan.is_unregistered_typed_heap());
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "covers Box::drop wrapper chain, typed_swap_nonoverlapping fallback/call, and field-view swaps"
)]
fn tier_a_isolation_accepts_box_drop_wrapper_and_typed_swap_and_fails_closed() {
    use mires_jir_ssa::repr::{CellDef, CellId};

    #[derive(Clone, Copy, Debug)]
    enum Case {
        BoxDropPreInlineManagedDealloc,
        BoxDropEvilMutatingCallee,
        TypedSwapDeadIntrinsicFallback,
        TypedSwapDirectCoreCall,
        UserMutatingByteCast,
        FieldViewCopyAndMemReplaceSwapOk,
        FieldViewSwapWithPoisonedCellFails,
        FieldViewSwapWithAddressEscapedCellFails,
    }

    let run = |case: Case| -> HeapPlan {
        let mut interns = Interns::new();
        let u8_ty = TypeId(1);
        let u32_ty = TypeId(2);
        let ptr_u8_ty = TypeId(3);
        let raw_table_ty = TypeId(4);
        let ptr_raw_table_ty = TypeId(5);
        let node_ty = TypeId(6);
        let ptr_node_ty = TypeId(7);
        let nn_u8_ty = TypeId(8);
        let ref_mut_ptr_u8_ty = TypeId(10);
        let ptr_ptr_u8_ty = TypeId(11);
        let ref_mut_table_ty = TypeId(12);

        let raw_table_def = DefinitionId {
            crate_id: 9,
            local_hash: 40,
        };
        let node_def = DefinitionId {
            crate_id: 9,
            local_hash: 41,
        };
        let nn_def = DefinitionId {
            crate_id: 2,
            local_hash: 42,
        };

        let k_mask = interns.intern_str("mask");
        let k_ctrl = interns.intern_str("ctrl");
        let k_table = interns.intern_str("table");
        let k_ptr = interns.intern_str("pointer");
        let sym_alloc = interns.intern_str("_RNvCs1_7___rustc12___rust_alloc");
        let sym_dealloc = interns.intern_str("_RNvCs1_7___rustc14___rust_dealloc");
        let sym_do_alloc = interns.intern_str("app$do_alloc$h2");
        let sym_box_drop = interns.intern_str("alloc$boxed$impl_10_drop$node");
        let sym_nn_from = interns.intern_str("core$ptr$non_null$from_ptr");
        let sym_dealloc_managed = interns.intern_str("alloc$alloc$deallocate_managed");
        let sym_typed_dealloc_raw = interns.intern_str("alloc$alloc$mires_typed_dealloc_raw");
        let sym_evil_dealloc = interns.intern_str("user$evil_dealloc");
        let sym_typed_swap_intr = interns.intern_str("typed_swap_nonoverlapping");
        let sym_core_typed_swap =
            interns.intern_str("core$intrinsics$typed_swap_nonoverlapping$rt");
        let sym_user_cast = interns.intern_str("user$evil_byte_cast");
        let sym_opaque_mut = interns.intern_str("user$opaque_mut_cell");

        interns.types.insert(make_desc(
            1,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W8,
            },
            1,
            false,
        ));
        interns.types.insert(make_desc(
            2,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            4,
            false,
        ));
        interns.types.insert(make_ptr_desc(3, u8_ty, true, true));
        interns.types.insert(make_desc(
            4,
            TypeKind::Adt {
                def: raw_table_def,
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: k_mask,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(k_mask),
                            ty: u32_ty,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(k_ctrl),
                            ty: ptr_u8_ty,
                            offset: 4,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            8,
            true,
        ));
        interns
            .types
            .insert(make_ptr_desc(5, raw_table_ty, true, true));
        interns.types.insert(make_desc(
            6,
            TypeKind::Adt {
                def: node_def,
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: k_table,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(k_table),
                        ty: raw_table_ty,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            8,
            true,
        ));
        interns.types.insert(make_ptr_desc(7, node_ty, true, true));
        interns.types.insert(make_desc(
            8,
            TypeKind::Adt {
                def: nn_def,
                args: vec![u8_ty],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: k_ptr,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(k_ptr),
                        ty: ptr_u8_ty,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            4,
            false,
        ));
        interns
            .types
            .insert(make_desc(9, TypeKind::Tuple(Vec::new()), 0, false));
        interns
            .types
            .insert(make_ptr_desc(10, ptr_u8_ty, false, true));
        interns
            .types
            .insert(make_ptr_desc(11, ptr_u8_ty, true, true));
        interns
            .types
            .insert(make_ptr_desc(12, raw_table_ty, false, true));

        let vd = |ty: TypeId| ValueDef {
            ty,
            origin: OriginId(0),
            carrier: Carrier::Baseline,
        };
        let mk_op = |result: Option<u32>, kind: OpKind| Op {
            result: result.map(ValueId),
            origin: OriginId(0),
            kind,
        };
        let direct_call = |res: Option<u32>, crate_id, hash, sym, args, semantic| {
            mk_op(
                res,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id,
                                local_hash: hash,
                            },
                            instantiation: 1,
                        },
                        link_name: sym,
                    },
                    args,
                    track_caller: CallerLocation::None,
                    semantic,
                },
            )
        };

        let mut do_alloc_fn = empty_func(
            2,
            vec![mk_op(
                Some(0),
                OpKind::Call {
                    callee: RCallee::Foreign {
                        definition: DefinitionId {
                            crate_id: 3,
                            local_hash: 1,
                        },
                        symbol: sym_alloc,
                    },
                    args: Vec::new(),
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
            )],
            vec![vd(ptr_u8_ty)],
        );
        do_alloc_fn.blocks[RBlockId(0)].term = RTerm::Return(Some(ValueId(0)));

        // `NonNull::from(p: *mut u8) -> NonNull<u8>`
        let mut nn_from_fn = empty_func(
            3,
            vec![mk_op(
                Some(1),
                OpKind::Aggregate {
                    ty: nn_u8_ty,
                    variant: 0,
                    active_field: None,
                    fields: vec![ValueId(0)],
                },
            )],
            vec![vd(ptr_u8_ty), vd(nn_u8_ty)],
        );
        *nn_from_fn.params_mut() = vec![ValueId(0)];
        nn_from_fn.blocks[RBlockId(0)].term = RTerm::Return(Some(ValueId(1)));

        // `<Global as ManagedDealloc>::deallocate_managed(nn: NonNull<u8>)`
        let mut dealloc_managed_fn = empty_func(
            4,
            vec![
                mk_op(
                    Some(1),
                    OpKind::Field {
                        base: ValueId(0),
                        variant: None,
                        field: 0,
                    },
                ),
                direct_call(
                    None,
                    2,
                    5,
                    sym_typed_dealloc_raw,
                    vec![ValueId(1)],
                    CallSemantic::Standard(StandardOperation::TypedDeallocRaw),
                ),
            ],
            vec![vd(nn_u8_ty), vd(ptr_u8_ty)],
        );
        *dealloc_managed_fn.params_mut() = vec![ValueId(0)];

        // Adversarial dealloc callee: writes a byte through `*mut u8`.
        let mut evil_dealloc_fn = empty_func(
            6,
            vec![
                mk_op(
                    Some(1),
                    OpKind::Field {
                        base: ValueId(0),
                        variant: None,
                        field: 0,
                    },
                ),
                mk_op(
                    Some(2),
                    OpKind::Const(ConstTree::Scalar {
                        bits: 0,
                        width: IntWidth::W8,
                    }),
                ),
                mk_op(
                    None,
                    OpKind::StoreThrough {
                        ptr: ValueId(1),
                        v: ValueId(2),
                    },
                ),
            ],
            vec![vd(nn_u8_ty), vd(ptr_u8_ty), vd(u8_ty)],
        );
        *evil_dealloc_fn.params_mut() = vec![ValueId(0)];

        // `Box::<Node>::drop(p: *mut Node)`: casts `*mut Node -> *mut u8`, calls `NonNull::from`,
        // then calls either `deallocate_managed` (safe) or `evil_dealloc` (adversarial).
        let drop_target = if matches!(case, Case::BoxDropEvilMutatingCallee) {
            (9, 6, sym_evil_dealloc)
        } else {
            (2, 4, sym_dealloc_managed)
        };
        let mut box_drop_fn = empty_func(
            7,
            vec![
                mk_op(
                    Some(1),
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId(0),
                        from: ptr_node_ty,
                        to: ptr_u8_ty,
                    },
                ),
                direct_call(
                    Some(2),
                    2,
                    3,
                    sym_nn_from,
                    vec![ValueId(1)],
                    CallSemantic::Ordinary,
                ),
                direct_call(
                    None,
                    drop_target.0,
                    drop_target.1,
                    drop_target.2,
                    vec![ValueId(2)],
                    CallSemantic::Ordinary,
                ),
            ],
            vec![vd(ptr_node_ty), vd(ptr_u8_ty), vd(nn_u8_ty)],
        );
        *box_drop_fn.params_mut() = vec![ValueId(0)];

        // `core::intrinsics::typed_swap_nonoverlapping::<RawTableInner>(x, y)` fallback body:
        // casts `*mut RawTableInner -> *mut u8`.
        let mut core_typed_swap_fn = empty_func(
            8,
            vec![
                mk_op(
                    Some(2),
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId(0),
                        from: ptr_raw_table_ty,
                        to: ptr_u8_ty,
                    },
                ),
                mk_op(
                    Some(3),
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId(1),
                        from: ptr_raw_table_ty,
                        to: ptr_u8_ty,
                    },
                ),
            ],
            vec![
                vd(ptr_raw_table_ty),
                vd(ptr_raw_table_ty),
                vd(ptr_u8_ty),
                vd(ptr_u8_ty),
            ],
        );
        *core_typed_swap_fn.params_mut() = vec![ValueId(0), ValueId(1)];

        // Adversarial user function casting `*mut RawTableInner -> *mut u8` and writing a byte.
        let mut user_cast_fn = empty_func(
            9,
            vec![
                mk_op(
                    Some(1),
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId(0),
                        from: ptr_raw_table_ty,
                        to: ptr_u8_ty,
                    },
                ),
                mk_op(
                    Some(2),
                    OpKind::Const(ConstTree::Scalar {
                        bits: 1,
                        width: IntWidth::W8,
                    }),
                ),
                mk_op(
                    None,
                    OpKind::StoreThrough {
                        ptr: ValueId(1),
                        v: ValueId(2),
                    },
                ),
            ],
            vec![vd(ptr_raw_table_ty), vd(ptr_u8_ty), vd(u8_ty)],
        );
        *user_cast_fn.params_mut() = vec![ValueId(0)];

        let mut opaque_mut_fn = empty_func(10, Vec::new(), vec![vd(ptr_ptr_u8_ty)]);
        *opaque_mut_fn.params_mut() = vec![ValueId(0)];

        // Entry constructs `RawTableInner { mask: 7, ctrl: do_alloc() }`, exercises the scenario,
        // and frees `table.ctrl` via `__rust_dealloc`.
        let mut entry_vals = vec![
            vd(ptr_u8_ty),        // 0: external param
            vd(u32_ty),           // 1: const 7
            vd(ptr_u8_ty),        // 2: do_alloc()
            vd(raw_table_ty),     // 3: RawTableInner
            vd(ptr_u8_ty),        // 4: table.ctrl
            vd(node_ty),          // 5: Node { table }
            vd(ptr_node_ty),      // 6: &raw mut node
            vd(ptr_raw_table_ty), // 7: &raw mut table
        ];
        let mut entry_ops = vec![
            mk_op(
                Some(1),
                OpKind::Const(ConstTree::Scalar {
                    bits: 7,
                    width: IntWidth::W32,
                }),
            ),
            direct_call(
                Some(2),
                9,
                2,
                sym_do_alloc,
                Vec::new(),
                CallSemantic::Ordinary,
            ),
            mk_op(
                Some(3),
                OpKind::Aggregate {
                    ty: raw_table_ty,
                    variant: 0,
                    active_field: None,
                    fields: vec![ValueId(1), ValueId(2)],
                },
            ),
            mk_op(
                Some(4),
                OpKind::Field {
                    base: ValueId(3),
                    variant: None,
                    field: 1,
                },
            ),
            mk_op(
                None,
                OpKind::Call {
                    callee: RCallee::Foreign {
                        definition: DefinitionId {
                            crate_id: 3,
                            local_hash: 2,
                        },
                        symbol: sym_dealloc,
                    },
                    args: vec![ValueId(4)],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
            ),
        ];
        let mut entry_cells: IndexVec<CellId, CellDef> = IndexVec::new();
        let mut entry_extra_blocks: Vec<RBlock> = Vec::new();
        let mut entry_term = RTerm::Return(None);
        let mut entry_refs = BTreeSet::new();

        match case {
            Case::BoxDropPreInlineManagedDealloc | Case::BoxDropEvilMutatingCallee => {
                entry_ops.extend([
                    mk_op(
                        Some(5),
                        OpKind::Aggregate {
                            ty: node_ty,
                            variant: 0,
                            active_field: None,
                            fields: vec![ValueId(3)],
                        },
                    ),
                    mk_op(
                        Some(6),
                        OpKind::RawView {
                            root: Root::Value(ValueId(5)),
                            path: Vec::new(),
                            mutable: true,
                        },
                    ),
                    direct_call(
                        None,
                        2,
                        7,
                        sym_box_drop,
                        vec![ValueId(6)],
                        CallSemantic::Ordinary,
                    ),
                ]);
            }
            Case::TypedSwapDeadIntrinsicFallback => {
                entry_refs.insert(JsName::new(
                    "core$intrinsics$typed_swap_nonoverlapping$rt".to_owned(),
                ));
                entry_ops.extend([
                    mk_op(
                        Some(7),
                        OpKind::RawView {
                            root: Root::Value(ValueId(3)),
                            path: Vec::new(),
                            mutable: true,
                        },
                    ),
                    mk_op(
                        None,
                        OpKind::Intrinsic {
                            name: sym_typed_swap_intr,
                            types: vec![raw_table_ty],
                            args: vec![ValueId(7), ValueId(7)],
                            fallback: Some(mires_object::jir::semantic::DirectItemRef {
                                item: ItemId {
                                    definition: DefinitionId {
                                        crate_id: 1,
                                        local_hash: 8,
                                    },
                                    instantiation: 1,
                                },
                                link_name: sym_core_typed_swap,
                            }),
                            track_caller: CallerLocation::None,
                        },
                    ),
                ]);
            }
            Case::TypedSwapDirectCoreCall => {
                entry_ops.extend([
                    mk_op(
                        Some(7),
                        OpKind::RawView {
                            root: Root::Value(ValueId(3)),
                            path: Vec::new(),
                            mutable: true,
                        },
                    ),
                    direct_call(
                        None,
                        1,
                        8,
                        sym_core_typed_swap,
                        vec![ValueId(7), ValueId(7)],
                        CallSemantic::Ordinary,
                    ),
                ]);
            }
            Case::UserMutatingByteCast => {
                entry_ops.extend([
                    mk_op(
                        Some(7),
                        OpKind::RawView {
                            root: Root::Value(ValueId(3)),
                            path: Vec::new(),
                            mutable: true,
                        },
                    ),
                    direct_call(
                        None,
                        9,
                        9,
                        sym_user_cast,
                        vec![ValueId(7)],
                        CallSemantic::Ordinary,
                    ),
                ]);
            }
            Case::FieldViewCopyAndMemReplaceSwapOk
            | Case::FieldViewSwapWithPoisonedCellFails
            | Case::FieldViewSwapWithAddressEscapedCellFails => {
                entry_cells.push(CellDef {
                    ty: ptr_u8_ty,
                    boxed: false,
                    preserve_identity: false,
                    origin: OriginId(0),
                });
                // 8: &mut RawTableInner, 9: &mut table.ctrl, 10: Copy(9), 11: phi(&mut ctrl),
                // 12: *mut *mut u8 (from phi), 13: const dangling ptr, 14: &raw mut cell,
                // 15: loaded old ctrl from cell.
                entry_vals.extend([
                    vd(ref_mut_table_ty),  // 8
                    vd(ref_mut_ptr_u8_ty), // 9
                    vd(ref_mut_ptr_u8_ty), // 10
                    vd(ref_mut_ptr_u8_ty), // 11 (block param)
                    vd(ptr_ptr_u8_ty),     // 12
                    vd(ptr_u8_ty),         // 13
                    vd(ptr_ptr_u8_ty),     // 14
                    vd(ptr_u8_ty),         // 15
                ]);
                let init_val = if matches!(case, Case::FieldViewSwapWithPoisonedCellFails) {
                    ValueId(0) // untrusted external param
                } else {
                    ValueId(13) // dangling const
                };
                entry_ops.extend([
                    mk_op(
                        Some(8),
                        OpKind::BorrowView {
                            root: Root::Value(ValueId(3)),
                            path: Vec::new(),
                            mutable: true,
                        },
                    ),
                    mk_op(
                        Some(9),
                        OpKind::BorrowView {
                            root: Root::Value(ValueId(8)),
                            path: vec![
                                Proj::Deref,
                                Proj::Field {
                                    field: 1,
                                    ty: ptr_u8_ty,
                                },
                            ],
                            mutable: true,
                        },
                    ),
                    mk_op(Some(10), OpKind::Copy(ValueId(9))),
                    mk_op(None, OpKind::CellAlloc(CellId(0))),
                    mk_op(
                        Some(13),
                        OpKind::Const(ConstTree::Scalar {
                            bits: 1,
                            width: IntWidth::W32,
                        }),
                    ),
                    mk_op(
                        None,
                        OpKind::CellStore {
                            cell: CellId(0),
                            v: init_val,
                        },
                    ),
                    mk_op(
                        Some(14),
                        OpKind::RawView {
                            root: Root::Cell(CellId(0)),
                            path: Vec::new(),
                            mutable: true,
                        },
                    ),
                ]);
                if matches!(case, Case::FieldViewSwapWithAddressEscapedCellFails) {
                    entry_ops.push(direct_call(
                        None,
                        9,
                        10,
                        sym_opaque_mut,
                        vec![ValueId(14)],
                        CallSemantic::Ordinary,
                    ));
                }
                entry_term = RTerm::Goto(BlockTarget::new(RBlockId(1), vec![ValueId(10)]));
                entry_extra_blocks.push(RBlock {
                    params: vec![ValueId(11)],
                    plain_ops: vec![
                        mk_op(
                            Some(12),
                            OpKind::Cast {
                                kind: CastKind::PtrToPtr,
                                v: ValueId(11),
                                from: ref_mut_ptr_u8_ty,
                                to: ptr_ptr_u8_ty,
                            },
                        ),
                        mk_op(
                            None,
                            OpKind::Intrinsic {
                                name: sym_typed_swap_intr,
                                types: vec![ptr_u8_ty],
                                args: vec![ValueId(12), ValueId(14)],
                                fallback: None,
                                track_caller: CallerLocation::None,
                            },
                        ),
                        mk_op(Some(15), OpKind::CellLoad(CellId(0))),
                        mk_op(
                            None,
                            OpKind::Call {
                                callee: RCallee::Foreign {
                                    definition: DefinitionId {
                                        crate_id: 3,
                                        local_hash: 2,
                                    },
                                    symbol: sym_dealloc,
                                },
                                args: vec![ValueId(15)],
                                track_caller: CallerLocation::None,
                                semantic: CallSemantic::Ordinary,
                            },
                        ),
                    ],
                    term: RTerm::Return(None),
                });
            }
        }

        let mut entry_fn = empty_func(1, entry_ops, entry_vals);
        entry_fn.cells = entry_cells;
        *entry_fn.params_mut() = vec![ValueId(0)];
        entry_fn.blocks[RBlockId(0)].term = entry_term;
        for blk in entry_extra_blocks {
            entry_fn.blocks.push(blk);
        }

        let mut table = BTreeMap::new();
        let mut funcs = BTreeMap::new();
        let mut entry_item = make_item(
            "entry",
            "app::entry",
            ItemKind::Fn,
            true,
            AllocatorProvider::Default,
            Some(interns.clone()),
            BodySemantic::Ordinary,
        );
        entry_item.refs.extend(entry_refs);
        table.insert(JsName::new("entry".to_owned()), entry_item);
        funcs.insert(JsName::new("entry".to_owned()), Ok(entry_fn));

        let mut insert_fn = |name: &str, crate_name: &str, dp: &str, sem: BodySemantic, f: Func| {
            let mut item = make_item(
                name,
                dp,
                ItemKind::Fn,
                false,
                AllocatorProvider::Default,
                Some(interns.clone()),
                sem,
            );
            item.crate_name = crate_name.to_owned();
            let js = JsName::new(name.to_owned());
            table.insert(js.clone(), item);
            funcs.insert(js, Ok(f));
        };
        insert_fn(
            "app$do_alloc$h2",
            "app",
            "app::do_alloc",
            BodySemantic::Ordinary,
            do_alloc_fn,
        );
        insert_fn(
            "core$ptr$non_null$from_ptr",
            "core",
            "core::ptr::non_null::NonNull::<u8>::from",
            BodySemantic::Ordinary,
            nn_from_fn,
        );
        insert_fn(
            "alloc$alloc$deallocate_managed",
            "alloc",
            "<alloc::alloc::Global as alloc::alloc::ManagedDealloc>::deallocate_managed",
            BodySemantic::Ordinary,
            dealloc_managed_fn,
        );
        insert_fn(
            "alloc$alloc$mires_typed_dealloc_raw",
            "alloc",
            "alloc::alloc::mires_typed_dealloc_raw",
            BodySemantic::Standard(StandardOperation::TypedDeallocRaw),
            empty_func(5, Vec::new(), vec![vd(ptr_u8_ty)]),
        );
        insert_fn(
            "user$evil_dealloc",
            "app",
            "app::evil_dealloc",
            BodySemantic::Ordinary,
            evil_dealloc_fn,
        );
        insert_fn(
            "alloc$boxed$impl_10_drop$node",
            "alloc",
            "<alloc::boxed::Box<Node> as core::ops::drop::Drop>::drop",
            BodySemantic::Ordinary,
            box_drop_fn,
        );
        insert_fn(
            "core$intrinsics$typed_swap_nonoverlapping$rt",
            "core",
            "core::intrinsics::typed_swap_nonoverlapping::<RawTableInner>",
            BodySemantic::Ordinary,
            core_typed_swap_fn,
        );
        insert_fn(
            "user$evil_byte_cast",
            "app",
            "app::evil_byte_cast",
            BodySemantic::Ordinary,
            user_cast_fn,
        );
        insert_fn(
            "user$opaque_mut_cell",
            "app",
            "app::opaque_mut_cell",
            BodySemantic::Ordinary,
            opaque_mut_fn,
        );
        for (aname, adp) in [
            ("_RNvCs1_7___rustc12___rust_alloc", "__rustc::__rust_alloc"),
            (
                "_RNvCs1_7___rustc14___rust_dealloc",
                "__rustc::__rust_dealloc",
            ),
        ] {
            table.insert(
                JsName::new(aname.to_owned()),
                make_item(
                    aname,
                    adp,
                    ItemKind::Alloc,
                    false,
                    AllocatorProvider::Default,
                    None,
                    BodySemantic::Ordinary,
                ),
            );
        }

        let speed_opts = crate::opts::Opts::default()
            .with_optimized()
            .with_profile(Some(Profile::ReleaseSpeed));
        analyze_reachable(
            &table,
            &funcs,
            &BTreeMap::new(),
            &speed_opts,
            ByteViewPlan::RawByteDerefs,
        )
    };

    for ok_case in [
        Case::BoxDropPreInlineManagedDealloc,
        Case::TypedSwapDeadIntrinsicFallback,
        Case::TypedSwapDirectCoreCall,
        Case::FieldViewCopyAndMemReplaceSwapOk,
    ] {
        let plan = run(ok_case);
        assert!(
            plan.typed_heap_enabled() && !plan.non_rc_raw_alloc_reachable(),
            "Tier-A isolation must stay ON for {ok_case:?}, got {plan:?}"
        );
    }

    for bad_case in [
        Case::BoxDropEvilMutatingCallee,
        Case::UserMutatingByteCast,
        Case::FieldViewSwapWithPoisonedCellFails,
        Case::FieldViewSwapWithAddressEscapedCellFails,
    ] {
        let plan = run(bad_case);
        assert!(
            !plan.typed_heap_enabled() && plan.non_rc_raw_alloc_reachable(),
            "Tier-A isolation MUST fail closed for {bad_case:?}, got {plan:?}"
        );
    }
}

#[test]
fn direct_field_ref_typed_swap_keeps_container_unboxed_and_escaping_raw_still_boxes() {
    #[derive(Clone, Copy, Debug)]
    enum SwapCase {
        InlinedRawViewSwapOnly,
        InlinedCastSwapOnly,
        MemSwapHelperCall,
        SwapAndExposeAddrEscape,
    }

    let run = |case: SwapCase| -> (HeapPlan, DefinitionId) {
        let mut interns = Interns::new();
        let u8_ty = TypeId(1);
        let usize_ty = TypeId(2);
        let ref_u8_ty = TypeId(3);
        let ref_mut_u8_ty = TypeId(4);
        let ptr_u8_ty = TypeId(5);
        let mut_ptr_u8_ty = TypeId(6);
        let node_ty = TypeId(7);
        let ref_mut_node_ty = TypeId(8);
        let unit_ty = TypeId(9);
        let node_def = DefinitionId {
            crate_id: 92,
            local_hash: 2001,
        };
        let k_tag = interns.intern_str("tag");
        let k_val = interns.intern_str("val");
        let sym_obs = interns.intern_str("app$observe_u8_addr");
        let sym_mem_swap = interns.intern_str("core$mem$swap_u8");
        let sym_typed_swap = interns.intern_str("typed_swap_nonoverlapping");

        interns.types.insert(make_desc(
            1,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W8,
            },
            1,
            false,
        ));
        interns.types.insert(make_desc(
            2,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            4,
            false,
        ));
        interns.types.insert(make_ptr_desc(3, u8_ty, false, false));
        interns.types.insert(make_ptr_desc(4, u8_ty, false, true));
        interns.types.insert(make_ptr_desc(5, u8_ty, true, false));
        interns.types.insert(make_ptr_desc(6, u8_ty, true, true));
        interns.types.insert(make_desc(
            7,
            TypeKind::Adt {
                def: node_def,
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: k_tag,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(k_tag),
                            ty: u8_ty,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(k_val),
                            ty: usize_ty,
                            offset: 4,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            8,
            true,
        ));
        interns.types.insert(make_ptr_desc(8, node_ty, false, true));
        interns
            .types
            .insert(make_desc(9, TypeKind::Tuple(Vec::new()), 0, false));

        let vd = |ty: TypeId| ValueDef {
            ty,
            origin: OriginId(0),
            carrier: Carrier::Baseline,
        };
        let mk_op = |result: Option<u32>, kind: OpKind| Op {
            result: result.map(ValueId),
            origin: OriginId(0),
            kind,
        };

        // Unrelated function observing `&u8 as *const u8 as usize`, so any unsafe `&mut node.tag`
        // ref-to-raw escape marks `Node` boxed.
        let mut obs_fn = empty_func(
            20,
            vec![
                mk_op(
                    Some(1),
                    OpKind::Cast {
                        kind: CastKind::PointerCoercion,
                        v: ValueId(0),
                        from: ref_u8_ty,
                        to: ptr_u8_ty,
                    },
                ),
                mk_op(
                    Some(2),
                    OpKind::Cast {
                        kind: CastKind::PointerExposeProvenance,
                        v: ValueId(1),
                        from: ptr_u8_ty,
                        to: usize_ty,
                    },
                ),
            ],
            vec![vd(ref_u8_ty), vd(ptr_u8_ty), vd(usize_ty)],
        );
        *obs_fn.params_mut() = vec![ValueId(0)];
        obs_fn.blocks[RBlockId(0)].term = RTerm::Return(Some(ValueId(2)));

        // `core::mem::swap(&mut u8, &mut u8)`: takes `RawView([Deref])` of both params and runs
        // `typed_swap_nonoverlapping`.
        let mut mem_swap_fn = empty_func(
            21,
            vec![
                mk_op(
                    Some(2),
                    OpKind::RawView {
                        root: Root::Value(ValueId(0)),
                        path: vec![Proj::Deref],
                        mutable: true,
                    },
                ),
                mk_op(
                    Some(3),
                    OpKind::RawView {
                        root: Root::Value(ValueId(1)),
                        path: vec![Proj::Deref],
                        mutable: true,
                    },
                ),
                mk_op(
                    None,
                    OpKind::Intrinsic {
                        name: sym_typed_swap,
                        types: vec![u8_ty],
                        args: vec![ValueId(2), ValueId(3)],
                        fallback: None,
                        track_caller: CallerLocation::None,
                    },
                ),
            ],
            vec![
                vd(ref_mut_u8_ty),
                vd(ref_mut_u8_ty),
                vd(mut_ptr_u8_ty),
                vd(mut_ptr_u8_ty),
            ],
        );
        *mem_swap_fn.params_mut() = vec![ValueId(0), ValueId(1)];

        // Entry params: v0: &mut Node, v1: &mut u8, v2: &u8
        let mut entry_vals = vec![
            vd(ref_mut_node_ty), // 0
            vd(ref_mut_u8_ty),   // 1
            vd(ref_u8_ty),       // 2
            vd(usize_ty),        // 3: obs(v2)
            vd(ref_mut_u8_ty),   // 4: &mut node.tag
            vd(mut_ptr_u8_ty),   // 5: p_tag
            vd(mut_ptr_u8_ty),   // 6: p_other
            vd(usize_ty),        // 7: exposed addr (adversarial)
        ];
        let mut entry_ops = vec![
            mk_op(
                Some(3),
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 92,
                                local_hash: 20,
                            },
                            instantiation: 1,
                        },
                        link_name: sym_obs,
                    },
                    args: vec![ValueId(2)],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
            ),
            mk_op(
                Some(4),
                OpKind::BorrowView {
                    root: Root::Value(ValueId(0)),
                    path: vec![
                        Proj::Deref,
                        Proj::Field {
                            field: 0,
                            ty: u8_ty,
                        },
                    ],
                    mutable: true,
                },
            ),
        ];

        match case {
            SwapCase::InlinedRawViewSwapOnly => {
                entry_ops.extend([
                    mk_op(
                        Some(5),
                        OpKind::RawView {
                            root: Root::Value(ValueId(4)),
                            path: vec![Proj::Deref],
                            mutable: true,
                        },
                    ),
                    mk_op(
                        Some(6),
                        OpKind::RawView {
                            root: Root::Value(ValueId(1)),
                            path: vec![Proj::Deref],
                            mutable: true,
                        },
                    ),
                    mk_op(
                        None,
                        OpKind::Intrinsic {
                            name: sym_typed_swap,
                            types: vec![u8_ty],
                            args: vec![ValueId(5), ValueId(6)],
                            fallback: None,
                            track_caller: CallerLocation::None,
                        },
                    ),
                ]);
            }
            SwapCase::InlinedCastSwapOnly => {
                entry_ops.extend([
                    mk_op(
                        Some(5),
                        OpKind::Cast {
                            kind: CastKind::PtrToPtr,
                            v: ValueId(4),
                            from: ref_mut_u8_ty,
                            to: mut_ptr_u8_ty,
                        },
                    ),
                    mk_op(
                        Some(6),
                        OpKind::Cast {
                            kind: CastKind::PtrToPtr,
                            v: ValueId(1),
                            from: ref_mut_u8_ty,
                            to: mut_ptr_u8_ty,
                        },
                    ),
                    mk_op(
                        None,
                        OpKind::Intrinsic {
                            name: sym_typed_swap,
                            types: vec![u8_ty],
                            args: vec![ValueId(5), ValueId(6)],
                            fallback: None,
                            track_caller: CallerLocation::None,
                        },
                    ),
                ]);
            }
            SwapCase::MemSwapHelperCall => {
                entry_ops.push(mk_op(
                    None,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: ItemId {
                                definition: DefinitionId {
                                    crate_id: 92,
                                    local_hash: 21,
                                },
                                instantiation: 1,
                            },
                            link_name: sym_mem_swap,
                        },
                        args: vec![ValueId(4), ValueId(1)],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                ));
            }
            SwapCase::SwapAndExposeAddrEscape => {
                entry_ops.extend([
                    mk_op(
                        Some(5),
                        OpKind::RawView {
                            root: Root::Value(ValueId(4)),
                            path: vec![Proj::Deref],
                            mutable: true,
                        },
                    ),
                    mk_op(
                        Some(6),
                        OpKind::RawView {
                            root: Root::Value(ValueId(1)),
                            path: vec![Proj::Deref],
                            mutable: true,
                        },
                    ),
                    mk_op(
                        None,
                        OpKind::Intrinsic {
                            name: sym_typed_swap,
                            types: vec![u8_ty],
                            args: vec![ValueId(5), ValueId(6)],
                            fallback: None,
                            track_caller: CallerLocation::None,
                        },
                    ),
                    mk_op(
                        Some(7),
                        OpKind::Cast {
                            kind: CastKind::PointerExposeProvenance,
                            v: ValueId(5),
                            from: mut_ptr_u8_ty,
                            to: usize_ty,
                        },
                    ),
                ]);
            }
        }
        entry_vals.push(vd(unit_ty));
        let mut entry_fn = empty_func(1, entry_ops, entry_vals);
        *entry_fn.params_mut() = vec![ValueId(0), ValueId(1), ValueId(2)];

        let mut table = BTreeMap::new();
        let mut funcs = BTreeMap::new();
        for (name, dp, root, f) in [
            ("entry", "app::entry", true, entry_fn),
            ("app$observe_u8_addr", "app::observe_u8_addr", false, obs_fn),
            ("core$mem$swap_u8", "core::mem::swap", false, mem_swap_fn),
        ] {
            let js = JsName::new(name.to_owned());
            table.insert(
                js.clone(),
                make_item(
                    name,
                    dp,
                    ItemKind::Fn,
                    root,
                    AllocatorProvider::Default,
                    Some(interns.clone()),
                    BodySemantic::Ordinary,
                ),
            );
            funcs.insert(js, Ok(f));
        }

        let opts = crate::opts::Opts::default()
            .with_optimized()
            .with_profile(Some(Profile::ReleaseSpeed));
        let plan = analyze_reachable(
            &table,
            &funcs,
            &BTreeMap::new(),
            &opts,
            ByteViewPlan::proxy_free_elide_scalar(),
        );
        (plan, node_def)
    };

    for ok_case in [
        SwapCase::InlinedRawViewSwapOnly,
        SwapCase::InlinedCastSwapOnly,
        SwapCase::MemSwapHelperCall,
    ] {
        let (plan, node_def) = run(ok_case);
        assert!(
            !plan.boxed_defs.contains(&node_def),
            "in-place typed_swap_nonoverlapping on direct field ({ok_case:?}) must keep Node unboxed: {plan:?}"
        );
    }

    let (bad_plan, node_def) = run(SwapCase::SwapAndExposeAddrEscape);
    assert!(
        bad_plan.boxed_defs.contains(&node_def),
        "raw field pointer escaping to addr exposure alongside swap MUST box Node: {bad_plan:?}"
    );
}

#[test]
fn post_abi_windowed_chunk_slice_handles_aggregate_unpacked_and_rejects_flat_slice() {
    use std::borrow::Cow;

    use crate::plan::abi_flat::{
        AbiPlan, ByteStrParam, FlatParam, FlatReturnMode, FlatSig, LaneComponent, ParamAccess,
        ProductNode, RecursiveShape, TaggedShape,
    };

    let mut interns = Interns::new();
    let u8_ty = TypeId(1);
    let usize_ty = TypeId(2);
    let arr16_ty = TypeId(4);
    let slice_arr16_ty = TypeId(5);
    let ref_slice_arr16_ty = TypeId(6);
    let raw_slice_arr16_ty = TypeId(7);
    let raw_arr16_ty = TypeId(8);
    let wrap_slice_ty = TypeId(9);
    let ctx_ty = TypeId(10);

    let sym_orig_agg = interns.intern_str("exported$agg_orig");
    let sym_flat_slice = interns.intern_str("callee$flat_slice");
    let sym_wrap = interns.intern_str("TransparentSliceWrap");
    let sym_ctx = interns.intern_str("ChunkCtx");
    let sym_tag = interns.intern_str("tag");
    let sym_blocks = interns.intern_str("blocks");

    let mut wrap_desc = make_desc(
        9,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 95,
                local_hash: 1,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: sym_wrap,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Transparent,
                    ty: ref_slice_arr16_ty,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
        },
        8,
        false,
    );
    wrap_desc.js.peeled = ref_slice_arr16_ty;
    wrap_desc.js.transparent = Some(mires_object::jir::types::TransparentField {
        field: FieldIdx(0),
        ty: ref_slice_arr16_ty,
    });

    let ctx_fields = vec![
        FieldDescriptor {
            key: FieldKey::Name(sym_tag),
            ty: usize_ty,
            offset: 0,
        },
        FieldDescriptor {
            key: FieldKey::Name(sym_blocks),
            ty: ref_slice_arr16_ty,
            offset: 4,
        },
    ];
    let ctx_desc = make_desc(
        10,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 95,
                local_hash: 2,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: sym_ctx,
                fields: IndexVec::from(ctx_fields),
                meta: StructMeta::default(),
            },
        },
        12,
        true,
    );

    for desc in [
        make_desc(
            1,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W8,
            },
            1,
            false,
        ),
        make_desc(
            2,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            4,
            false,
        ),
        make_desc(3, TypeKind::Tuple(Vec::new()), 0, false),
        make_desc(
            4,
            TypeKind::Array {
                element: u8_ty,
                length: 16,
            },
            16,
            true,
        ),
        make_desc(5, TypeKind::Slice(arr16_ty), 0, true),
        make_desc(
            6,
            TypeKind::Reference {
                pointee: slice_arr16_ty,
                mutable: false,
            },
            8,
            false,
        ),
        make_desc(
            7,
            TypeKind::RawPointer {
                pointee: slice_arr16_ty,
                mutable: false,
            },
            8,
            false,
        ),
        make_desc(
            8,
            TypeKind::RawPointer {
                pointee: arr16_ty,
                mutable: false,
            },
            4,
            false,
        ),
        wrap_desc,
        ctx_desc,
    ] {
        interns.intern_type(desc);
    }

    // 1. Exhaustive unit check of `FlatSig::is_post_abi_param_unsplit_slice`.
    let mixed_sig = FlatSig::from_parts(
        vec![
            Some(FlatParam::aggregate(
                ctx_ty,
                vec![usize_ty, ref_slice_arr16_ty],
                vec![0, 1],
                ParamAccess::ByValue,
            )), // post 0, 1 -> true
            None, // post 2 -> true
            Some(FlatParam::slice(
                ref_slice_arr16_ty,
                vec![ref_slice_arr16_ty, usize_ty, usize_ty],
            )), // post 3 -> false
            Some(FlatParam::recursive_param(
                ref_slice_arr16_ty,
                RecursiveShape {
                    ty: ref_slice_arr16_ty,
                    root: ProductNode::Leaf {
                        ty: ref_slice_arr16_ty,
                        components: vec![
                            LaneComponent::Buffer,
                            LaneComponent::Offset,
                            LaneComponent::Length,
                        ],
                    },
                    fields: Vec::new(),
                },
            )), // post 4 -> false
            Some(FlatParam::byte_str_param(
                ref_slice_arr16_ty,
                usize_ty,
                ByteStrParam::Full,
            )), // post 5 -> false
            Some(FlatParam::i64_pair(usize_ty)), // post 6 -> false
            Some(FlatParam::tagged_param(
                usize_ty,
                TaggedShape {
                    ty: usize_ty,
                    lanes: Vec::new(),
                    payload_lanes: 0,
                    fields: Vec::new(),
                },
            )), // post 7 -> false
            Some(FlatParam::mut_enum(
                ctx_ty,
                vec![usize_ty, ref_slice_arr16_ty],
                vec![0, 1],
                false,
            )), // post 8, 9 -> false
            Some(FlatParam::scalar_ref(usize_ty, false, false)), // post 10 -> false
        ],
        FlatReturnMode::Canonical,
    );
    assert!(mixed_sig.is_post_abi_param_unsplit_slice(0));
    assert!(mixed_sig.is_post_abi_param_unsplit_slice(1));
    assert!(mixed_sig.is_post_abi_param_unsplit_slice(2));
    for rejected in 3..=12 {
        assert!(
            !mixed_sig.is_post_abi_param_unsplit_slice(rejected),
            "post_idx {rejected} MUST fail closed"
        );
    }

    let vd = |ty: TypeId| ValueDef {
        ty,
        carrier: Carrier::Baseline,
        origin: OriginId(0),
    };
    let mk_op = |result: Option<u32>, kind: OpKind| Op {
        result: result.map(ValueId),
        origin: OriginId(0),
        kind,
    };
    let mk_item_id = |hash: u64| ItemId {
        definition: DefinitionId {
            crate_id: 95,
            local_hash: hash,
        },
        instantiation: 1,
    };

    // 2. Post-ABI `callee$agg_flat(tag: usize, blocks: &[[u8; 16]], extra: &[[u8; 16]])`:
    //    `blocks` (post 1, unpacked from FlatParamKind::Aggregate) steps through transparent
    //    1-field wrapper (`Aggregate` + `Field`); `extra` (post 2, untouched `None`) is cast
    //    to `*const [u8; 16]` and dereferenced.
    let agg_item = mk_item_id(10);
    let mut agg_fn = empty_func(
        10,
        vec![
            mk_op(
                Some(3),
                OpKind::Aggregate {
                    ty: wrap_slice_ty,
                    variant: 0,
                    active_field: None,
                    fields: vec![ValueId(1)],
                },
            ),
            mk_op(
                Some(4),
                OpKind::Field {
                    base: ValueId(3),
                    variant: None,
                    field: 0,
                },
            ),
            mk_op(
                Some(5),
                OpKind::Unary {
                    op: mires_object::jir::semantic::UnaryOp::PtrMetadata,
                    v: ValueId(4),
                    ty: ref_slice_arr16_ty,
                },
            ),
            mk_op(
                Some(6),
                OpKind::RawView {
                    root: Root::Value(ValueId(2)),
                    path: vec![Proj::Deref],
                    mutable: false,
                },
            ),
            mk_op(
                Some(7),
                OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: ValueId(6),
                    from: raw_slice_arr16_ty,
                    to: raw_arr16_ty,
                },
            ),
            mk_op(Some(8), OpKind::Deref(ValueId(7))),
        ],
        vec![
            vd(usize_ty),
            vd(ref_slice_arr16_ty),
            vd(ref_slice_arr16_ty),
            vd(wrap_slice_ty),
            vd(ref_slice_arr16_ty),
            vd(usize_ty),
            vd(raw_slice_arr16_ty),
            vd(raw_arr16_ty),
            vd(arr16_ty),
        ],
    );
    agg_fn.item = agg_item;
    *agg_fn.params_mut() = vec![ValueId(0), ValueId(1), ValueId(2)];

    // 3. Post-ABI `callee$flat_slice(tag: usize, blocks: &[[u8; 16]])`:
    //    body is clean, but `FlatParamKind::Slice` on param 1 strips `$w` -> MUST be rejected.
    let flat_slice_item = mk_item_id(20);
    let mut flat_slice_fn = empty_func(
        20,
        vec![mk_op(
            Some(2),
            OpKind::Unary {
                op: mires_object::jir::semantic::UnaryOp::PtrMetadata,
                v: ValueId(1),
                ty: ref_slice_arr16_ty,
            },
        )],
        vec![vd(usize_ty), vd(ref_slice_arr16_ty), vd(usize_ty)],
    );
    flat_slice_fn.item = flat_slice_item;
    *flat_slice_fn.params_mut() = vec![ValueId(0), ValueId(1)];

    // 4. `caller$retargeted(blocks: &[[u8; 16]])`: calls `agg_item` under stale link_name
    //    `exported$agg_orig`, retargeted via `retargets_for` to `callee$agg_flat`.
    let caller_ok_item = mk_item_id(30);
    let mut caller_ok_fn = empty_func(
        30,
        vec![
            mk_op(
                Some(1),
                OpKind::Const(ConstTree::Scalar {
                    bits: 0,
                    width: IntWidth::W32,
                }),
            ),
            mk_op(
                None,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: agg_item,
                        link_name: sym_orig_agg,
                    },
                    args: vec![ValueId(1), ValueId(0), ValueId(0)],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
            ),
        ],
        vec![vd(ref_slice_arr16_ty), vd(usize_ty)],
    );
    caller_ok_fn.item = caller_ok_item;
    *caller_ok_fn.params_mut() = vec![ValueId(0)];

    // 5. `caller$calls_flat_slice(blocks: &[[u8; 16]])`: calls rejected `callee$flat_slice` ->
    //    MUST fail closed.
    let caller_bad_item = mk_item_id(40);
    let mut caller_bad_fn = empty_func(
        40,
        vec![
            mk_op(
                Some(1),
                OpKind::Const(ConstTree::Scalar {
                    bits: 0,
                    width: IntWidth::W32,
                }),
            ),
            mk_op(
                None,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: flat_slice_item,
                        link_name: sym_flat_slice,
                    },
                    args: vec![ValueId(1), ValueId(0)],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
            ),
        ],
        vec![vd(ref_slice_arr16_ty), vd(usize_ty)],
    );
    caller_bad_fn.item = caller_bad_item;
    *caller_bad_fn.params_mut() = vec![ValueId(0)];

    let mut table = BTreeMap::new();
    let mut funcs = BTreeMap::new();
    for (name, f) in [
        ("callee$agg_flat", agg_fn),
        ("callee$flat_slice", flat_slice_fn),
        ("caller$retargeted", caller_ok_fn),
        ("caller$calls_flat_slice", caller_bad_fn),
    ] {
        let js = JsName::new(name.to_owned());
        table.insert(
            js.clone(),
            make_item(
                name,
                name,
                ItemKind::Fn,
                false,
                AllocatorProvider::Default,
                Some(interns.clone()),
                BodySemantic::Ordinary,
            ),
        );
        funcs.insert(js, Ok(f));
    }

    let mut abi = AbiPlan::default();
    abi.insert_test_target(
        agg_item,
        JsName::new("callee$agg_flat".to_owned()),
        FlatSig::from_parts(
            vec![
                Some(FlatParam::aggregate(
                    ctx_ty,
                    vec![usize_ty, ref_slice_arr16_ty],
                    vec![0, 1],
                    ParamAccess::ByValue,
                )),
                None,
            ],
            FlatReturnMode::Canonical,
        ),
    );
    abi.insert_test_target(
        flat_slice_item,
        JsName::new("callee$flat_slice".to_owned()),
        FlatSig::from_parts(
            vec![
                None,
                Some(FlatParam::slice(
                    ref_slice_arr16_ty,
                    vec![ref_slice_arr16_ty, usize_ty, usize_ty],
                )),
            ],
            FlatReturnMode::Canonical,
        ),
    );

    let mut retarget_map: BTreeMap<JsName, crate::lower::CallRetargets> = BTreeMap::new();
    let mut caller_ok_retargets = crate::lower::CallRetargets::new();
    caller_ok_retargets.insert(agg_item, JsName::new("callee$agg_flat".to_owned()));
    retarget_map.insert(
        JsName::new("caller$retargeted".to_owned()),
        caller_ok_retargets,
    );

    let reachable: BTreeSet<JsName> = funcs.keys().cloned().collect();
    let win = super::array_identity::compute_windowed_chunk_slice_params_post_abi(
        &table,
        &funcs,
        &reachable,
        None,
        &abi,
        |caller| {
            retarget_map.get(caller).map_or(
                Cow::Borrowed(crate::lower::EMPTY_CALL_RETARGETS),
                Cow::Borrowed,
            )
        },
    );

    assert_eq!(
        win.get("callee$agg_flat").copied(),
        Some((1u64 << 1) | (1u64 << 2)),
        "unpacked FlatParamKind::Aggregate slice (bit 1) + untouched None slice (bit 2) must both be accepted: {win:?}"
    );
    assert_eq!(
        win.get("caller$retargeted").copied(),
        Some(1u64),
        "retargeted direct call to agg_flat clone must propagate windowed chunk-slice eligibility: {win:?}"
    );
    assert!(
        !win.contains_key("callee$flat_slice"),
        "FlatParamKind::Slice callee MUST fail closed: {win:?}"
    );
    assert!(
        !win.contains_key("caller$calls_flat_slice"),
        "caller of FlatParamKind::Slice callee MUST fail closed: {win:?}"
    );
}

#[test]
fn ty_effectively_needs_drop_recurses_into_plain_structs_enums_and_rejects_own_drop_or_union() {
    let mut interns = Interns::default();
    let label_name = interns.intern_str("label");
    let count_name = interns.intern_str("count");
    let extra_name = interns.intern_str("extra");
    let var_a = interns.intern_str("A");
    let var_b = interns.intern_str("B");
    let type_name = interns.intern_str("T");
    let table = &mut interns.types;

    let i32_ty = TypeId(1);
    let str_ty = TypeId(2);
    let vec_i32_ty = TypeId(3);
    let bin_ty = TypeId(4);
    let vec_bin_ty = TypeId(5);
    let pair_vec_bin_ty = TypeId(6);
    let enum_clean_ty = TypeId(7);
    let option_str_ty = TypeId(8);
    let own_drop_struct_ty = TypeId(9);
    let zst_own_drop_ty = TypeId(10);
    let struct_with_zst_drop_ty = TypeId(11);
    let enum_with_own_drop_ty = TypeId(12);
    let union_ty = TypeId(13);
    let opaque_adt_ty = TypeId(14);
    let cyclic_struct_ty = TypeId(15);

    table.insert(make_desc(
        1,
        TypeKind::Integer {
            signed: true,
            width: IntWidth::W32,
        },
        4,
        false,
    ));

    let mut str_desc = make_desc(
        2,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 100,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: type_name,
                fields: IndexVec::new(),
                meta: StructMeta::default(),
            },
        },
        12,
        true,
    );
    str_desc.layout.drop = DropKind::Structural;
    str_desc.struct_meta_mut().unwrap().candidate = StructCandidate::String;
    table.insert(str_desc);

    let mk_vec = |id: u128, elem: TypeId| {
        let mut v = make_desc(
            id,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 101,
                },
                args: vec![elem],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: type_name,
                    fields: IndexVec::new(),
                    meta: StructMeta::default(),
                },
            },
            12,
            true,
        );
        v.layout.drop = DropKind::Own;
        v.struct_meta_mut().unwrap().candidate = StructCandidate::Vec(HeapAllocator::Global);
        v
    };
    table.insert(mk_vec(3, i32_ty));

    // Non-transparent plain struct `{ label: String, count: i32 }` with `DropKind::Structural`.
    let mut bin_desc = make_desc(
        4,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 102,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: type_name,
                fields: IndexVec::from(vec![
                    FieldDescriptor {
                        key: FieldKey::Name(label_name),
                        ty: str_ty,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: FieldKey::Name(count_name),
                        ty: i32_ty,
                        offset: 12,
                    },
                ]),
                meta: StructMeta::default(),
            },
        },
        16,
        true,
    );
    bin_desc.layout.drop = DropKind::Structural;
    table.insert(bin_desc);

    table.insert(mk_vec(5, bin_ty));

    // Tuple `(Vec<Bin>, Vec<Bin>)` exercises shared-DAG reuse without false cycle detection.
    let mut pair_desc = make_desc(6, TypeKind::Tuple(vec![vec_bin_ty, vec_bin_ty]), 24, true);
    pair_desc.layout.drop = DropKind::Structural;
    table.insert(pair_desc);

    // Non-transparent enum `E { A(String), B(Vec<i32>) }` with `DropKind::Structural`.
    let mut enum_clean = make_desc(
        7,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 103,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Enum {
                variants: IndexVec::from(vec![
                    VariantDescriptor {
                        name: var_a,
                        logical_discr: 0,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Index(0),
                            ty: str_ty,
                            offset: 0,
                        }]),
                    },
                    VariantDescriptor {
                        name: var_b,
                        logical_discr: 1,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Index(0),
                            ty: vec_i32_ty,
                            offset: 0,
                        }]),
                    },
                ]),
                tag_layout: EnumTagLayout::None,
                result_ok_variant: None,
                tag_key: None,
                meta: EnumMeta::default(),
            },
        },
        16,
        true,
    );
    enum_clean.layout.drop = DropKind::Structural;
    table.insert(enum_clean);

    // `Option<String>` (one fieldless variant + one payload variant).
    let mut opt_str = make_desc(
        8,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 104,
            },
            args: vec![str_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Enum {
                variants: IndexVec::from(vec![
                    VariantDescriptor {
                        name: var_a,
                        logical_discr: 0,
                        fields: IndexVec::new(),
                    },
                    VariantDescriptor {
                        name: var_b,
                        logical_discr: 1,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Index(0),
                            ty: str_ty,
                            offset: 0,
                        }]),
                    },
                ]),
                tag_layout: EnumTagLayout::None,
                result_ok_variant: None,
                tag_key: None,
                meta: EnumMeta::default(),
            },
        },
        16,
        true,
    );
    opt_str.layout.drop = DropKind::Structural;
    table.insert(opt_str);

    // Plain struct with `DropKind::Own`.
    let mut own_drop = make_desc(
        9,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 105,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: type_name,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Name(label_name),
                    ty: str_ty,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
        },
        12,
        true,
    );
    own_drop.layout.drop = DropKind::Own;
    table.insert(own_drop);

    // ZST with `DropKind::Own`.
    let mut zst_own = make_desc(
        10,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 106,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: type_name,
                fields: IndexVec::new(),
                meta: StructMeta::default(),
            },
        },
        0,
        false,
    );
    zst_own.layout.drop = DropKind::Own;
    table.insert(zst_own);

    // Non-transparent struct with a ZST `DropKind::Own` field alongside plain fields.
    let mut struct_zst = make_desc(
        11,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 107,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: type_name,
                fields: IndexVec::from(vec![
                    FieldDescriptor {
                        key: FieldKey::Name(label_name),
                        ty: str_ty,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: FieldKey::Name(count_name),
                        ty: i32_ty,
                        offset: 12,
                    },
                    FieldDescriptor {
                        key: FieldKey::Name(extra_name),
                        ty: zst_own_drop_ty,
                        offset: 16,
                    },
                ]),
                meta: StructMeta::default(),
            },
        },
        16,
        true,
    );
    struct_zst.layout.drop = DropKind::Structural;
    table.insert(struct_zst);

    // Enum with one clean variant and one `DropKind::Own` variant.
    let mut enum_own = make_desc(
        12,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 108,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Enum {
                variants: IndexVec::from(vec![
                    VariantDescriptor {
                        name: var_a,
                        logical_discr: 0,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Index(0),
                            ty: str_ty,
                            offset: 0,
                        }]),
                    },
                    VariantDescriptor {
                        name: var_b,
                        logical_discr: 1,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Index(0),
                            ty: own_drop_struct_ty,
                            offset: 0,
                        }]),
                    },
                ]),
                tag_layout: EnumTagLayout::None,
                result_ok_variant: None,
                tag_key: None,
                meta: EnumMeta::default(),
            },
        },
        16,
        true,
    );
    enum_own.layout.drop = DropKind::Structural;
    table.insert(enum_own);

    // Union with `DropKind::Structural` -> must remain conservative (`true`).
    let mut union_desc = make_desc(
        13,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 109,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Union {
                name: type_name,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Name(count_name),
                    ty: i32_ty,
                    offset: 0,
                }]),
                opaque: false,
            },
        },
        4,
        true,
    );
    union_desc.layout.drop = DropKind::Structural;
    table.insert(union_desc);

    // Opaque ADT -> must remain conservative (`true`).
    let mut opaque_desc = make_desc(
        14,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 110,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Opaque,
        },
        8,
        true,
    );
    opaque_desc.layout.drop = DropKind::Structural;
    table.insert(opaque_desc);

    // Cyclic struct descriptor -> cycle guard must return `true`.
    let mut cyclic_desc = make_desc(
        15,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 111,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: type_name,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Name(extra_name),
                    ty: cyclic_struct_ty,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
        },
        8,
        true,
    );
    cyclic_desc.layout.drop = DropKind::Structural;
    table.insert(cyclic_desc);

    // Positive no-drop cases under native String + native Vec.
    assert!(!ty_effectively_needs_drop(table, bin_ty, true, true));
    assert!(ty_effectively_needs_drop(table, bin_ty, false, true));
    assert!(!ty_effectively_needs_drop(table, vec_bin_ty, true, true));
    assert!(ty_effectively_needs_drop(table, vec_bin_ty, true, false));
    assert!(!ty_effectively_needs_drop(
        table,
        pair_vec_bin_ty,
        true,
        true
    ));
    assert!(!ty_effectively_needs_drop(table, enum_clean_ty, true, true));
    assert!(ty_effectively_needs_drop(table, enum_clean_ty, true, false));
    assert!(ty_effectively_needs_drop(table, enum_clean_ty, false, true));
    assert!(!ty_effectively_needs_drop(table, option_str_ty, true, true));
    assert!(ty_effectively_needs_drop(table, option_str_ty, false, true));

    // Negative / fail-closed cases.
    assert!(ty_effectively_needs_drop(
        table,
        own_drop_struct_ty,
        true,
        true
    ));
    assert!(ty_effectively_needs_drop(
        table,
        struct_with_zst_drop_ty,
        true,
        true
    ));
    assert!(ty_effectively_needs_drop(
        table,
        enum_with_own_drop_ty,
        true,
        true
    ));
    assert!(ty_effectively_needs_drop(table, union_ty, true, true));
    assert!(ty_effectively_needs_drop(table, opaque_adt_ty, true, true));
    assert!(ty_effectively_needs_drop(
        table,
        cyclic_struct_ty,
        true,
        true
    ));
}

#[test]
fn is_rc_or_sync_item_recognizes_alloc_rcs_layout() {
    let check = |name: &str, dp: &str| {
        is_rc_or_sync_item(&make_item(
            name,
            dp,
            ItemKind::Fn,
            false,
            AllocatorProvider::Default,
            None,
            BodySemantic::Ordinary,
        ))
    };
    assert!(check(
        "alloc$rcs$arc$mires_arc_alloc_slice$h1",
        "alloc::rcs::arc::mires_arc_alloc_slice::<u8>"
    ));
    assert!(check(
        "alloc$rcs$rc$allocate_for_layout$h2",
        "alloc::rcs::rc::Rc::<[u8]>::allocate_for_layout"
    ));
    assert!(check(
        "alloc$rcs$arc$from_str$h3",
        "<alloc::rcs::arc::Arc<str> as core::convert::From<&str>>::from"
    ));
    assert!(check(
        "std_rc_alias$h5",
        "<std::sync::Arc<[u8]> as core::convert::From<&[u8]>>::from"
    ));
    assert!(!check("my_crate$alloc_raw$h4", "my_crate::alloc_raw"));

    let check_global = |name: &str, dp: &str| {
        is_global_alloc_impl_item(&make_item(
            name,
            dp,
            ItemKind::Fn,
            false,
            AllocatorProvider::Default,
            None,
            BodySemantic::Ordinary,
        ))
    };
    assert!(check_global(
        "alloc$alloc$impl_3_allocate$h1",
        "<alloc::alloc::Global as core::alloc::Allocator>::allocate"
    ));
    assert!(check_global(
        "global_alias$h2",
        "<std::alloc::Global as core::alloc::Allocator>::deallocate"
    ));
    assert!(!check_global(
        "my_crate$alloc_raw$h4",
        "my_crate::alloc_raw"
    ));
}

#[test]
fn world2_mode_activates_when_raw_alloc_reachable_and_respects_pod_only() {
    let base = World2Demand {
        default_allocator: true,
        ..World2Demand::default()
    };
    assert_eq!(
        World2Mode::Off,
        World2Mode::compute(World2Demand::default())
    );
    assert_eq!(
        World2Mode::Off,
        World2Mode::compute(World2Demand {
            default_allocator: false,
            raw_alloc_non_rc: true,
            has_int_to_ptr: true,
            func_flags: World2FuncFlags {
                has_ptr_mask_or_bitop: true,
                has_over_aligned: true,
                has_mixed_scalar_retype: true,
            },
        })
    );
    // Pure World-1 safe crates (and raw-alloc-only crates without World-2 hazards) stay Off.
    assert_eq!(World2Mode::Off, World2Mode::compute(base));
    assert_eq!(
        World2Mode::Off,
        World2Mode::compute(World2Demand {
            raw_alloc_non_rc: true,
            ..base
        })
    );
    assert_eq!(
        World2Mode::Off,
        World2Mode::compute(World2Demand {
            has_int_to_ptr: true,
            ..base
        })
    );
    assert_eq!(
        World2Mode::Off,
        World2Mode::compute(World2Demand {
            func_flags: World2FuncFlags {
                has_over_aligned: true,
                ..World2FuncFlags::default()
            },
            ..base
        })
    );
    assert_eq!(
        World2Mode::Off,
        World2Mode::compute(World2Demand {
            func_flags: World2FuncFlags {
                has_mixed_scalar_retype: true,
                ..World2FuncFlags::default()
            },
            ..base
        })
    );
    // Genuine World-2 workloads auto-route to `Active { all_raw: false }` (never full `all_raw: true`).
    for demand in [
        World2Demand {
            raw_alloc_non_rc: true,
            has_int_to_ptr: true,
            ..base
        },
        World2Demand {
            raw_alloc_non_rc: true,
            func_flags: World2FuncFlags {
                has_over_aligned: true,
                ..World2FuncFlags::default()
            },
            ..base
        },
        World2Demand {
            raw_alloc_non_rc: true,
            func_flags: World2FuncFlags {
                has_mixed_scalar_retype: true,
                ..World2FuncFlags::default()
            },
            ..base
        },
        World2Demand {
            func_flags: World2FuncFlags {
                has_ptr_mask_or_bitop: true,
                ..World2FuncFlags::default()
            },
            ..base
        },
    ] {
        let mode = World2Mode::compute(demand);
        assert_eq!(World2Mode::Active { all_raw: false }, mode, "{demand:?}");
        assert!(!mode.is_all_raw());
    }
    assert_eq!(World2Mode::Off.tag(), 0);
    assert_eq!(World2Mode::Active { all_raw: false }.tag(), 1);
    assert_eq!(World2Mode::Active { all_raw: true }.tag(), 2);
    assert!(!World2Mode::Active { all_raw: false }.is_all_raw());
    assert!(World2Mode::Active { all_raw: true }.is_all_raw());
}

#[test]
fn opaque_array_and_single_elem_transmutes_preserve_native_vec_and_string_and_fail_closed() {
    use mires_object::jir::semantic::CastKind;
    use mires_object::jir::types::TransparentField;

    let mut interns = Interns::new();
    let s_vec = interns.intern_str("vec");
    let s_buf = interns.intern_str("buf");
    let s_len = interns.intern_str("len");
    let s_name = interns.intern_str("name");
    let s_items = interns.intern_str("items");
    let s_val = interns.intern_str("value");
    let s_mu = interns.intern_str("MaybeUninit");
    let s_node = interns.intern_str("Node");
    let s_transmute_unchecked = interns.intern_str("transmute_unchecked");

    let unit_ty = TypeId(1);
    let u8_ty = TypeId(2);
    let u32_ty = TypeId(3);
    let vec_u8_ty = TypeId(4);
    let str_ty = TypeId(5);
    let vec_u32_ty = TypeId(6);
    let node_ty = TypeId(7);
    let mu_node_ty = TypeId(8);
    let arr2_node_ty = TypeId(9);
    let arr2_mu_node_ty = TypeId(10);
    let arr1_mu_node_ty = TypeId(11);
    let mu_str_ty = TypeId(12);
    let arr2_str_ty = TypeId(13);
    let arr2_mu_str_ty = TypeId(14);
    let nested_arr_str_ty = TypeId(15);
    let nested_arr_mu_str_ty = TypeId(16);
    let mu_vec_u32_ty = TypeId(17);
    let arr0_vec_u32_ty = TypeId(18);
    let arr0_mu_vec_u32_ty = TypeId(19);
    let arr12_u8_ty = TypeId(20);
    let arr3_u32_ty = TypeId(21);
    let arr2_vec_u8_ty = TypeId(22);
    let arr1_str_ty = TypeId(23);
    let arr1_vec_u8_ty = TypeId(24);
    let arr3_str_ty = TypeId(25);
    let arr0_str_ty = TypeId(26);

    interns
        .types
        .insert(make_desc(1, TypeKind::Tuple(Vec::new()), 0, false));
    interns.types.insert(make_desc(
        2,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W8,
        },
        1,
        false,
    ));
    interns.types.insert(make_desc(
        3,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        4,
        false,
    ));

    let mk_vec = |id: u128, elem: TypeId| {
        let mut d = make_desc(
            id,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 20,
                },
                args: vec![elem],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_vec,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(s_buf),
                            ty: u32_ty,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_len),
                            ty: u32_ty,
                            offset: 8,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            12,
            true,
        );
        d.struct_meta_mut().unwrap().candidate = StructCandidate::Vec(HeapAllocator::Global);
        d
    };
    interns.types.insert(mk_vec(4, u8_ty));
    interns.types.insert(mk_vec(6, u32_ty));

    let mut d_str = make_desc(
        5,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 21,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_name,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Name(s_vec),
                    ty: vec_u8_ty,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
        },
        12,
        true,
    );
    d_str.struct_meta_mut().unwrap().candidate = StructCandidate::String;
    interns.types.insert(d_str);

    interns.types.insert(make_desc(
        7,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 7,
                local_hash: 70,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_node,
                fields: IndexVec::from(vec![
                    FieldDescriptor {
                        key: FieldKey::Name(s_name),
                        ty: str_ty,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: FieldKey::Name(s_items),
                        ty: vec_u32_ty,
                        offset: 12,
                    },
                ]),
                meta: StructMeta::default(),
            },
        },
        24,
        true,
    ));

    let mk_mu = |id: u128, inner: TypeId, size: u64, hash: u64| {
        let mut d = make_desc(
            id,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: hash,
                },
                args: vec![inner],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Union {
                    name: s_mu,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_val),
                        ty: inner,
                        offset: 0,
                    }]),
                    opaque: false,
                },
            },
            size,
            false,
        );
        d.js.transparent = Some(TransparentField {
            field: FieldIdx(0),
            ty: inner,
        });
        d.js.peeled = inner;
        d.js.crosses_transparent_union = true;
        d
    };
    interns.types.insert(mk_mu(8, node_ty, 24, 80));
    interns.types.insert(mk_mu(12, str_ty, 12, 81));
    interns.types.insert(mk_mu(17, vec_u32_ty, 12, 82));

    let mk_arr = |id: u128, element: TypeId, length: u64, elem_size: u64| {
        make_desc(
            id,
            TypeKind::Array { element, length },
            elem_size * length,
            length > 0,
        )
    };
    interns.types.insert(mk_arr(9, node_ty, 2, 24));
    interns.types.insert(mk_arr(10, mu_node_ty, 2, 24));
    interns.types.insert(mk_arr(11, mu_node_ty, 1, 24));
    interns.types.insert(mk_arr(13, str_ty, 2, 12));
    interns.types.insert(mk_arr(14, mu_str_ty, 2, 12));
    interns.types.insert(mk_arr(15, arr2_str_ty, 3, 24));
    interns.types.insert(mk_arr(16, arr2_mu_str_ty, 3, 24));
    interns.types.insert(mk_arr(18, vec_u32_ty, 0, 12));
    interns.types.insert(mk_arr(19, mu_vec_u32_ty, 0, 12));
    interns.types.insert(mk_arr(20, u8_ty, 12, 1));
    interns.types.insert(mk_arr(21, u32_ty, 3, 4));
    interns.types.insert(mk_arr(22, vec_u8_ty, 2, 12));
    interns.types.insert(mk_arr(23, str_ty, 1, 12));
    interns.types.insert(mk_arr(24, vec_u8_ty, 1, 12));
    interns.types.insert(mk_arr(25, str_ty, 3, 12));
    interns.types.insert(mk_arr(26, str_ty, 0, 12));

    let speed_opts = crate::opts::Opts::default()
        .with_optimized()
        .with_profile(Some(Profile::ReleaseSpeed));

    let run_case = |op: Op, from_ty: TypeId, to_ty: TypeId| {
        let mut func = empty_func(
            1,
            vec![op],
            vec![
                ValueDef {
                    ty: from_ty,
                    origin: OriginId(0),
                    carrier: Carrier::Baseline,
                },
                ValueDef {
                    ty: to_ty,
                    origin: OriginId(0),
                    carrier: Carrier::Baseline,
                },
            ],
        );
        *func.params_mut() = vec![ValueId(0)];
        func.sig.arguments = vec![from_ty];
        func.sig.result = unit_ty;

        let entry_name = JsName::new("entry".to_owned());
        let mut table = BTreeMap::new();
        table.insert(
            entry_name.clone(),
            make_item(
                "entry",
                "app::entry",
                ItemKind::Fn,
                true,
                AllocatorProvider::Default,
                Some(interns.clone()),
                BodySemantic::Ordinary,
            ),
        );
        let mut funcs = BTreeMap::new();
        funcs.insert(entry_name.clone(), Ok(func));

        let whole = analyze_reachable(
            &table,
            &funcs,
            &BTreeMap::new(),
            &speed_opts,
            ByteViewPlan::proxy_free_elide_scalar(),
        );
        let facts = partition_facts::scan_partition_heap_facts(
            &table,
            &funcs,
            &[entry_name],
            &BTreeSet::new(),
            None,
        );
        let solved = partition_facts::solve_heap_and_byte_views_from_partition_facts(
            &[&facts],
            &speed_opts,
            false,
            false,
            &BTreeMap::new(),
            None,
        );
        assert_eq!(
            solved.analysis.plan.native_string_enabled(),
            whole.native_string_enabled(),
            "partition_facts native_string must agree with whole-program analysis"
        );
        assert_eq!(
            solved.analysis.plan.native_vec_enabled(),
            whole.native_vec_enabled(),
            "partition_facts native_vec must agree with whole-program analysis"
        );
        assert_eq!(
            solved
                .analysis
                .plan
                .is_native_vec_ty(&interns.types, vec_u8_ty),
            whole.is_native_vec_ty(&interns.types, vec_u8_ty),
            "partition_facts is_native_vec_ty(Vec<u8>) must agree with whole-program analysis"
        );
        assert_eq!(
            solved
                .analysis
                .plan
                .is_native_vec_ty(&interns.types, vec_u32_ty),
            whole.is_native_vec_ty(&interns.types, vec_u32_ty),
            "partition_facts is_native_vec_ty(Vec<u32>) must agree with whole-program analysis"
        );
        (
            whole.native_string_enabled(),
            whole.is_native_vec_ty(&interns.types, vec_u8_ty),
            whole.is_native_vec_ty(&interns.types, vec_u32_ty),
        )
    };

    let cast_op = |from: TypeId, to: TypeId| Op {
        result: Some(ValueId(1)),
        origin: OriginId(0),
        kind: OpKind::Cast {
            kind: CastKind::Transmute,
            v: ValueId(0),
            from,
            to,
        },
    };

    // Positive opaque transmutes: preserve both native String and all native Vec types.
    for (label, op, from, to) in [
        (
            "[MaybeUninit<Node>; 2] -> [Node; 2]",
            cast_op(arr2_mu_node_ty, arr2_node_ty),
            arr2_mu_node_ty,
            arr2_node_ty,
        ),
        (
            "Node -> [MaybeUninit<Node>; 1]",
            cast_op(node_ty, arr1_mu_node_ty),
            node_ty,
            arr1_mu_node_ty,
        ),
        (
            "[MaybeUninit<Node>; 1] -> Node",
            cast_op(arr1_mu_node_ty, node_ty),
            arr1_mu_node_ty,
            node_ty,
        ),
        (
            "[[MaybeUninit<String>; 2]; 3] -> [[String; 2]; 3]",
            cast_op(nested_arr_mu_str_ty, nested_arr_str_ty),
            nested_arr_mu_str_ty,
            nested_arr_str_ty,
        ),
        (
            "[MaybeUninit<Vec<u32>>; 0] -> [Vec<u32>; 0]",
            cast_op(arr0_mu_vec_u32_ty, arr0_vec_u32_ty),
            arr0_mu_vec_u32_ty,
            arr0_vec_u32_ty,
        ),
        (
            "intrinsic transmute_unchecked [MaybeUninit<String>; 2] -> [String; 2]",
            Op {
                result: Some(ValueId(1)),
                origin: OriginId(0),
                kind: OpKind::Intrinsic {
                    name: s_transmute_unchecked,
                    args: vec![ValueId(0)],
                    types: vec![arr2_mu_str_ty, arr2_str_ty],
                    track_caller: CallerLocation::None,
                    fallback: None,
                },
            },
            arr2_mu_str_ty,
            arr2_str_ty,
        ),
    ] {
        let (nstr, nvec_u8, nvec_u32) = run_case(op, from, to);
        assert!(
            nstr && nvec_u8 && nvec_u32,
            "{label} must preserve native_string and native_vec (got nstr={nstr}, u8={nvec_u8}, u32={nvec_u32})"
        );
    }

    // Adversarial fail-closed transmutes: must disable ONLY the affected container representation(s)
    // while unrelated Vec<T> types stay native!
    for (label, from, to, expect_nstr, expect_u8, expect_u32) in [
        ("String -> Vec<u8>", str_ty, vec_u8_ty, false, false, true),
        (
            "String -> [u8; 12]",
            str_ty,
            arr12_u8_ty,
            false,
            false,
            true,
        ),
        (
            "[u8; 12] -> String",
            arr12_u8_ty,
            str_ty,
            false,
            false,
            true,
        ),
        (
            "Vec<u32> -> [u32; 3]",
            vec_u32_ty,
            arr3_u32_ty,
            true,
            true,
            false,
        ),
        (
            "[MaybeUninit<String>; 2] -> [Vec<u8>; 2]",
            arr2_mu_str_ty,
            arr2_vec_u8_ty,
            false,
            false,
            true,
        ),
        (
            "[String; 1] -> Vec<u8>",
            arr1_str_ty,
            vec_u8_ty,
            false,
            false,
            true,
        ),
        (
            "String -> [Vec<u8>; 1]",
            str_ty,
            arr1_vec_u8_ty,
            false,
            false,
            true,
        ),
        (
            "[MaybeUninit<String>; 2] -> [String; 3]",
            arr2_mu_str_ty,
            arr3_str_ty,
            false,
            false,
            true,
        ),
        (
            "() -> [String; 0]",
            unit_ty,
            arr0_str_ty,
            false,
            false,
            true,
        ),
    ] {
        let (nstr, nvec_u8, nvec_u32) = run_case(cast_op(from, to), from, to);
        assert_eq!(
            (nstr, nvec_u8, nvec_u32),
            (expect_nstr, expect_u8, expect_u32),
            "adversarial transmute `{label}` mismatch"
        );
    }
}

#[test]
fn packed_arr_vec_const_tree_ignores_empty_variants_and_slices_and_fails_closed() {
    use mires_object::jir::semantic::GlobalReference;

    let mut interns = Interns::new();
    let s_len = interns.intern_str("len");
    let s_node = interns.intern_str("Node");
    let s_children = interns.intern_str("children");
    let s_none = interns.intern_str("None");
    let s_some = interns.intern_str("Some");
    let s_payload = interns.intern_str("_0");
    let s_union = interns.intern_str("U");
    let hook_sym = interns.intern_str("alloc$vec$mires_vec_hook$h1");

    let unit_ty = TypeId(1);
    let usize_ty = TypeId(2);
    let node_clean_ty = TypeId(10);
    let vec_clean_ty = TypeId(11);
    let opt_node_clean_ty = TypeId(12);
    let slice_node_clean_ty = TypeId(13);
    let ref_slice_clean_ty = TypeId(14);

    let node_some_ty = TypeId(20);
    let vec_some_ty = TypeId(21);
    let opt_node_some_ty = TypeId(22);

    let node_global_ty = TypeId(30);
    let vec_global_ty = TypeId(31);
    let ref_node_global_ty = TypeId(32);

    let node_union_ty = TypeId(40);
    let vec_union_ty = TypeId(41);
    let union_ty = TypeId(42);

    interns
        .types
        .insert(make_desc(1, TypeKind::Tuple(Vec::new()), 0, false));
    interns.types.insert(make_desc(
        2,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        4,
        false,
    ));

    let mk_node_and_vec = |interns: &mut Interns, node_id: u128, vec_id: u128, hash: u64| {
        interns.types.insert(make_desc(
            node_id,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 7,
                    local_hash: hash,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_node,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_children),
                        ty: TypeId(vec_id),
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            12,
            true,
        ));
        let mut v = make_desc(
            vec_id,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 100,
                },
                args: vec![TypeId(node_id)],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_len,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_len),
                        ty: usize_ty,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            12,
            true,
        );
        v.struct_meta_mut().unwrap().candidate = StructCandidate::Vec(HeapAllocator::Global);
        interns.types.insert(v);
    };

    mk_node_and_vec(&mut interns, 10, 11, 1);
    mk_node_and_vec(&mut interns, 20, 21, 2);
    mk_node_and_vec(&mut interns, 30, 31, 3);
    mk_node_and_vec(&mut interns, 40, 41, 4);

    let mk_opt = |id: u128, inner: TypeId, hash: u64| {
        let mut d = make_desc(
            id,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: hash,
                },
                args: vec![inner],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Enum {
                    variants: IndexVec::from(vec![
                        VariantDescriptor {
                            name: s_none,
                            fields: IndexVec::new(),
                            logical_discr: 0,
                        },
                        VariantDescriptor {
                            name: s_some,
                            fields: IndexVec::from(vec![FieldDescriptor {
                                key: FieldKey::Name(s_payload),
                                ty: inner,
                                offset: 4,
                            }]),
                            logical_discr: 1,
                        },
                    ]),
                    tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                    result_ok_variant: None,
                    tag_key: None,
                    meta: EnumMeta::default(),
                },
            },
            16,
            true,
        );
        d.js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
        d
    };
    interns.types.insert(mk_opt(12, node_clean_ty, 10));
    interns.types.insert(mk_opt(22, node_some_ty, 11));

    interns
        .types
        .insert(make_desc(13, TypeKind::Slice(node_clean_ty), 0, true));
    let mut d_ref_slice = make_desc(
        14,
        TypeKind::Reference {
            pointee: slice_node_clean_ty,
            mutable: false,
        },
        8,
        false,
    );
    d_ref_slice.js.shape = JsShape::Pointer(PointerForm::FatSlice);
    interns.types.insert(d_ref_slice);

    let mut d_ref_global = make_desc(
        32,
        TypeKind::Reference {
            pointee: node_global_ty,
            mutable: false,
        },
        4,
        false,
    );
    d_ref_global.js.shape = JsShape::Pointer(PointerForm::Thin);
    interns.types.insert(d_ref_global);

    interns.types.insert(make_desc(
        42,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 7,
                local_hash: 40,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Union {
                name: s_union,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Name(s_payload),
                    ty: node_union_ty,
                    offset: 0,
                }]),
                opaque: false,
            },
        },
        12,
        true,
    ));

    let call_new = |res: ValueId| Op {
        result: Some(res),
        origin: OriginId(0),
        kind: OpKind::Call {
            callee: RCallee::Direct {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id: 2,
                        local_hash: 50,
                    },
                    instantiation: 1,
                },
                link_name: hook_sym,
            },
            args: Vec::new(),
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Standard(StandardOperation::NativeVecNew),
        },
    };

    let values = vec![
        ValueDef {
            ty: vec_clean_ty,
            origin: OriginId(0),
            carrier: Carrier::Baseline,
        },
        ValueDef {
            ty: opt_node_clean_ty,
            origin: OriginId(0),
            carrier: Carrier::Baseline,
        },
        ValueDef {
            ty: ref_slice_clean_ty,
            origin: OriginId(0),
            carrier: Carrier::Baseline,
        },
        ValueDef {
            ty: vec_some_ty,
            origin: OriginId(0),
            carrier: Carrier::Baseline,
        },
        ValueDef {
            ty: opt_node_some_ty,
            origin: OriginId(0),
            carrier: Carrier::Baseline,
        },
        ValueDef {
            ty: vec_global_ty,
            origin: OriginId(0),
            carrier: Carrier::Baseline,
        },
        ValueDef {
            ty: ref_node_global_ty,
            origin: OriginId(0),
            carrier: Carrier::Baseline,
        },
        ValueDef {
            ty: vec_union_ty,
            origin: OriginId(0),
            carrier: Carrier::Baseline,
        },
        ValueDef {
            ty: union_ty,
            origin: OriginId(0),
            carrier: Carrier::Baseline,
        },
    ];
    let ops = vec![
        // Clean: `Option::None` + empty `&[]` must NOT disqualify `vec_clean_ty`.
        call_new(ValueId(0)),
        Op {
            result: Some(ValueId(1)),
            origin: OriginId(0),
            kind: OpKind::Const(ConstTree::Variant {
                variant: VariantIdx(0),
                fields: Vec::new(),
            }),
        },
        Op {
            result: Some(ValueId(2)),
            origin: OriginId(0),
            kind: OpKind::Const(ConstTree::Slice(Vec::new())),
        },
        // Populated `Some(Node { children: Vec::new() })`: MUST disqualify `vec_some_ty`.
        call_new(ValueId(3)),
        Op {
            result: Some(ValueId(4)),
            origin: OriginId(0),
            kind: OpKind::Const(ConstTree::Variant {
                variant: VariantIdx(1),
                fields: vec![ConstTree::Aggregate(vec![ConstTree::Aggregate(Vec::new())])],
            }),
        },
        // Global reference const: fails closed and disqualifies `vec_global_ty`.
        call_new(ValueId(5)),
        Op {
            result: Some(ValueId(6)),
            origin: OriginId(0),
            kind: OpKind::Const(ConstTree::Global {
                target: GlobalReference::Type(node_global_ty),
                offset: 0,
            }),
        },
        // Non-transparent Union aggregate const: fails closed and disqualifies `vec_union_ty`.
        call_new(ValueId(7)),
        Op {
            result: Some(ValueId(8)),
            origin: OriginId(0),
            kind: OpKind::Const(ConstTree::Aggregate(vec![ConstTree::Unit])),
        },
    ];

    let mut func = empty_func(1, ops, values);
    func.sig.result = unit_ty;
    let entry_name = JsName::new("entry".to_owned());
    let mut table = BTreeMap::new();
    table.insert(
        entry_name.clone(),
        make_item(
            "entry",
            "app::entry",
            ItemKind::Fn,
            true,
            AllocatorProvider::Default,
            Some(interns.clone()),
            BodySemantic::Ordinary,
        ),
    );
    let mut funcs = BTreeMap::new();
    funcs.insert(entry_name.clone(), Ok(func));

    let speed_opts = crate::opts::Opts::default()
        .with_optimized()
        .with_profile(Some(Profile::ReleaseSpeed));
    let whole = analyze_reachable(
        &table,
        &funcs,
        &BTreeMap::new(),
        &speed_opts,
        ByteViewPlan::proxy_free_elide_scalar(),
    );
    let facts = partition_facts::scan_partition_heap_facts(
        &table,
        &funcs,
        &[entry_name],
        &BTreeSet::new(),
        None,
    );
    let solved = partition_facts::solve_heap_and_byte_views_from_partition_facts(
        &[&facts],
        &speed_opts,
        false,
        false,
        &BTreeMap::new(),
        None,
    );
    assert_eq!(
        solved.analysis.plan.packed_arr_vec_types, whole.packed_arr_vec_types,
        "partition_facts packed_arr_vec_types must match whole-program analysis"
    );
    assert!(whole.is_packed_arr_vec(&interns.types, vec_clean_ty));
    assert!(!whole.is_packed_arr_vec(&interns.types, vec_some_ty));
    assert!(!whole.is_packed_arr_vec(&interns.types, vec_global_ty));
    assert!(!whole.is_packed_arr_vec(&interns.types, vec_union_ty));
}

#[test]
fn world2_auto_routing_signals_and_partition_facts_parity() {
    use mires_object::jir::semantic::CastKind;

    let mut interns = Interns::new();
    let s_raw_alloc = interns.intern_str("_RNvCs1_7___rustc12___rust_alloc");
    let s_ptr_mask = interns.intern_str("ptr_mask");
    let s_atomic_or = interns.intern_str("atomic_or_seqcst");
    let s_transmute = interns.intern_str("transmute");

    let unit_ty = TypeId(1);
    let u8_ty = TypeId(2);
    let u32_ty = TypeId(3);
    let i32_ty = TypeId(4);
    let u64_ty = TypeId(5);
    let f32_ty = TypeId(6);
    let ptr_u8 = TypeId(10);
    let ptr_u32 = TypeId(11);
    let ptr_i32 = TypeId(12);
    let ptr_u64 = TypeId(13);
    let ptr_f32 = TypeId(14);
    let aligned16_ty = TypeId(15);
    let aligned64_ty = TypeId(16);
    let ptr_aligned64 = TypeId(17);

    let insert_prim = |interns: &mut Interns, id: u128, kind: TypeKind, size: u64| {
        interns.types.insert(make_desc(id, kind, size, false));
    };
    insert_prim(&mut interns, 1, TypeKind::Tuple(Vec::new()), 0);
    insert_prim(
        &mut interns,
        2,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W8,
        },
        1,
    );
    insert_prim(
        &mut interns,
        3,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        4,
    );
    insert_prim(
        &mut interns,
        4,
        TypeKind::Integer {
            signed: true,
            width: IntWidth::W32,
        },
        4,
    );
    insert_prim(
        &mut interns,
        5,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W64,
        },
        8,
    );
    insert_prim(&mut interns, 6, TypeKind::Float(FloatWidth::F32), 4);
    for (id, pt) in [
        (10, u8_ty),
        (11, u32_ty),
        (12, i32_ty),
        (13, u64_ty),
        (14, f32_ty),
        (17, aligned64_ty),
    ] {
        insert_prim(
            &mut interns,
            id,
            TypeKind::RawPointer {
                pointee: pt,
                mutable: true,
            },
            4,
        );
    }
    let mut a16 = make_desc(15, TypeKind::Tuple(vec![u64_ty, u64_ty]), 16, true);
    a16.layout = LayoutFacts::sized(16, std::num::NonZeroU64::new(16).unwrap());
    interns.types.insert(a16);
    let mut a64 = make_desc(16, TypeKind::Tuple(vec![u64_ty, u64_ty]), 64, true);
    a64.layout = LayoutFacts::sized(64, std::num::NonZeroU64::new(64).unwrap());
    interns.types.insert(a64);

    let val_def = |ty: TypeId| ValueDef {
        ty,
        origin: OriginId(0),
        carrier: Carrier::Baseline,
    };
    let raw_alloc_call = |size_v: ValueId, align_v: ValueId, res: ValueId| Op {
        result: Some(res),
        origin: OriginId(0),
        kind: OpKind::Call {
            callee: RCallee::Foreign {
                definition: DefinitionId {
                    crate_id: 2,
                    local_hash: 1,
                },
                symbol: s_raw_alloc,
            },
            args: vec![size_v, align_v],
            semantic: CallSemantic::Ordinary,
            track_caller: CallerLocation::None,
        },
    };
    let const_u32 = |v: ValueId, bits: u128| Op {
        result: Some(v),
        origin: OriginId(0),
        kind: OpKind::Const(ConstTree::Scalar {
            bits,
            width: IntWidth::W32,
        }),
    };

    let run_both = |entry_func: Func,
                    provider: AllocatorProvider,
                    bv: ByteViewPlan,
                    opt: bool|
     -> (HeapAnalysis, HeapAnalysis) {
        let entry_name = JsName::new("entry".to_owned());
        let alloc_name = JsName::new("_RNvCs1_7___rustc12___rust_alloc".to_owned());
        let mut table = BTreeMap::new();
        table.insert(
            entry_name.clone(),
            make_item(
                "entry",
                "app::entry",
                ItemKind::Fn,
                true,
                provider,
                Some(interns.clone()),
                BodySemantic::Ordinary,
            ),
        );
        table.insert(
            alloc_name.clone(),
            make_item(
                alloc_name.as_str(),
                "alloc::alloc::__rust_alloc",
                ItemKind::Alloc,
                false,
                provider,
                None,
                BodySemantic::Ordinary,
            ),
        );
        let mut funcs = BTreeMap::new();
        funcs.insert(entry_name.clone(), Ok(entry_func));
        let opts = if opt {
            crate::opts::Opts::default()
                .with_optimized()
                .with_profile(Some(Profile::ReleaseSpeed))
        } else {
            crate::opts::Opts::default()
        };
        let empty_native_bodies = BTreeMap::new();
        let heap_input = HeapAnalysisInput {
            table: &table,
            funcs: &funcs,
            native_bodies: &empty_native_bodies,
            opts: &opts,
            byte_views: bv,
            fat_str: false,
            string_provenance_observed: false,
            pod_flat: None,
        };
        let mono = analyze_reachable_with_str_prov_and_pod_flat_ex(heap_input);
        // Split across two partitions and round-trip through wire bytes to verify ThinLTO parity.
        let p0 = partition_facts::scan_partition_heap_facts(
            &table,
            &funcs,
            &[entry_name],
            &BTreeSet::new(),
            None,
        );
        let p1 = partition_facts::scan_partition_heap_facts(
            &table,
            &funcs,
            &[alloc_name],
            &BTreeSet::new(),
            None,
        );
        let p0_rt = partition_facts::PartitionHeapFacts::from_wire_bytes(&p0.to_wire_bytes())
            .expect("wire round-trip p0");
        let p1_rt = partition_facts::PartitionHeapFacts::from_wire_bytes(&p1.to_wire_bytes())
            .expect("wire round-trip p1");
        let iso_override = if opt {
            let iso = run_exact_tier_a_isolation(heap_input);
            Some(iso)
        } else {
            None
        };
        let solved = partition_facts::solve_heap_and_byte_views_from_partition_facts(
            &[&p0_rt, &p1_rt],
            &opts,
            false,
            false,
            &BTreeMap::new(),
            iso_override,
        );
        assert_eq!(
            solved.analysis.plan.world2_mode, mono.plan.world2_mode,
            "monolithic vs ThinLTO world2_mode parity mismatch"
        );
        (mono, solved.analysis)
    };

    // 1. Safe World-1 function: single-width `*mut u8 -> *mut u32`, sign-only `*mut u32 -> *mut i32`,
    //    `align = 16`, and atomic_or on plain `u32` (not a raw pointer) => World2Mode::Off.
    {
        let mut f = empty_func(
            1,
            vec![
                const_u32(ValueId(0), 16),
                const_u32(ValueId(1), 16),
                raw_alloc_call(ValueId(0), ValueId(1), ValueId(2)),
                Op {
                    result: Some(ValueId(3)),
                    origin: OriginId(0),
                    kind: OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId(2),
                        from: ptr_u8,
                        to: ptr_u32,
                    },
                },
                Op {
                    result: Some(ValueId(4)),
                    origin: OriginId(0),
                    kind: OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId(3),
                        from: ptr_u32,
                        to: ptr_i32,
                    },
                },
                Op {
                    result: Some(ValueId(5)),
                    origin: OriginId(0),
                    kind: OpKind::Intrinsic {
                        name: s_atomic_or,
                        types: vec![u32_ty],
                        args: vec![ValueId(3), ValueId(0)],
                        fallback: None,
                        track_caller: CallerLocation::None,
                    },
                },
                Op {
                    result: Some(ValueId(6)),
                    origin: OriginId(0),
                    kind: OpKind::Aggregate {
                        ty: aligned16_ty,
                        variant: 0,
                        active_field: None,
                        fields: Vec::new(),
                    },
                },
            ],
            vec![
                val_def(u32_ty),
                val_def(u32_ty),
                val_def(ptr_u8),
                val_def(ptr_u32),
                val_def(ptr_i32),
                val_def(u32_ty),
                val_def(aligned16_ty),
            ],
        );
        f.sig.result = unit_ty;
        let (mono, _) = run_both(
            f,
            AllocatorProvider::Default,
            ByteViewPlan::raw_byte_derefs_plan(),
            true,
        );
        assert_eq!(mono.plan.world2_mode, World2Mode::Off);
    }

    // 2. Multi-width byte-to-scalar retype on isolated raw alloc (`ThinBox`/`bumpalo`: u8 -> u32 & u8 -> u64)
    //    auto-routes to `Active { all_raw: false }` in BOTH opt and dev, while keeping Tier-A isolated!
    {
        let make_mixed_func = || {
            let mut f = empty_func(
                2,
                vec![
                    const_u32(ValueId(0), 16),
                    const_u32(ValueId(1), 8),
                    raw_alloc_call(ValueId(0), ValueId(1), ValueId(2)),
                    Op {
                        result: Some(ValueId(3)),
                        origin: OriginId(0),
                        kind: OpKind::Cast {
                            kind: CastKind::PtrToPtr,
                            v: ValueId(2),
                            from: ptr_u8,
                            to: ptr_u32,
                        },
                    },
                    Op {
                        result: Some(ValueId(4)),
                        origin: OriginId(0),
                        kind: OpKind::Cast {
                            kind: CastKind::PtrToPtr,
                            v: ValueId(2),
                            from: ptr_u8,
                            to: ptr_u64,
                        },
                    },
                ],
                vec![
                    val_def(u32_ty),
                    val_def(u32_ty),
                    val_def(ptr_u8),
                    val_def(ptr_u32),
                    val_def(ptr_u64),
                ],
            );
            f.sig.result = unit_ty;
            f
        };
        let (mono_opt, _) = run_both(
            make_mixed_func(),
            AllocatorProvider::Default,
            ByteViewPlan::raw_byte_derefs_plan(),
            true,
        );
        assert_eq!(
            mono_opt.plan.world2_mode,
            World2Mode::Active { all_raw: false }
        );
        assert!(
            mono_opt.plan.typed_heap_enabled(),
            "isolated raw alloc should preserve Tier-A fast paths alongside World2Mode::Active"
        );
        let (mono_dev, _) = run_both(
            make_mixed_func(),
            AllocatorProvider::Default,
            ByteViewPlan::raw_byte_derefs_plan(),
            false,
        );
        assert_eq!(
            mono_dev.plan.world2_mode,
            World2Mode::Active { all_raw: false }
        );
        // Custom allocator must remain Off.
        let (mono_custom, _) = run_both(
            make_mixed_func(),
            AllocatorProvider::Custom,
            ByteViewPlan::raw_byte_derefs_plan(),
            true,
        );
        assert_eq!(mono_custom.plan.world2_mode, World2Mode::Off);
    }

    // 3. Direct cross-kind scalar pointer reinterpretation (`*mut u32 -> *mut f32`) via transmute + raw alloc.
    {
        let mut f = empty_func(
            3,
            vec![
                const_u32(ValueId(0), 16),
                const_u32(ValueId(1), 4),
                raw_alloc_call(ValueId(0), ValueId(1), ValueId(2)),
                Op {
                    result: Some(ValueId(3)),
                    origin: OriginId(0),
                    kind: OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId(2),
                        from: ptr_u8,
                        to: ptr_u32,
                    },
                },
                Op {
                    result: Some(ValueId(4)),
                    origin: OriginId(0),
                    kind: OpKind::Intrinsic {
                        name: s_transmute,
                        types: vec![ptr_u32, ptr_f32],
                        args: vec![ValueId(3)],
                        fallback: None,
                        track_caller: CallerLocation::None,
                    },
                },
            ],
            vec![
                val_def(u32_ty),
                val_def(u32_ty),
                val_def(ptr_u8),
                val_def(ptr_u32),
                val_def(ptr_f32),
            ],
        );
        f.sig.result = unit_ty;
        let (mono, _) = run_both(
            f,
            AllocatorProvider::Default,
            ByteViewPlan::raw_byte_derefs_plan(),
            true,
        );
        assert_eq!(mono.plan.world2_mode, World2Mode::Active { all_raw: false });
    }

    // 4. Over-aligned raw alloc (const align = 64 > 16) and over-aligned pointee type (`align = 64`).
    {
        let mut f_const_align = empty_func(
            4,
            vec![
                const_u32(ValueId(0), 64),
                const_u32(ValueId(1), 64),
                raw_alloc_call(ValueId(0), ValueId(1), ValueId(2)),
            ],
            vec![val_def(u32_ty), val_def(u32_ty), val_def(ptr_u8)],
        );
        f_const_align.sig.result = unit_ty;
        let (mono, _) = run_both(
            f_const_align,
            AllocatorProvider::Default,
            ByteViewPlan::raw_byte_derefs_plan(),
            true,
        );
        assert_eq!(mono.plan.world2_mode, World2Mode::Active { all_raw: false });

        let mut f_ty_align = empty_func(
            5,
            vec![
                const_u32(ValueId(0), 64),
                const_u32(ValueId(1), 8),
                raw_alloc_call(ValueId(0), ValueId(1), ValueId(2)),
                Op {
                    result: Some(ValueId(3)),
                    origin: OriginId(0),
                    kind: OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId(2),
                        from: ptr_u8,
                        to: ptr_aligned64,
                    },
                },
            ],
            vec![
                val_def(u32_ty),
                val_def(u32_ty),
                val_def(ptr_u8),
                val_def(ptr_aligned64),
            ],
        );
        f_ty_align.sig.result = unit_ty;
        let (mono, _) = run_both(
            f_ty_align,
            AllocatorProvider::Default,
            ByteViewPlan::raw_byte_derefs_plan(),
            true,
        );
        assert_eq!(mono.plan.world2_mode, World2Mode::Active { all_raw: false });
    }

    // 5. `ptr_mask` and atomic raw-pointer bitops activate World2Mode even without raw `__rust_alloc`.
    {
        let mut f_mask = empty_func(
            6,
            vec![
                const_u32(ValueId(0), 0xFFFF_FFF0),
                Op {
                    result: Some(ValueId(1)),
                    origin: OriginId(0),
                    kind: OpKind::Intrinsic {
                        name: s_ptr_mask,
                        types: vec![ptr_u32],
                        args: vec![ValueId(2), ValueId(0)],
                        fallback: None,
                        track_caller: CallerLocation::None,
                    },
                },
            ],
            vec![val_def(u32_ty), val_def(ptr_u32), val_def(ptr_u32)],
        );
        f_mask.blocks[RBlockId(0)].params.push(ValueId(2));
        f_mask.sig.result = unit_ty;
        let (mono, _) = run_both(
            f_mask,
            AllocatorProvider::Default,
            ByteViewPlan::proxy_free_elide_scalar(),
            true,
        );
        assert_eq!(mono.plan.world2_mode, World2Mode::Active { all_raw: false });

        let mut f_atomic_ptr = empty_func(
            7,
            vec![
                const_u32(ValueId(0), 1),
                Op {
                    result: Some(ValueId(1)),
                    origin: OriginId(0),
                    kind: OpKind::Intrinsic {
                        name: s_atomic_or,
                        types: vec![ptr_u32],
                        args: vec![ValueId(2), ValueId(0)],
                        fallback: None,
                        track_caller: CallerLocation::None,
                    },
                },
            ],
            vec![val_def(u32_ty), val_def(ptr_u32), val_def(ptr_u32)],
        );
        f_atomic_ptr.blocks[RBlockId(0)].params.push(ValueId(2));
        f_atomic_ptr.sig.result = unit_ty;
        let (mono, _) = run_both(
            f_atomic_ptr,
            AllocatorProvider::Default,
            ByteViewPlan::proxy_free_elide_scalar(),
            true,
        );
        assert_eq!(mono.plan.world2_mode, World2Mode::Active { all_raw: false });
    }

    // 6. Isolated raw alloc + `PointerWithExposedProvenance` keeps Tier-A enabled AND activates World-2.
    {
        let mut f_iso_prov = empty_func(
            8,
            vec![
                const_u32(ValueId(0), 16),
                const_u32(ValueId(1), 8),
                raw_alloc_call(ValueId(0), ValueId(1), ValueId(2)),
                const_u32(ValueId(3), 0x1_0000),
                Op {
                    result: Some(ValueId(4)),
                    origin: OriginId(0),
                    kind: OpKind::Cast {
                        kind: CastKind::PointerWithExposedProvenance,
                        v: ValueId(3),
                        from: u32_ty,
                        to: ptr_u32,
                    },
                },
            ],
            vec![
                val_def(u32_ty),
                val_def(u32_ty),
                val_def(ptr_u8),
                val_def(u32_ty),
                val_def(ptr_u32),
            ],
        );
        f_iso_prov.sig.result = unit_ty;
        let (mono, _) = run_both(
            f_iso_prov,
            AllocatorProvider::Default,
            ByteViewPlan::raw_byte_derefs_plan(),
            true,
        );
        assert_eq!(mono.plan.world2_mode, World2Mode::Active { all_raw: false });
        assert!(mono.plan.typed_heap_enabled());
    }
}

#[test]
fn per_type_native_vec_internals_isolates_disqualified_vec_from_clean_vec() {
    let mut interns = Interns::new();
    let s_vec = interns.intern_str("Vec");
    let s_buf = interns.intern_str("buf");
    let s_len = interns.intern_str("len");
    let unit_ty = TypeId(1);
    let u8_ty = TypeId(2);
    let u32_ty = TypeId(3);
    let vec_u8_ty = TypeId(4);
    let vec_u32_ty = TypeId(5);
    let vec_def = DefinitionId {
        crate_id: 2,
        local_hash: 100,
    };

    let make_vec_desc = |id: u128, elem: TypeId| {
        make_desc(
            id,
            TypeKind::Adt {
                def: vec_def,
                args: vec![elem],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_vec,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(s_buf),
                            ty: u32_ty,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_len),
                            ty: u32_ty,
                            offset: 8,
                        },
                    ]),
                    meta: StructMeta {
                        candidate: StructCandidate::Vec(HeapAllocator::Global),
                        ..StructMeta::default()
                    },
                },
            },
            12,
            true,
        )
    };

    interns
        .types
        .insert(make_desc(unit_ty.0, TypeKind::Tuple(Vec::new()), 0, false));
    interns.types.insert(make_desc(
        u8_ty.0,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W8,
        },
        1,
        false,
    ));
    interns.types.insert(make_desc(
        u32_ty.0,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        4,
        false,
    ));
    interns.types.insert(make_vec_desc(vec_u8_ty.0, u8_ty));
    interns.types.insert(make_vec_desc(vec_u32_ty.0, u32_ty));

    // Entry projects `vec_u8.buf` (internal field 0) -> disqualifies ONLY `Vec<u8, Global>`,
    // leaving `Vec<u32, Global>` native in both monolithic and ThinLTO partition_facts solves.
    let val_def = |ty: TypeId| ValueDef {
        ty,
        origin: OriginId(0),
        carrier: Carrier::Baseline,
    };
    let mut entry_fn = empty_func(
        1,
        vec![Op {
            result: Some(ValueId(1)),
            origin: OriginId(0),
            kind: OpKind::Field {
                base: ValueId(0),
                variant: None,
                field: 0,
            },
        }],
        vec![val_def(vec_u8_ty), val_def(u32_ty)],
    );
    entry_fn.sig.arguments = vec![vec_u8_ty];
    entry_fn.sig.result = unit_ty;
    entry_fn.blocks[RBlockId(0)].params.push(ValueId(0));

    let entry_name = JsName::new("entry".to_owned());
    let mut table = BTreeMap::new();
    table.insert(
        entry_name.clone(),
        make_item(
            "entry",
            "app::entry",
            ItemKind::Fn,
            true,
            AllocatorProvider::Default,
            Some(interns.clone()),
            BodySemantic::Ordinary,
        ),
    );
    let mut funcs = BTreeMap::new();
    funcs.insert(entry_name.clone(), Ok(entry_fn));

    let opts = crate::opts::Opts::default()
        .with_optimized()
        .with_profile(Some(Profile::ReleaseSpeed));
    let mono = analyze_reachable(
        &table,
        &funcs,
        &BTreeMap::new(),
        &opts,
        ByteViewPlan::proxy_free_elide_scalar(),
    );
    assert!(mono.native_vec_enabled());
    assert!(
        !mono.is_native_vec_ty(&interns.types, vec_u8_ty),
        "Vec<u8> whose internal buf field was projected must be disqualified"
    );
    assert!(
        mono.is_native_vec_ty(&interns.types, vec_u32_ty),
        "unrelated Vec<u32> must stay native"
    );

    let pf = partition_facts::scan_partition_heap_facts(
        &table,
        &funcs,
        &[entry_name],
        &BTreeSet::new(),
        None,
    );
    let solved = partition_facts::solve_heap_and_byte_views_from_partition_facts_with_allocator(
        &[&pf],
        AllocatorProvider::Default,
        &opts,
        false,
        false,
        &BTreeMap::new(),
        None,
    );
    assert!(!solved
        .analysis
        .plan
        .is_native_vec_ty(&interns.types, vec_u8_ty));
    assert!(solved
        .analysis
        .plan
        .is_native_vec_ty(&interns.types, vec_u32_ty));
}

#[test]
fn per_type_rc_retype_isolates_retyped_rc_slice_from_unrelated_rc_slice() {
    let mut interns = Interns::new();
    let s_rc_inner = interns.intern_str("RcInner");
    let s_strong = interns.intern_str("strong");
    let s_weak = interns.intern_str("weak");
    let s_value = interns.intern_str("value");
    let unit_ty = TypeId(1);
    let u8_ty = TypeId(2);
    let u32_ty = TypeId(3);
    let usize_ty = TypeId(4);
    let slice_u8 = TypeId(5);
    let slice_u32 = TypeId(6);
    let rc_inner_u8 = TypeId(7);
    let rc_inner_u32 = TypeId(8);
    let ptr_slice_u8 = TypeId(9);
    let ptr_rc_inner_u8 = TypeId(10);
    let rc_inner_def = DefinitionId {
        crate_id: 2,
        local_hash: 200,
    };

    let make_rc_inner = |id: u128, tail_ty: TypeId| {
        let mut d = make_desc(
            id,
            TypeKind::Adt {
                def: rc_inner_def,
                args: vec![tail_ty],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_rc_inner,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(s_strong),
                            ty: usize_ty,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_weak),
                            ty: usize_ty,
                            offset: 4,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_value),
                            ty: tail_ty,
                            offset: 8,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            8,
            true,
        );
        d.js.shape = JsShape::UnsizedTail(mires_object::jir::types::TransparentField {
            field: FieldIdx(2),
            ty: tail_ty,
        });
        d
    };
    let make_raw_ptr = |id: u128, pointee: TypeId| {
        let mut d = make_desc(
            id,
            TypeKind::RawPointer {
                pointee,
                mutable: false,
            },
            8,
            false,
        );
        d.js.shape = JsShape::Pointer(PointerForm::FatSlice);
        d
    };

    interns
        .types
        .insert(make_desc(unit_ty.0, TypeKind::Tuple(Vec::new()), 0, false));
    interns.types.insert(make_desc(
        u8_ty.0,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W8,
        },
        1,
        false,
    ));
    interns.types.insert(make_desc(
        u32_ty.0,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        4,
        false,
    ));
    interns.types.insert(make_desc(
        usize_ty.0,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        4,
        false,
    ));
    interns
        .types
        .insert(make_desc(slice_u8.0, TypeKind::Slice(u8_ty), 0, true));
    interns
        .types
        .insert(make_desc(slice_u32.0, TypeKind::Slice(u32_ty), 0, true));
    interns.types.insert(make_rc_inner(rc_inner_u8.0, slice_u8));
    interns
        .types
        .insert(make_rc_inner(rc_inner_u32.0, slice_u32));
    interns.types.insert(make_raw_ptr(ptr_slice_u8.0, slice_u8));
    interns
        .types
        .insert(make_raw_ptr(ptr_rc_inner_u8.0, rc_inner_u8));

    // Entry casts `*const [u8] -> *const RcInner<[u8]>` (a `retype_rc` recovery cast).
    let val_def = |ty: TypeId| ValueDef {
        ty,
        origin: OriginId(0),
        carrier: Carrier::Baseline,
    };
    let mut entry_fn = empty_func(
        1,
        vec![Op {
            result: Some(ValueId(1)),
            origin: OriginId(0),
            kind: OpKind::Cast {
                kind: CastKind::PtrToPtr,
                v: ValueId(0),
                from: ptr_slice_u8,
                to: ptr_rc_inner_u8,
            },
        }],
        vec![val_def(ptr_slice_u8), val_def(ptr_rc_inner_u8)],
    );
    entry_fn.sig.arguments = vec![ptr_slice_u8];
    entry_fn.sig.result = unit_ty;
    entry_fn.blocks[RBlockId(0)].params.push(ValueId(0));

    let entry_name = JsName::new("entry".to_owned());
    let mut table = BTreeMap::new();
    table.insert(
        entry_name.clone(),
        make_item(
            "entry",
            "app::entry",
            ItemKind::Fn,
            true,
            AllocatorProvider::Default,
            Some(interns.clone()),
            BodySemantic::Ordinary,
        ),
    );
    let mut funcs = BTreeMap::new();
    funcs.insert(entry_name.clone(), Ok(entry_fn));

    let opts = crate::opts::Opts::default()
        .with_optimized()
        .with_profile(Some(Profile::ReleaseSpeed));
    let mono = analyze_reachable(
        &table,
        &funcs,
        &BTreeMap::new(),
        &opts,
        ByteViewPlan::proxy_free_elide_scalar(),
    );
    assert!(mono.is_rc_retyped(rc_inner_u8));
    assert!(mono.is_rc_retyped(slice_u8));
    assert!(
        !mono.is_rc_retyped(rc_inner_u32),
        "unrelated RcInner<[u32]> must NOT be marked retyped"
    );
    assert!(
        !mono.is_rc_retyped(slice_u32),
        "unrelated [u32] tail must NOT be marked retyped"
    );

    let pf = partition_facts::scan_partition_heap_facts(
        &table,
        &funcs,
        &[entry_name],
        &BTreeSet::new(),
        None,
    );
    let solved = partition_facts::solve_heap_and_byte_views_from_partition_facts_with_allocator(
        &[&pf],
        AllocatorProvider::Default,
        &opts,
        false,
        false,
        &BTreeMap::new(),
        None,
    );
    assert!(solved.analysis.plan.is_rc_retyped(rc_inner_u8));
    assert!(solved.analysis.plan.is_rc_retyped(slice_u8));
    assert!(!solved.analysis.plan.is_rc_retyped(rc_inner_u32));
    assert!(!solved.analysis.plan.is_rc_retyped(slice_u32));
}

#[test]
fn per_type_vec_from_raw_parts_failure_disqualifies_only_offending_vec_type() {
    let mut interns = Interns::new();
    let s_vec = interns.intern_str("Vec");
    let s_from_raw = interns.intern_str("alloc$vec$from_raw_parts$u8");
    let s_alloc = interns.intern_str("_RNvCs1_7___rustc12___rust_alloc");
    let s_dealloc = interns.intern_str("_RNvCs1_7___rustc14___rust_dealloc");
    let unit_ty = TypeId(1);
    let u8_ty = TypeId(2);
    let u32_ty = TypeId(3);
    let usize_ty = TypeId(4);
    let ptr_u8 = TypeId(5);
    let vec_u8_ty = TypeId(6);
    let vec_u32_ty = TypeId(7);
    let vec_def = DefinitionId {
        crate_id: 2,
        local_hash: 300,
    };

    let make_vec = |id: u128, elem: TypeId| {
        make_desc(
            id,
            TypeKind::Adt {
                def: vec_def,
                args: vec![elem],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_vec,
                    fields: IndexVec::new(),
                    meta: StructMeta {
                        candidate: StructCandidate::Vec(HeapAllocator::Global),
                        ..StructMeta::default()
                    },
                },
            },
            12,
            true,
        )
    };
    let mut p_u8_desc = make_desc(
        ptr_u8.0,
        TypeKind::RawPointer {
            pointee: u8_ty,
            mutable: true,
        },
        4,
        false,
    );
    p_u8_desc.js.shape = JsShape::Pointer(PointerForm::Slot);

    interns
        .types
        .insert(make_desc(unit_ty.0, TypeKind::Tuple(Vec::new()), 0, false));
    interns.types.insert(make_desc(
        u8_ty.0,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W8,
        },
        1,
        false,
    ));
    interns.types.insert(make_desc(
        u32_ty.0,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        4,
        false,
    ));
    interns.types.insert(make_desc(
        usize_ty.0,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        4,
        false,
    ));
    interns.types.insert(p_u8_desc);
    interns.types.insert(make_vec(vec_u8_ty.0, u8_ty));
    interns.types.insert(make_vec(vec_u32_ty.0, u32_ty));

    // Entry performs an isolated non-RC raw alloc+dealloc pair (triggering Tier-A isolation under
    // `!raw_byte_derefs`) AND calls `Vec::<u8>::from_raw_parts(param_ptr, len, cap)` where
    // `param_ptr` is an unknown parameter (NOT a proven Tier-A allocation), disqualifying ONLY
    // `Vec<u8, Global>` while keeping `TypedHeapMode::Unregistered` and `Vec<u32, Global>` native!
    let val_def = |ty: TypeId| ValueDef {
        ty,
        origin: OriginId(0),
        carrier: Carrier::Baseline,
    };
    let mut entry_fn = empty_func(
        1,
        vec![
            Op {
                result: Some(ValueId(4)),
                origin: OriginId(0),
                kind: OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 2,
                                local_hash: 302,
                            },
                            instantiation: 1,
                        },
                        link_name: s_alloc,
                    },
                    args: vec![ValueId(1), ValueId(2)],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
            },
            Op {
                result: None,
                origin: OriginId(0),
                kind: OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 2,
                                local_hash: 303,
                            },
                            instantiation: 1,
                        },
                        link_name: s_dealloc,
                    },
                    args: vec![ValueId(4), ValueId(1), ValueId(2)],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
            },
            Op {
                result: Some(ValueId(3)),
                origin: OriginId(0),
                kind: OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 2,
                                local_hash: 301,
                            },
                            instantiation: 1,
                        },
                        link_name: s_from_raw,
                    },
                    args: vec![ValueId(0), ValueId(1), ValueId(2)],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::NativeVecFromRawParts),
                },
            },
        ],
        vec![
            val_def(ptr_u8),
            val_def(usize_ty),
            val_def(usize_ty),
            val_def(vec_u8_ty),
            val_def(ptr_u8),
        ],
    );
    entry_fn.sig.arguments = vec![ptr_u8, usize_ty, usize_ty];
    entry_fn.sig.result = unit_ty;
    entry_fn.blocks[RBlockId(0)]
        .params
        .extend([ValueId(0), ValueId(1), ValueId(2)]);

    let entry_name = JsName::new("entry".to_owned());
    let alloc_name = JsName::new("_RNvCs1_7___rustc12___rust_alloc".to_owned());
    let dealloc_name = JsName::new("_RNvCs1_7___rustc14___rust_dealloc".to_owned());
    let mut table = BTreeMap::new();
    let mut entry_item = make_item(
        "entry",
        "app::entry",
        ItemKind::Fn,
        true,
        AllocatorProvider::Default,
        Some(interns.clone()),
        BodySemantic::Ordinary,
    );
    entry_item.refs.insert(alloc_name.clone());
    entry_item.refs.insert(dealloc_name.clone());
    table.insert(entry_name.clone(), entry_item);
    table.insert(
        alloc_name,
        make_item(
            "_RNvCs1_7___rustc12___rust_alloc",
            "__rustc::__rust_alloc",
            ItemKind::Alloc,
            false,
            AllocatorProvider::Default,
            None,
            BodySemantic::Ordinary,
        ),
    );
    table.insert(
        dealloc_name,
        make_item(
            "_RNvCs1_7___rustc14___rust_dealloc",
            "__rustc::__rust_dealloc",
            ItemKind::Alloc,
            false,
            AllocatorProvider::Default,
            None,
            BodySemantic::Ordinary,
        ),
    );
    let mut funcs = BTreeMap::new();
    funcs.insert(entry_name, Ok(entry_fn));

    let opts = crate::opts::Opts::default()
        .with_optimized()
        .with_profile(Some(Profile::ReleaseSpeed));
    let plan = analyze_reachable(
        &table,
        &funcs,
        &BTreeMap::new(),
        &opts,
        ByteViewPlan::proxy_free_elide_scalar(),
    );
    assert!(
        plan.is_unregistered_typed_heap(),
        "per-type Vec::from_raw_parts failure with isolated raw alloc must keep Tier A Unregistered"
    );
    assert!(plan.native_vec_enabled());
    assert!(plan.has_vec_from_raw_disqualified());
    assert!(
        !plan.is_native_vec_ty(&interns.types, vec_u8_ty),
        "Vec<u8> failing from_raw_parts audit must be disqualified"
    );
    assert!(
        plan.is_native_vec_ty(&interns.types, vec_u32_ty),
        "unrelated Vec<u32> must remain native"
    );
}

#[test]
fn ty_needs_box_tracking_distinguishes_boxed_vs_unboxed_array_elements() {
    let mut interns = Interns::new();
    let s_x = interns.intern_str("x");
    let s_boxed = interns.intern_str("BoxedS");
    let s_plain = interns.intern_str("PlainS");
    let unit_ty = TypeId(1);
    let u8_ty = TypeId(2);
    let u32_ty = TypeId(3);
    let arr_u8_ty = TypeId(4);
    let arr_u32_ty = TypeId(5);
    let ptr_arr_u8 = TypeId(6);
    let boxed_adt = TypeId(7);
    let plain_adt = TypeId(8);
    let ptr_boxed_adt = TypeId(9);
    let arr_boxed_adt = TypeId(10);
    let arr_plain_adt = TypeId(11);
    let def_boxed = DefinitionId {
        crate_id: 9,
        local_hash: 10,
    };
    let def_plain = DefinitionId {
        crate_id: 9,
        local_hash: 11,
    };

    interns
        .types
        .insert(make_desc(unit_ty.0, TypeKind::Tuple(Vec::new()), 0, false));
    interns.types.insert(make_desc(
        u8_ty.0,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W8,
        },
        1,
        false,
    ));
    interns.types.insert(make_desc(
        u32_ty.0,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        4,
        false,
    ));
    interns.types.insert(make_desc(
        arr_u8_ty.0,
        TypeKind::Array {
            element: u8_ty,
            length: 4,
        },
        4,
        true,
    ));
    interns.types.insert(make_desc(
        arr_u32_ty.0,
        TypeKind::Array {
            element: u32_ty,
            length: 4,
        },
        16,
        true,
    ));
    let field = FieldDescriptor {
        key: FieldKey::Name(s_x),
        ty: u32_ty,
        offset: 0,
    };
    interns.types.insert(make_desc(
        boxed_adt.0,
        TypeKind::Adt {
            def: def_boxed,
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_boxed,
                fields: IndexVec::from(vec![field.clone()]),
                meta: StructMeta::default(),
            },
        },
        4,
        true,
    ));
    interns.types.insert(make_desc(
        plain_adt.0,
        TypeKind::Adt {
            def: def_plain,
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_plain,
                fields: IndexVec::from(vec![field]),
                meta: StructMeta::default(),
            },
        },
        4,
        true,
    ));
    interns.types.insert(make_desc(
        arr_boxed_adt.0,
        TypeKind::Array {
            element: boxed_adt,
            length: 2,
        },
        8,
        true,
    ));
    interns.types.insert(make_desc(
        arr_plain_adt.0,
        TypeKind::Array {
            element: plain_adt,
            length: 2,
        },
        8,
        true,
    ));
    let mut p_arr_desc = make_desc(
        ptr_arr_u8.0,
        TypeKind::RawPointer {
            pointee: arr_u8_ty,
            mutable: false,
        },
        4,
        false,
    );
    p_arr_desc.js.shape = JsShape::Pointer(PointerForm::Slot);
    interns.types.insert(p_arr_desc);
    let mut p_boxed_desc = make_desc(
        ptr_boxed_adt.0,
        TypeKind::RawPointer {
            pointee: boxed_adt,
            mutable: false,
        },
        4,
        false,
    );
    p_boxed_desc.js.shape = JsShape::Pointer(PointerForm::Slot);
    interns.types.insert(p_boxed_desc);

    // Take `RawView` of `[u8; 4]` (recorded in `boxed_array_elems`) and `BoxedS` + observe its
    // address via `PtrToInt` (forcing WeakMap `_boxes` tracking on `def_boxed`, setting
    // `any_boxed = true`), while leaving `[u32; 4]`, `PlainS`, and `[PlainS; 2]` completely
    // unboxed.
    let val_def = |ty: TypeId| ValueDef {
        ty,
        origin: OriginId(0),
        carrier: Carrier::Baseline,
    };
    let mut entry_fn = empty_func(
        1,
        vec![
            Op {
                result: Some(ValueId(2)),
                origin: OriginId(0),
                kind: OpKind::RawView {
                    root: Root::Value(ValueId(0)),
                    path: Vec::new(),
                    mutable: false,
                },
            },
            Op {
                result: Some(ValueId(3)),
                origin: OriginId(0),
                kind: OpKind::RawView {
                    root: Root::Value(ValueId(1)),
                    path: Vec::new(),
                    mutable: false,
                },
            },
            Op {
                result: Some(ValueId(4)),
                origin: OriginId(0),
                kind: OpKind::Cast {
                    kind: CastKind::PointerExposeProvenance,
                    v: ValueId(3),
                    from: ptr_boxed_adt,
                    to: u32_ty,
                },
            },
        ],
        vec![
            val_def(arr_u8_ty),
            val_def(boxed_adt),
            val_def(ptr_arr_u8),
            val_def(ptr_boxed_adt),
            val_def(u32_ty),
        ],
    );
    entry_fn.sig.arguments = vec![arr_u8_ty, boxed_adt];
    entry_fn.sig.result = u32_ty;
    entry_fn.blocks[RBlockId(0)]
        .params
        .extend([ValueId(0), ValueId(1)]);
    entry_fn.blocks[RBlockId(0)].term = RTerm::Return(Some(ValueId(4)));

    let entry_name = JsName::new("entry".to_owned());
    let mut table = BTreeMap::new();
    table.insert(
        entry_name.clone(),
        make_item(
            "entry",
            "app::entry",
            ItemKind::Fn,
            true,
            AllocatorProvider::Default,
            Some(interns.clone()),
            BodySemantic::Ordinary,
        ),
    );
    let mut funcs = BTreeMap::new();
    funcs.insert(entry_name, Ok(entry_fn));

    let opts = crate::opts::Opts::default()
        .with_optimized()
        .with_profile(Some(Profile::ReleaseSpeed));
    let plan = analyze_reachable(
        &table,
        &funcs,
        &BTreeMap::new(),
        &opts,
        ByteViewPlan::proxy_free_elide_scalar(),
    );
    assert!(plan.any_boxed(), "RawView of BoxedS sets any_boxed");
    assert!(
        plan.ty_needs_box_tracking(&interns.types, boxed_adt),
        "boxed ADT must require box tracking"
    );
    assert!(
        plan.ty_needs_box_tracking(&interns.types, arr_boxed_adt),
        "array of boxed ADT must require box tracking"
    );
    assert!(
        !plan.ty_needs_box_tracking(&interns.types, plain_adt),
        "unboxed ADT must NOT require box tracking even when any_boxed is true"
    );
    assert!(
        !plan.ty_needs_box_tracking(&interns.types, arr_plain_adt),
        "array of unboxed ADT must NOT require box tracking even when any_boxed is true"
    );
    assert!(
        plan.ty_needs_box_tracking(&interns.types, arr_u8_ty),
        "raw-viewed [u8; 4] must require box tracking"
    );
    assert!(
        !plan.ty_needs_box_tracking(&interns.types, arr_u32_ty),
        "unboxed [u32; 4] must NOT require box tracking even when any_boxed is true"
    );
}

#[test]
fn evicted_fn_preserves_rc_alloc_slice_and_vec_item_tys() {
    let mut interns = Interns::new();
    let s_vec = interns.intern_str("Vec");
    let s_rc_inner = interns.intern_str("RcInner");
    let s_value = interns.intern_str("value");
    let s_vec_path = interns.intern_str("alloc::vec::Vec::new");
    let s_rc_path = interns.intern_str("alloc::rc::Rc::allocate_for_slice");

    let u8_ty = TypeId(1);
    let usize_ty = TypeId(2);
    let slice_u8 = TypeId(3);
    let rc_inner_u8 = TypeId(4);
    let ptr_rc_inner_u8 = TypeId(5);
    let vec_u8_ty = TypeId(6);

    interns.types.insert(make_desc(
        u8_ty.0,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W8,
        },
        1,
        false,
    ));
    interns.types.insert(make_desc(
        usize_ty.0,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        4,
        false,
    ));
    let mut slice_desc = make_desc(slice_u8.0, TypeKind::Slice(u8_ty), 0, true);
    slice_desc.layout = LayoutFacts::unsized_layout(0, std::num::NonZeroU64::MIN);
    interns.types.insert(slice_desc);

    let mut rc_inner_desc = make_desc(
        rc_inner_u8.0,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 901,
            },
            args: vec![slice_u8],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_rc_inner,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Name(s_value),
                    ty: slice_u8,
                    offset: 8,
                }]),
                meta: StructMeta::default(),
            },
        },
        0,
        true,
    );
    rc_inner_desc.layout =
        LayoutFacts::unsized_layout(8, std::num::NonZeroU64::new(4).expect("align"));
    rc_inner_desc.js.shape = JsShape::UnsizedTail(mires_object::jir::types::TransparentField {
        field: FieldIdx(0),
        ty: slice_u8,
    });
    interns.types.insert(rc_inner_desc);

    let mut ptr_desc = make_desc(
        ptr_rc_inner_u8.0,
        TypeKind::RawPointer {
            pointee: rc_inner_u8,
            mutable: true,
        },
        8,
        false,
    );
    ptr_desc.js.shape = JsShape::Pointer(PointerForm::FatSlice);
    interns.types.insert(ptr_desc);

    interns.types.insert(make_desc(
        vec_u8_ty.0,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 902,
            },
            args: vec![u8_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_vec,
                fields: IndexVec::new(),
                meta: StructMeta {
                    candidate: StructCandidate::Vec(HeapAllocator::Global),
                    ..StructMeta::default()
                },
            },
        },
        12,
        true,
    ));

    let make_stub_fn_item =
        |name: &str,
         local_hash: u64,
         semantic: BodySemantic,
         arguments: Vec<TypeId>,
         result: TypeId,
         item_path: mires_object::jir::interns::StrId| {
            let item_id = ItemId {
                definition: DefinitionId {
                    crate_id: 2,
                    local_hash,
                },
                instantiation: 1,
            };
            let mut locals = IndexVec::new();
            locals.push(mires_object::jir::semantic::Local {
                role: mires_object::jir::semantic::LocalRole::Return,
                ty: result,
            });
            for &arg_ty in &arguments {
                locals.push(mires_object::jir::semantic::Local {
                    role: mires_object::jir::semantic::LocalRole::Argument,
                    ty: arg_ty,
                });
            }
            let mut blocks = IndexVec::new();
            blocks.push(mires_object::jir::semantic::BasicBlock {
                statements: Vec::new(),
                terminator: mires_object::jir::semantic::Terminator::Unreachable,
                cleanup: false,
            });
            let parameters = arguments.len() as u16;
            let fn_body = Body::Function(FnBody {
                item: item_id,
                signature: Signature {
                    arguments,
                    result,
                    abi: AbiSignature {
                        parameters,
                        ..AbiSignature::default()
                    },
                },
                locals,
                blocks,
                semantic,
            });
            let origins = mires_object::jir::origin::OriginTable {
                origins: IndexVec::from(vec![
                    mires_object::jir::origin::Origin {
                        kind: mires_object::jir::origin::OriginKind::Terminator,
                        source: None,
                        local_name: None,
                        inline_stack: Vec::new(),
                    },
                    mires_object::jir::origin::Origin {
                        kind: mires_object::jir::origin::OriginKind::Local,
                        source: None,
                        local_name: None,
                        inline_stack: Vec::new(),
                    },
                ]),
                statements: Vec::new(),
                terminators: IndexVec::from(vec![OriginId(0)]),
                locals: IndexVec::from(vec![OriginId(1); fn_body.function_locals().len()]),
                item_path,
                root: None,
            };
            mires_object::item::JsItem::new_jir(
                JsName::new(name.to_owned()),
                ItemKind::Fn,
                BTreeSet::new(),
                Vec::new(),
                Linkage::internal(),
                name.to_owned(),
                mires_object::item::JsItemPayload::encoded(mires_object::jir::JirItem {
                    body: fn_body,
                    origins,
                }),
            )
        };

    let js_items = vec![
        make_stub_fn_item(
            "vec_new_u8",
            910,
            BodySemantic::Standard(StandardOperation::VecNew),
            Vec::new(),
            vec_u8_ty,
            s_vec_path,
        ),
        make_stub_fn_item(
            "rc_alloc_slice_u8",
            911,
            BodySemantic::Standard(StandardOperation::RcAllocSlice),
            vec![usize_ty],
            ptr_rc_inner_u8,
            s_rc_path,
        ),
    ];

    let bytes = crate::item::write_object(
        &js_items,
        "test",
        &mires_object::item::ObjectIdentity::default(),
        interns,
        &BTreeMap::new(),
    );
    let read = crate::item::read_object(&bytes)
        .expect("valid object")
        .expect("mires object");
    let mut evicted_items = BTreeMap::new();
    for mut entry in read.items {
        assert!(entry.jir.decode().expect("decode"));
        assert!(
            entry
                .jir
                .evict_fn_body(|fb, _| mires_object::item::FnBodyHeader {
                    item: fb.item,
                    semantic: fb.semantic,
                    signature: fb.signature.clone(),
                    caller_location_tys: Vec::new(),
                    has_host_block_or_extern: false,
                    boundary_call_tys: Vec::new(),
                    boundary_host_helpers: Vec::new(),
                    std_call_crates: Vec::new(),
                }),
            "must transition to LinkJir::EvictedFn"
        );
        assert!(entry.jir.body().is_none(), "EvictedFn drops Body");
        evicted_items.insert(entry.name.clone(), entry);
    }

    let vec_item = evicted_items.get(&JsName::new("vec_new_u8".to_owned()));
    let rc_item = evicted_items.get(&JsName::new("rc_alloc_slice_u8".to_owned()));
    assert_eq!(containers::vec_item_ty(vec_item), Some(vec_u8_ty));
    assert_eq!(
        containers::rc_alloc_slice_item_tys(rc_item),
        Some((rc_inner_u8, Some(slice_u8)))
    );

    let mut plan = HeapPlan::default().with_rc_retype_reachable(true);
    plan.set_ext(HeapPlanExt {
        rc_retyped: TrackedSet::Exact(BTreeSet::from([rc_inner_u8, slice_u8])),
        ..HeapPlanExt::default()
    });
    assert!(
        !plan.skips_hook(rc_item),
        "EvictedFn RcAllocSlice for a retyped Rc<[u8]> must NOT be skipped"
    );
}

#[test]
fn tier_a_isolation_smallvec_union_data_preserves_unregistered_and_fails_closed() {
    #[derive(Clone, Copy, Debug)]
    enum Case {
        ValidTryGrow,
        UnknownPtrIntoUnionHeap,
        MutableEscapeHeapPtr,
        InactiveUnionFieldPun,
    }

    let run = |case: Case| -> HeapPlan {
        let mut interns = Interns::new();
        let u8_ty = TypeId(1);
        let u32_ty = TypeId(2);
        let usize_ty = TypeId(3);
        let bool_ty = TypeId(4);
        let ptr_u8_ty = TypeId(5);
        let inline_arr_ty = TypeId(6);
        let heap_tup_ty = TypeId(7);
        let union_data_ty = TypeId(8);
        let smallvec_ty = TypeId(9);
        let ref_mut_sv_ty = TypeId(10);
        let ref_mut_usize_ty = TypeId(11);
        let ref_mut_ptr_u8_ty = TypeId(12);
        let ptr_ptr_u8_ty = TypeId(13);

        let union_def = DefinitionId {
            crate_id: 11,
            local_hash: 71,
        };
        let sv_def = DefinitionId {
            crate_id: 11,
            local_hash: 72,
        };

        let k_sv_data = interns.intern_str("SmallVecData");
        let k_sv = interns.intern_str("SmallVec");
        let k_inline = interns.intern_str("inline");
        let k_heap = interns.intern_str("heap");
        let k_capacity = interns.intern_str("capacity");
        let k_data = interns.intern_str("data");

        let sym_alloc = interns.intern_str("_RNvCs1_7___rustc12___rust_alloc");
        let sym_realloc = interns.intern_str("_RNvCs1_7___rustc14___rust_realloc");
        let sym_dealloc = interns.intern_str("_RNvCs1_7___rustc14___rust_dealloc");
        let sym_try_grow = interns.intern_str("smallvec$try_grow");
        let sym_from_inline = interns.intern_str("smallvec$from_inline");
        let sym_from_heap = interns.intern_str("smallvec$from_heap");

        interns.types.insert(make_desc(
            1,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W8,
            },
            1,
            false,
        ));
        interns.types.insert(make_desc(
            2,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            4,
            false,
        ));
        interns.types.insert(make_desc(
            3,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            4,
            false,
        ));
        interns.types.insert(make_desc(4, TypeKind::Bool, 1, false));
        interns.types.insert(make_ptr_desc(5, u8_ty, true, true));
        interns.types.insert(make_desc(
            6,
            TypeKind::Array {
                element: u32_ty,
                length: 4,
            },
            16,
            true,
        ));
        let mut heap_tup_desc = make_desc(7, TypeKind::Tuple(vec![ptr_u8_ty, usize_ty]), 8, true);
        heap_tup_desc.js.shape = JsShape::PositionalFields(IndexVec::from(vec![
            FieldDescriptor {
                key: FieldKey::Index(0),
                ty: ptr_u8_ty,
                offset: 0,
            },
            FieldDescriptor {
                key: FieldKey::Index(1),
                ty: usize_ty,
                offset: 4,
            },
        ]));
        interns.types.insert(heap_tup_desc);
        interns.types.insert(make_desc(
            8,
            TypeKind::Adt {
                def: union_def,
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Union {
                    name: k_sv_data,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(k_inline),
                            ty: inline_arr_ty,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(k_heap),
                            ty: heap_tup_ty,
                            offset: 0,
                        },
                    ]),
                    opaque: false,
                },
            },
            16,
            true,
        ));
        interns.types.insert(make_desc(
            9,
            TypeKind::Adt {
                def: sv_def,
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: k_sv,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(k_capacity),
                            ty: usize_ty,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(k_data),
                            ty: union_data_ty,
                            offset: 4,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            20,
            true,
        ));
        interns
            .types
            .insert(make_ptr_desc(10, smallvec_ty, false, true));
        interns
            .types
            .insert(make_ptr_desc(11, usize_ty, false, true));
        interns
            .types
            .insert(make_ptr_desc(12, ptr_u8_ty, false, true));
        interns
            .types
            .insert(make_ptr_desc(13, ptr_u8_ty, true, true));

        let vd = |ty| ValueDef {
            ty,
            origin: OriginId(0),
            carrier: Carrier::Baseline,
        };
        let mk_op = |result: Option<u32>, kind: OpKind| Op {
            result: result.map(ValueId),
            kind,
            origin: OriginId(0),
        };
        let direct_call =
            |result: Option<u32>, crate_id: u64, local_hash: u64, link_name, args: Vec<ValueId>| {
                mk_op(
                    result,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: ItemId {
                                definition: DefinitionId {
                                    crate_id,
                                    local_hash,
                                },
                                instantiation: 1,
                            },
                            link_name,
                        },
                        args,
                        semantic: CallSemantic::Ordinary,
                        track_caller: CallerLocation::None,
                    },
                )
            };
        let foreign_call = |result: Option<u32>, local_hash: u64, symbol, args: Vec<ValueId>| {
            mk_op(
                result,
                OpKind::Call {
                    callee: RCallee::Foreign {
                        definition: DefinitionId {
                            crate_id: 3,
                            local_hash,
                        },
                        symbol,
                    },
                    args,
                    semantic: CallSemantic::Ordinary,
                    track_caller: CallerLocation::None,
                },
            )
        };

        // `from_inline(arr: [u32; 4]) -> SmallVec`: constructs SmallVecData with active_field=0.
        let mut from_inline_ops = vec![
            mk_op(
                Some(1),
                OpKind::Const(ConstTree::Scalar {
                    bits: 4,
                    width: IntWidth::W32,
                }),
            ),
            mk_op(
                Some(2),
                OpKind::Aggregate {
                    ty: union_data_ty,
                    variant: 0,
                    active_field: Some(0),
                    fields: vec![ValueId(0)],
                },
            ),
            mk_op(
                Some(3),
                OpKind::Aggregate {
                    ty: smallvec_ty,
                    variant: 0,
                    active_field: None,
                    fields: vec![ValueId(1), ValueId(2)],
                },
            ),
        ];
        let mut from_inline_vals = vec![
            vd(inline_arr_ty), // 0: param
            vd(usize_ty),      // 1: cap = 4
            vd(union_data_ty), // 2: SmallVecData { inline }
            vd(smallvec_ty),   // 3: SmallVec
        ];
        if matches!(case, Case::InactiveUnionFieldPun) {
            // Read inactive union field 1 (`heap`) off an `inline`-initialized union!
            from_inline_vals.push(vd(heap_tup_ty)); // 4
            from_inline_ops.push(mk_op(
                Some(4),
                OpKind::Field {
                    base: ValueId(2),
                    variant: None,
                    field: 1,
                },
            ));
        }
        let mut from_inline_fn = empty_func(1, from_inline_ops, from_inline_vals);
        *from_inline_fn.params_mut() = vec![ValueId(0)];
        from_inline_fn.sig.arguments = vec![inline_arr_ty];
        from_inline_fn.sig.result = smallvec_ty;
        from_inline_fn.blocks[RBlockId(0)].term = RTerm::Return(Some(ValueId(3)));

        // `from_heap(ext_ptr: *mut u8) -> SmallVec`: allocates via `__rust_alloc` (or uses untrusted
        // `ext_ptr` in `UnknownPtrIntoUnionHeap`) and writes `(ptr, cap)` to `active_field = Some(1)`.
        let mut from_heap_ops = vec![
            mk_op(
                Some(1),
                OpKind::Const(ConstTree::Scalar {
                    bits: 16,
                    width: IntWidth::W32,
                }),
            ),
            mk_op(
                Some(2),
                OpKind::Const(ConstTree::Scalar {
                    bits: 1,
                    width: IntWidth::W32,
                }),
            ),
            foreign_call(Some(3), 1, sym_alloc, vec![ValueId(1), ValueId(2)]),
        ];
        let heap_ptr_val = if matches!(case, Case::UnknownPtrIntoUnionHeap) {
            ValueId(0) // untrusted external pointer parameter!
        } else {
            ValueId(3) // fresh __rust_alloc result
        };
        from_heap_ops.extend([
            mk_op(
                Some(4),
                OpKind::Aggregate {
                    ty: heap_tup_ty,
                    variant: 0,
                    active_field: None,
                    fields: vec![heap_ptr_val, ValueId(1)],
                },
            ),
            mk_op(
                Some(5),
                OpKind::Aggregate {
                    ty: union_data_ty,
                    variant: 0,
                    active_field: Some(1),
                    fields: vec![ValueId(4)],
                },
            ),
            mk_op(
                Some(6),
                OpKind::Aggregate {
                    ty: smallvec_ty,
                    variant: 0,
                    active_field: None,
                    fields: vec![ValueId(1), ValueId(5)],
                },
            ),
        ]);
        let mut from_heap_fn = empty_func(
            2,
            from_heap_ops,
            vec![
                vd(ptr_u8_ty),     // 0: ext_ptr param
                vd(usize_ty),      // 1: size/cap = 16
                vd(usize_ty),      // 2: align = 1
                vd(ptr_u8_ty),     // 3: alloc ptr
                vd(heap_tup_ty),   // 4: (ptr, cap)
                vd(union_data_ty), // 5: SmallVecData { heap }
                vd(smallvec_ty),   // 6: SmallVec
            ],
        );
        *from_heap_fn.params_mut() = vec![ValueId(0)];
        from_heap_fn.sig.arguments = vec![ptr_u8_ty];
        from_heap_fn.sig.result = smallvec_ty;
        from_heap_fn.blocks[RBlockId(0)].term = RTerm::Return(Some(ValueId(6)));

        // `try_grow(sv: &mut SmallVec, spilled: bool, ext_ptr: *mut u8)`:
        // - Mirrors `SmallVecData::heap_mut` borrowing `&mut self.data.heap.1` (disjoint `usize` len).
        // - Correlated `if spilled { realloc + dealloc on self.data.heap.0 } else { inline }`.
        // - In `MutableEscapeHeapPtr`, also stores `ext_ptr` through `&mut self.data.heap.0`.
        let mut grow_vals = vec![
            vd(ref_mut_sv_ty),    // 0: sv: &mut SmallVec
            vd(bool_ty),          // 1: spilled
            vd(ptr_u8_ty),        // 2: ext_ptr
            vd(usize_ty),         // 3: 16
            vd(usize_ty),         // 4: 1
            vd(usize_ty),         // 5: 32
            vd(ref_mut_usize_ty), // 6: &mut (*sv).data.heap.1 (sibling len borrow)
            vd(smallvec_ty),      // 7: *sv
            vd(union_data_ty),    // 8: (*sv).data
            vd(heap_tup_ty),      // 9: data.heap
            vd(ptr_u8_ty),        // 10: data.heap.0
            vd(ptr_u8_ty),        // 11: realloc result
        ];
        let mut bb0_ops = vec![
            mk_op(
                Some(3),
                OpKind::Const(ConstTree::Scalar {
                    bits: 16,
                    width: IntWidth::W32,
                }),
            ),
            mk_op(
                Some(4),
                OpKind::Const(ConstTree::Scalar {
                    bits: 1,
                    width: IntWidth::W32,
                }),
            ),
            mk_op(
                Some(5),
                OpKind::Const(ConstTree::Scalar {
                    bits: 32,
                    width: IntWidth::W32,
                }),
            ),
            // Disjoint sibling borrow `&mut (*sv).data.heap.1` must NOT poison `heap.0`!
            mk_op(
                Some(6),
                OpKind::BorrowView {
                    root: Root::Value(ValueId(0)),
                    path: vec![
                        Proj::Deref,
                        Proj::Field {
                            field: 1,
                            ty: union_data_ty,
                        },
                        Proj::Field {
                            field: 1,
                            ty: heap_tup_ty,
                        },
                        Proj::Field {
                            field: 1,
                            ty: usize_ty,
                        },
                    ],
                    mutable: true,
                },
            ),
        ];
        if matches!(case, Case::MutableEscapeHeapPtr) {
            grow_vals.push(vd(ref_mut_ptr_u8_ty)); // 12
            grow_vals.push(vd(ptr_ptr_u8_ty)); // 13
            bb0_ops.extend([
                mk_op(
                    Some(12),
                    OpKind::BorrowView {
                        root: Root::Value(ValueId(0)),
                        path: vec![
                            Proj::Deref,
                            Proj::Field {
                                field: 1,
                                ty: union_data_ty,
                            },
                            Proj::Field {
                                field: 1,
                                ty: heap_tup_ty,
                            },
                            Proj::Field {
                                field: 0,
                                ty: ptr_u8_ty,
                            },
                        ],
                        mutable: true,
                    },
                ),
                mk_op(
                    Some(13),
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId(12),
                        from: ref_mut_ptr_u8_ty,
                        to: ptr_ptr_u8_ty,
                    },
                ),
                mk_op(
                    None,
                    OpKind::StoreThrough {
                        ptr: ValueId(13),
                        v: ValueId(2),
                    },
                ),
            ]);
        }
        let bb1_ops = vec![
            mk_op(Some(7), OpKind::Deref(ValueId(0))),
            mk_op(
                Some(8),
                OpKind::Field {
                    base: ValueId(7),
                    variant: None,
                    field: 1,
                },
            ),
            mk_op(
                Some(9),
                OpKind::Field {
                    base: ValueId(8),
                    variant: None,
                    field: 1,
                },
            ),
            mk_op(
                Some(10),
                OpKind::Field {
                    base: ValueId(9),
                    variant: None,
                    field: 0,
                },
            ),
            foreign_call(
                Some(11),
                2,
                sym_realloc,
                vec![ValueId(10), ValueId(3), ValueId(4), ValueId(5)],
            ),
            foreign_call(
                None,
                3,
                sym_dealloc,
                vec![ValueId(11), ValueId(5), ValueId(4)],
            ),
        ];
        let mut try_grow_fn = empty_func(3, Vec::new(), grow_vals);
        try_grow_fn.sig.arguments = vec![ref_mut_sv_ty, bool_ty, ptr_u8_ty];
        try_grow_fn.blocks = IndexVec::from(vec![
            RBlock {
                params: vec![ValueId(0), ValueId(1), ValueId(2)],
                plain_ops: bb0_ops,
                term: RTerm::Switch {
                    scrut: ValueId(1),
                    scrut_ty: bool_ty,
                    cases: vec![mires_jir_ssa::repr::SwitchCase::bare(1, RBlockId(1))],
                    default: BlockTarget::bare(RBlockId(2)),
                },
            },
            RBlock {
                params: Vec::new(),
                plain_ops: bb1_ops,
                term: RTerm::Return(None),
            },
            RBlock {
                params: Vec::new(),
                plain_ops: Vec::new(),
                term: RTerm::Return(None),
            },
        ]);

        // Entry calls `from_inline`, `from_heap`, and `try_grow`.
        let mut entry_fn = empty_func(
            0,
            vec![
                direct_call(Some(3), 11, 1, sym_from_inline, vec![ValueId(0)]),
                direct_call(Some(4), 11, 2, sym_from_heap, vec![ValueId(2)]),
                mk_op(
                    Some(5),
                    OpKind::BorrowView {
                        root: Root::Value(ValueId(4)),
                        path: Vec::new(),
                        mutable: true,
                    },
                ),
                direct_call(
                    None,
                    11,
                    3,
                    sym_try_grow,
                    vec![ValueId(5), ValueId(1), ValueId(2)],
                ),
            ],
            vec![
                vd(inline_arr_ty), // 0
                vd(bool_ty),       // 1
                vd(ptr_u8_ty),     // 2
                vd(smallvec_ty),   // 3: inline sv
                vd(smallvec_ty),   // 4: heap sv
                vd(ref_mut_sv_ty), // 5: &mut heap sv
            ],
        );
        *entry_fn.params_mut() = vec![ValueId(0), ValueId(1), ValueId(2)];
        entry_fn.sig.arguments = vec![inline_arr_ty, bool_ty, ptr_u8_ty];
        entry_fn.blocks[RBlockId(0)].term = RTerm::Return(None);

        let mut table = BTreeMap::new();
        let mut funcs = BTreeMap::new();
        let mut entry_item = make_item(
            "entry",
            "app::entry",
            ItemKind::Fn,
            true,
            AllocatorProvider::Default,
            Some(interns.clone()),
            BodySemantic::Ordinary,
        );
        entry_item.refs.extend([
            JsName::new("smallvec$from_inline".to_owned()),
            JsName::new("smallvec$from_heap".to_owned()),
            JsName::new("smallvec$try_grow".to_owned()),
        ]);
        table.insert(JsName::new("entry".to_owned()), entry_item);
        funcs.insert(JsName::new("entry".to_owned()), Ok(entry_fn));

        let mut insert_fn = |name: &str, dp: &str, refs: &[&str], f: Func| {
            let mut item = make_item(
                name,
                dp,
                ItemKind::Fn,
                false,
                AllocatorProvider::Default,
                Some(interns.clone()),
                BodySemantic::Ordinary,
            );
            item.refs
                .extend(refs.iter().map(|r| JsName::new((*r).to_owned())));
            let js = JsName::new(name.to_owned());
            table.insert(js.clone(), item);
            funcs.insert(js, Ok(f));
        };
        insert_fn(
            "smallvec$from_inline",
            "smallvec::from_inline",
            &[],
            from_inline_fn,
        );
        insert_fn(
            "smallvec$from_heap",
            "smallvec::from_heap",
            &["_RNvCs1_7___rustc12___rust_alloc"],
            from_heap_fn,
        );
        insert_fn(
            "smallvec$try_grow",
            "smallvec::try_grow",
            &[
                "_RNvCs1_7___rustc14___rust_realloc",
                "_RNvCs1_7___rustc14___rust_dealloc",
            ],
            try_grow_fn,
        );
        for (sym, dp) in [
            ("_RNvCs1_7___rustc12___rust_alloc", "__rustc::__rust_alloc"),
            (
                "_RNvCs1_7___rustc14___rust_realloc",
                "__rustc::__rust_realloc",
            ),
            (
                "_RNvCs1_7___rustc14___rust_dealloc",
                "__rustc::__rust_dealloc",
            ),
        ] {
            let item = make_item(
                sym,
                dp,
                ItemKind::Alloc,
                false,
                AllocatorProvider::Default,
                None,
                BodySemantic::Ordinary,
            );
            table.insert(JsName::new(sym.to_owned()), item);
        }

        let speed_opts = crate::opts::Opts::default()
            .with_optimized()
            .with_profile(Some(Profile::ReleaseSpeed));
        analyze_reachable(
            &table,
            &funcs,
            &BTreeMap::new(),
            &speed_opts,
            ByteViewPlan::RawByteDerefs,
        )
    };

    let ok_plan = run(Case::ValidTryGrow);
    assert!(
        ok_plan.typed_heap_enabled()
            && !ok_plan.non_rc_raw_alloc_reachable()
            && ok_plan.native_vec_enabled(),
        "AdtKind::Union SmallVec::try_grow must preserve Unregistered typed_heap and native_vec, got {ok_plan:?}"
    );

    for bad in [
        Case::UnknownPtrIntoUnionHeap,
        Case::MutableEscapeHeapPtr,
        Case::InactiveUnionFieldPun,
    ] {
        let bad_plan = run(bad);
        assert!(
            !bad_plan.typed_heap_enabled() && bad_plan.non_rc_raw_alloc_reachable(),
            "AdtKind::Union isolation MUST fail closed for {bad:?}, got {bad_plan:?}"
        );
    }
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "six-case Tier-A isolation fixture testing single-pred params, 0-arg const folding, predicate-correlated callees, and local immutable enum forwarding"
)]
fn tier_a_isolation_enum_single_pred_correlated_callee_and_local_enum_forwarding() {
    #[derive(Clone, Copy, Debug)]
    enum Case {
        Valid,
        MutationBeforeCall,
        MutationInsideCalleeBeforeCheck,
        ImpureSizeCallee,
        MutatedOptionTemp,
        ContradictingPredicate,
    }

    let run = |case: Case| -> HeapPlan {
        let mut interns = Interns::new();
        let unit_ty = TypeId(1);
        let u8_ty = TypeId(2);
        let u32_ty = TypeId(3);
        let usize_ty = TypeId(4);
        let bool_ty = TypeId(5);
        let ptr_u8_ty = TypeId(6);
        let inline_arr_ty = TypeId(7);
        let enum_data_ty = TypeId(8);
        let sv_ty = TypeId(9);
        let ref_mut_sv_ty = TypeId(10);
        let ref_mut_usize_ty = TypeId(11);
        let triple_tup_ty = TypeId(12);
        let opt_ptr_ty = TypeId(13);
        let res_ptr_ty = TypeId(14);
        let ptr_arr_ty = TypeId(15);

        let enum_data_def = DefinitionId {
            crate_id: 12,
            local_hash: 81,
        };
        let sv_def = DefinitionId {
            crate_id: 12,
            local_hash: 82,
        };
        let opt_def = DefinitionId {
            crate_id: 12,
            local_hash: 83,
        };
        let res_def = DefinitionId {
            crate_id: 12,
            local_hash: 84,
        };

        let k_sv_data = interns.intern_str("SmallVecData");
        let k_inline = interns.intern_str("Inline");
        let k_heap = interns.intern_str("Heap");
        let k_sv = interns.intern_str("SmallVec");
        let k_cap = interns.intern_str("capacity");
        let k_data = interns.intern_str("data");
        let k_none = interns.intern_str("None");
        let k_some = interns.intern_str("Some");
        let k_ok = interns.intern_str("Ok");
        let k_err = interns.intern_str("Err");

        let sym_alloc = interns.intern_str("_RNvCs1_7___rustc12___rust_alloc");
        let sym_realloc = interns.intern_str("_RNvCs1_7___rustc14___rust_realloc");
        let sym_dealloc = interns.intern_str("_RNvCs1_7___rustc14___rust_dealloc");
        let sym_size = interns.intern_str("smallvec$array_size");
        let sym_triple_mut = interns.intern_str("smallvec$triple_mut");
        let sym_deallocate = interns.intern_str("smallvec$deallocate");
        let sym_try_grow = interns.intern_str("smallvec$try_grow");
        let sym_other_opt = interns.intern_str("app$other_option_user");
        let sym_ext_impure = interns.intern_str("app$impure_hook");

        interns
            .types
            .insert(make_desc(1, TypeKind::Tuple(Vec::new()), 0, false));
        interns.types.insert(make_desc(
            2,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W8,
            },
            1,
            false,
        ));
        interns.types.insert(make_desc(
            3,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            4,
            false,
        ));
        interns.types.insert(make_desc(
            4,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            4,
            false,
        ));
        interns.types.insert(make_desc(5, TypeKind::Bool, 1, false));
        interns.types.insert(make_ptr_desc(6, u8_ty, true, true));
        interns.types.insert(make_desc(
            7,
            TypeKind::Array {
                element: u32_ty,
                length: 8,
            },
            32,
            true,
        ));
        interns.types.insert(make_desc(
            8,
            TypeKind::Adt {
                def: enum_data_def,
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Enum {
                    variants: IndexVec::from(vec![
                        VariantDescriptor {
                            name: k_inline,
                            logical_discr: 0,
                            fields: IndexVec::from(vec![FieldDescriptor {
                                key: FieldKey::Index(0),
                                ty: inline_arr_ty,
                                offset: 0,
                            }]),
                        },
                        VariantDescriptor {
                            name: k_heap,
                            logical_discr: 1,
                            fields: IndexVec::from(vec![
                                FieldDescriptor {
                                    key: FieldKey::Index(0),
                                    ty: ptr_u8_ty,
                                    offset: 0,
                                },
                                FieldDescriptor {
                                    key: FieldKey::Index(1),
                                    ty: usize_ty,
                                    offset: 4,
                                },
                            ]),
                        },
                    ]),
                    tag_layout: EnumTagLayout::None,
                    result_ok_variant: None,
                    tag_key: Some(k_sv_data),
                    meta: EnumMeta::default(),
                },
            },
            36,
            true,
        ));
        interns.types.insert(make_desc(
            9,
            TypeKind::Adt {
                def: sv_def,
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: k_sv,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(k_cap),
                            ty: usize_ty,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(k_data),
                            ty: enum_data_ty,
                            offset: 4,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            40,
            true,
        ));
        interns.types.insert(make_ptr_desc(10, sv_ty, false, true));
        interns
            .types
            .insert(make_ptr_desc(11, usize_ty, false, true));
        let mut triple_desc = make_desc(
            12,
            TypeKind::Tuple(vec![ptr_u8_ty, ref_mut_usize_ty, usize_ty]),
            12,
            true,
        );
        triple_desc.js.shape = JsShape::PositionalFields(IndexVec::from(vec![
            FieldDescriptor {
                key: FieldKey::Index(0),
                ty: ptr_u8_ty,
                offset: 0,
            },
            FieldDescriptor {
                key: FieldKey::Index(1),
                ty: ref_mut_usize_ty,
                offset: 4,
            },
            FieldDescriptor {
                key: FieldKey::Index(2),
                ty: usize_ty,
                offset: 8,
            },
        ]));
        interns.types.insert(triple_desc);
        interns.types.insert(make_desc(
            13,
            TypeKind::Adt {
                def: opt_def,
                args: vec![ptr_u8_ty],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Enum {
                    variants: IndexVec::from(vec![
                        VariantDescriptor {
                            name: k_none,
                            logical_discr: 0,
                            fields: IndexVec::new(),
                        },
                        VariantDescriptor {
                            name: k_some,
                            logical_discr: 1,
                            fields: IndexVec::from(vec![FieldDescriptor {
                                key: FieldKey::Index(0),
                                ty: ptr_u8_ty,
                                offset: 0,
                            }]),
                        },
                    ]),
                    tag_layout: EnumTagLayout::None,
                    result_ok_variant: None,
                    tag_key: Some(k_some),
                    meta: EnumMeta::default(),
                },
            },
            8,
            true,
        ));
        interns.types.insert(make_desc(
            14,
            TypeKind::Adt {
                def: res_def,
                args: vec![ptr_u8_ty, unit_ty],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Enum {
                    variants: IndexVec::from(vec![
                        VariantDescriptor {
                            name: k_ok,
                            logical_discr: 0,
                            fields: IndexVec::from(vec![FieldDescriptor {
                                key: FieldKey::Index(0),
                                ty: ptr_u8_ty,
                                offset: 0,
                            }]),
                        },
                        VariantDescriptor {
                            name: k_err,
                            logical_discr: 1,
                            fields: IndexVec::from(vec![FieldDescriptor {
                                key: FieldKey::Index(0),
                                ty: unit_ty,
                                offset: 0,
                            }]),
                        },
                    ]),
                    tag_layout: EnumTagLayout::None,
                    result_ok_variant: Some(VariantIdx(0)),
                    tag_key: Some(k_ok),
                    meta: EnumMeta::default(),
                },
            },
            8,
            true,
        ));
        interns
            .types
            .insert(make_ptr_desc(15, inline_arr_ty, true, true));

        let vd = |ty| ValueDef {
            ty,
            origin: OriginId(0),
            carrier: Carrier::Baseline,
        };
        let mk_op = |result: Option<u32>, kind: OpKind| Op {
            result: result.map(ValueId),
            kind,
            origin: OriginId(0),
        };
        let direct_call =
            |result: Option<u32>, crate_id: u64, local_hash: u64, link_name, args: Vec<ValueId>| {
                mk_op(
                    result,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: ItemId {
                                definition: DefinitionId {
                                    crate_id,
                                    local_hash,
                                },
                                instantiation: 1,
                            },
                            link_name,
                        },
                        args,
                        semantic: CallSemantic::Ordinary,
                        track_caller: CallerLocation::None,
                    },
                )
            };
        let foreign_call = |result: Option<u32>, local_hash: u64, symbol, args: Vec<ValueId>| {
            mk_op(
                result,
                OpKind::Call {
                    callee: RCallee::Foreign {
                        definition: DefinitionId {
                            crate_id: 3,
                            local_hash,
                        },
                        symbol,
                    },
                    args,
                    semantic: CallSemantic::Ordinary,
                    track_caller: CallerLocation::None,
                },
            )
        };

        // 1. `smallvec$array_size() -> usize`: returns constant 8 (or executes impure foreign call).
        let mut size_ops = Vec::new();
        if matches!(case, Case::ImpureSizeCallee) {
            size_ops.push(foreign_call(None, 99, sym_ext_impure, Vec::new()));
        }
        size_ops.push(mk_op(
            Some(0),
            OpKind::Const(ConstTree::Scalar {
                bits: 8,
                width: IntWidth::W32,
            }),
        ));
        let mut size_fn = empty_func(10, size_ops, vec![vd(usize_ty)]);
        size_fn.sig.result = usize_ty;
        size_fn.blocks[RBlockId(0)].term = RTerm::Return(Some(ValueId(0)));

        // 2. `smallvec$deallocate(ptr: *mut u8, cap: usize)`: forwards `ptr` to `__rust_dealloc`.
        let mut deallocate_fn = empty_func(
            11,
            vec![
                mk_op(
                    Some(2),
                    OpKind::Const(ConstTree::Scalar {
                        bits: 4,
                        width: IntWidth::W32,
                    }),
                ),
                foreign_call(
                    None,
                    3,
                    sym_dealloc,
                    vec![ValueId(0), ValueId(1), ValueId(2)],
                ),
            ],
            vec![vd(ptr_u8_ty), vd(usize_ty), vd(usize_ty)],
        );
        *deallocate_fn.params_mut() = vec![ValueId(0), ValueId(1)];
        deallocate_fn.sig.arguments = vec![ptr_u8_ty, usize_ty];

        // 3. `smallvec$triple_mut(self: &mut SmallVec) -> (*mut u8, &mut usize, usize)`:
        //    Checks `(*p0).0 > size()`:
        //      - true (bb1): returns `(Field(Field(*p0, 1), Some(1), 0), &mut len, cap)` -> Heap field!
        //      - false (bb3): returns `(RawView(*p0.data.Inline.0) as *mut u8, &mut cap, 8)` -> Top!
        let mut tm_bb0_ops = Vec::new();
        let mut tm_vals = vec![
            vd(ref_mut_sv_ty),    // 0: param self
            vd(sv_ty),            // 1: *p0
            vd(usize_ty),         // 2: (*p0).0
            vd(usize_ty),         // 3: Call(size)
            vd(bool_ty),          // 4: (*p0).0 > 8
            vd(sv_ty),            // 5: *p0 (heap branch)
            vd(enum_data_ty),     // 6: (*p0).1
            vd(ptr_u8_ty),        // 7: Enum(SmallVecData, 1, 0)
            vd(ref_mut_usize_ty), // 8: &mut heap.1
            vd(triple_tup_ty),    // 9: heap tuple
            vd(ptr_arr_ty),       // 10: RawView inline
            vd(ptr_u8_ty),        // 11: Transmute inline ptr
            vd(ref_mut_usize_ty), // 12: &mut cap
            vd(triple_tup_ty),    // 13: inline tuple
            vd(triple_tup_ty),    // 14: merge param
        ];
        if matches!(case, Case::MutationInsideCalleeBeforeCheck) {
            tm_vals.push(vd(ref_mut_usize_ty)); // 15
            tm_vals.push(vd(usize_ty)); // 16
            tm_bb0_ops.extend([
                mk_op(
                    Some(15),
                    OpKind::BorrowView {
                        root: Root::Value(ValueId(0)),
                        path: vec![
                            Proj::Deref,
                            Proj::Field {
                                field: 0,
                                ty: usize_ty,
                            },
                        ],
                        mutable: true,
                    },
                ),
                mk_op(
                    Some(16),
                    OpKind::Const(ConstTree::Scalar {
                        bits: 0,
                        width: IntWidth::W32,
                    }),
                ),
                mk_op(
                    None,
                    OpKind::StoreThrough {
                        ptr: ValueId(15),
                        v: ValueId(16),
                    },
                ),
            ]);
        }
        tm_bb0_ops.extend([
            mk_op(Some(1), OpKind::Deref(ValueId(0))),
            mk_op(
                Some(2),
                OpKind::Field {
                    base: ValueId(1),
                    variant: None,
                    field: 0,
                },
            ),
            direct_call(Some(3), 12, 10, sym_size, Vec::new()),
            mk_op(
                Some(4),
                OpKind::Binary {
                    op: BinaryOp::Gt,
                    l: ValueId(2),
                    r: ValueId(3),
                    ty: usize_ty,
                },
            ),
        ]);
        let mut triple_mut_fn = empty_func(12, Vec::new(), tm_vals);
        triple_mut_fn.sig.arguments = vec![ref_mut_sv_ty];
        triple_mut_fn.sig.result = triple_tup_ty;
        triple_mut_fn.blocks = IndexVec::from(vec![
            RBlock {
                params: vec![ValueId(0)],
                plain_ops: tm_bb0_ops,
                term: RTerm::Switch {
                    scrut: ValueId(4),
                    scrut_ty: bool_ty,
                    cases: vec![mires_jir_ssa::repr::SwitchCase::bare(0, RBlockId(2))],
                    default: BlockTarget::bare(RBlockId(1)),
                },
            },
            // bb1: spilled == true (Heap branch)
            RBlock {
                params: Vec::new(),
                plain_ops: vec![
                    mk_op(Some(5), OpKind::Deref(ValueId(0))),
                    mk_op(
                        Some(6),
                        OpKind::Field {
                            base: ValueId(5),
                            variant: None,
                            field: 1,
                        },
                    ),
                    mk_op(
                        Some(7),
                        OpKind::Field {
                            base: ValueId(6),
                            variant: Some(1),
                            field: 0,
                        },
                    ),
                    mk_op(
                        Some(8),
                        OpKind::BorrowView {
                            root: Root::Value(ValueId(0)),
                            path: vec![
                                Proj::Deref,
                                Proj::Field {
                                    field: 1,
                                    ty: enum_data_ty,
                                },
                                Proj::Downcast { variant: 1 },
                                Proj::Field {
                                    field: 1,
                                    ty: usize_ty,
                                },
                            ],
                            mutable: true,
                        },
                    ),
                    mk_op(
                        Some(9),
                        OpKind::Aggregate {
                            ty: triple_tup_ty,
                            variant: 0,
                            active_field: None,
                            fields: vec![ValueId(7), ValueId(8), ValueId(2)],
                        },
                    ),
                ],
                term: RTerm::Goto(BlockTarget::new(RBlockId(3), vec![ValueId(9)])),
            },
            // bb2: spilled == false (Inline branch -> RawView -> Top)
            RBlock {
                params: Vec::new(),
                plain_ops: vec![
                    mk_op(
                        Some(10),
                        OpKind::RawView {
                            root: Root::Value(ValueId(0)),
                            path: vec![
                                Proj::Deref,
                                Proj::Field {
                                    field: 1,
                                    ty: enum_data_ty,
                                },
                                Proj::Downcast { variant: 0 },
                                Proj::Field {
                                    field: 0,
                                    ty: inline_arr_ty,
                                },
                            ],
                            mutable: true,
                        },
                    ),
                    mk_op(
                        Some(11),
                        OpKind::Cast {
                            kind: CastKind::Transmute,
                            v: ValueId(10),
                            from: ptr_arr_ty,
                            to: ptr_u8_ty,
                        },
                    ),
                    mk_op(
                        Some(12),
                        OpKind::BorrowView {
                            root: Root::Value(ValueId(0)),
                            path: vec![
                                Proj::Deref,
                                Proj::Field {
                                    field: 0,
                                    ty: usize_ty,
                                },
                            ],
                            mutable: true,
                        },
                    ),
                    mk_op(
                        Some(13),
                        OpKind::Aggregate {
                            ty: triple_tup_ty,
                            variant: 0,
                            active_field: None,
                            fields: vec![ValueId(11), ValueId(12), ValueId(3)],
                        },
                    ),
                ],
                term: RTerm::Goto(BlockTarget::new(RBlockId(3), vec![ValueId(13)])),
            },
            // bb3: return join
            RBlock {
                params: vec![ValueId(14)],
                plain_ops: Vec::new(),
                term: RTerm::Return(Some(ValueId(14))),
            },
        ]);

        // 4. `smallvec$try_grow(sv: &mut SmallVec, new_cap: usize, ext_ptr: *mut u8)`:
        //    - bb0: computes `v3 = (*v0).0`, `v4 = Call(size)`, `v5 = v3 > v4`, `v6 = !v5`,
        //      (optional mutation in `MutationBeforeCall`), `v7 = Call(triple_mut, [v0])`,
        //      `v8 = Field(v7, 0)`, `Goto(bb1, [v6, v8])`.
        //    - bb1 (single-pred block params `[v9, v10]`): `Switch(v9) { 0 -> bb2, default -> bb3 }`
        //      (or inverted in `ContradictingPredicate`).
        //    - bb2 (heap path): calls BOTH `__rust_realloc(v10, ...)` AND `deallocate(v10, new_cap)`,
        //      wraps realloc result through local `Option::Some` -> `Field(Some(1), 0)` ->
        //      `Result::Ok` -> `Field(Some(0), 0)` and stores into `SmallVecData::Heap`.
        //    - bb3: `__rust_alloc`, wraps through `Option::Some` -> `Result::Ok` -> `SmallVecData::Heap`.
        let mut tg_bb0_ops = vec![
            mk_op(Some(3), OpKind::Deref(ValueId(0))),
            mk_op(
                Some(4),
                OpKind::Field {
                    base: ValueId(3),
                    variant: None,
                    field: 0,
                },
            ),
            direct_call(Some(5), 12, 10, sym_size, Vec::new()),
            mk_op(
                Some(6),
                OpKind::Binary {
                    op: BinaryOp::Gt,
                    l: ValueId(4),
                    r: ValueId(5),
                    ty: usize_ty,
                },
            ),
            mk_op(
                Some(7),
                OpKind::Unary {
                    op: mires_object::jir::semantic::UnaryOp::Not,
                    v: ValueId(6),
                    ty: bool_ty,
                },
            ),
        ];
        let mut tg_vals = vec![
            vd(ref_mut_sv_ty), // 0: sv
            vd(usize_ty),      // 1: new_cap
            vd(ptr_u8_ty),     // 2: ext_ptr (unused in valid case)
            vd(sv_ty),         // 3: *sv
            vd(usize_ty),      // 4: (*sv).0
            vd(usize_ty),      // 5: size()
            vd(bool_ty),       // 6: (*sv).0 > 8
            vd(bool_ty),       // 7: !spilled
            vd(triple_tup_ty), // 8: triple_mut(sv)
            vd(ptr_u8_ty),     // 9: triple.0
            vd(bool_ty),       // 10: bb1 param (!spilled)
            vd(ptr_u8_ty),     // 11: bb1 param (ptr)
            vd(usize_ty),      // 12: const 4 (align)
            vd(ptr_u8_ty),     // 13: realloc result
            vd(opt_ptr_ty),    // 14: Option::Some(realloc)
            vd(ptr_u8_ty),     // 15: Field(Some, 0)
            vd(res_ptr_ty),    // 16: Result::Ok(v15)
            vd(ptr_u8_ty),     // 17: Field(Ok, 0)
            vd(enum_data_ty),  // 18: SmallVecData::Heap(v17, new_cap)
            vd(ptr_u8_ty),     // 19: alloc result in bb3
        ];
        if matches!(case, Case::MutationBeforeCall) {
            tg_vals.push(vd(ref_mut_usize_ty)); // 20
            tg_vals.push(vd(usize_ty)); // 21
            tg_bb0_ops.extend([
                mk_op(
                    Some(20),
                    OpKind::BorrowView {
                        root: Root::Value(ValueId(0)),
                        path: vec![
                            Proj::Deref,
                            Proj::Field {
                                field: 0,
                                ty: usize_ty,
                            },
                        ],
                        mutable: true,
                    },
                ),
                mk_op(
                    Some(21),
                    OpKind::Const(ConstTree::Scalar {
                        bits: 0,
                        width: IntWidth::W32,
                    }),
                ),
                mk_op(
                    None,
                    OpKind::StoreThrough {
                        ptr: ValueId(20),
                        v: ValueId(21),
                    },
                ),
            ]);
        }
        tg_bb0_ops.extend([
            direct_call(Some(8), 12, 12, sym_triple_mut, vec![ValueId(0)]),
            mk_op(
                Some(9),
                OpKind::Field {
                    base: ValueId(8),
                    variant: None,
                    field: 0,
                },
            ),
        ]);

        let mut tg_bb2_ops = vec![
            mk_op(
                Some(12),
                OpKind::Const(ConstTree::Scalar {
                    bits: 4,
                    width: IntWidth::W32,
                }),
            ),
            foreign_call(
                Some(13),
                2,
                sym_realloc,
                vec![ValueId(11), ValueId(1), ValueId(12), ValueId(1)],
            ),
            direct_call(None, 12, 11, sym_deallocate, vec![ValueId(11), ValueId(1)]),
            mk_op(
                Some(14),
                OpKind::Aggregate {
                    ty: opt_ptr_ty,
                    variant: 1,
                    active_field: None,
                    fields: vec![ValueId(13)],
                },
            ),
        ];
        if matches!(case, Case::MutatedOptionTemp) {
            // Mutate the local `Option` temporary via `SetField` so forwarding MUST fail closed
            // and fall back to `Enum(Option, 1, 0)` (which fails audit due to `other_option_user`).
            tg_bb2_ops.push(mk_op(
                None,
                OpKind::SetField {
                    base: ValueId(14),
                    variant: Some(1),
                    field: 0,
                    v: ValueId(13),
                },
            ));
        }
        tg_bb2_ops.extend([
            mk_op(
                Some(15),
                OpKind::Field {
                    base: ValueId(14),
                    variant: Some(1),
                    field: 0,
                },
            ),
            mk_op(
                Some(16),
                OpKind::Aggregate {
                    ty: res_ptr_ty,
                    variant: 0,
                    active_field: None,
                    fields: vec![ValueId(15)],
                },
            ),
            mk_op(
                Some(17),
                OpKind::Field {
                    base: ValueId(16),
                    variant: Some(0),
                    field: 0,
                },
            ),
            mk_op(
                Some(18),
                OpKind::Aggregate {
                    ty: enum_data_ty,
                    variant: 1,
                    active_field: None,
                    fields: vec![ValueId(17), ValueId(1)],
                },
            ),
        ]);

        let (case_val, case_target, default_target) =
            if matches!(case, Case::ContradictingPredicate) {
                // Branch on `v10 == true` (i.e. `!spilled == true` -> inline!) into realloc sink.
                (1u128, RBlockId(2), RBlockId(3))
            } else {
                // Branch on `v10 == false` (i.e. `spilled == true` -> heap!) into realloc/dealloc sinks.
                (0u128, RBlockId(2), RBlockId(3))
            };

        let mut try_grow_fn = empty_func(13, Vec::new(), tg_vals);
        try_grow_fn.sig.arguments = vec![ref_mut_sv_ty, usize_ty, ptr_u8_ty];
        try_grow_fn.blocks = IndexVec::from(vec![
            RBlock {
                params: vec![ValueId(0), ValueId(1), ValueId(2)],
                plain_ops: tg_bb0_ops,
                term: RTerm::Goto(BlockTarget::new(RBlockId(1), vec![ValueId(7), ValueId(9)])),
            },
            // bb1: single-pred join block carrying `v10 = !spilled`, `v11 = triple.0`.
            RBlock {
                params: vec![ValueId(10), ValueId(11)],
                plain_ops: Vec::new(),
                term: RTerm::Switch {
                    scrut: ValueId(10),
                    scrut_ty: bool_ty,
                    cases: vec![mires_jir_ssa::repr::SwitchCase::bare(case_val, case_target)],
                    default: BlockTarget::bare(default_target),
                },
            },
            // bb2: realloc + deallocate wrapper + Option/Result wrap-unwrap into SmallVecData::Heap.
            RBlock {
                params: Vec::new(),
                plain_ops: tg_bb2_ops,
                term: RTerm::Return(None),
            },
            // bb3: fresh __rust_alloc path.
            RBlock {
                params: Vec::new(),
                plain_ops: vec![foreign_call(
                    Some(19),
                    1,
                    sym_alloc,
                    vec![ValueId(1), ValueId(1)],
                )],
                term: RTerm::Return(None),
            },
        ]);

        // 5. Unrelated function putting an untrusted external pointer into `Option::Some` and
        //    `Result::Ok` — proves local `Option`/`Result` temporaries in `try_grow` did NOT leak
        //    into `audit_isolated_raw_fields`!
        let mut other_opt_fn = empty_func(
            14,
            vec![
                mk_op(
                    Some(1),
                    OpKind::Aggregate {
                        ty: opt_ptr_ty,
                        variant: 1,
                        active_field: None,
                        fields: vec![ValueId(0)],
                    },
                ),
                mk_op(
                    Some(2),
                    OpKind::Aggregate {
                        ty: res_ptr_ty,
                        variant: 0,
                        active_field: None,
                        fields: vec![ValueId(0)],
                    },
                ),
            ],
            vec![vd(ptr_u8_ty), vd(opt_ptr_ty), vd(res_ptr_ty)],
        );
        *other_opt_fn.params_mut() = vec![ValueId(0)];
        other_opt_fn.sig.arguments = vec![ptr_u8_ty];

        // 6. Entry calls `try_grow` and `other_option_user`.
        let mut entry_fn = empty_func(
            0,
            vec![
                mk_op(
                    Some(3),
                    OpKind::Const(ConstTree::Scalar {
                        bits: 16,
                        width: IntWidth::W32,
                    }),
                ),
                mk_op(
                    Some(4),
                    OpKind::Aggregate {
                        ty: enum_data_ty,
                        variant: 0,
                        active_field: None,
                        fields: vec![ValueId(0)],
                    },
                ),
                mk_op(
                    Some(5),
                    OpKind::Aggregate {
                        ty: sv_ty,
                        variant: 0,
                        active_field: None,
                        fields: vec![ValueId(3), ValueId(4)],
                    },
                ),
                mk_op(
                    Some(6),
                    OpKind::BorrowView {
                        root: Root::Value(ValueId(5)),
                        path: Vec::new(),
                        mutable: true,
                    },
                ),
                direct_call(
                    None,
                    12,
                    13,
                    sym_try_grow,
                    vec![ValueId(6), ValueId(3), ValueId(1)],
                ),
                direct_call(None, 12, 14, sym_other_opt, vec![ValueId(1)]),
            ],
            vec![
                vd(inline_arr_ty), // 0
                vd(ptr_u8_ty),     // 1
                vd(usize_ty),      // 2
                vd(usize_ty),      // 3
                vd(enum_data_ty),  // 4
                vd(sv_ty),         // 5
                vd(ref_mut_sv_ty), // 6
            ],
        );
        *entry_fn.params_mut() = vec![ValueId(0), ValueId(1), ValueId(2)];
        entry_fn.sig.arguments = vec![inline_arr_ty, ptr_u8_ty, usize_ty];

        let mut table = BTreeMap::new();
        let mut funcs = BTreeMap::new();
        let mut entry_item = make_item(
            "entry",
            "app::entry",
            ItemKind::Fn,
            true,
            AllocatorProvider::Default,
            Some(interns.clone()),
            BodySemantic::Ordinary,
        );
        entry_item.refs.extend([
            JsName::new("smallvec$try_grow".to_owned()),
            JsName::new("app$other_option_user".to_owned()),
        ]);
        table.insert(JsName::new("entry".to_owned()), entry_item);
        funcs.insert(JsName::new("entry".to_owned()), Ok(entry_fn));

        let mut insert_fn = |name: &str, dp: &str, refs: &[&str], f: Func| {
            let mut item = make_item(
                name,
                dp,
                ItemKind::Fn,
                false,
                AllocatorProvider::Default,
                Some(interns.clone()),
                BodySemantic::Ordinary,
            );
            item.refs
                .extend(refs.iter().map(|r| JsName::new((*r).to_owned())));
            let js = JsName::new(name.to_owned());
            table.insert(js.clone(), item);
            funcs.insert(js, Ok(f));
        };
        insert_fn("smallvec$array_size", "smallvec::Array::size", &[], size_fn);
        insert_fn(
            "smallvec$deallocate",
            "smallvec::deallocate",
            &["_RNvCs1_7___rustc14___rust_dealloc"],
            deallocate_fn,
        );
        insert_fn(
            "smallvec$triple_mut",
            "smallvec::SmallVec::triple_mut",
            &["smallvec$array_size"],
            triple_mut_fn,
        );
        insert_fn(
            "smallvec$try_grow",
            "smallvec::SmallVec::try_grow",
            &[
                "smallvec$array_size",
                "smallvec$triple_mut",
                "smallvec$deallocate",
                "_RNvCs1_7___rustc12___rust_alloc",
                "_RNvCs1_7___rustc14___rust_realloc",
            ],
            try_grow_fn,
        );
        insert_fn(
            "app$other_option_user",
            "app::other_option_user",
            &[],
            other_opt_fn,
        );
        for (sym, dp) in [
            ("_RNvCs1_7___rustc12___rust_alloc", "__rustc::__rust_alloc"),
            (
                "_RNvCs1_7___rustc14___rust_realloc",
                "__rustc::__rust_realloc",
            ),
            (
                "_RNvCs1_7___rustc14___rust_dealloc",
                "__rustc::__rust_dealloc",
            ),
        ] {
            let item = make_item(
                sym,
                dp,
                ItemKind::Alloc,
                false,
                AllocatorProvider::Default,
                None,
                BodySemantic::Ordinary,
            );
            table.insert(JsName::new(sym.to_owned()), item);
        }

        let speed_opts = crate::opts::Opts::default()
            .with_optimized()
            .with_profile(Some(Profile::ReleaseSpeed));
        analyze_reachable(
            &table,
            &funcs,
            &BTreeMap::new(),
            &speed_opts,
            ByteViewPlan::RawByteDerefs,
        )
    };

    let ok_plan = run(Case::Valid);
    assert!(
        ok_plan.typed_heap_enabled()
            && !ok_plan.non_rc_raw_alloc_reachable()
            && ok_plan.native_vec_enabled(),
        "Enum SmallVec::try_grow with single-pred params, 0-arg const size(), correlated triple_mut, and local Option/Result temps must preserve Tier-A, got {ok_plan:?}"
    );

    for bad in [
        Case::MutationBeforeCall,
        Case::MutationInsideCalleeBeforeCheck,
        Case::ImpureSizeCallee,
        Case::MutatedOptionTemp,
        Case::ContradictingPredicate,
    ] {
        let bad_plan = run(bad);
        assert!(
            !bad_plan.typed_heap_enabled() && bad_plan.non_rc_raw_alloc_reachable(),
            "Enum SmallVec isolation MUST fail closed for {bad:?}, got {bad_plan:?}"
        );
    }
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "models post-inline SmallVec::try_grow with distinct structural predicate ValueIds plus adversarial fail-closed cases"
)]
fn tier_a_isolation_inlined_structural_predicate_equivalence_and_fail_closed() {
    #[derive(Clone, Copy, Debug)]
    enum Case {
        /// Caller loads `(*v0).0 > 8` (`v4`) before inlined `triple_mut` re-loads `(*v0).0 > 8`
        /// (`v8`) with no mutation in between; sink checks `!v4 == false`.
        ValidCallerBeforeInlined,
        /// Inlined `triple_mut` loads `(*v0).0 > 8` first, then outer switch re-loads `(*v0).0 > 8`
        /// later with no mutation in between.
        ValidInlinedBeforeCaller,
        /// Single `Deref(v0)` feeds both `(*v0).0 <= 8` and `(*v0).0 > 8` (distinct `ValueId`s).
        ValidSameDerefOppositeCmp,
        /// A `StoreThrough` mutates `*v0` between caller's load and inlined load -> MUST fail closed.
        MutationBetweenLoads,
        /// A `StoreThrough` mutates `*v0` between inlined load and caller's later load -> MUST fail closed.
        MutationBetweenLoadsReverse,
        /// Caller checks `(*v0).0 > 8` while inlined branch checks `(*v0).0 > 4` -> MUST fail closed.
        DifferentConstThreshold,
        /// Caller checks `(*v0).0 > 8` while inlined branch checks `(*v0).2 > 8` -> MUST fail closed.
        DifferentFieldIndex,
        /// Loop backedge carries inline ptr from earlier iteration where `(*v0).0 <= 8` -> MUST fail closed.
        LoopBackedgeNotPruned,
    }

    let run = |case: Case| -> HeapPlan {
        let mut interns = Interns::new();
        let sym_alloc = interns.intern_str("_RNvCs1_7___rustc12___rust_alloc");
        let sym_realloc = interns.intern_str("_RNvCs1_7___rustc14___rust_realloc");
        let sym_try_grow = interns.intern_str("smallvec$inlined_try_grow");
        let k_sv = interns.intern_str("SmallVec");
        let k_cap = interns.intern_str("capacity");
        let k_data = interns.intern_str("data");
        let k_aux = interns.intern_str("aux");
        let k_sv_data = interns.intern_str("SmallVecData");
        let k_inline = interns.intern_str("Inline");
        let k_heap = interns.intern_str("Heap");

        let u8_ty = TypeId(2);
        let u32_ty = TypeId(3);
        let usize_ty = TypeId(4);
        let bool_ty = TypeId(5);
        let ptr_u8_ty = TypeId(6);
        let inline_arr_ty = TypeId(7);
        let enum_data_ty = TypeId(8);
        let sv_ty = TypeId(9);
        let ref_mut_sv_ty = TypeId(10);
        let ref_mut_usize_ty = TypeId(11);
        let triple_tup_ty = TypeId(12);
        let ptr_arr_ty = TypeId(13);

        let sv_def = DefinitionId {
            crate_id: 12,
            local_hash: 1001,
        };
        let enum_data_def = DefinitionId {
            crate_id: 12,
            local_hash: 1002,
        };

        interns
            .types
            .insert(make_desc(1, TypeKind::Tuple(Vec::new()), 0, false));
        interns.types.insert(make_desc(
            2,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W8,
            },
            1,
            false,
        ));
        interns.types.insert(make_desc(
            3,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            4,
            false,
        ));
        interns.types.insert(make_desc(
            4,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            4,
            false,
        ));
        interns.types.insert(make_desc(5, TypeKind::Bool, 1, false));
        interns.types.insert(make_ptr_desc(6, u8_ty, true, true));
        interns.types.insert(make_desc(
            7,
            TypeKind::Array {
                element: u32_ty,
                length: 8,
            },
            32,
            true,
        ));
        interns.types.insert(make_desc(
            8,
            TypeKind::Adt {
                def: enum_data_def,
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Enum {
                    variants: IndexVec::from(vec![
                        VariantDescriptor {
                            name: k_inline,
                            logical_discr: 0,
                            fields: IndexVec::from(vec![FieldDescriptor {
                                key: FieldKey::Index(0),
                                ty: inline_arr_ty,
                                offset: 0,
                            }]),
                        },
                        VariantDescriptor {
                            name: k_heap,
                            logical_discr: 1,
                            fields: IndexVec::from(vec![
                                FieldDescriptor {
                                    key: FieldKey::Index(0),
                                    ty: ptr_u8_ty,
                                    offset: 0,
                                },
                                FieldDescriptor {
                                    key: FieldKey::Index(1),
                                    ty: usize_ty,
                                    offset: 4,
                                },
                            ]),
                        },
                    ]),
                    tag_layout: EnumTagLayout::None,
                    result_ok_variant: None,
                    tag_key: Some(k_sv_data),
                    meta: EnumMeta::default(),
                },
            },
            36,
            true,
        ));
        interns.types.insert(make_desc(
            9,
            TypeKind::Adt {
                def: sv_def,
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: k_sv,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(k_cap),
                            ty: usize_ty,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(k_data),
                            ty: enum_data_ty,
                            offset: 4,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(k_aux),
                            ty: usize_ty,
                            offset: 40,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            44,
            true,
        ));
        interns.types.insert(make_ptr_desc(10, sv_ty, false, true));
        interns
            .types
            .insert(make_ptr_desc(11, usize_ty, false, true));
        let mut triple_desc = make_desc(
            12,
            TypeKind::Tuple(vec![ptr_u8_ty, ref_mut_usize_ty, usize_ty]),
            12,
            true,
        );
        triple_desc.js.shape = JsShape::PositionalFields(IndexVec::from(vec![
            FieldDescriptor {
                key: FieldKey::Index(0),
                ty: ptr_u8_ty,
                offset: 0,
            },
            FieldDescriptor {
                key: FieldKey::Index(1),
                ty: ref_mut_usize_ty,
                offset: 4,
            },
            FieldDescriptor {
                key: FieldKey::Index(2),
                ty: usize_ty,
                offset: 8,
            },
        ]));
        interns.types.insert(triple_desc);
        interns
            .types
            .insert(make_ptr_desc(13, inline_arr_ty, true, true));

        let vd = |ty| ValueDef {
            ty,
            origin: OriginId(0),
            carrier: Carrier::Baseline,
        };
        let mk_op = |result: Option<u32>, kind: OpKind| Op {
            result: result.map(ValueId),
            kind,
            origin: OriginId(0),
        };
        let direct_call =
            |result: Option<u32>, crate_id: u64, local_hash: u64, link_name, args: Vec<ValueId>| {
                mk_op(
                    result,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: ItemId {
                                definition: DefinitionId {
                                    crate_id,
                                    local_hash,
                                },
                                instantiation: 1,
                            },
                            link_name,
                        },
                        args,
                        semantic: CallSemantic::Ordinary,
                        track_caller: CallerLocation::None,
                    },
                )
            };
        let foreign_call = |result: Option<u32>, local_hash: u64, symbol, args: Vec<ValueId>| {
            mk_op(
                result,
                OpKind::Call {
                    callee: RCallee::Foreign {
                        definition: DefinitionId {
                            crate_id: 3,
                            local_hash,
                        },
                        symbol,
                    },
                    args,
                    semantic: CallSemantic::Ordinary,
                    track_caller: CallerLocation::None,
                },
            )
        };

        let vals = vec![
            vd(ref_mut_sv_ty),    // 0: self
            vd(usize_ty),         // 1: new_cap
            vd(sv_ty),            // 2: *self (load 1)
            vd(usize_ty),         // 3: (*self).0 (load 1)
            vd(usize_ty),         // 4: Const(8) (load 1)
            vd(bool_ty),          // 5: spilled_1
            vd(bool_ty),          // 6: !spilled_1
            vd(sv_ty),            // 7: *self (load 2)
            vd(usize_ty),         // 8: (*self).field (load 2)
            vd(usize_ty),         // 9: Const(thresh_2) (load 2)
            vd(bool_ty),          // 10: spilled_2
            vd(sv_ty),            // 11: *self (heap branch)
            vd(enum_data_ty),     // 12: (*self).data
            vd(ptr_u8_ty),        // 13: (*self).data.Heap.0
            vd(ref_mut_usize_ty), // 14: &mut (*self).data.Heap.1
            vd(triple_tup_ty),    // 15: heap triple
            vd(ptr_arr_ty),       // 16: inline raw ptr
            vd(ptr_u8_ty),        // 17: inline *mut u8
            vd(ref_mut_usize_ty), // 18: &mut (*self).cap
            vd(triple_tup_ty),    // 19: inline triple
            vd(triple_tup_ty),    // 20: bb_join param (triple)
            vd(ptr_u8_ty),        // 21: triple.0
            vd(usize_ty),         // 22: align=4
            vd(ptr_u8_ty),        // 23: realloc result
            vd(ptr_u8_ty),        // 24: alloc result
            vd(ref_mut_usize_ty), // 25: &mut (*self).cap (for mutation)
            vd(usize_ty),         // 26: Const(16) (for mutation)
            vd(enum_data_ty),     // 27: Heap(alloc_res, new_cap)
            vd(ref_mut_sv_ty),    // 28: unused placeholder / loop cond
            vd(bool_ty),          // 29: loop exit cond
            vd(ptr_u8_ty),        // 30: loop-carried ptr param
        ];

        let mut try_grow_fn = empty_func(13, Vec::new(), vals);
        try_grow_fn.sig.arguments = vec![ref_mut_sv_ty, usize_ty];

        let heap_ops = vec![
            mk_op(Some(11), OpKind::Deref(ValueId(0))),
            mk_op(
                Some(12),
                OpKind::Field {
                    base: ValueId(11),
                    variant: None,
                    field: 1,
                },
            ),
            mk_op(
                Some(13),
                OpKind::Field {
                    base: ValueId(12),
                    variant: Some(1),
                    field: 0,
                },
            ),
            mk_op(
                Some(14),
                OpKind::BorrowView {
                    root: Root::Value(ValueId(0)),
                    path: vec![
                        Proj::Deref,
                        Proj::Field {
                            field: 1,
                            ty: enum_data_ty,
                        },
                        Proj::Downcast { variant: 1 },
                        Proj::Field {
                            field: 1,
                            ty: usize_ty,
                        },
                    ],
                    mutable: true,
                },
            ),
            mk_op(
                Some(15),
                OpKind::Aggregate {
                    ty: triple_tup_ty,
                    variant: 0,
                    active_field: None,
                    fields: vec![ValueId(13), ValueId(14), ValueId(1)],
                },
            ),
        ];
        let inline_ops = vec![
            mk_op(
                Some(16),
                OpKind::RawView {
                    root: Root::Value(ValueId(0)),
                    path: vec![
                        Proj::Deref,
                        Proj::Field {
                            field: 1,
                            ty: enum_data_ty,
                        },
                        Proj::Downcast { variant: 0 },
                        Proj::Field {
                            field: 0,
                            ty: inline_arr_ty,
                        },
                    ],
                    mutable: true,
                },
            ),
            mk_op(
                Some(17),
                OpKind::Cast {
                    kind: CastKind::Transmute,
                    v: ValueId(16),
                    from: ptr_arr_ty,
                    to: ptr_u8_ty,
                },
            ),
            mk_op(
                Some(18),
                OpKind::BorrowView {
                    root: Root::Value(ValueId(0)),
                    path: vec![
                        Proj::Deref,
                        Proj::Field {
                            field: 0,
                            ty: usize_ty,
                        },
                    ],
                    mutable: true,
                },
            ),
            mk_op(
                Some(19),
                OpKind::Aggregate {
                    ty: triple_tup_ty,
                    variant: 0,
                    active_field: None,
                    fields: vec![ValueId(17), ValueId(18), ValueId(1)],
                },
            ),
        ];
        let mutate_cap_ops = || {
            vec![
                mk_op(
                    Some(25),
                    OpKind::BorrowView {
                        root: Root::Value(ValueId(0)),
                        path: vec![
                            Proj::Deref,
                            Proj::Field {
                                field: 0,
                                ty: usize_ty,
                            },
                        ],
                        mutable: true,
                    },
                ),
                mk_op(
                    Some(26),
                    OpKind::Const(ConstTree::Scalar {
                        bits: 16,
                        width: IntWidth::W32,
                    }),
                ),
                mk_op(
                    None,
                    OpKind::StoreThrough {
                        ptr: ValueId(25),
                        v: ValueId(26),
                    },
                ),
            ]
        };

        if matches!(case, Case::LoopBackedgeNotPruned) {
            // bb0: seed loop header bb1 with heap ptr `v13`
            // bb1(v30): load `v5 = (*v0).0 > 8`, `v10 = (*v0).0 > 8` (identical!).
            //   Switch(v10): 0 -> bb2 (sets v30_next = inline_ptr, mutates cap=16, loops to bb1!),
            //                default -> bb3 (realloc(v30)!).
            // Because bb2 -> bb1 is a loop backedge (`bb1` dominates `bb2`), `edge_infeasible`
            // MUST NOT prune bb2 -> bb1 using current-iteration `v5 == true`!
            let bb0_ops = vec![
                mk_op(Some(11), OpKind::Deref(ValueId(0))),
                mk_op(
                    Some(12),
                    OpKind::Field {
                        base: ValueId(11),
                        variant: None,
                        field: 1,
                    },
                ),
                mk_op(
                    Some(13),
                    OpKind::Field {
                        base: ValueId(12),
                        variant: Some(1),
                        field: 0,
                    },
                ),
            ];
            let bb1_ops = vec![
                mk_op(Some(2), OpKind::Deref(ValueId(0))),
                mk_op(
                    Some(3),
                    OpKind::Field {
                        base: ValueId(2),
                        variant: None,
                        field: 0,
                    },
                ),
                mk_op(
                    Some(4),
                    OpKind::Const(ConstTree::Scalar {
                        bits: 8,
                        width: IntWidth::W32,
                    }),
                ),
                mk_op(
                    Some(5),
                    OpKind::Binary {
                        op: BinaryOp::Gt,
                        l: ValueId(3),
                        r: ValueId(4),
                        ty: usize_ty,
                    },
                ),
                mk_op(Some(7), OpKind::Deref(ValueId(0))),
                mk_op(
                    Some(8),
                    OpKind::Field {
                        base: ValueId(7),
                        variant: None,
                        field: 0,
                    },
                ),
                mk_op(
                    Some(9),
                    OpKind::Const(ConstTree::Scalar {
                        bits: 8,
                        width: IntWidth::W32,
                    }),
                ),
                mk_op(
                    Some(10),
                    OpKind::Binary {
                        op: BinaryOp::Gt,
                        l: ValueId(8),
                        r: ValueId(9),
                        ty: usize_ty,
                    },
                ),
            ];
            let mut bb2_ops = vec![
                mk_op(
                    Some(16),
                    OpKind::RawView {
                        root: Root::Value(ValueId(0)),
                        path: vec![
                            Proj::Deref,
                            Proj::Field {
                                field: 1,
                                ty: enum_data_ty,
                            },
                            Proj::Downcast { variant: 0 },
                            Proj::Field {
                                field: 0,
                                ty: inline_arr_ty,
                            },
                        ],
                        mutable: true,
                    },
                ),
                mk_op(
                    Some(17),
                    OpKind::Cast {
                        kind: CastKind::Transmute,
                        v: ValueId(16),
                        from: ptr_arr_ty,
                        to: ptr_u8_ty,
                    },
                ),
            ];
            bb2_ops.extend(mutate_cap_ops());
            let bb3_ops = vec![
                mk_op(
                    Some(22),
                    OpKind::Const(ConstTree::Scalar {
                        bits: 4,
                        width: IntWidth::W32,
                    }),
                ),
                foreign_call(
                    Some(23),
                    2,
                    sym_realloc,
                    vec![ValueId(30), ValueId(1), ValueId(22), ValueId(1)],
                ),
            ];
            try_grow_fn.blocks = IndexVec::from(vec![
                RBlock {
                    params: vec![ValueId(0), ValueId(1)],
                    plain_ops: bb0_ops,
                    term: RTerm::Goto(BlockTarget::new(RBlockId(1), vec![ValueId(13)])),
                },
                RBlock {
                    params: vec![ValueId(30)],
                    plain_ops: bb1_ops,
                    term: RTerm::Switch {
                        scrut: ValueId(10),
                        scrut_ty: bool_ty,
                        cases: vec![mires_jir_ssa::repr::SwitchCase::bare(0, RBlockId(2))],
                        default: BlockTarget::bare(RBlockId(4)),
                    },
                },
                RBlock {
                    params: Vec::new(),
                    plain_ops: bb2_ops,
                    term: RTerm::Goto(BlockTarget::new(RBlockId(1), vec![ValueId(17)])),
                },
                RBlock {
                    params: Vec::new(),
                    plain_ops: bb3_ops,
                    term: RTerm::Return(None),
                },
                // bb4: Switch(v5): default (v5==true) -> bb3 (realloc sink!)
                RBlock {
                    params: Vec::new(),
                    plain_ops: Vec::new(),
                    term: RTerm::Switch {
                        scrut: ValueId(5),
                        scrut_ty: bool_ty,
                        cases: vec![mires_jir_ssa::repr::SwitchCase::bare(0, RBlockId(2))],
                        default: BlockTarget::bare(RBlockId(3)),
                    },
                },
            ]);
        } else if matches!(
            case,
            Case::ValidInlinedBeforeCaller | Case::MutationBetweenLoadsReverse
        ) {
            // Inlined load (`v10 = (*v0).0 > 8`) happens FIRST in bb0 -> (optional mutation in bb0)
            // -> caller load (`v5 = (*v0).0 > 8`, `v6 = !v5`) happens in bb1 -> Switch(v10) ->
            // bb2 (heap) / bb3 (inline) -> bb4(v20) -> Switch(v6): 0 -> bb5 (realloc), default -> bb6 (alloc).
            let mut bb0_ops = vec![
                mk_op(Some(7), OpKind::Deref(ValueId(0))),
                mk_op(
                    Some(8),
                    OpKind::Field {
                        base: ValueId(7),
                        variant: None,
                        field: 0,
                    },
                ),
                mk_op(
                    Some(9),
                    OpKind::Const(ConstTree::Scalar {
                        bits: 8,
                        width: IntWidth::W32,
                    }),
                ),
                mk_op(
                    Some(10),
                    OpKind::Binary {
                        op: BinaryOp::Gt,
                        l: ValueId(8),
                        r: ValueId(9),
                        ty: usize_ty,
                    },
                ),
            ];
            if matches!(case, Case::MutationBetweenLoadsReverse) {
                bb0_ops.extend(mutate_cap_ops());
            }
            let bb1_ops = vec![
                mk_op(Some(2), OpKind::Deref(ValueId(0))),
                mk_op(
                    Some(3),
                    OpKind::Field {
                        base: ValueId(2),
                        variant: None,
                        field: 0,
                    },
                ),
                mk_op(
                    Some(4),
                    OpKind::Const(ConstTree::Scalar {
                        bits: 8,
                        width: IntWidth::W32,
                    }),
                ),
                mk_op(
                    Some(5),
                    OpKind::Binary {
                        op: BinaryOp::Gt,
                        l: ValueId(3),
                        r: ValueId(4),
                        ty: usize_ty,
                    },
                ),
                mk_op(
                    Some(6),
                    OpKind::Unary {
                        op: mires_object::jir::semantic::UnaryOp::Not,
                        v: ValueId(5),
                        ty: bool_ty,
                    },
                ),
            ];
            try_grow_fn.blocks = IndexVec::from(vec![
                RBlock {
                    params: vec![ValueId(0), ValueId(1)],
                    plain_ops: bb0_ops,
                    term: RTerm::Goto(BlockTarget::bare(RBlockId(1))),
                },
                RBlock {
                    params: Vec::new(),
                    plain_ops: bb1_ops,
                    term: RTerm::Switch {
                        scrut: ValueId(10),
                        scrut_ty: bool_ty,
                        cases: vec![mires_jir_ssa::repr::SwitchCase::bare(0, RBlockId(3))],
                        default: BlockTarget::bare(RBlockId(2)),
                    },
                },
                RBlock {
                    params: Vec::new(),
                    plain_ops: heap_ops,
                    term: RTerm::Goto(BlockTarget::new(RBlockId(4), vec![ValueId(15)])),
                },
                RBlock {
                    params: Vec::new(),
                    plain_ops: inline_ops,
                    term: RTerm::Goto(BlockTarget::new(RBlockId(4), vec![ValueId(19)])),
                },
                RBlock {
                    params: vec![ValueId(20)],
                    plain_ops: vec![mk_op(
                        Some(21),
                        OpKind::Field {
                            base: ValueId(20),
                            variant: None,
                            field: 0,
                        },
                    )],
                    term: RTerm::Switch {
                        scrut: ValueId(6),
                        scrut_ty: bool_ty,
                        cases: vec![mires_jir_ssa::repr::SwitchCase::bare(0, RBlockId(5))],
                        default: BlockTarget::bare(RBlockId(6)),
                    },
                },
                RBlock {
                    params: Vec::new(),
                    plain_ops: vec![
                        mk_op(
                            Some(22),
                            OpKind::Const(ConstTree::Scalar {
                                bits: 4,
                                width: IntWidth::W32,
                            }),
                        ),
                        foreign_call(
                            Some(23),
                            2,
                            sym_realloc,
                            vec![ValueId(21), ValueId(1), ValueId(22), ValueId(1)],
                        ),
                    ],
                    term: RTerm::Return(None),
                },
                RBlock {
                    params: Vec::new(),
                    plain_ops: vec![
                        foreign_call(Some(24), 1, sym_alloc, vec![ValueId(1), ValueId(1)]),
                        mk_op(
                            Some(27),
                            OpKind::Aggregate {
                                ty: enum_data_ty,
                                variant: 1,
                                active_field: None,
                                fields: vec![ValueId(24), ValueId(1)],
                            },
                        ),
                    ],
                    term: RTerm::Return(None),
                },
            ]);
        } else {
            // Caller loads `v5 = (*v0).0 > 8`, `v6 = !v5` in bb0 -> Goto bb1 (inlined triple_mut)
            // -> bb1 computes `v10` -> Switch(v10) -> bb2 (heap) / bb3 (inline) -> bb4(v20) ->
            // Switch(v6): 0 -> bb5 (realloc), default -> bb6 (alloc).
            let mut bb0_ops = vec![
                mk_op(Some(2), OpKind::Deref(ValueId(0))),
                mk_op(
                    Some(3),
                    OpKind::Field {
                        base: ValueId(2),
                        variant: None,
                        field: 0,
                    },
                ),
                mk_op(
                    Some(4),
                    OpKind::Const(ConstTree::Scalar {
                        bits: 8,
                        width: IntWidth::W32,
                    }),
                ),
                mk_op(
                    Some(5),
                    OpKind::Binary {
                        op: BinaryOp::Gt,
                        l: ValueId(3),
                        r: ValueId(4),
                        ty: usize_ty,
                    },
                ),
                mk_op(
                    Some(6),
                    OpKind::Unary {
                        op: mires_object::jir::semantic::UnaryOp::Not,
                        v: ValueId(5),
                        ty: bool_ty,
                    },
                ),
            ];
            if matches!(case, Case::MutationBetweenLoads) {
                bb0_ops.extend(mutate_cap_ops());
            }
            let (bb1_ops, inline_on_zero) = if matches!(case, Case::ValidSameDerefOppositeCmp) {
                // Same `Deref` (`v2`), opposite comparison (`(*v0).0 <= 8`): true -> inline!
                (
                    vec![
                        mk_op(
                            Some(8),
                            OpKind::Field {
                                base: ValueId(2),
                                variant: None,
                                field: 0,
                            },
                        ),
                        mk_op(
                            Some(9),
                            OpKind::Const(ConstTree::Scalar {
                                bits: 8,
                                width: IntWidth::W32,
                            }),
                        ),
                        mk_op(
                            Some(10),
                            OpKind::Binary {
                                op: BinaryOp::Le,
                                l: ValueId(8),
                                r: ValueId(9),
                                ty: usize_ty,
                            },
                        ),
                    ],
                    false,
                )
            } else {
                let field_idx = if matches!(case, Case::DifferentFieldIndex) {
                    2
                } else {
                    0
                };
                let thresh = if matches!(case, Case::DifferentConstThreshold) {
                    4
                } else {
                    8
                };
                (
                    vec![
                        mk_op(Some(7), OpKind::Deref(ValueId(0))),
                        mk_op(
                            Some(8),
                            OpKind::Field {
                                base: ValueId(7),
                                variant: None,
                                field: field_idx,
                            },
                        ),
                        mk_op(
                            Some(9),
                            OpKind::Const(ConstTree::Scalar {
                                bits: thresh,
                                width: IntWidth::W32,
                            }),
                        ),
                        mk_op(
                            Some(10),
                            OpKind::Binary {
                                op: BinaryOp::Gt,
                                l: ValueId(8),
                                r: ValueId(9),
                                ty: usize_ty,
                            },
                        ),
                    ],
                    true,
                )
            };
            let (case0_blk, def_blk) = if inline_on_zero {
                (RBlockId(3), RBlockId(2))
            } else {
                (RBlockId(2), RBlockId(3))
            };
            try_grow_fn.blocks = IndexVec::from(vec![
                RBlock {
                    params: vec![ValueId(0), ValueId(1)],
                    plain_ops: bb0_ops,
                    term: RTerm::Goto(BlockTarget::bare(RBlockId(1))),
                },
                RBlock {
                    params: Vec::new(),
                    plain_ops: bb1_ops,
                    term: RTerm::Switch {
                        scrut: ValueId(10),
                        scrut_ty: bool_ty,
                        cases: vec![mires_jir_ssa::repr::SwitchCase::bare(0, case0_blk)],
                        default: BlockTarget::bare(def_blk),
                    },
                },
                RBlock {
                    params: Vec::new(),
                    plain_ops: heap_ops,
                    term: RTerm::Goto(BlockTarget::new(RBlockId(4), vec![ValueId(15)])),
                },
                RBlock {
                    params: Vec::new(),
                    plain_ops: inline_ops,
                    term: RTerm::Goto(BlockTarget::new(RBlockId(4), vec![ValueId(19)])),
                },
                RBlock {
                    params: vec![ValueId(20)],
                    plain_ops: vec![mk_op(
                        Some(21),
                        OpKind::Field {
                            base: ValueId(20),
                            variant: None,
                            field: 0,
                        },
                    )],
                    term: RTerm::Switch {
                        scrut: ValueId(6),
                        scrut_ty: bool_ty,
                        cases: vec![mires_jir_ssa::repr::SwitchCase::bare(0, RBlockId(5))],
                        default: BlockTarget::bare(RBlockId(6)),
                    },
                },
                RBlock {
                    params: Vec::new(),
                    plain_ops: vec![
                        mk_op(
                            Some(22),
                            OpKind::Const(ConstTree::Scalar {
                                bits: 4,
                                width: IntWidth::W32,
                            }),
                        ),
                        foreign_call(
                            Some(23),
                            2,
                            sym_realloc,
                            vec![ValueId(21), ValueId(1), ValueId(22), ValueId(1)],
                        ),
                    ],
                    term: RTerm::Return(None),
                },
                RBlock {
                    params: Vec::new(),
                    plain_ops: vec![
                        foreign_call(Some(24), 1, sym_alloc, vec![ValueId(1), ValueId(1)]),
                        mk_op(
                            Some(27),
                            OpKind::Aggregate {
                                ty: enum_data_ty,
                                variant: 1,
                                active_field: None,
                                fields: vec![ValueId(24), ValueId(1)],
                            },
                        ),
                    ],
                    term: RTerm::Return(None),
                },
            ]);
        }

        let mut entry_fn = empty_func(
            0,
            vec![
                mk_op(
                    Some(2),
                    OpKind::Const(ConstTree::Scalar {
                        bits: 16,
                        width: IntWidth::W32,
                    }),
                ),
                mk_op(
                    Some(3),
                    OpKind::Aggregate {
                        ty: enum_data_ty,
                        variant: 0,
                        active_field: None,
                        fields: vec![ValueId(0)],
                    },
                ),
                mk_op(
                    Some(4),
                    OpKind::Aggregate {
                        ty: sv_ty,
                        variant: 0,
                        active_field: None,
                        fields: vec![ValueId(2), ValueId(3), ValueId(1)],
                    },
                ),
                mk_op(
                    Some(5),
                    OpKind::BorrowView {
                        root: Root::Value(ValueId(4)),
                        path: Vec::new(),
                        mutable: true,
                    },
                ),
                direct_call(None, 12, 13, sym_try_grow, vec![ValueId(5), ValueId(2)]),
            ],
            vec![
                vd(inline_arr_ty), // 0
                vd(usize_ty),      // 1
                vd(usize_ty),      // 2
                vd(enum_data_ty),  // 3
                vd(sv_ty),         // 4
                vd(ref_mut_sv_ty), // 5
            ],
        );
        *entry_fn.params_mut() = vec![ValueId(0), ValueId(1)];
        entry_fn.sig.arguments = vec![inline_arr_ty, usize_ty];

        let mut table = BTreeMap::new();
        let mut funcs = BTreeMap::new();
        let mut entry_item = make_item(
            "entry",
            "app::entry",
            ItemKind::Fn,
            true,
            AllocatorProvider::Default,
            Some(interns.clone()),
            BodySemantic::Ordinary,
        );
        entry_item
            .refs
            .insert(JsName::new("smallvec$inlined_try_grow".to_owned()));
        table.insert(JsName::new("entry".to_owned()), entry_item);
        funcs.insert(JsName::new("entry".to_owned()), Ok(entry_fn));

        let mut tg_item = make_item(
            "smallvec$inlined_try_grow",
            "smallvec::SmallVec::try_grow",
            ItemKind::Fn,
            false,
            AllocatorProvider::Default,
            Some(interns.clone()),
            BodySemantic::Ordinary,
        );
        tg_item.refs.extend([
            JsName::new("_RNvCs1_7___rustc12___rust_alloc".to_owned()),
            JsName::new("_RNvCs1_7___rustc14___rust_realloc".to_owned()),
        ]);
        table.insert(JsName::new("smallvec$inlined_try_grow".to_owned()), tg_item);
        funcs.insert(
            JsName::new("smallvec$inlined_try_grow".to_owned()),
            Ok(try_grow_fn),
        );

        for (sym, dp) in [
            ("_RNvCs1_7___rustc12___rust_alloc", "__rustc::__rust_alloc"),
            (
                "_RNvCs1_7___rustc14___rust_realloc",
                "__rustc::__rust_realloc",
            ),
        ] {
            table.insert(
                JsName::new(sym.to_owned()),
                make_item(
                    sym,
                    dp,
                    ItemKind::Alloc,
                    false,
                    AllocatorProvider::Default,
                    None,
                    BodySemantic::Ordinary,
                ),
            );
        }

        let speed_opts = crate::opts::Opts::default()
            .with_optimized()
            .with_profile(Some(Profile::ReleaseSpeed));
        analyze_reachable(
            &table,
            &funcs,
            &BTreeMap::new(),
            &speed_opts,
            ByteViewPlan::RawByteDerefs,
        )
    };

    for ok in [
        Case::ValidCallerBeforeInlined,
        Case::ValidInlinedBeforeCaller,
        Case::ValidSameDerefOppositeCmp,
    ] {
        let plan = run(ok);
        assert!(
            plan.typed_heap_enabled()
                && !plan.non_rc_raw_alloc_reachable()
                && plan.native_vec_enabled(),
            "post-inline structural predicate equivalence MUST preserve Tier-A for {ok:?}, got {plan:?}"
        );
    }

    for bad in [
        Case::MutationBetweenLoads,
        Case::MutationBetweenLoadsReverse,
        Case::DifferentConstThreshold,
        Case::DifferentFieldIndex,
        Case::LoopBackedgeNotPruned,
    ] {
        let plan = run(bad);
        assert!(
            !plan.typed_heap_enabled() && plan.non_rc_raw_alloc_reachable(),
            "structural predicate equivalence MUST fail closed for {bad:?}, got {plan:?}"
        );
    }
}

#[test]
fn global_vec_drop_glue_scans_buf_borrow_and_preserves_clean_vec_drop() {
    let mut interns = Interns::new();
    let s_vec = interns.intern_str("Vec");
    let s_buf = interns.intern_str("buf");
    let s_len = interns.intern_str("len");
    let s_droppable = interns.intern_str("Droppable");
    let s_raw_vec = interns.intern_str("RawVec");
    let s_val = interns.intern_str("val");
    let sym_vec_dg = interns.intern_str("core$ptr$drop_in_place$vec_droppable");
    let sym_vec_drop_impl = interns.intern_str("alloc$vec$Vec$drop$droppable");
    let sym_raw_vec_dg = interns.intern_str("core$ptr$drop_in_place$alloc$raw_vec$RawVec$drop");

    let unit_ty = TypeId(1);
    let u32_ty = TypeId(2);
    let droppable_ty = TypeId(3);
    let raw_vec_ty = TypeId(4);
    let ref_raw_vec_ty = TypeId(5);
    let vec_drop_ty = TypeId(6);
    let ptr_vec_drop_ty = TypeId(7);
    let ref_vec_drop_ty = TypeId(8);
    let vec_clean_ty = TypeId(9);
    let vec_def = DefinitionId {
        crate_id: 2,
        local_hash: 200,
    };

    interns
        .types
        .insert(make_desc(unit_ty.0, TypeKind::Tuple(Vec::new()), 0, false));
    interns.types.insert(make_desc(
        u32_ty.0,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        4,
        false,
    ));
    let mut droppable_desc = make_desc(
        droppable_ty.0,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 201,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_droppable,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Name(s_val),
                    ty: u32_ty,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
        },
        4,
        true,
    );
    droppable_desc.layout.drop = DropKind::Own;
    interns.types.insert(droppable_desc);

    let mut raw_vec_desc = make_desc(
        raw_vec_ty.0,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 202,
            },
            args: vec![droppable_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_raw_vec,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Name(s_val),
                    ty: u32_ty,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
        },
        4,
        true,
    );
    raw_vec_desc.layout.drop = DropKind::Own;
    interns.types.insert(raw_vec_desc);

    let mut ref_raw_vec_desc = make_desc(
        ref_raw_vec_ty.0,
        TypeKind::Reference {
            pointee: raw_vec_ty,
            mutable: true,
        },
        4,
        false,
    );
    ref_raw_vec_desc.js.shape = JsShape::Pointer(PointerForm::Slot);
    interns.types.insert(ref_raw_vec_desc);

    let make_vec_desc = |id: u128, elem: TypeId| {
        let fields = IndexVec::from(vec![
            FieldDescriptor {
                key: FieldKey::Name(s_buf),
                ty: raw_vec_ty,
                offset: 0,
            },
            FieldDescriptor {
                key: FieldKey::Name(s_len),
                ty: u32_ty,
                offset: 4,
            },
        ]);
        let mut d = make_desc(
            id,
            TypeKind::Adt {
                def: vec_def,
                args: vec![elem],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_vec,
                    fields,
                    meta: StructMeta {
                        candidate: StructCandidate::Vec(HeapAllocator::Global),
                        ..StructMeta::default()
                    },
                },
            },
            8,
            true,
        );
        d.layout.drop = DropKind::Own;
        d
    };
    interns
        .types
        .insert(make_vec_desc(vec_drop_ty.0, droppable_ty));
    interns.types.insert(make_vec_desc(vec_clean_ty.0, u32_ty));

    let mut ptr_vec_desc = make_desc(
        ptr_vec_drop_ty.0,
        TypeKind::RawPointer {
            pointee: vec_drop_ty,
            mutable: true,
        },
        4,
        false,
    );
    ptr_vec_desc.js.shape = JsShape::Pointer(PointerForm::Slot);
    interns.types.insert(ptr_vec_desc);

    let mut ref_vec_desc = make_desc(
        ref_vec_drop_ty.0,
        TypeKind::Reference {
            pointee: vec_drop_ty,
            mutable: true,
        },
        4,
        false,
    );
    ref_vec_desc.js.shape = JsShape::Pointer(PointerForm::Slot);
    interns.types.insert(ref_vec_desc);

    let val_def = |ty: TypeId| ValueDef {
        ty,
        origin: OriginId(0),
        carrier: Carrier::Baseline,
    };
    let mk_item_id = |hash: u64| ItemId {
        definition: DefinitionId {
            crate_id: 1,
            local_hash: hash,
        },
        instantiation: 1,
    };

    let run_case = |spliced_buf_borrow: bool| -> (HeapPlan, HeapPlan) {
        let entry_name = JsName::new("entry".to_owned());
        let vec_dg_name = JsName::new("core$ptr$drop_in_place$vec_droppable".to_owned());
        let vec_drop_impl_name = JsName::new("alloc$vec$Vec$drop$droppable".to_owned());
        let raw_vec_dg_name =
            JsName::new("core$ptr$drop_in_place$alloc$raw_vec$RawVec$drop".to_owned());

        let mut entry_fn = empty_func(
            1,
            vec![Op {
                result: None,
                origin: OriginId(0),
                kind: OpKind::Drop {
                    root: Root::Value(ValueId(0)),
                    path: Vec::new(),
                    glue: DropGlue::Direct(mires_object::jir::semantic::DirectItemRef {
                        item: mk_item_id(2),
                        link_name: sym_vec_dg,
                    }),
                },
            }],
            vec![val_def(vec_drop_ty)],
        );
        entry_fn.sig.arguments = vec![vec_drop_ty];
        entry_fn.sig.result = unit_ty;
        entry_fn.blocks[RBlockId(0)].params.push(ValueId(0));

        let mut vec_dg_ops = vec![
            Op {
                result: Some(ValueId(1)),
                origin: OriginId(0),
                kind: OpKind::BorrowView {
                    root: Root::Value(ValueId(0)),
                    path: vec![Proj::Deref],
                    mutable: true,
                },
            },
            Op {
                result: None,
                origin: OriginId(0),
                kind: OpKind::Call {
                    callee: RCallee::Direct {
                        item: mk_item_id(3),
                        link_name: sym_vec_drop_impl,
                    },
                    args: vec![ValueId(1)],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::VecDrop),
                },
            },
        ];
        let mut vec_dg_vals = vec![val_def(ptr_vec_drop_ty), val_def(ref_vec_drop_ty)];
        if spliced_buf_borrow {
            vec_dg_ops.push(Op {
                result: Some(ValueId(2)),
                origin: OriginId(0),
                kind: OpKind::BorrowView {
                    root: Root::Value(ValueId(0)),
                    path: vec![
                        Proj::Deref,
                        Proj::Field {
                            field: 0,
                            ty: raw_vec_ty,
                        },
                    ],
                    mutable: true,
                },
            });
            vec_dg_vals.push(val_def(ref_raw_vec_ty));
        } else {
            vec_dg_ops.push(Op {
                result: None,
                origin: OriginId(0),
                kind: OpKind::Drop {
                    root: Root::Value(ValueId(0)),
                    path: vec![
                        Proj::Deref,
                        Proj::Field {
                            field: 0,
                            ty: raw_vec_ty,
                        },
                    ],
                    glue: DropGlue::Direct(mires_object::jir::semantic::DirectItemRef {
                        item: mk_item_id(4),
                        link_name: sym_raw_vec_dg,
                    }),
                },
            });
        }
        let mut vec_dg_fn = empty_func(2, vec_dg_ops, vec_dg_vals);
        vec_dg_fn.sig.arguments = vec![ptr_vec_drop_ty];
        vec_dg_fn.sig.result = unit_ty;
        vec_dg_fn.blocks[RBlockId(0)].params.push(ValueId(0));

        let mut vec_drop_impl_fn = empty_func(3, Vec::new(), vec![val_def(ref_vec_drop_ty)]);
        vec_drop_impl_fn.sig.arguments = vec![ref_vec_drop_ty];
        vec_drop_impl_fn.sig.result = unit_ty;
        vec_drop_impl_fn.blocks[RBlockId(0)].params.push(ValueId(0));

        let mut raw_vec_dg_fn = empty_func(4, Vec::new(), vec![val_def(ref_raw_vec_ty)]);
        raw_vec_dg_fn.sig.arguments = vec![ref_raw_vec_ty];
        raw_vec_dg_fn.sig.result = unit_ty;
        raw_vec_dg_fn.blocks[RBlockId(0)].params.push(ValueId(0));

        let mut table = BTreeMap::new();
        let mut entry_item = make_item(
            entry_name.as_str(),
            "app::entry",
            ItemKind::Fn,
            true,
            AllocatorProvider::Default,
            Some(interns.clone()),
            BodySemantic::Ordinary,
        );
        entry_item.refs.insert(vec_dg_name.clone());
        table.insert(entry_name.clone(), entry_item);

        let mut vec_dg_item = make_item(
            vec_dg_name.as_str(),
            "core::ptr::drop_in_place::<alloc::vec::Vec<Droppable>>",
            ItemKind::Fn,
            false,
            AllocatorProvider::Default,
            Some(interns.clone()),
            BodySemantic::drop_glue(vec_drop_ty),
        );
        vec_dg_item.refs.insert(vec_drop_impl_name.clone());
        vec_dg_item.refs.insert(raw_vec_dg_name.clone());
        assert!(is_global_vec_drop_glue(Some(&vec_dg_item)));
        assert!(!is_noop_global_vec_drop_glue(
            Some(&vec_dg_item),
            true,
            true
        ));
        table.insert(vec_dg_name.clone(), vec_dg_item);

        table.insert(
            vec_drop_impl_name.clone(),
            make_item(
                vec_drop_impl_name.as_str(),
                "<alloc::vec::Vec<Droppable> as core::ops::Drop>::drop",
                ItemKind::Fn,
                false,
                AllocatorProvider::Default,
                Some(interns.clone()),
                BodySemantic::Standard(StandardOperation::VecDrop),
            ),
        );
        table.insert(
            raw_vec_dg_name.clone(),
            make_item(
                raw_vec_dg_name.as_str(),
                "core::ptr::drop_in_place::<alloc::raw_vec::RawVec<Droppable>>",
                ItemKind::Fn,
                false,
                AllocatorProvider::Default,
                Some(interns.clone()),
                BodySemantic::drop_glue(raw_vec_ty),
            ),
        );

        let mut funcs = BTreeMap::new();
        funcs.insert(entry_name.clone(), Ok(entry_fn));
        funcs.insert(vec_dg_name.clone(), Ok(vec_dg_fn));
        funcs.insert(vec_drop_impl_name.clone(), Ok(vec_drop_impl_fn));
        funcs.insert(raw_vec_dg_name.clone(), Ok(raw_vec_dg_fn));

        let opts = crate::opts::Opts::default()
            .with_optimized()
            .with_profile(Some(Profile::ReleaseSpeed));
        let mono = analyze_reachable(
            &table,
            &funcs,
            &BTreeMap::new(),
            &opts,
            ByteViewPlan::proxy_free_elide_scalar(),
        );
        let pf = partition_facts::scan_partition_heap_facts(
            &table,
            &funcs,
            &[entry_name, vec_dg_name, vec_drop_impl_name, raw_vec_dg_name],
            &BTreeSet::new(),
            None,
        );
        let solved = partition_facts::solve_heap_and_byte_views_from_partition_facts_with_allocator(
            &[&pf],
            AllocatorProvider::Default,
            &opts,
            false,
            false,
            &BTreeMap::new(),
            None,
        );
        (mono, solved.analysis.plan)
    };

    let (clean_mono, clean_part) = run_case(false);
    for (label, plan) in [("mono", &clean_mono), ("partition", &clean_part)] {
        assert!(
            plan.native_vec_enabled(),
            "{label}: clean vec drop keeps native_vec"
        );
        assert!(
            plan.is_native_vec_ty(&interns.types, vec_drop_ty),
            "{label}: clean DropGlue(Vec<Droppable, Global>) must stay native_vec-qualified"
        );
        assert!(
            plan.is_native_vec_ty(&interns.types, vec_clean_ty),
            "{label}: unrelated Vec<u32, Global> must stay native_vec-qualified"
        );
    }

    let (spliced_mono, spliced_part) = run_case(true);
    for (label, plan) in [("mono", &spliced_mono), ("partition", &spliced_part)] {
        assert!(
            plan.native_vec_enabled(),
            "{label}: per-type disqualification must keep global native_vec_enabled"
        );
        assert!(
            !plan.is_native_vec_ty(&interns.types, vec_drop_ty),
            "{label}: DropGlue(Vec<Droppable, Global>) with BorrowView([Deref, Field(0)]) must fail closed"
        );
        assert!(
            plan.is_native_vec_ty(&interns.types, vec_clean_ty),
            "{label}: unrelated Vec<u32, Global> must stay native_vec-qualified"
        );
    }
}

#[test]
fn ty_effectively_needs_drop_for_heap_recurses_into_closure_upvars() {
    let mut interns = Interns::new();
    let s_rc = interns.intern_str("Rc");
    let s_ptr = interns.intern_str("ptr");
    let s_droppable = interns.intern_str("Droppable");
    let s_val = interns.intern_str("val");

    let u32_ty = TypeId(1);
    let rc_ty = TypeId(2);
    let droppable_ty = TypeId(3);
    let closure_rcfree_only = TypeId(4);
    let closure_with_droppable = TypeId(5);
    let closure_empty_needs_drop = TypeId(6);

    interns.types.insert(make_desc(
        u32_ty.0,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        4,
        false,
    ));

    let mut rc_desc = make_desc(
        rc_ty.0,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 20,
            },
            args: vec![u32_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_rc,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Name(s_ptr),
                    ty: u32_ty,
                    offset: 0,
                }]),
                meta: StructMeta {
                    candidate: StructCandidate::Rc(HeapAllocator::Global),
                    ..StructMeta::default()
                },
            },
        },
        4,
        false,
    );
    rc_desc.layout.drop = DropKind::Own;
    interns.types.insert(rc_desc);

    let mut droppable_desc = make_desc(
        droppable_ty.0,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 30,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_droppable,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Name(s_val),
                    ty: u32_ty,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
        },
        4,
        true,
    );
    droppable_desc.layout.drop = DropKind::Own;
    interns.types.insert(droppable_desc);

    let make_closure = |id: TypeId, hash: u64, upvars: Vec<TypeId>| {
        let mut d = make_desc(
            id.0,
            TypeKind::Closure {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: hash,
                },
                upvars,
                fn_pointer_shim: None,
            },
            8,
            true,
        );
        d.layout.drop = DropKind::Structural;
        d
    };
    interns
        .types
        .insert(make_closure(closure_rcfree_only, 40, vec![rc_ty, u32_ty]));
    interns.types.insert(make_closure(
        closure_with_droppable,
        41,
        vec![rc_ty, droppable_ty],
    ));
    interns
        .types
        .insert(make_closure(closure_empty_needs_drop, 42, Vec::new()));

    let table = &interns.types;
    let heap = HeapPlan::default();
    let empty_rcfree = BTreeSet::new();
    let committed_rcfree = BTreeSet::from([rc_ty]);

    assert!(
        !ty_effectively_needs_drop_for_heap(table, closure_rcfree_only, &heap, &committed_rcfree),
        "closure capturing only rcfree Rc<T> and primitives needs no drop"
    );
    assert!(
        ty_effectively_needs_drop_for_heap(table, closure_rcfree_only, &heap, &empty_rcfree),
        "closure capturing non-rcfree Rc<T> still needs drop"
    );
    assert!(
        ty_effectively_needs_drop_for_heap(table, closure_with_droppable, &heap, &committed_rcfree),
        "closure capturing a genuinely droppable type still needs drop"
    );
    assert!(
        ty_effectively_needs_drop_for_heap(
            table,
            closure_empty_needs_drop,
            &heap,
            &committed_rcfree
        ),
        "closure claiming needs_drop with empty upvars must fail closed"
    );

    assert!(!super::containers::ty_effectively_needs_drop_with_rcfree(
        table,
        closure_rcfree_only,
        false,
        false,
        &committed_rcfree,
    ));
    assert!(super::containers::ty_effectively_needs_drop_with_rcfree(
        table,
        closure_with_droppable,
        false,
        false,
        &committed_rcfree,
    ));
}

#[test]
fn tier_a_isolation_transparent_wrapper_read_only_callee_and_fieldless_enum_dangling() {
    use mires_object::jir::types::{
        AdtKind, EnumTagLayout, FieldDescriptor, FieldKey, IntWidth, TransparentField,
        VariantDescriptor,
    };

    #[derive(Clone, Copy)]
    enum Mode {
        TransparentWrapperAndReadOnlyDrop,
        MutatingFieldCalleeFailsClosed,
        EscapingFieldCalleeFailsClosed,
        FieldlessEnumDanglingPasses,
        ReexposedFieldlessEnumFailsClosed,
    }

    let run = |mode: Mode| -> HeapPlan {
        let mut interns = Interns::new();
        let s_mask = interns.intern_str("mask");
        let s_ctrl = interns.intern_str("ctrl");
        let s_zst = interns.intern_str("hasher");
        let s_inner = interns.intern_str("inner");
        let s_map = interns.intern_str("MapWrap");
        let s_align = interns.intern_str("Alignment");
        let s_a1 = interns.intern_str("A1");
        let s_a8 = interns.intern_str("A8");
        let s_alloc = interns.intern_str("_RNvCs1_7___rustc12___rust_alloc");
        let s_dealloc = interns.intern_str("_RNvCs1_7___rustc14___rust_dealloc");
        let s_do_alloc = interns.intern_str("app$do_alloc$h2");
        let s_helper = interns.intern_str("app$ctrl_helper$h3");

        let t_u8 = TypeId(1);
        let t_u32 = TypeId(2);
        let t_ptr_u8 = TypeId(3);
        let t_raw_table = TypeId(4);
        let t_unit = TypeId(5);
        let t_map_wrap = TypeId(6);
        let t_mut_ptr_u8 = TypeId(7);
        let t_align = TypeId(8);
        let t_mut_map_wrap = TypeId(9);
        let t_mut_raw_table = TypeId(10);
        let t_mut_u32 = TypeId(11);

        let def_raw = DefinitionId {
            crate_id: 9,
            local_hash: 100,
        };
        let def_map = DefinitionId {
            crate_id: 9,
            local_hash: 101,
        };
        let def_align = DefinitionId {
            crate_id: 9,
            local_hash: 102,
        };

        interns.types.insert(make_desc(
            1,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W8,
            },
            1,
            false,
        ));
        interns.types.insert(make_desc(
            2,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            4,
            false,
        ));
        interns.types.insert(make_ptr_desc(3, t_u8, true, true));
        interns.types.insert(make_desc(
            4,
            TypeKind::Adt {
                def: def_raw,
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_mask,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(s_mask),
                            ty: t_u32,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_ctrl),
                            ty: t_ptr_u8,
                            offset: 4,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            8,
            true,
        ));
        interns
            .types
            .insert(make_desc(5, TypeKind::Tuple(Vec::new()), 0, false));
        // Transparent wrapper `struct MapWrap { hasher: (), inner: RawTable }` whose `peeled` is
        // `RawTable`, with `inner` at field index 1 (same numeric index as `RawTable.ctrl`!).
        let mut map_desc = make_desc(
            6,
            TypeKind::Adt {
                def: def_map,
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_map,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(s_zst),
                            ty: t_unit,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Transparent,
                            ty: t_raw_table,
                            offset: 0,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            8,
            true,
        );
        map_desc.js.peeled = t_raw_table;
        map_desc.js.transparent = Some(TransparentField {
            field: FieldIdx(1),
            ty: t_raw_table,
        });
        let _ = s_inner;
        interns.types.insert(map_desc);
        interns
            .types
            .insert(make_ptr_desc(7, t_ptr_u8, true, false));
        interns.types.insert(make_desc(
            8,
            TypeKind::Adt {
                def: def_align,
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Enum {
                    tag_layout: EnumTagLayout::Direct(IntWidth::W32),
                    result_ok_variant: None,
                    tag_key: None,
                    variants: IndexVec::from(vec![
                        VariantDescriptor {
                            name: s_a1,
                            logical_discr: 1,
                            fields: IndexVec::new(),
                        },
                        VariantDescriptor {
                            name: s_a8,
                            logical_discr: 8,
                            fields: IndexVec::new(),
                        },
                    ]),
                    meta: EnumMeta::default(),
                },
            },
            4,
            false,
        ));
        let _ = s_align;
        interns
            .types
            .insert(make_ptr_desc(9, t_map_wrap, true, false));
        interns
            .types
            .insert(make_ptr_desc(10, t_raw_table, true, false));
        interns.types.insert(make_ptr_desc(11, t_u32, true, false));

        // `do_alloc() -> *mut u8`
        let mut do_alloc_fn = empty_func(
            2,
            vec![Op {
                result: Some(ValueId(0)),
                origin: OriginId(0),
                kind: OpKind::Call {
                    callee: RCallee::Foreign {
                        definition: DefinitionId {
                            crate_id: 3,
                            local_hash: 1,
                        },
                        symbol: s_alloc,
                    },
                    args: Vec::new(),
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
            }],
            vec![ValueDef {
                ty: t_ptr_u8,
                origin: OriginId(0),
                carrier: Carrier::Baseline,
            }],
        );
        do_alloc_fn.blocks[RBlockId(0)].term = RTerm::Return(Some(ValueId(0)));

        // `ctrl_helper(p: &mut *mut u8, bad: *mut u8)`:
        // - read-only: only derefs `*p` (never writes `*p`, never returns `p`)
        // - mutating: stores `bad` into `*p`
        // - escaping: returns `p`
        let helper_fn = match mode {
            Mode::MutatingFieldCalleeFailsClosed => {
                let mut f = empty_func(
                    3,
                    vec![Op {
                        result: None,
                        origin: OriginId(0),
                        kind: OpKind::StoreThrough {
                            ptr: ValueId(0),
                            v: ValueId(1),
                        },
                    }],
                    vec![
                        ValueDef {
                            ty: t_mut_ptr_u8,
                            origin: OriginId(0),
                            carrier: Carrier::Baseline,
                        },
                        ValueDef {
                            ty: t_ptr_u8,
                            origin: OriginId(0),
                            carrier: Carrier::Baseline,
                        },
                    ],
                );
                *f.params_mut() = vec![ValueId(0), ValueId(1)];
                f
            }
            Mode::EscapingFieldCalleeFailsClosed => {
                let mut f = empty_func(
                    3,
                    Vec::new(),
                    vec![
                        ValueDef {
                            ty: t_mut_ptr_u8,
                            origin: OriginId(0),
                            carrier: Carrier::Baseline,
                        },
                        ValueDef {
                            ty: t_ptr_u8,
                            origin: OriginId(0),
                            carrier: Carrier::Baseline,
                        },
                    ],
                );
                *f.params_mut() = vec![ValueId(0), ValueId(1)];
                f.blocks[RBlockId(0)].term = RTerm::Return(Some(ValueId(0)));
                f
            }
            _ => {
                let mut f = empty_func(
                    3,
                    vec![Op {
                        result: Some(ValueId(2)),
                        origin: OriginId(0),
                        kind: OpKind::Deref(ValueId(0)),
                    }],
                    vec![
                        ValueDef {
                            ty: t_mut_ptr_u8,
                            origin: OriginId(0),
                            carrier: Carrier::Baseline,
                        },
                        ValueDef {
                            ty: t_ptr_u8,
                            origin: OriginId(0),
                            carrier: Carrier::Baseline,
                        },
                        ValueDef {
                            ty: t_ptr_u8,
                            origin: OriginId(0),
                            carrier: Carrier::Baseline,
                        },
                    ],
                );
                *f.params_mut() = vec![ValueId(0), ValueId(1)];
                f
            }
        };

        // Entry `(bad_ptr: *mut u8, align: Alignment)`:
        let mut values = vec![
            ValueDef {
                ty: t_ptr_u8,
                origin: OriginId(0),
                carrier: Carrier::Baseline,
            },
            ValueDef {
                ty: t_align,
                origin: OriginId(0),
                carrier: Carrier::Baseline,
            },
            ValueDef {
                ty: t_u32,
                origin: OriginId(0),
                carrier: Carrier::Baseline,
            },
            ValueDef {
                ty: t_ptr_u8,
                origin: OriginId(0),
                carrier: Carrier::Baseline,
            },
            ValueDef {
                ty: t_raw_table,
                origin: OriginId(0),
                carrier: Carrier::Baseline,
            },
            ValueDef {
                ty: t_unit,
                origin: OriginId(0),
                carrier: Carrier::Baseline,
            },
            ValueDef {
                ty: t_map_wrap,
                origin: OriginId(0),
                carrier: Carrier::Baseline,
            },
            ValueDef {
                ty: t_mut_map_wrap,
                origin: OriginId(0),
                carrier: Carrier::Baseline,
            },
            ValueDef {
                ty: t_mut_raw_table,
                origin: OriginId(0),
                carrier: Carrier::Baseline,
            },
            ValueDef {
                ty: t_mut_ptr_u8,
                origin: OriginId(0),
                carrier: Carrier::Baseline,
            },
        ];
        let mut ops = vec![
            Op {
                result: Some(ValueId(2)),
                origin: OriginId(0),
                kind: OpKind::Const(ConstTree::Scalar {
                    bits: 7,
                    width: IntWidth::W32,
                }),
            },
            Op {
                result: Some(ValueId(3)),
                origin: OriginId(0),
                kind: match mode {
                    Mode::FieldlessEnumDanglingPasses => OpKind::Cast {
                        kind: CastKind::Transmute,
                        v: ValueId(1),
                        from: t_align,
                        to: t_ptr_u8,
                    },
                    _ => OpKind::Call {
                        callee: RCallee::Direct {
                            item: ItemId {
                                definition: DefinitionId {
                                    crate_id: 9,
                                    local_hash: 2,
                                },
                                instantiation: 1,
                            },
                            link_name: s_do_alloc,
                        },
                        args: Vec::new(),
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                },
            },
        ];
        let ctrl_val = if matches!(mode, Mode::ReexposedFieldlessEnumFailsClosed) {
            values.push(ValueDef {
                ty: t_ptr_u8,
                origin: OriginId(0),
                carrier: Carrier::Baseline,
            });
            values.push(ValueDef {
                ty: t_u32,
                origin: OriginId(0),
                carrier: Carrier::Baseline,
            });
            values.push(ValueDef {
                ty: t_ptr_u8,
                origin: OriginId(0),
                carrier: Carrier::Baseline,
            });
            ops.push(Op {
                result: Some(ValueId(10)),
                origin: OriginId(0),
                kind: OpKind::Cast {
                    kind: CastKind::Transmute,
                    v: ValueId(1),
                    from: t_align,
                    to: t_ptr_u8,
                },
            });
            ops.push(Op {
                result: Some(ValueId(11)),
                origin: OriginId(0),
                kind: OpKind::Cast {
                    kind: CastKind::PointerExposeProvenance,
                    v: ValueId(10),
                    from: t_ptr_u8,
                    to: t_u32,
                },
            });
            ops.push(Op {
                result: Some(ValueId(12)),
                origin: OriginId(0),
                kind: OpKind::Cast {
                    kind: CastKind::PointerWithExposedProvenance,
                    v: ValueId(11),
                    from: t_u32,
                    to: t_ptr_u8,
                },
            });
            ValueId(12)
        } else {
            ValueId(3)
        };
        ops.extend([
            Op {
                result: Some(ValueId(4)),
                origin: OriginId(0),
                kind: OpKind::Aggregate {
                    ty: t_raw_table,
                    variant: 0,
                    active_field: None,
                    fields: vec![ValueId(2), ctrl_val],
                },
            },
            Op {
                result: Some(ValueId(5)),
                origin: OriginId(0),
                kind: OpKind::Const(ConstTree::Unit),
            },
            // Wrap `RawTable` in transparent `MapWrap { hasher: (), inner: table }` (field 1!).
            Op {
                result: Some(ValueId(6)),
                origin: OriginId(0),
                kind: OpKind::Aggregate {
                    ty: t_map_wrap,
                    variant: 0,
                    active_field: None,
                    fields: vec![ValueId(5), ValueId(4)],
                },
            },
            Op {
                result: Some(ValueId(7)),
                origin: OriginId(0),
                kind: OpKind::BorrowView {
                    root: Root::Value(ValueId(6)),
                    path: Vec::new(),
                    mutable: true,
                },
            },
            // Borrow `&mut (*map).inner` (MapWrap field 1 — must NOT collide with RawTable.ctrl!).
            Op {
                result: Some(ValueId(8)),
                origin: OriginId(0),
                kind: OpKind::BorrowView {
                    root: Root::Value(ValueId(7)),
                    path: vec![
                        Proj::Deref,
                        Proj::Field {
                            field: 1,
                            ty: t_raw_table,
                        },
                    ],
                    mutable: true,
                },
            },
            // Borrow `&mut (*raw).ctrl` (isolated field view) and pass to `ctrl_helper`.
            Op {
                result: Some(ValueId(9)),
                origin: OriginId(0),
                kind: OpKind::BorrowView {
                    root: Root::Value(ValueId(8)),
                    path: vec![
                        Proj::Deref,
                        Proj::Field {
                            field: 1,
                            ty: t_ptr_u8,
                        },
                    ],
                    mutable: true,
                },
            },
            Op {
                result: None,
                origin: OriginId(0),
                kind: OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 9,
                                local_hash: 3,
                            },
                            instantiation: 1,
                        },
                        link_name: s_helper,
                    },
                    args: vec![ValueId(9), ValueId(0)],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
            },
        ]);
        // Mutate `(*raw).mask` through `ValueId(8)` (`&mut (*map).inner`) — if `MapWrap`'s
        // transparent field `1` were mis-peeled onto `RawTable.ctrl` (also field `1`),
        // this sub-borrow + store would spuriously trip the isolated-field audit.
        let mask_ref_idx = values.len() as u32;
        values.push(ValueDef {
            ty: t_mut_u32,
            origin: OriginId(0),
            carrier: Carrier::Baseline,
        });
        ops.push(Op {
            result: Some(ValueId(mask_ref_idx)),
            origin: OriginId(0),
            kind: OpKind::BorrowView {
                root: Root::Value(ValueId(8)),
                path: vec![
                    Proj::Deref,
                    Proj::Field {
                        field: 0,
                        ty: t_u32,
                    },
                ],
                mutable: true,
            },
        });
        ops.push(Op {
            result: None,
            origin: OriginId(0),
            kind: OpKind::StoreThrough {
                ptr: ValueId(mask_ref_idx),
                v: ValueId(2),
            },
        });
        // Keep `__rust_dealloc` reachable on `RawTable.ctrl` in every mode so `RawTable.ctrl`
        // enters `required` and is strictly audited.
        let d_idx = values.len() as u32;
        values.push(ValueDef {
            ty: t_ptr_u8,
            origin: OriginId(0),
            carrier: Carrier::Baseline,
        });
        ops.push(Op {
            result: Some(ValueId(d_idx)),
            origin: OriginId(0),
            kind: OpKind::Field {
                base: ValueId(4),
                variant: None,
                field: 1,
            },
        });
        ops.push(Op {
            result: None,
            origin: OriginId(0),
            kind: OpKind::Call {
                callee: RCallee::Foreign {
                    definition: DefinitionId {
                        crate_id: 3,
                        local_hash: 2,
                    },
                    symbol: s_dealloc,
                },
                args: vec![ValueId(d_idx)],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
        });
        let mut entry_fn = empty_func(1, ops, values);
        *entry_fn.params_mut() = vec![ValueId(0), ValueId(1)];

        let entry_name = JsName::new("entry".to_owned());
        let do_alloc_name = JsName::new("app$do_alloc$h2".to_owned());
        let helper_name = JsName::new("app$ctrl_helper$h3".to_owned());
        let alloc_name = JsName::new("_RNvCs1_7___rustc12___rust_alloc".to_owned());
        let dealloc_name = JsName::new("_RNvCs1_7___rustc14___rust_dealloc".to_owned());
        let mut table = BTreeMap::new();
        table.insert(
            entry_name.clone(),
            make_item(
                "entry",
                "app::entry",
                ItemKind::Fn,
                true,
                AllocatorProvider::Default,
                Some(interns.clone()),
                BodySemantic::Ordinary,
            ),
        );
        table.insert(
            do_alloc_name.clone(),
            make_item(
                "app$do_alloc$h2",
                "app::do_alloc",
                ItemKind::Fn,
                false,
                AllocatorProvider::Default,
                Some(interns.clone()),
                BodySemantic::Ordinary,
            ),
        );
        table.insert(
            helper_name.clone(),
            make_item(
                "app$ctrl_helper$h3",
                "app::ctrl_helper",
                ItemKind::Fn,
                false,
                AllocatorProvider::Default,
                Some(interns),
                BodySemantic::Ordinary,
            ),
        );
        table.insert(
            alloc_name,
            make_item(
                "_RNvCs1_7___rustc12___rust_alloc",
                "__rustc::__rust_alloc",
                ItemKind::Alloc,
                false,
                AllocatorProvider::Default,
                None,
                BodySemantic::Ordinary,
            ),
        );
        table.insert(
            dealloc_name,
            make_item(
                "_RNvCs1_7___rustc14___rust_dealloc",
                "__rustc::__rust_dealloc",
                ItemKind::Alloc,
                false,
                AllocatorProvider::Default,
                None,
                BodySemantic::Ordinary,
            ),
        );
        let mut funcs = BTreeMap::new();
        funcs.insert(entry_name, Ok(entry_fn));
        funcs.insert(do_alloc_name, Ok(do_alloc_fn));
        funcs.insert(helper_name, Ok(helper_fn));

        let speed_opts = crate::opts::Opts::default()
            .with_optimized()
            .with_profile(Some(Profile::ReleaseSpeed));
        analyze_reachable(
            &table,
            &funcs,
            &BTreeMap::new(),
            &speed_opts,
            ByteViewPlan::RawByteDerefs,
        )
    };

    let ok_wrap = run(Mode::TransparentWrapperAndReadOnlyDrop);
    assert!(
        ok_wrap.typed_heap_enabled()
            && ok_wrap.native_vec_enabled()
            && !ok_wrap.non_rc_raw_alloc_reachable(),
        "transparent wrapper MapWrap + read-only Drop helper must preserve Tier-A isolation"
    );

    let ok_dangling = run(Mode::FieldlessEnumDanglingPasses);
    assert!(
        ok_dangling.typed_heap_enabled()
            && ok_dangling.native_vec_enabled()
            && !ok_dangling.non_rc_raw_alloc_reachable(),
        "fieldless enum (Alignment) transmute to thin raw pointer must preserve Tier-A isolation"
    );

    let bad_mut = run(Mode::MutatingFieldCalleeFailsClosed);
    assert!(
        bad_mut.non_rc_raw_alloc_reachable() && !bad_mut.typed_heap_enabled(),
        "callee mutating &mut isolated field MUST fail closed"
    );

    let bad_esc = run(Mode::EscapingFieldCalleeFailsClosed);
    assert!(
        bad_esc.non_rc_raw_alloc_reachable() && !bad_esc.typed_heap_enabled(),
        "callee returning &mut isolated field MUST fail closed"
    );

    let bad_reexpose = run(Mode::ReexposedFieldlessEnumFailsClosed);
    assert!(
        bad_reexpose.non_rc_raw_alloc_reachable() && !bad_reexpose.typed_heap_enabled(),
        "re-exposing a no_prov_dangling pointer via PointerExposeProvenance->PointerWithExposedProvenance MUST fail closed"
    );
}

#[test]
fn tracked_set_full_api_and_lattice_invariants() {
    let mut set: TrackedSet<u32> = TrackedSet::default();
    assert!(set.is_empty());
    assert!(!set.is_all());
    assert_eq!(set, TrackedSet::empty());
    assert!(!set.contains(&1));
    assert_eq!(set.exact(), Some(&BTreeSet::new()));

    assert!(set.insert(10));
    assert!(!set.insert(10));
    assert!(!set.is_empty());
    assert!(set.contains(&10));
    assert!(!set.contains(&20));
    set.extend_exact([20, 30]);
    assert_eq!(set.exact_len(), 3);
    assert!(set.contains(&20) && set.contains(&30));

    let mut other = TrackedSet::empty();
    other.insert(30);
    other.insert(40);
    set.union_with(&other);
    assert_eq!(set.exact(), Some(&BTreeSet::from([10, 20, 30, 40])));

    let all_set: TrackedSet<u32> = TrackedSet::all();
    assert!(all_set.is_all());
    assert!(!all_set.is_empty());
    assert!(all_set.contains(&999));
    assert_eq!(all_set.exact(), None);

    let mut via_union = set.clone();
    via_union.union_with(&all_set);
    assert!(via_union.is_all());
    assert!(via_union.contains(&12345));

    set.mark_all();
    assert!(set.is_all());
    assert!(!set.insert(50));
    set.extend_exact([60, 70]);
    assert!(set.is_all());
    assert_eq!(set, TrackedSet::all());
}

#[test]
fn missing_heap_plan_ext_fails_closed_on_all_extended_queries() {
    let mut interns = Interns::new();
    let u32_ty = TypeId(1);
    let vec_u32_ty = TypeId(2);
    let rc_inner_ty = TypeId(3);
    let pair_ty = TypeId(4);

    interns.types.insert(make_desc(
        1,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        4,
        false,
    ));

    let vec_def = DefinitionId {
        crate_id: 2,
        local_hash: 11,
    };
    let s_vec = interns.intern_str("Vec");
    interns.types.insert(make_desc(
        2,
        TypeKind::Adt {
            def: vec_def,
            args: vec![u32_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_vec,
                fields: IndexVec::new(),
                meta: StructMeta {
                    candidate: StructCandidate::Vec(HeapAllocator::Global),
                    ..StructMeta::default()
                },
            },
        },
        12,
        true,
    ));

    interns
        .types
        .insert(make_desc(4, TypeKind::Tuple(vec![u32_ty, u32_ty]), 8, true));

    // Plan with `ext: None` despite optimistic scalar flags must fail closed on every ext query.
    let no_ext = HeapPlan {
        typed_heap_mode: TypedHeapMode::Unregistered,
        flags: HeapPlanFlags::from_bits(
            HeapPlanFlags::NATIVE_VEC
                | HeapPlanFlags::NATIVE_STRING
                | HeapPlanFlags::STRING_CAPACITY_OBSERVED,
        ),
        raw_alloc_reach: RawAllocReach::None,
        boxed_defs: TrackedSet::empty(),
        boxed_non_adt_keys: TrackedSet::empty(),
        observed_zst_fields: TrackedSet::empty(),
        ext: None,
        ..HeapPlan::default()
    };
    assert!(
        !no_ext.is_native_vec_ty(&interns.types, vec_u32_ty),
        "missing ext must fail closed to false on is_native_vec_ty"
    );
    assert!(
        no_ext.has_disqualified_vecs(),
        "missing ext must fail closed to true on has_disqualified_vecs"
    );
    assert!(
        no_ext.has_vec_from_raw_disqualified(),
        "missing ext must fail closed to true on has_vec_from_raw_disqualified"
    );
    assert!(
        no_ext.disqualified_vecs().is_all(),
        "missing ext must fail closed to TrackedSet::All on disqualified_vecs"
    );
    assert!(
        no_ext.is_rc_retyped(rc_inner_ty),
        "missing ext must fail closed to true on is_rc_retyped"
    );
    assert!(
        no_ext.isolated_raw_alloc_needs_byte_slice_ref(),
        "Unregistered plan with missing ext must fail closed to true on isolated_raw_alloc_needs_byte_slice_ref"
    );
    assert!(
        no_ext.ty_needs_box_tracking(&interns.types, pair_ty),
        "missing ext must fail closed to true on ty_needs_box_tracking for indirect types"
    );

    // Conservative `Off` plan with `ext: None` must NOT claim isolated raw allocations.
    assert!(
        !HeapPlan::default().isolated_raw_alloc_needs_byte_slice_ref(),
        "Off/DEFAULT_HEAP_PLAN without ext has no isolated raw allocations"
    );

    // Populating clean `HeapPlanExt` unlocks exact per-type answers.
    let with_ext = no_ext.with_clean_ext();
    assert!(with_ext.is_native_vec_ty(&interns.types, vec_u32_ty));
    assert!(!with_ext.has_disqualified_vecs());
    assert!(!with_ext.has_vec_from_raw_disqualified());
    assert!(with_ext.disqualified_vecs().is_empty());
    assert!(!with_ext.is_rc_retyped(rc_inner_ty));
    assert!(!with_ext.isolated_raw_alloc_needs_byte_slice_ref());
    assert!(!with_ext.ty_needs_box_tracking(&interns.types, pair_ty));
}

#[test]
fn heap_facade_key_equality_and_hash_parity() {
    let hash_of = |plan: &HeapPlan| {
        let mut h = Hasher128::new();
        plan.cache_observable().hash_into(&mut h);
        h.finish()
    };

    let def_a = DefinitionId {
        crate_id: 1,
        local_hash: 10,
    };
    let def_b = DefinitionId {
        crate_id: 2,
        local_hash: 20,
    };
    let base =
        HeapPlan::test_unregistered().with_boxed_defs(TrackedSet::Exact(BTreeSet::from([def_a])));

    // `identity_free_array_params` is intentionally excluded from `cache_observable()`.
    let mut with_id_free = base.clone();
    with_id_free.set_identity_free_array_params(BTreeMap::from([(JsName::from("f"), 1)]));
    assert_eq!(base.cache_observable(), with_id_free.cache_observable());
    assert_eq!(hash_of(&base), hash_of(&with_id_free));

    // Changing any global scalar/mode flag changes both `cache_observable()` and `hash_into`.
    let mut utf16 = base.clone();
    utf16.set_utf16_str_enabled(true);
    assert_ne!(base.cache_observable(), utf16.cache_observable());
    assert_ne!(hash_of(&base), hash_of(&utf16));

    let mut fat = base.clone();
    fat.set_fat_str(true);
    assert_ne!(base.cache_observable(), fat.cache_observable());
    assert_ne!(hash_of(&base), hash_of(&fat));

    let saturated = base.clone().with_boxed_defs(TrackedSet::all());
    assert_ne!(base.cache_observable(), saturated.cache_observable());
    assert_ne!(hash_of(&base), hash_of(&saturated));

    // Adding a second exact boxed_def changes `cache_observable()` equality (Stage 2 drift check)
    // while keeping `hash_into` unchanged (narrow Stage 1 key; per-partition slice hashes sets).
    let more_defs = base
        .clone()
        .with_boxed_defs(TrackedSet::Exact(BTreeSet::from([def_a, def_b])));
    assert_ne!(base.cache_observable(), more_defs.cache_observable());
    assert_eq!(hash_of(&base), hash_of(&more_defs));

    // `ext` differences are observable in `cache_observable()` (Stage 2 incremental drift check).
    let mut ext_changed = base.clone();
    ext_changed.set_ext(HeapPlanExt {
        isolated_raw_alloc_needs_byte_slice_ref: true,
        ..HeapPlanExt::default()
    });
    assert_ne!(base.cache_observable(), ext_changed.cache_observable());
}

#[test]
fn heap_reach_flags_merge_and_derived_queries() {
    let mut a = HeapReachFlags::default();
    assert!(!a.raw_alloc_reach.any());
    assert!(!a.string_capacity_observed());
    assert!(!a.effective_has_int_to_ptr());
    assert_eq!(World2Mode::compute(a.world2_demand(true)), World2Mode::Off);

    a.raw_alloc_reach = RawAllocReach::RcSyncOnly;
    a.set(HeapReachFlags::HAS_INT_TO_PTR);
    a.set(HeapReachFlags::NATIVE_STR_CAPACITY);
    assert!(a.raw_alloc_reach.any());
    assert!(!a.raw_alloc_reach.non_rc());
    assert!(a.effective_has_int_to_ptr());
    assert!(a.string_capacity_observed());
    assert_eq!(World2Mode::compute(a.world2_demand(true)), World2Mode::Off);

    let mut b = HeapReachFlags {
        raw_alloc_reach: RawAllocReach::General,
        ..Default::default()
    };
    b.set(HeapReachFlags::W2_PTR_MASK_OR_BITOP);
    b.set(HeapReachFlags::RC_RETYPE_REACHABLE);

    a.merge(b);
    assert!(a.raw_alloc_reach.non_rc());
    assert!(a.has(HeapReachFlags::RC_RETYPE_REACHABLE));
    let demand = a.world2_demand(true);
    assert!(
        demand.raw_alloc_non_rc && demand.func_flags.has_ptr_mask_or_bitop && demand.has_int_to_ptr
    );
    assert_eq!(
        World2Mode::compute(demand),
        World2Mode::Active { all_raw: false }
    );
    assert_eq!(World2Mode::compute(a.world2_demand(false)), World2Mode::Off);
}

#[test]
fn packed_arr_vec_retained_across_intercepted_vec_methods() {
    let mut interns = Interns::new();
    let len_key = interns.intern_str("len");
    let x_key = interns.intern_str("x");
    let fallback_clean_sym = interns.intern_str("vec_clean_remove_fallback");
    let fallback_drop_sym = interns.intern_str("vec_drop_clear_fallback");
    let hook_sym = interns.intern_str("alloc$vec$mires_vec_hook$h1");

    let unit_ty = TypeId(1);
    let u32_ty = TypeId(2);
    let usize_ty = TypeId(3);
    interns
        .types
        .insert(make_desc(1, TypeKind::Tuple(Vec::new()), 0, false));
    interns.types.insert(make_desc(
        2,
        TypeKind::Integer {
            signed: false,
            width: mires_object::jir::types::IntWidth::W32,
        },
        4,
        false,
    ));
    interns.types.insert(make_desc(
        3,
        TypeKind::Integer {
            signed: false,
            width: mires_object::jir::types::IntWidth::W32,
        },
        4,
        false,
    ));

    let mk_obj = |interns: &mut Interns, id: u128, hash: u64, needs_drop: bool| {
        let mut desc = make_desc(
            id,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 7,
                    local_hash: hash,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: x_key,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(x_key),
                        ty: u32_ty,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            8,
            true,
        );
        if needs_drop {
            desc.layout.drop = mires_object::jir::types::DropKind::Own;
        }
        interns.types.insert(desc);
        TypeId(id)
    };
    let obj_clean = mk_obj(&mut interns, 10, 1, false);
    let obj_drop = mk_obj(&mut interns, 11, 2, true);

    let mk_vec = |interns: &mut Interns, vec_id: u128, ref_id: u128, elem: TypeId| {
        let mut desc = make_desc(
            vec_id,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 100,
                },
                args: vec![elem],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: len_key,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(len_key),
                        ty: usize_ty,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            12,
            true,
        );
        desc.struct_meta_mut().unwrap().candidate = StructCandidate::Vec(HeapAllocator::Global);
        interns.types.insert(desc);
        let mut rdesc = make_desc(
            ref_id,
            TypeKind::Reference {
                pointee: TypeId(vec_id),
                mutable: true,
            },
            4,
            false,
        );
        rdesc.js.shape = JsShape::Pointer(PointerForm::Thin);
        interns.types.insert(rdesc);
        (TypeId(vec_id), TypeId(ref_id))
    };

    let (vec_clean, ref_clean) = mk_vec(&mut interns, 20, 30, obj_clean);
    let (vec_drop, ref_drop) = mk_vec(&mut interns, 21, 31, obj_drop);

    let call_std = |res: Option<ValueId>,
                    sym: mires_object::jir::StrId,
                    op: StandardOperation,
                    args: Vec<ValueId>| Op {
        result: res,
        origin: OriginId(0),
        kind: OpKind::Call {
            callee: RCallee::Direct {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id: 2,
                        local_hash: 50,
                    },
                    instantiation: 1,
                },
                link_name: sym,
            },
            args,
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Standard(op),
        },
    };

    // entry calls all 6 mutating Vec ops on vec_clean (no-drop elem) and VecClear on vec_drop.
    // The fallback bodies for both call NativeVecAsMutPtr; only vec_drop's fallback should be
    // reached (because VecClear is NOT intercepted when elem.needs_drop()).
    let entry_values = vec![
        ValueDef {
            ty: vec_clean,
            origin: OriginId(0),
            carrier: Carrier::Baseline,
        },
        ValueDef {
            ty: ref_clean,
            origin: OriginId(0),
            carrier: Carrier::Baseline,
        },
        ValueDef {
            ty: obj_clean,
            origin: OriginId(0),
            carrier: Carrier::Baseline,
        },
        ValueDef {
            ty: usize_ty,
            origin: OriginId(0),
            carrier: Carrier::Baseline,
        },
        ValueDef {
            ty: unit_ty,
            origin: OriginId(0),
            carrier: Carrier::Baseline,
        },
        ValueDef {
            ty: vec_drop,
            origin: OriginId(0),
            carrier: Carrier::Baseline,
        },
        ValueDef {
            ty: ref_drop,
            origin: OriginId(0),
            carrier: Carrier::Baseline,
        },
    ];
    let entry_ops = vec![
        call_std(
            Some(ValueId(0)),
            hook_sym,
            StandardOperation::NativeVecNew,
            vec![],
        ),
        call_std(
            Some(ValueId(2)),
            fallback_clean_sym,
            StandardOperation::VecRemove,
            vec![ValueId(1), ValueId(3)],
        ),
        call_std(
            Some(ValueId(2)),
            fallback_clean_sym,
            StandardOperation::VecSwapRemove,
            vec![ValueId(1), ValueId(3)],
        ),
        call_std(
            Some(ValueId(4)),
            fallback_clean_sym,
            StandardOperation::VecInsert,
            vec![ValueId(1), ValueId(3), ValueId(2)],
        ),
        call_std(
            Some(ValueId(0)),
            fallback_clean_sym,
            StandardOperation::VecSplitOff,
            vec![ValueId(1), ValueId(3)],
        ),
        call_std(
            Some(ValueId(4)),
            fallback_clean_sym,
            StandardOperation::VecTruncate,
            vec![ValueId(1), ValueId(3)],
        ),
        call_std(
            Some(ValueId(4)),
            fallback_clean_sym,
            StandardOperation::VecClear,
            vec![ValueId(1)],
        ),
        call_std(
            Some(ValueId(5)),
            hook_sym,
            StandardOperation::NativeVecNew,
            vec![],
        ),
        call_std(
            Some(ValueId(4)),
            fallback_drop_sym,
            StandardOperation::VecClear,
            vec![ValueId(6)],
        ),
    ];

    // Fallback bodies call NativeVecAsMutPtr — disqualifying packed_arr_vec if reached.
    let mk_disqualifying_fallback = |vec_ref_ty: TypeId, id: u64| {
        empty_func(
            id,
            vec![call_std(
                Some(ValueId(1)),
                hook_sym,
                StandardOperation::NativeVecAsMutPtr,
                vec![ValueId(0)],
            )],
            vec![
                ValueDef {
                    ty: vec_ref_ty,
                    origin: OriginId(0),
                    carrier: Carrier::Baseline,
                },
                ValueDef {
                    ty: usize_ty,
                    origin: OriginId(0),
                    carrier: Carrier::Baseline,
                },
            ],
        )
    };

    let mut table = BTreeMap::new();
    let mut funcs = BTreeMap::new();
    for (name, exported, func) in [
        ("entry", true, empty_func(1, entry_ops, entry_values)),
        (
            "vec_clean_remove_fallback",
            false,
            mk_disqualifying_fallback(ref_clean, 2),
        ),
        (
            "vec_drop_clear_fallback",
            false,
            mk_disqualifying_fallback(ref_drop, 3),
        ),
    ] {
        let js_name = JsName::new(name.to_owned());
        table.insert(
            js_name.clone(),
            make_item(
                name,
                name,
                ItemKind::Fn,
                exported,
                AllocatorProvider::Default,
                Some(interns.clone()),
                BodySemantic::Ordinary,
            ),
        );
        funcs.insert(js_name, Ok(func));
    }

    let plan = analyze_reachable(
        &table,
        &funcs,
        &BTreeMap::new(),
        &crate::opts::Opts::default()
            .with_optimized()
            .with_profile(Some(Profile::ReleaseSpeed)),
        ByteViewPlan::proxy_free_elide_scalar(),
    );
    assert!(plan.native_vec_enabled());
    assert!(
        plan.is_packed_arr_vec(&interns.types, vec_clean),
        "intercepted Vec methods on no-drop elem must keep vec_clean in packed_arr_vec_types"
    );
    assert!(
        !plan.is_packed_arr_vec(&interns.types, vec_drop),
        "VecClear on needs_drop elem must fall back to Rust body and disqualify packed_arr_vec"
    );
}

#[test]
fn smi_arr_vec_selects_rc_and_recursive_cloned_i32_vecs_and_fails_closed() {
    use mires_object::jir::types::{FloatWidth, IntWidth};

    let mut interns = Interns::new();
    let len_key = interns.intern_str("len");
    let vals_key = interns.intern_str("vals");
    let next_key = interns.intern_str("next");
    let inner_key = interns.intern_str("inner");
    let hook_sym = interns.intern_str("alloc$vec$mires_vec_hook$h1");

    let i32_ty = TypeId(1);
    let u32_ty = TypeId(2);
    let f64_ty = TypeId(3);
    let usize_ty = TypeId(4);
    interns.types.insert(make_desc(
        1,
        TypeKind::Integer {
            signed: true,
            width: IntWidth::W32,
        },
        4,
        false,
    ));
    interns.types.insert(make_desc(
        2,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        4,
        false,
    ));
    interns
        .types
        .insert(make_desc(3, TypeKind::Float(FloatWidth::F64), 8, false));
    interns.types.insert(make_desc(
        4,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        4,
        false,
    ));

    // Helper: distinct Vec<T> nominal defs (simulating distinct monomorphized/wrapper vecs)
    // Wait: distinct element types or separate Vec type IDs with distinct struct defs?
    // Real Rust has one Vec<i32> TypeId per element type, so test with separate programs or
    // distinct element-typed Vecs:
    // - Program 1: Rc<Node { vals: Vec<i32> }> + VecClone  AND  recursive Tree { vals: Vec<u32>, next: Box<Tree> } + SliceToVec
    //              AND Rc<NodeF64 { vals: Vec<f64> }> + VecClone (must stay Float64Array)
    // - Program 2: Top-level Vec<i32> + VecClone (no Rc/recursive ADT -> must stay Int32Array)
    // - Program 3: Rc<Node { vals: Vec<i32> }> WITHOUT VecClone/SliceToVec -> must stay Int32Array
    // - Program 4: Rc<Node { vals: Vec<i32> }> WITH VecClone AND VecCapacity -> must stay Int32Array
    let mk_vec = |interns: &mut Interns, vec_id: u128, ref_id: u128, elem: TypeId| {
        let mut desc = make_desc(
            vec_id,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 100,
                },
                args: vec![elem],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: len_key,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(len_key),
                        ty: usize_ty,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            12,
            true,
        );
        desc.struct_meta_mut().unwrap().candidate = StructCandidate::Vec(HeapAllocator::Global);
        interns.types.insert(desc);
        let mut rdesc = make_desc(
            ref_id,
            TypeKind::Reference {
                pointee: TypeId(vec_id),
                mutable: false,
            },
            4,
            false,
        );
        rdesc.js.shape = JsShape::Pointer(PointerForm::Thin);
        interns.types.insert(rdesc);
        (TypeId(vec_id), TypeId(ref_id))
    };

    let (vec_i32, ref_vec_i32) = mk_vec(&mut interns, 10, 11, i32_ty);
    let (vec_u32, _ref_vec_u32) = mk_vec(&mut interns, 12, 13, u32_ty);
    let (vec_f64, ref_vec_f64) = mk_vec(&mut interns, 14, 15, f64_ty);

    // &[u32] for SliceToVec
    let slice_u32 = TypeId(16);
    interns
        .types
        .insert(make_desc(16, TypeKind::Slice(u32_ty), 0, false));
    let ref_slice_u32 = TypeId(17);
    let mut rs = make_desc(
        17,
        TypeKind::Reference {
            pointee: slice_u32,
            mutable: false,
        },
        8,
        false,
    );
    rs.js.shape = JsShape::Pointer(PointerForm::FatSlice);
    interns.types.insert(rs);

    // NodeI32 { vals: Vec<i32> } wrapped in Rc<NodeI32>
    let node_i32 = TypeId(20);
    interns.types.insert(make_desc(
        20,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 9,
                local_hash: 20,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: vals_key,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Name(vals_key),
                    ty: vec_i32,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
        },
        12,
        true,
    ));
    let rc_node_i32 = TypeId(21);
    let mut rc_desc = make_desc(
        21,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 21,
            },
            args: vec![node_i32],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: inner_key,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Name(inner_key),
                    ty: usize_ty,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
        },
        4,
        true,
    );
    rc_desc.struct_meta_mut().unwrap().candidate = StructCandidate::Rc(HeapAllocator::Global);
    interns.types.insert(rc_desc);

    // Recursive Tree { vals: Vec<u32>, next: Box<Tree> }
    let tree_ty = TypeId(30);
    let box_tree_ty = TypeId(31);
    let mut box_desc = make_desc(
        31,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 31,
            },
            args: vec![tree_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: inner_key,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Name(inner_key),
                    ty: usize_ty,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
        },
        4,
        true,
    );
    box_desc.struct_meta_mut().unwrap().candidate = StructCandidate::Box(HeapAllocator::Global);
    interns.types.insert(box_desc);
    interns.types.insert(make_desc(
        30,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 9,
                local_hash: 30,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: next_key,
                fields: IndexVec::from(vec![
                    FieldDescriptor {
                        key: FieldKey::Name(vals_key),
                        ty: vec_u32,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: FieldKey::Name(next_key),
                        ty: box_tree_ty,
                        offset: 12,
                    },
                ]),
                meta: StructMeta::default(),
            },
        },
        16,
        true,
    ));

    // NodeF64 { vals: Vec<f64> } wrapped in Rc<NodeF64>
    let node_f64 = TypeId(40);
    interns.types.insert(make_desc(
        40,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 9,
                local_hash: 40,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: vals_key,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Name(vals_key),
                    ty: vec_f64,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
        },
        12,
        true,
    ));
    let rc_node_f64 = TypeId(41);
    let mut rc_f64_desc = make_desc(
        41,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 41,
            },
            args: vec![node_f64],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: inner_key,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Name(inner_key),
                    ty: usize_ty,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
        },
        4,
        true,
    );
    rc_f64_desc.struct_meta_mut().unwrap().candidate = StructCandidate::Rc(HeapAllocator::Global);
    interns.types.insert(rc_f64_desc);

    let call_std = |res: Option<ValueId>, op: StandardOperation, args: Vec<ValueId>| Op {
        result: res,
        origin: OriginId(0),
        kind: OpKind::Call {
            callee: RCallee::Direct {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id: 2,
                        local_hash: 50,
                    },
                    instantiation: 1,
                },
                link_name: hook_sym,
            },
            args,
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Standard(op),
        },
    };

    let run_case = |case_interns: &Interns, ops: Vec<Op>, values: Vec<ValueDef>| {
        let mut table = BTreeMap::new();
        let js_name = JsName::new("entry".to_owned());
        table.insert(
            js_name.clone(),
            make_item(
                "entry",
                "app::entry",
                ItemKind::Fn,
                true,
                AllocatorProvider::Default,
                Some(case_interns.clone()),
                BodySemantic::Ordinary,
            ),
        );
        let mut funcs = BTreeMap::new();
        funcs.insert(js_name, Ok(empty_func(1, ops, values)));
        analyze_reachable(
            &table,
            &funcs,
            &BTreeMap::new(),
            &crate::opts::Opts::default()
                .with_optimized()
                .with_profile(Some(Profile::ReleaseSpeed)),
            ByteViewPlan::proxy_free_elide_scalar(),
        )
    };

    // Case 1: Positive Rc<NodeI32> + VecClone, recursive Tree + SliceToVec, negative Rc<NodeF64> + VecClone
    let plan_pos = run_case(
        &interns,
        vec![
            call_std(Some(ValueId(0)), StandardOperation::NativeVecNew, vec![]),
            call_std(
                Some(ValueId(0)),
                StandardOperation::VecClone,
                vec![ValueId(1)],
            ),
            call_std(
                Some(ValueId(3)),
                StandardOperation::SliceToVec,
                vec![ValueId(4)],
            ),
            call_std(
                Some(ValueId(6)),
                StandardOperation::VecClone,
                vec![ValueId(7)],
            ),
        ],
        vec![
            ValueDef {
                ty: vec_i32,
                origin: OriginId(0),
                carrier: Carrier::Baseline,
            },
            ValueDef {
                ty: ref_vec_i32,
                origin: OriginId(0),
                carrier: Carrier::Baseline,
            },
            ValueDef {
                ty: rc_node_i32,
                origin: OriginId(0),
                carrier: Carrier::Baseline,
            },
            ValueDef {
                ty: vec_u32,
                origin: OriginId(0),
                carrier: Carrier::Baseline,
            },
            ValueDef {
                ty: ref_slice_u32,
                origin: OriginId(0),
                carrier: Carrier::Baseline,
            },
            ValueDef {
                ty: tree_ty,
                origin: OriginId(0),
                carrier: Carrier::Baseline,
            },
            ValueDef {
                ty: vec_f64,
                origin: OriginId(0),
                carrier: Carrier::Baseline,
            },
            ValueDef {
                ty: ref_vec_f64,
                origin: OriginId(0),
                carrier: Carrier::Baseline,
            },
            ValueDef {
                ty: rc_node_f64,
                origin: OriginId(0),
                carrier: Carrier::Baseline,
            },
        ],
    );
    assert!(plan_pos.is_smi_arr_vec(&interns.types, vec_i32));
    assert!(plan_pos.smi_arr_vec_types().contains(&vec_i32));
    assert!(plan_pos.is_packed_arr_vec(&interns.types, vec_i32));
    assert!(plan_pos.is_smi_arr_vec(&interns.types, vec_u32));
    assert!(plan_pos.smi_arr_vec_types().contains(&vec_u32));
    assert!(plan_pos.is_packed_arr_vec(&interns.types, vec_u32));
    assert!(!plan_pos.is_smi_arr_vec(&interns.types, vec_f64));
    assert!(!plan_pos.is_packed_arr_vec(&interns.types, vec_f64));

    // Case 2: Top-level cloned Vec<i32> (no Rc/recursive ADT in program) must remain TypedArray
    let mut interns_top = Interns::new();
    let _ = interns_top.intern_str("len");
    let _ = interns_top.intern_str("vals");
    let _ = interns_top.intern_str("next");
    let _ = interns_top.intern_str("inner");
    let _ = interns_top.intern_str("alloc$vec$mires_vec_hook$h1");
    for tid in [i32_ty, usize_ty, vec_i32, ref_vec_i32] {
        interns_top
            .types
            .insert(interns.types.get(tid).unwrap().clone());
    }
    let plan_top = run_case(
        &interns_top,
        vec![
            call_std(Some(ValueId(0)), StandardOperation::NativeVecNew, vec![]),
            call_std(
                Some(ValueId(0)),
                StandardOperation::VecClone,
                vec![ValueId(1)],
            ),
        ],
        vec![
            ValueDef {
                ty: vec_i32,
                origin: OriginId(0),
                carrier: Carrier::Baseline,
            },
            ValueDef {
                ty: ref_vec_i32,
                origin: OriginId(0),
                carrier: Carrier::Baseline,
            },
        ],
    );
    assert!(!plan_top.is_smi_arr_vec(&interns_top.types, vec_i32));
    assert!(!plan_top.is_packed_arr_vec(&interns_top.types, vec_i32));

    // Case 3: Rc<NodeI32> without VecClone/SliceToVec must remain TypedArray
    let plan_no_clone = run_case(
        &interns,
        vec![call_std(
            Some(ValueId(0)),
            StandardOperation::NativeVecNew,
            vec![],
        )],
        vec![
            ValueDef {
                ty: vec_i32,
                origin: OriginId(0),
                carrier: Carrier::Baseline,
            },
            ValueDef {
                ty: rc_node_i32,
                origin: OriginId(0),
                carrier: Carrier::Baseline,
            },
        ],
    );
    assert!(!plan_no_clone.is_smi_arr_vec(&interns.types, vec_i32));

    // Case 4: Rc<NodeI32> with VecClone AND VecCapacity must fail closed
    let plan_cap = run_case(
        &interns,
        vec![
            call_std(Some(ValueId(0)), StandardOperation::NativeVecNew, vec![]),
            call_std(
                Some(ValueId(0)),
                StandardOperation::VecClone,
                vec![ValueId(1)],
            ),
            call_std(
                Some(ValueId(3)),
                StandardOperation::VecCapacity,
                vec![ValueId(1)],
            ),
        ],
        vec![
            ValueDef {
                ty: vec_i32,
                origin: OriginId(0),
                carrier: Carrier::Baseline,
            },
            ValueDef {
                ty: ref_vec_i32,
                origin: OriginId(0),
                carrier: Carrier::Baseline,
            },
            ValueDef {
                ty: rc_node_i32,
                origin: OriginId(0),
                carrier: Carrier::Baseline,
            },
            ValueDef {
                ty: usize_ty,
                origin: OriginId(0),
                carrier: Carrier::Baseline,
            },
        ],
    );
    assert!(!plan_cap.is_smi_arr_vec(&interns.types, vec_i32));
}

#[test]
fn vec_clear_std_container_only_and_into_iter_preserve_packed_and_smi_vecs_and_fail_closed() {
    use mires_object::jir::types::IntWidth;

    let mut interns = Interns::new();
    let len_key = interns.intern_str("len");
    let buf_key = interns.intern_str("buf");
    let cap_key = interns.intern_str("cap");
    let pos_key = interns.intern_str("pos");
    let end_key = interns.intern_str("end");
    let children_key = interns.intern_str("children");
    let items_key = interns.intern_str("items");
    let vals_key = interns.intern_str("vals");
    let into_iter_name = interns.intern_str("IntoIter");
    let non_null_name = interns.intern_str("NonNull");
    let raw_vec_name = interns.intern_str("RawVec");
    let node_name = interns.intern_str("Node");
    let hook_sym = interns.intern_str("alloc$vec$mires_vec_hook$h1");
    let drop_slice_sym = interns.intern_str("core$ptr$drop_in_place$slice_node");
    let fallback_clear_sym = interns.intern_str("vec_node_clear_fallback");
    let user_fn_sym = interns.intern_str("user_observe_cap_or_ptr");

    let unit_ty = TypeId(1);
    let usize_ty = TypeId(2);
    let i32_ty = TypeId(3);
    let rc_i32 = TypeId(4);
    let vec_rc_i32 = TypeId(5);
    let node_ty = TypeId(6);
    let vec_node = TypeId(7);
    let mut_vec_node = TypeId(8);
    let ref_vec_node = TypeId(9);
    let ptr_mut_node = TypeId(10);
    let non_null_node = TypeId(11);
    let into_iter_node = TypeId(12);
    let slice_mut_node = TypeId(13);
    let vec_i32 = TypeId(20);
    let mut_vec_i32 = TypeId(21);
    let ref_vec_i32 = TypeId(22);
    let ptr_mut_i32 = TypeId(23);
    let non_null_i32 = TypeId(24);
    let into_iter_i32 = TypeId(25);
    let holder_ty = TypeId(26);
    let rc_holder_ty = TypeId(27);
    let raw_vec_i32 = TypeId(28);

    const ALLOC_CRATE: u64 = 2;

    interns
        .types
        .insert(make_desc(unit_ty.0, TypeKind::Tuple(Vec::new()), 0, false));
    interns.types.insert(make_desc(
        usize_ty.0,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        4,
        false,
    ));
    interns.types.insert(make_desc(
        i32_ty.0,
        TypeKind::Integer {
            signed: true,
            width: IntWidth::W32,
        },
        4,
        false,
    ));

    // `Rc<i32, Global>` (own drop, Global allocator, sized drop-free payload)
    let mut rc_i32_desc = make_desc(
        rc_i32.0,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: ALLOC_CRATE,
                local_hash: 201,
            },
            args: vec![i32_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: items_key,
                fields: IndexVec::new(),
                meta: StructMeta {
                    candidate: StructCandidate::Rc(HeapAllocator::Global),
                    ..StructMeta::default()
                },
            },
        },
        4,
        false,
    );
    rc_i32_desc.layout.drop = mires_object::jir::types::DropKind::Own;
    interns.types.insert(rc_i32_desc);

    let mk_vec_desc = |id: TypeId, elem: TypeId, needs_drop: bool| {
        let mut d = make_desc(
            id.0,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: ALLOC_CRATE,
                    local_hash: 100,
                },
                args: vec![elem],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: len_key,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(len_key),
                        ty: usize_ty,
                        offset: 0,
                    }]),
                    meta: StructMeta {
                        candidate: StructCandidate::Vec(HeapAllocator::Global),
                        ..StructMeta::default()
                    },
                },
            },
            12,
            true,
        );
        if needs_drop {
            d.layout.drop = mires_object::jir::types::DropKind::Own;
        }
        d
    };
    let mk_ref = |id: TypeId, pt: TypeId, mutable: bool| {
        let mut r = make_desc(
            id.0,
            TypeKind::Reference {
                pointee: pt,
                mutable,
            },
            4,
            false,
        );
        r.js.shape = JsShape::Pointer(PointerForm::Thin);
        r
    };
    let mk_raw_ptr = |id: TypeId, pt: TypeId| {
        let mut r = make_desc(
            id.0,
            TypeKind::RawPointer {
                pointee: pt,
                mutable: true,
            },
            4,
            false,
        );
        r.js.shape = JsShape::Pointer(PointerForm::Slot);
        r
    };
    let mk_non_null = |id: TypeId, ptr_ty: TypeId, elem: TypeId| {
        let mut d = make_desc(
            id.0,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 300,
                },
                args: vec![elem],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: non_null_name,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(buf_key),
                        ty: ptr_ty,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            4,
            false,
        );
        d.js.transparent = Some(mires_object::jir::types::TransparentField {
            field: mires_object::jir::types::FieldIdx(0),
            ty: ptr_ty,
        });
        d.js.peeled = ptr_ty;
        d
    };
    let mk_into_iter = |id: TypeId, elem: TypeId, nn_ty: TypeId| {
        make_desc(
            id.0,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: ALLOC_CRATE,
                    local_hash: 400,
                },
                args: vec![elem],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: into_iter_name,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(buf_key),
                            ty: nn_ty,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(cap_key),
                            ty: usize_ty,
                            offset: 4,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(pos_key),
                            ty: usize_ty,
                            offset: 8,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(end_key),
                            ty: usize_ty,
                            offset: 12,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            16,
            true,
        )
    };

    interns.types.insert(mk_vec_desc(vec_rc_i32, rc_i32, true));
    // Recursive struct `Node { children: Vec<Node>, items: Vec<Rc<i32>> }` (structural drop only!)
    let mut node_desc = make_desc(
        node_ty.0,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 9,
                local_hash: 1,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: node_name,
                fields: IndexVec::from(vec![
                    FieldDescriptor {
                        key: FieldKey::Name(children_key),
                        ty: vec_node,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: FieldKey::Name(items_key),
                        ty: vec_rc_i32,
                        offset: 12,
                    },
                ]),
                meta: StructMeta::default(),
            },
        },
        24,
        true,
    );
    node_desc.layout.drop = mires_object::jir::types::DropKind::Structural;
    interns.types.insert(node_desc);

    interns.types.insert(mk_vec_desc(vec_node, node_ty, true));
    interns.types.insert(mk_ref(mut_vec_node, vec_node, true));
    interns.types.insert(mk_ref(ref_vec_node, vec_node, false));
    interns.types.insert(mk_raw_ptr(ptr_mut_node, node_ty));
    interns
        .types
        .insert(mk_non_null(non_null_node, ptr_mut_node, node_ty));
    interns
        .types
        .insert(mk_into_iter(into_iter_node, node_ty, non_null_node));
    let mut slice_node_desc = make_desc(slice_mut_node.0, TypeKind::Slice(node_ty), 0, true);
    slice_node_desc.js.shape = JsShape::Pointer(PointerForm::FatSlice);
    interns.types.insert(slice_node_desc);

    // SMI candidate `Rc<Holder { vals: Vec<i32> }>`
    interns.types.insert(mk_vec_desc(vec_i32, i32_ty, true));
    interns.types.insert(mk_ref(mut_vec_i32, vec_i32, true));
    interns.types.insert(mk_ref(ref_vec_i32, vec_i32, false));
    interns.types.insert(mk_raw_ptr(ptr_mut_i32, i32_ty));
    interns
        .types
        .insert(mk_non_null(non_null_i32, ptr_mut_i32, i32_ty));
    interns
        .types
        .insert(mk_into_iter(into_iter_i32, i32_ty, non_null_i32));
    interns.types.insert(make_desc(
        holder_ty.0,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 9,
                local_hash: 2,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: vals_key,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Name(vals_key),
                    ty: vec_i32,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
        },
        12,
        true,
    ));
    interns.types.insert(make_desc(
        rc_holder_ty.0,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: ALLOC_CRATE,
                local_hash: 202,
            },
            args: vec![holder_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: vals_key,
                fields: IndexVec::new(),
                meta: StructMeta {
                    candidate: StructCandidate::Rc(HeapAllocator::Global),
                    ..StructMeta::default()
                },
            },
        },
        4,
        false,
    ));
    interns.types.insert(make_desc(
        raw_vec_i32.0,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: ALLOC_CRATE,
                local_hash: 500,
            },
            args: vec![i32_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: raw_vec_name,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Name(cap_key),
                    ty: usize_ty,
                    offset: 0,
                }]),
                meta: StructMeta {
                    well_known: Some(mires_object::jir::types::WellKnownAdt::RawVec),
                    ..StructMeta::default()
                },
            },
        },
        8,
        true,
    ));

    let call_std = |res: Option<ValueId>,
                    sym: mires_object::jir::StrId,
                    op: StandardOperation,
                    args: Vec<ValueId>| Op {
        result: res,
        origin: OriginId(0),
        kind: OpKind::Call {
            callee: RCallee::Direct {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id: ALLOC_CRATE,
                        local_hash: 50,
                    },
                    instantiation: 1,
                },
                link_name: sym,
            },
            args,
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Standard(op),
        },
    };
    let val_def = |ty: TypeId| ValueDef {
        ty,
        origin: OriginId(0),
        carrier: Carrier::Baseline,
    };

    // Build clean program:
    // 1. `Vec<Node>::clear` + `Vec<Node>::truncate` (fallback calls disqualifying NativeVecAsMutPtr,
    //    must be skipped because `Node` has std-container-only drops!).
    // 2. `Vec<Node>::drop` pattern (`NativeVecAsMutPtr` -> `SliceView(len)` -> `drop_in_place`).
    // 3. `Vec<Node>::into_iter` + `Vec<i32>::into_iter` (`NativeVecAsMutPtr` -> `NonNull` ->
    //    `IntoIter.buf`, `NativeVecCapacity` -> `IntoIter.cap`, plus `IntoIter.cap` read into
    //    `RawVec` drop dealloc-only!).
    // 4. `Vec<i32>::clone` so `vec_i32` qualifies for `smi_arr_vec_types`.
    let base_entry_values = vec![
        val_def(vec_node),       // 0
        val_def(mut_vec_node),   // 1
        val_def(ref_vec_node),   // 2
        val_def(usize_ty),       // 3: const / len
        val_def(ptr_mut_node),   // 4: as_mut_ptr (into_iter)
        val_def(non_null_node),  // 5: NonNull<Node>
        val_def(usize_ty),       // 6: capacity (into_iter)
        val_def(into_iter_node), // 7: IntoIter<Node>
        val_def(ptr_mut_node),   // 8: as_mut_ptr (drop)
        val_def(usize_ty),       // 9: vec.len field
        val_def(slice_mut_node), // 10: SliceView
        val_def(vec_i32),        // 11
        val_def(mut_vec_i32),    // 12
        val_def(ref_vec_i32),    // 13
        val_def(ptr_mut_i32),    // 14: as_mut_ptr (into_iter i32)
        val_def(non_null_i32),   // 15: NonNull<i32>
        val_def(usize_ty),       // 16: capacity (into_iter i32)
        val_def(into_iter_i32),  // 17: IntoIter<i32>
        val_def(usize_ty),       // 18: read IntoIter<i32>.cap (dealloc-only)
        val_def(raw_vec_i32),    // 19: RawVec<i32> (dropped)
        val_def(rc_holder_ty),   // 20
        val_def(unit_ty),        // 21
        val_def(vec_node),       // 22: `*self` deref of `mut_vec_node` in `Vec<Node>::drop`
    ];
    let base_entry_ops = vec![
        call_std(
            Some(ValueId(0)),
            hook_sym,
            StandardOperation::NativeVecNew,
            vec![],
        ),
        call_std(
            Some(ValueId(21)),
            fallback_clear_sym,
            StandardOperation::VecClear,
            vec![ValueId(1)],
        ),
        call_std(
            Some(ValueId(21)),
            fallback_clear_sym,
            StandardOperation::VecTruncate,
            vec![ValueId(1), ValueId(3)],
        ),
        // Vec<Node>::into_iter
        call_std(
            Some(ValueId(4)),
            hook_sym,
            StandardOperation::NativeVecAsMutPtr,
            vec![ValueId(1)],
        ),
        Op {
            result: Some(ValueId(5)),
            origin: OriginId(0),
            kind: OpKind::Cast {
                kind: CastKind::Transmute,
                v: ValueId(4),
                from: ptr_mut_node,
                to: non_null_node,
            },
        },
        call_std(
            Some(ValueId(6)),
            hook_sym,
            StandardOperation::NativeVecCapacity,
            vec![ValueId(2)],
        ),
        Op {
            result: Some(ValueId(7)),
            origin: OriginId(0),
            kind: OpKind::Aggregate {
                ty: into_iter_node,
                variant: 0,
                active_field: None,
                fields: vec![ValueId(5), ValueId(6), ValueId(3), ValueId(3)],
            },
        },
        // Vec<Node>::drop (`NativeVecAsMutPtr` -> `SliceView((*self).len)` -> `drop_in_place`)
        call_std(
            Some(ValueId(8)),
            hook_sym,
            StandardOperation::NativeVecAsMutPtr,
            vec![ValueId(1)],
        ),
        Op {
            result: Some(ValueId(22)),
            origin: OriginId(0),
            kind: OpKind::Deref(ValueId(1)),
        },
        Op {
            result: Some(ValueId(9)),
            origin: OriginId(0),
            kind: OpKind::Field {
                base: ValueId(22),
                variant: None,
                field: 0,
            },
        },
        Op {
            result: Some(ValueId(10)),
            origin: OriginId(0),
            kind: OpKind::SliceView {
                ptr: ValueId(8),
                len: ValueId(9),
            },
        },
        Op {
            result: None,
            origin: OriginId(0),
            kind: OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 1,
                            local_hash: 99,
                        },
                        instantiation: 0,
                    },
                    link_name: drop_slice_sym,
                },
                args: vec![ValueId(10)],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::DropInPlace),
            },
        },
        // Vec<i32>::clone + Vec<i32>::into_iter + dealloc-only IntoIter<i32>.cap read
        call_std(
            Some(ValueId(11)),
            hook_sym,
            StandardOperation::NativeVecNew,
            vec![],
        ),
        call_std(
            Some(ValueId(11)),
            hook_sym,
            StandardOperation::VecClone,
            vec![ValueId(13)],
        ),
        call_std(
            Some(ValueId(14)),
            hook_sym,
            StandardOperation::NativeVecAsMutPtr,
            vec![ValueId(12)],
        ),
        Op {
            result: Some(ValueId(15)),
            origin: OriginId(0),
            kind: OpKind::Aggregate {
                ty: non_null_i32,
                variant: 0,
                active_field: None,
                fields: vec![ValueId(14)],
            },
        },
        call_std(
            Some(ValueId(16)),
            hook_sym,
            StandardOperation::NativeVecCapacity,
            vec![ValueId(13)],
        ),
        Op {
            result: Some(ValueId(17)),
            origin: OriginId(0),
            kind: OpKind::Aggregate {
                ty: into_iter_i32,
                variant: 0,
                active_field: None,
                fields: vec![ValueId(15), ValueId(16), ValueId(3), ValueId(3)],
            },
        },
        Op {
            result: Some(ValueId(18)),
            origin: OriginId(0),
            kind: OpKind::Field {
                base: ValueId(17),
                variant: None,
                field: 1, // cap
            },
        },
        Op {
            result: Some(ValueId(19)),
            origin: OriginId(0),
            kind: OpKind::Aggregate {
                ty: raw_vec_i32,
                variant: 0,
                active_field: None,
                fields: vec![ValueId(18)],
            },
        },
        Op {
            result: None,
            origin: OriginId(0),
            kind: OpKind::Drop {
                root: Root::Value(ValueId(19)),
                path: Vec::new(),
                glue: DropGlue::None,
            },
        },
    ];

    let run_prog = |extra_ops: Vec<Op>, extra_vals: Vec<ValueDef>| {
        let mut ops = base_entry_ops.clone();
        ops.extend(extra_ops);
        let mut vals = base_entry_values.clone();
        vals.extend(extra_vals);

        // Disqualifying clear fallback (must stay unreachable when `vec_method_intercept` accepts `Node`!).
        let clear_fallback = empty_func(
            2,
            vec![call_std(
                Some(ValueId(1)),
                hook_sym,
                StandardOperation::NativeVecAsMutPtr,
                vec![ValueId(0)],
            )],
            vec![val_def(mut_vec_node), val_def(ptr_mut_node)],
        );
        let drop_slice_fn = empty_func(3, vec![], vec![val_def(slice_mut_node)]);
        let user_fn = empty_func(4, vec![], vec![val_def(usize_ty)]);

        let mut table = BTreeMap::new();
        let mut funcs = BTreeMap::new();
        for (name, exported, func) in [
            ("entry", true, empty_func(1, ops, vals)),
            ("vec_node_clear_fallback", false, clear_fallback),
            ("core$ptr$drop_in_place$slice_node", false, drop_slice_fn),
            ("user_observe_cap_or_ptr", false, user_fn),
        ] {
            let jn = JsName::new(name.to_owned());
            table.insert(
                jn.clone(),
                make_item(
                    name,
                    name,
                    ItemKind::Fn,
                    exported,
                    AllocatorProvider::Default,
                    Some(interns.clone()),
                    BodySemantic::Ordinary,
                ),
            );
            funcs.insert(jn, Ok(func));
        }
        analyze_reachable(
            &table,
            &funcs,
            &BTreeMap::new(),
            &crate::opts::Opts::default()
                .with_optimized()
                .with_profile(Some(Profile::ReleaseSpeed)),
            ByteViewPlan::proxy_free_elide_scalar(),
        )
    };

    // 1. Positive: `Vec<Node>` stays in `packed_arr_vec_types` and `Vec<i32>` stays in `smi_arr_vec_types`!
    let plan_ok = run_prog(Vec::new(), Vec::new());
    assert!(
        plan_ok.is_packed_arr_vec(&interns.types, vec_node),
        "Vec<Node> with std-container-only clear/truncate + Vec::drop + Vec::into_iter must stay packed_arr_vec"
    );
    assert!(
        plan_ok.is_smi_arr_vec(&interns.types, vec_i32),
        "Vec<i32> with Vec::into_iter + dealloc-only IntoIter.cap read must stay smi_arr_vec"
    );

    // 2. Negative: non-dealloc read of `IntoIter<i32>.cap` (e.g. `IntoIter::into_vecdeque`) MUST disqualify!
    let bad_cap_v = ValueId(base_entry_values.len() as u32);
    let plan_bad_into_iter_cap = run_prog(
        vec![
            Op {
                result: Some(bad_cap_v),
                origin: OriginId(0),
                kind: OpKind::Field {
                    base: ValueId(17),
                    variant: None,
                    field: 1, // IntoIter<i32>.cap
                },
            },
            Op {
                result: None,
                origin: OriginId(0),
                kind: OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 9,
                                local_hash: 4,
                            },
                            instantiation: 0,
                        },
                        link_name: user_fn_sym,
                    },
                    args: vec![bad_cap_v],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
            },
        ],
        vec![val_def(usize_ty)],
    );
    assert!(
        !plan_bad_into_iter_cap.is_smi_arr_vec(&interns.types, vec_i32),
        "non-dealloc read of IntoIter<i32>.cap (e.g. into_vecdeque) must disqualify smi_arr_vec"
    );
    assert!(
        plan_bad_into_iter_cap.is_packed_arr_vec(&interns.types, vec_node),
        "disqualifying Vec<i32> via IntoIter<i32>.cap must not poison unrelated Vec<Node>"
    );

    // 3. Negative: `NativeVecAsMutPtr` flowing into `StoreThrough` MUST disqualify `Vec<Node>`!
    let bad_ptr_v = ValueId(base_entry_values.len() as u32);
    let bad_node_v = ValueId(base_entry_values.len() as u32 + 1);
    let plan_bad_write = run_prog(
        vec![
            call_std(
                Some(bad_ptr_v),
                hook_sym,
                StandardOperation::NativeVecAsMutPtr,
                vec![ValueId(1)],
            ),
            Op {
                result: None,
                origin: OriginId(0),
                kind: OpKind::StoreThrough {
                    ptr: bad_ptr_v,
                    v: bad_node_v,
                },
            },
        ],
        vec![val_def(ptr_mut_node), val_def(node_ty)],
    );
    assert!(
        !plan_bad_write.is_packed_arr_vec(&interns.types, vec_node),
        "NativeVecAsMutPtr flowing into StoreThrough must disqualify packed_arr_vec"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "tests packed_arr_vec Move/reborrow Vec::drop + std-container Vec::insert in monolithic and partition_facts"
)]
fn packed_arr_vec_accepts_vec_drop_move_reborrow_and_std_container_insert() {
    use mires_jir_ssa::repr::{Proj, RBlock, RTerm, ValueDef};
    use mires_object::item::AllocatorProvider;
    use mires_object::jir::origin::{CallerLocation, OriginId};
    use mires_object::jir::semantic::{
        AbiSignature, BodySemantic, CallSemantic, DropGlue, ItemId, Signature, StandardOperation,
    };
    use mires_object::jir::types::{
        AdtKind, DropKind, FieldDescriptor, FieldKey, HeapAllocator, IntWidth, JsFacts, JsShape,
        LayoutFacts, NominalAbi, PinnedBoundary, PointerForm, StructCandidate, StructMeta,
        TypeDescriptor, TypeKind,
    };
    use mires_object::opts::Profile;
    use std::num::NonZeroU64;

    let mut interns = Interns::new();
    let unit_ty = TypeId(1);
    let usize_ty = TypeId(2);
    let node_ty = TypeId(3);
    let rc_node = TypeId(4);
    let custom_drop = TypeId(5);
    let vec_rc = TypeId(6);
    let mut_vec_rc = TypeId(7);
    let ptr_mut_rc = TypeId(8);
    let slice_mut_rc = TypeId(9);
    let ptr_usize = TypeId(10);
    let vec_custom = TypeId(11);
    let mut_vec_custom = TypeId(12);
    let ptr_mut_custom = TypeId(13);

    let len_sym = interns.intern_str("len");
    let val_sym = interns.intern_str("val");
    let vec_sym = interns.intern_str("Vec");
    let rc_sym = interns.intern_str("Rc");
    let node_sym = interns.intern_str("Node");
    let custom_sym = interns.intern_str("CustomDrop");
    let hook_sym = interns.intern_str("std_vec_hook");
    let agg_raw_ptr_sym = interns.intern_str("aggregate_raw_ptr");
    let insert_rc_fb_sym = interns.intern_str("vec_rc_insert_fallback");
    let insert_custom_fb_sym = interns.intern_str("vec_custom_insert_fallback");
    let vec_drop_sym = interns.intern_str("core$ptr$drop_in_place$vec_rc");
    let slice_drop_sym = interns.intern_str("core$ptr$drop_in_place$slice_rc");

    let mk_ptr = |id: TypeId, pointee: TypeId, is_ref: bool, mutable: bool| TypeDescriptor {
        id,
        name: None,
        kind: if is_ref {
            TypeKind::Reference { pointee, mutable }
        } else {
            TypeKind::RawPointer { pointee, mutable }
        },
        layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            shape: JsShape::Pointer(if is_ref {
                PointerForm::Thin
            } else {
                PointerForm::Slot
            }),
            ..JsFacts::plain(id)
        },
    };
    interns.types.insert(TypeDescriptor {
        id: unit_ty,
        name: None,
        kind: TypeKind::Tuple(Vec::new()),
        layout: LayoutFacts::zst(),
        js: JsFacts::plain(unit_ty),
    });
    interns.types.insert(TypeDescriptor {
        id: usize_ty,
        name: None,
        kind: TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
        js: JsFacts::plain(usize_ty),
    });
    interns.types.insert(TypeDescriptor {
        id: node_ty,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 7,
                local_hash: 1,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: node_sym,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Name(val_sym),
                    ty: usize_ty,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            is_indirect: true,
            ..JsFacts::plain(node_ty)
        },
    });
    interns.types.insert(TypeDescriptor {
        id: rc_node,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 40,
            },
            args: vec![node_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: rc_sym,
                fields: IndexVec::new(),
                meta: StructMeta {
                    candidate: StructCandidate::Rc(HeapAllocator::Global),
                    ..StructMeta::default()
                },
            },
        },
        layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()).with_drop(DropKind::Own),
        js: JsFacts::plain(rc_node),
    });
    interns.types.insert(TypeDescriptor {
        id: custom_drop,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 7,
                local_hash: 2,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: custom_sym,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Name(val_sym),
                    ty: usize_ty,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()).with_drop(DropKind::Own),
        js: JsFacts {
            is_indirect: true,
            ..JsFacts::plain(custom_drop)
        },
    });
    for (vty, elem, hash) in [(vec_rc, rc_node, 50u64), (vec_custom, custom_drop, 51u64)] {
        interns.types.insert(TypeDescriptor {
            id: vty,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: hash,
                },
                args: vec![elem],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: vec_sym,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(len_sym),
                        ty: usize_ty,
                        offset: 8,
                    }]),
                    meta: StructMeta {
                        candidate: StructCandidate::Vec(HeapAllocator::Global),
                        ..StructMeta::default()
                    },
                },
            },
            layout: LayoutFacts::sized(12, NonZeroU64::new(4).unwrap()).with_drop(DropKind::Own),
            js: JsFacts {
                is_indirect: true,
                ..JsFacts::plain(vty)
            },
        });
    }
    interns.types.insert(mk_ptr(mut_vec_rc, vec_rc, true, true));
    interns
        .types
        .insert(mk_ptr(ptr_mut_rc, rc_node, false, true));
    interns.types.insert(TypeDescriptor {
        id: slice_mut_rc,
        name: None,
        kind: TypeKind::RawPointer {
            pointee: rc_node,
            mutable: true,
        },
        layout: LayoutFacts::sized(8, NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            shape: JsShape::Pointer(PointerForm::FatSlice),
            ..JsFacts::plain(slice_mut_rc)
        },
    });
    interns
        .types
        .insert(mk_ptr(ptr_usize, usize_ty, true, false));
    interns
        .types
        .insert(mk_ptr(mut_vec_custom, vec_custom, true, true));
    interns
        .types
        .insert(mk_ptr(ptr_mut_custom, custom_drop, false, true));

    let val_def = |ty: TypeId| ValueDef {
        ty,
        carrier: mires_jir_ssa::repr::Carrier::Baseline,
        origin: OriginId(0),
    };
    let call_std = |res: Option<ValueId>,
                    link: mires_object::jir::interns::StrId,
                    op: StandardOperation,
                    args: Vec<ValueId>| Op {
        result: res,
        origin: OriginId(0),
        kind: OpKind::Call {
            callee: RCallee::Direct {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id: 2,
                        local_hash: op as u64 + 200,
                    },
                    instantiation: 0,
                },
                link_name: link,
            },
            args,
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Standard(op),
        },
    };
    let mk_fn = |hash: u64, ops: Vec<Op>, vals: Vec<ValueDef>, params: Vec<ValueId>| Func {
        item: ItemId {
            definition: DefinitionId {
                crate_id: 9,
                local_hash: hash,
            },
            instantiation: 0,
        },
        sig: Signature {
            arguments: params.iter().map(|p| vals[p.0 as usize].ty).collect(),
            result: unit_ty,
            abi: AbiSignature::default(),
        },
        cells: IndexVec::new(),
        values: IndexVec::from(vals),
        blocks: IndexVec::from(vec![RBlock {
            params,
            plain_ops: ops,
            term: RTerm::Return(None),
        }]),
    };

    let run = |bad_drop_len: bool| {
        // `Vec<Rc<Node>>::drop`: reborrows `&mut *self` via `BorrowView([Deref])`, moves the
        // `as_mut_ptr()` result via `OpKind::Move`, reads `(*self).len` via
        // `OpKind::Deref(BorrowView([Deref, Field(0)]))`, builds raw slice via
        // `aggregate_raw_ptr`, and drops `(*slice)`.
        let drop_len_val = if bad_drop_len { ValueId(1) } else { ValueId(6) };
        let vec_drop_fn = mk_fn(
            10,
            vec![
                Op {
                    result: Some(ValueId(2)),
                    origin: OriginId(0),
                    kind: OpKind::BorrowView {
                        root: Root::Value(ValueId(0)),
                        path: vec![Proj::Deref],
                        mutable: true,
                    },
                },
                call_std(
                    Some(ValueId(3)),
                    hook_sym,
                    StandardOperation::NativeVecAsMutPtr,
                    vec![ValueId(2)],
                ),
                Op {
                    result: Some(ValueId(4)),
                    origin: OriginId(0),
                    kind: OpKind::Move(ValueId(3)),
                },
                Op {
                    result: Some(ValueId(5)),
                    origin: OriginId(0),
                    kind: OpKind::BorrowView {
                        root: Root::Value(ValueId(0)),
                        path: vec![
                            Proj::Deref,
                            Proj::Field {
                                field: 0,
                                ty: usize_ty,
                            },
                        ],
                        mutable: false,
                    },
                },
                Op {
                    result: Some(ValueId(6)),
                    origin: OriginId(0),
                    kind: OpKind::Deref(ValueId(5)),
                },
                Op {
                    result: Some(ValueId(7)),
                    origin: OriginId(0),
                    kind: OpKind::Intrinsic {
                        name: agg_raw_ptr_sym,
                        args: vec![ValueId(4), drop_len_val],
                        types: Vec::new(),
                        fallback: None,
                        track_caller: CallerLocation::None,
                    },
                },
                Op {
                    result: Some(ValueId(8)),
                    origin: OriginId(0),
                    kind: OpKind::Move(ValueId(7)),
                },
                Op {
                    result: None,
                    origin: OriginId(0),
                    kind: OpKind::Drop {
                        root: Root::Value(ValueId(8)),
                        path: vec![Proj::Deref],
                        glue: DropGlue::Direct(mires_object::jir::semantic::DirectItemRef {
                            item: ItemId {
                                definition: DefinitionId {
                                    crate_id: 9,
                                    local_hash: 11,
                                },
                                instantiation: 0,
                            },
                            link_name: slice_drop_sym,
                        }),
                    },
                },
            ],
            vec![
                val_def(mut_vec_rc),
                val_def(usize_ty),
                val_def(mut_vec_rc),
                val_def(ptr_mut_rc),
                val_def(ptr_mut_rc),
                val_def(ptr_usize),
                val_def(usize_ty),
                val_def(slice_mut_rc),
                val_def(slice_mut_rc),
            ],
            vec![ValueId(0), ValueId(1)],
        );

        let entry_fn = mk_fn(
            1,
            vec![
                call_std(
                    Some(ValueId(0)),
                    hook_sym,
                    StandardOperation::NativeVecNew,
                    vec![],
                ),
                call_std(
                    None,
                    insert_rc_fb_sym,
                    StandardOperation::VecInsert,
                    vec![ValueId(1), ValueId(2), ValueId(3)],
                ),
                Op {
                    result: None,
                    origin: OriginId(0),
                    kind: OpKind::Call {
                        callee: RCallee::Direct {
                            item: ItemId {
                                definition: DefinitionId {
                                    crate_id: 9,
                                    local_hash: 10,
                                },
                                instantiation: 0,
                            },
                            link_name: vec_drop_sym,
                        },
                        args: vec![ValueId(1), ValueId(2)],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Standard(StandardOperation::DropInPlace),
                    },
                },
                call_std(
                    Some(ValueId(4)),
                    hook_sym,
                    StandardOperation::NativeVecNew,
                    vec![],
                ),
                call_std(
                    None,
                    insert_custom_fb_sym,
                    StandardOperation::VecInsert,
                    vec![ValueId(5), ValueId(2), ValueId(6)],
                ),
            ],
            vec![
                val_def(vec_rc),
                val_def(mut_vec_rc),
                val_def(usize_ty),
                val_def(rc_node),
                val_def(vec_custom),
                val_def(mut_vec_custom),
                val_def(custom_drop),
            ],
            vec![ValueId(1), ValueId(2), ValueId(3), ValueId(5), ValueId(6)],
        );

        let insert_rc_fb = mk_fn(
            2,
            vec![call_std(
                Some(ValueId(1)),
                hook_sym,
                StandardOperation::NativeVecAsMutPtr,
                vec![ValueId(0)],
            )],
            vec![val_def(mut_vec_rc), val_def(ptr_mut_rc)],
            vec![ValueId(0)],
        );
        let insert_custom_fb = mk_fn(
            3,
            vec![call_std(
                Some(ValueId(1)),
                hook_sym,
                StandardOperation::NativeVecAsMutPtr,
                vec![ValueId(0)],
            )],
            vec![val_def(mut_vec_custom), val_def(ptr_mut_custom)],
            vec![ValueId(0)],
        );
        let slice_drop_fn = mk_fn(11, vec![], vec![val_def(slice_mut_rc)], vec![ValueId(0)]);

        let mut table = BTreeMap::new();
        let mut funcs = BTreeMap::new();
        for (name, exported, func) in [
            ("entry", true, entry_fn),
            ("core$ptr$drop_in_place$vec_rc", false, vec_drop_fn),
            ("core$ptr$drop_in_place$slice_rc", false, slice_drop_fn),
            ("vec_rc_insert_fallback", false, insert_rc_fb),
            ("vec_custom_insert_fallback", false, insert_custom_fb),
        ] {
            let jn = JsName::new(name.to_owned());
            table.insert(
                jn.clone(),
                make_item(
                    name,
                    name,
                    ItemKind::Fn,
                    exported,
                    AllocatorProvider::Default,
                    Some(interns.clone()),
                    BodySemantic::Ordinary,
                ),
            );
            funcs.insert(jn, Ok(func));
        }

        let opts = crate::opts::Opts::default()
            .with_optimized()
            .with_profile(Some(Profile::ReleaseSpeed));
        let whole = analyze_reachable(
            &table,
            &funcs,
            &BTreeMap::new(),
            &opts,
            ByteViewPlan::proxy_free_elide_scalar(),
        );
        let all_names: Vec<JsName> = table.keys().cloned().collect();
        let pf = partition_facts::scan_partition_heap_facts(
            &table,
            &funcs,
            &all_names,
            &BTreeSet::new(),
            None,
        );
        let solved = partition_facts::solve_heap_and_byte_views_from_partition_facts(
            &[&pf],
            &opts,
            false,
            false,
            &BTreeMap::new(),
            None,
        );
        assert_eq!(
            solved.analysis.plan.packed_arr_vec_types(),
            whole.packed_arr_vec_types(),
            "monolithic and partition_facts packed_arr_vec_types must match"
        );
        whole
    };

    let plan_ok = run(false);
    assert!(
        plan_ok.is_packed_arr_vec(&interns.types, vec_rc),
        "Vec<Rc<Node>> with OpKind::Move + &mut *self reborrow + Deref(BorrowView([Deref, Field(len)])) + aggregate_raw_ptr Vec::drop and std-container Vec::insert must commit to packed_arr_vec_types"
    );
    assert!(
        !plan_ok.is_packed_arr_vec(&interns.types, vec_custom),
        "Vec<CustomDrop> with custom-Drop Vec::insert must fail closed (fallback as_mut_ptr remains reachable)"
    );

    let plan_bad_len = run(true);
    assert!(
        !plan_bad_len.is_packed_arr_vec(&interns.types, vec_rc),
        "Vec::drop-like aggregate_raw_ptr with non-self.len length must fail closed"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "tests unboxed_box_types positive, fail-closed negative, ThinLTO wire/solve parity, and partition cache hash isolation"
)]
fn unboxed_box_analysis_positive_negative_and_partition_parity() {
    use mires_jir_ssa::repr::{Proj, RBlock, RTerm, ValueDef};
    use mires_object::item::AllocatorProvider;
    use mires_object::jir::origin::{CallerLocation, OriginId};
    use mires_object::jir::semantic::{
        AbiSignature, BodySemantic, CallSemantic, CastKind, ConstTree, ItemId, Signature,
        StandardOperation,
    };
    use mires_object::jir::types::{
        AdtKind, DropKind, EnumBoundaryKind, EnumMeta, EnumTagLayout, FieldDescriptor, FieldKey,
        HeapAllocator, IntWidth, JsFacts, JsShape, LayoutFacts, NominalAbi, PinnedBoundary,
        PointerForm, SpecializedEnumRepr, StructCandidate, StructMeta, TypeDescriptor, TypeKind,
        VariantDescriptor, VariantIdx, WireEnumRepr,
    };
    use mires_object::opts::Profile;
    use std::num::NonZeroU64;

    let mut interns = Interns::new();
    let unit_ty = TypeId(1);
    let u32_ty = TypeId(2);
    let node_ty = TypeId(3);
    let quad_ty = TypeId(4);
    let custom_drop_ty = TypeId(5);
    let arr_ty = TypeId(6);
    let null_niche_enum_ty = TypeId(7);
    let leaf_ty = TypeId(8);
    let outer_ty = TypeId(9);

    let ptr_node = TypeId(20);
    let ptr_quad = TypeId(21);
    let ptr_custom = TypeId(22);
    let ptr_arr = TypeId(23);
    let ptr_nn = TypeId(24);
    let ptr_leaf = TypeId(25);
    let ptr_outer = TypeId(26);

    let box_node = TypeId(30);
    let box_quad = TypeId(31);
    let box_custom = TypeId(32);
    let box_arr = TypeId(33);
    let box_nn = TypeId(34);
    let box_leaf = TypeId(35);
    let box_outer = TypeId(36);

    let opt_box_quad = TypeId(40);
    let children_arr = TypeId(41);
    let children_slice = TypeId(42);
    let ref_children_arr = TypeId(43);
    let ref_children_slice = TypeId(44);
    let ref_mut_box_quad = TypeId(45);
    let ref_node = TypeId(46);

    let s_box = interns.intern_str("Box");
    let s_node = interns.intern_str("Node");
    let s_leaf = interns.intern_str("Leaf");
    let s_internal = interns.intern_str("Internal");
    let s_none = interns.intern_str("None");
    let s_some = interns.intern_str("Some");
    let s_val = interns.intern_str("val");
    let s_children = interns.intern_str("children");
    let s_inner = interns.intern_str("inner");
    let s_box_new = interns.intern_str("mires_box_new");
    let s_box_drop = interns.intern_str("box_quad_drop");
    let raw_alloc_sym = interns.intern_str("__rust_alloc");

    let mk_ptr = |id: TypeId, pointee: TypeId, is_ref: bool, mutable: bool| TypeDescriptor {
        id,
        name: None,
        kind: if is_ref {
            TypeKind::Reference { pointee, mutable }
        } else {
            TypeKind::RawPointer { pointee, mutable }
        },
        layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            shape: JsShape::Pointer(if is_ref {
                PointerForm::Thin
            } else {
                PointerForm::Slot
            }),
            ..JsFacts::plain(id)
        },
    };
    let mk_box = |id: TypeId, pointee: TypeId, peeled_ptr: TypeId, hash: u64| TypeDescriptor {
        id,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: hash,
            },
            args: vec![pointee],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_box,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Transparent,
                    ty: peeled_ptr,
                    offset: 0,
                }]),
                meta: StructMeta {
                    candidate: StructCandidate::Box(HeapAllocator::Global),
                    ..StructMeta::default()
                },
            },
        },
        layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()).with_drop(DropKind::Own),
        js: JsFacts {
            peeled: peeled_ptr,
            shape: JsShape::Pointer(PointerForm::Slot),
            ..JsFacts::plain(id)
        },
    };

    interns.types.insert(TypeDescriptor {
        id: unit_ty,
        name: None,
        kind: TypeKind::Tuple(Vec::new()),
        layout: LayoutFacts::zst(),
        js: JsFacts::plain(unit_ty),
    });
    interns.types.insert(TypeDescriptor {
        id: u32_ty,
        name: None,
        kind: TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
        js: JsFacts::plain(u32_ty),
    });
    for (id, hash, drop) in [
        (node_ty, 10u64, DropKind::None),
        (custom_drop_ty, 11u64, DropKind::Own),
        (leaf_ty, 12u64, DropKind::None),
    ] {
        interns.types.insert(TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 7,
                    local_hash: hash,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_node,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_val),
                        ty: u32_ty,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()).with_drop(drop),
            js: JsFacts {
                is_indirect: true,
                ..JsFacts::plain(id)
            },
        });
    }
    interns.types.insert(TypeDescriptor {
        id: arr_ty,
        name: None,
        kind: TypeKind::Array {
            element: u32_ty,
            length: 4,
        },
        layout: LayoutFacts::sized(16, NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            is_indirect: true,
            ..JsFacts::plain(arr_ty)
        },
    });
    interns.types.insert(TypeDescriptor {
        id: null_niche_enum_ty,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 7,
                local_hash: 13,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Enum {
                variants: IndexVec::from(vec![
                    VariantDescriptor {
                        name: s_none,
                        logical_discr: 0,
                        fields: IndexVec::new(),
                    },
                    VariantDescriptor {
                        name: s_some,
                        logical_discr: 1,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Transparent,
                            ty: ptr_node,
                            offset: 0,
                        }]),
                    },
                ]),
                tag_layout: EnumTagLayout::None,
                result_ok_variant: None,
                tag_key: None,
                meta: EnumMeta::default(),
            },
        },
        layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            is_indirect: true,
            shape: JsShape::Enum(WireEnumRepr::Tag { fieldless: false }),
            ..JsFacts::plain(null_niche_enum_ty)
        },
    });
    interns.types.set_specialized_enum_repr(
        null_niche_enum_ty,
        SpecializedEnumRepr::NullNiche {
            none_variant: VariantIdx(0),
            some_variant: VariantIdx(1),
        },
    );
    interns.types.insert(TypeDescriptor {
        id: opt_box_quad,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 99,
            },
            args: vec![box_quad],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Enum {
                variants: IndexVec::from(vec![
                    VariantDescriptor {
                        name: s_none,
                        logical_discr: 0,
                        fields: IndexVec::new(),
                    },
                    VariantDescriptor {
                        name: s_some,
                        logical_discr: 1,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Transparent,
                            ty: box_quad,
                            offset: 0,
                        }]),
                    },
                ]),
                tag_layout: EnumTagLayout::None,
                result_ok_variant: None,
                tag_key: None,
                meta: EnumMeta {
                    boundary_kind: EnumBoundaryKind::Option,
                    ..EnumMeta::default()
                },
            },
        },
        layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()).with_drop(DropKind::Structural),
        js: JsFacts {
            shape: JsShape::Enum(WireEnumRepr::Tag { fieldless: false }),
            ..JsFacts::plain(opt_box_quad)
        },
    });
    interns.types.set_specialized_enum_repr(
        opt_box_quad,
        SpecializedEnumRepr::NullNiche {
            none_variant: VariantIdx(0),
            some_variant: VariantIdx(1),
        },
    );
    interns.types.insert(TypeDescriptor {
        id: children_arr,
        name: None,
        kind: TypeKind::Array {
            element: opt_box_quad,
            length: 4,
        },
        layout: LayoutFacts::sized(16, NonZeroU64::new(4).unwrap()).with_drop(DropKind::Structural),
        js: JsFacts {
            is_indirect: true,
            ..JsFacts::plain(children_arr)
        },
    });
    interns.types.insert(TypeDescriptor {
        id: children_slice,
        name: None,
        kind: TypeKind::Slice(opt_box_quad),
        layout: LayoutFacts::unsized_layout(0, NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            is_indirect: true,
            ..JsFacts::plain(children_slice)
        },
    });
    interns.types.insert(TypeDescriptor {
        id: quad_ty,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 7,
                local_hash: 14,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Enum {
                variants: IndexVec::from(vec![
                    VariantDescriptor {
                        name: s_leaf,
                        logical_discr: 0,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Name(s_val),
                            ty: u32_ty,
                            offset: 4,
                        }]),
                    },
                    VariantDescriptor {
                        name: s_internal,
                        logical_discr: 1,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Name(s_children),
                            ty: children_arr,
                            offset: 4,
                        }]),
                    },
                ]),
                tag_layout: EnumTagLayout::None,
                result_ok_variant: None,
                tag_key: None,
                meta: EnumMeta::default(),
            },
        },
        layout: LayoutFacts::sized(20, NonZeroU64::new(4).unwrap()).with_drop(DropKind::Structural),
        js: JsFacts {
            is_indirect: true,
            shape: JsShape::Enum(WireEnumRepr::Tag { fieldless: false }),
            ..JsFacts::plain(quad_ty)
        },
    });
    interns.types.insert(TypeDescriptor {
        id: outer_ty,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 7,
                local_hash: 15,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_node,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Name(s_inner),
                    ty: box_leaf,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(4, NonZeroU64::new(4).unwrap()).with_drop(DropKind::Structural),
        js: JsFacts {
            is_indirect: true,
            ..JsFacts::plain(outer_ty)
        },
    });

    for (pid, pt) in [
        (ptr_node, node_ty),
        (ptr_quad, quad_ty),
        (ptr_custom, custom_drop_ty),
        (ptr_arr, arr_ty),
        (ptr_nn, null_niche_enum_ty),
        (ptr_leaf, leaf_ty),
        (ptr_outer, outer_ty),
    ] {
        interns.types.insert(mk_ptr(pid, pt, false, true));
    }
    for (bid, pt, pid, hash) in [
        (box_node, node_ty, ptr_node, 100u64),
        (box_quad, quad_ty, ptr_quad, 101),
        (box_custom, custom_drop_ty, ptr_custom, 102),
        (box_arr, arr_ty, ptr_arr, 103),
        (box_nn, null_niche_enum_ty, ptr_nn, 104),
        (box_leaf, leaf_ty, ptr_leaf, 105),
        (box_outer, outer_ty, ptr_outer, 106),
    ] {
        interns.types.insert(mk_box(bid, pt, pid, hash));
    }
    interns
        .types
        .insert(mk_ptr(ref_children_arr, children_arr, true, false));
    interns
        .types
        .insert(mk_ptr(ref_children_slice, children_slice, true, false));
    interns
        .types
        .insert(mk_ptr(ref_mut_box_quad, box_quad, true, true));
    interns.types.insert(mk_ptr(ref_node, node_ty, true, false));

    let val_def = |ty: TypeId| ValueDef {
        ty,
        carrier: mires_jir_ssa::repr::Carrier::Baseline,
        origin: OriginId(0),
    };
    let box_new_op = |res: ValueId, arg: ValueId| Op {
        result: Some(res),
        origin: OriginId(0),
        kind: OpKind::Call {
            callee: RCallee::Direct {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id: 2,
                        local_hash: 500,
                    },
                    instantiation: 0,
                },
                link_name: s_box_new,
            },
            args: vec![arg],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Standard(StandardOperation::BoxNew),
        },
    };

    #[derive(Clone, Copy, Debug)]
    enum DisqCase {
        Clean,
        FieldIntoRaw,
        AggregateFromRaw,
        CastBox,
        RawViewDeref,
        PointeeBoxTracked,
        InnerBoxDisqualified,
        RawAllocReachable,
    }

    let run = |case: DisqCase| {
        let mut ops = vec![
            box_new_op(ValueId(7), ValueId(0)),  // Box<Node>
            box_new_op(ValueId(8), ValueId(1)),  // Box<Quad>
            box_new_op(ValueId(9), ValueId(2)),  // Box<CustomDrop>
            box_new_op(ValueId(10), ValueId(3)), // Box<[u32; 4]>
            box_new_op(ValueId(11), ValueId(4)), // Box<NullNicheEnum>
            box_new_op(ValueId(12), ValueId(5)), // Box<Leaf>
            box_new_op(ValueId(13), ValueId(6)), // Box<Outer>
            // Const Option::<Box<Quad>>::None must NOT disqualify Box<Quad>.
            Op {
                result: Some(ValueId(14)),
                origin: OriginId(0),
                kind: OpKind::Const(ConstTree::Variant {
                    variant: VariantIdx(0),
                    fields: Vec::new(),
                }),
            },
            // Array-to-slice unsizing coercion &[Option<Box<Quad>>; 4] -> &[Option<Box<Quad>>]
            // must NOT disqualify Box<Quad>.
            Op {
                result: Some(ValueId(16)),
                origin: OriginId(0),
                kind: OpKind::Cast {
                    kind: CastKind::PointerCoercion,
                    v: ValueId(15),
                    from: ref_children_arr,
                    to: ref_children_slice,
                },
            },
            // Call <Box<Quad> as Drop>::drop (whose internal self.0 must NOT disqualify Box<Quad>).
            Op {
                result: None,
                origin: OriginId(0),
                kind: OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 2,
                                local_hash: 501,
                            },
                            instantiation: 0,
                        },
                        link_name: s_box_drop,
                    },
                    args: vec![ValueId(17)],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::BoxDrop),
                },
            },
        ];
        let mut vals = vec![
            val_def(node_ty),            // 0
            val_def(quad_ty),            // 1
            val_def(custom_drop_ty),     // 2
            val_def(arr_ty),             // 3
            val_def(null_niche_enum_ty), // 4
            val_def(leaf_ty),            // 5
            val_def(outer_ty),           // 6
            val_def(box_node),           // 7
            val_def(box_quad),           // 8
            val_def(box_custom),         // 9
            val_def(box_arr),            // 10
            val_def(box_nn),             // 11
            val_def(box_leaf),           // 12
            val_def(box_outer),          // 13
            val_def(opt_box_quad),       // 14
            val_def(ref_children_arr),   // 15
            val_def(ref_children_slice), // 16
            val_def(ref_mut_box_quad),   // 17
            val_def(ref_node),           // 18
        ];
        let next_v = ValueId(vals.len() as u32);
        match case {
            DisqCase::Clean => {}
            DisqCase::FieldIntoRaw => {
                vals.push(val_def(ptr_node));
                ops.push(Op {
                    result: Some(next_v),
                    origin: OriginId(0),
                    kind: OpKind::Field {
                        base: ValueId(7),
                        variant: None,
                        field: 0,
                    },
                });
            }
            DisqCase::AggregateFromRaw => {
                vals.push(val_def(ptr_node));
                let b_v = ValueId(vals.len() as u32);
                vals.push(val_def(box_node));
                ops.push(Op {
                    result: Some(b_v),
                    origin: OriginId(0),
                    kind: OpKind::Aggregate {
                        ty: box_node,
                        variant: 0,
                        active_field: None,
                        fields: vec![next_v],
                    },
                });
            }
            DisqCase::CastBox => {
                vals.push(val_def(ptr_node));
                ops.push(Op {
                    result: Some(next_v),
                    origin: OriginId(0),
                    kind: OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId(7),
                        from: box_node,
                        to: ptr_node,
                    },
                });
            }
            DisqCase::RawViewDeref => {
                vals.push(val_def(ptr_node));
                ops.push(Op {
                    result: Some(next_v),
                    origin: OriginId(0),
                    kind: OpKind::RawView {
                        root: Root::Value(ValueId(7)),
                        path: vec![Proj::Deref],
                        mutable: false,
                    },
                });
            }
            DisqCase::PointeeBoxTracked => {
                vals.push(val_def(ptr_node));
                let addr_v = ValueId(vals.len() as u32);
                vals.push(val_def(u32_ty));
                ops.push(Op {
                    result: Some(next_v),
                    origin: OriginId(0),
                    kind: OpKind::Cast {
                        kind: CastKind::PointerCoercion,
                        v: ValueId(18),
                        from: ref_node,
                        to: ptr_node,
                    },
                });
                ops.push(Op {
                    result: Some(addr_v),
                    origin: OriginId(0),
                    kind: OpKind::Cast {
                        kind: CastKind::PointerExposeProvenance,
                        v: next_v,
                        from: ptr_node,
                        to: u32_ty,
                    },
                });
            }
            DisqCase::InnerBoxDisqualified => {
                vals.push(val_def(ptr_leaf));
                ops.push(Op {
                    result: Some(next_v),
                    origin: OriginId(0),
                    kind: OpKind::Field {
                        base: ValueId(12),
                        variant: None,
                        field: 0,
                    },
                });
            }
            DisqCase::RawAllocReachable => {
                ops.push(Op {
                    result: None,
                    origin: OriginId(0),
                    kind: OpKind::Call {
                        callee: RCallee::Foreign {
                            definition: DefinitionId {
                                crate_id: 0,
                                local_hash: 999,
                            },
                            symbol: raw_alloc_sym,
                        },
                        args: Vec::new(),
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                });
            }
        }

        let entry_func = Func {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 9,
                    local_hash: 1,
                },
                instantiation: 0,
            },
            sig: Signature {
                arguments: vec![
                    node_ty,
                    quad_ty,
                    custom_drop_ty,
                    arr_ty,
                    null_niche_enum_ty,
                    leaf_ty,
                    outer_ty,
                    ref_children_arr,
                    ref_mut_box_quad,
                    ref_node,
                ],
                result: unit_ty,
                abi: AbiSignature::default(),
            },
            cells: IndexVec::new(),
            values: IndexVec::from(vals),
            blocks: IndexVec::from(vec![RBlock {
                params: vec![
                    ValueId(0),
                    ValueId(1),
                    ValueId(2),
                    ValueId(3),
                    ValueId(4),
                    ValueId(5),
                    ValueId(6),
                    ValueId(15),
                    ValueId(17),
                    ValueId(18),
                ],
                plain_ops: ops,
                term: RTerm::Return(None),
            }]),
        };

        // `<Box<Quad> as Drop>::drop` reads `(*self).0` internally — must NOT disqualify `box_quad`.
        let box_drop_func = Func {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 2,
                    local_hash: 501,
                },
                instantiation: 0,
            },
            sig: Signature {
                arguments: vec![ref_mut_box_quad],
                result: unit_ty,
                abi: AbiSignature::default(),
            },
            cells: IndexVec::new(),
            values: IndexVec::from(vec![val_def(ref_mut_box_quad), val_def(ptr_quad)]),
            blocks: IndexVec::from(vec![RBlock {
                params: vec![ValueId(0)],
                plain_ops: vec![Op {
                    result: Some(ValueId(1)),
                    origin: OriginId(0),
                    kind: OpKind::Field {
                        base: ValueId(0),
                        variant: None,
                        field: 0,
                    },
                }],
                term: RTerm::Return(None),
            }]),
        };

        let mut table = BTreeMap::new();
        let mut funcs = BTreeMap::new();
        for (name, exported, sem, func) in [
            ("entry", true, BodySemantic::Ordinary, entry_func),
            (
                "box_quad_drop",
                false,
                BodySemantic::Standard(StandardOperation::BoxDrop),
                box_drop_func,
            ),
        ] {
            let jn = JsName::new(name.to_owned());
            table.insert(
                jn.clone(),
                make_item(
                    name,
                    name,
                    ItemKind::Fn,
                    exported,
                    AllocatorProvider::Default,
                    Some(interns.clone()),
                    sem,
                ),
            );
            funcs.insert(jn, Ok(func));
        }

        let opts = crate::opts::Opts::default()
            .with_optimized()
            .with_profile(Some(Profile::ReleaseSpeed));
        let whole = analyze_reachable(
            &table,
            &funcs,
            &BTreeMap::new(),
            &opts,
            ByteViewPlan::proxy_free_elide_scalar(),
        );
        let all_names: Vec<JsName> = table.keys().cloned().collect();
        let pf = partition_facts::scan_partition_heap_facts(
            &table,
            &funcs,
            &all_names,
            &BTreeSet::new(),
            None,
        );
        let wire = pf.to_wire_bytes();
        let decoded = partition_facts::PartitionHeapFacts::from_wire_bytes(&wire)
            .expect("wire round-trip must succeed");
        assert_eq!(decoded, pf);
        let solved = partition_facts::solve_heap_and_byte_views_from_partition_facts(
            &[&decoded],
            &opts,
            false,
            false,
            &BTreeMap::new(),
            None,
        );
        assert_eq!(
            solved.analysis.plan.unboxed_box_types(),
            whole.unboxed_box_types(),
            "partition_facts unboxed_box_types must match monolithic analysis"
        );
        (whole, decoded)
    };

    let (clean, clean_pf) = run(DisqCase::Clean);
    assert!(clean.is_unboxed_box_ty(&interns.types, box_node));
    assert!(clean.is_unboxed_box_ty(&interns.types, box_quad));
    assert!(clean.is_unboxed_box_ty(&interns.types, box_leaf));
    assert!(clean.is_unboxed_box_ty(&interns.types, box_outer));
    // Droppable indirect `Box<CustomDrop>` now unboxes (but is NOT coinductively drop-free).
    assert!(clean.is_unboxed_box_ty(&interns.types, box_custom));
    assert!(is_drop_free_unboxed_box_ty(
        &interns.types,
        box_node,
        &clean
    ));
    assert!(is_drop_free_unboxed_box_ty(
        &interns.types,
        box_quad,
        &clean
    ));
    assert!(
        !is_drop_free_unboxed_box_ty(&interns.types, box_custom, &clean),
        "droppable Box<CustomDrop> must NOT be classified as drop-free"
    );
    // Peeled raw pointer sharing `table.peeled(box_node)` MUST return false!
    assert!(
        !clean.is_unboxed_box_ty(&interns.types, ptr_node),
        "raw *mut Node shares table.peeled(Box<Node>) and must NEVER match is_unboxed_box_ty"
    );
    // Array pointee and NullNiche enum pointee stay ineligible.
    assert!(!clean.is_unboxed_box_ty(&interns.types, box_arr));
    assert!(!clean.is_unboxed_box_ty(&interns.types, box_nn));

    // Cache hash sensitivity: changing `unboxed_box_types` changes the partition slice hash.
    let hash_for = |pf: &partition_facts::PartitionHeapFacts, heap: &HeapPlan| {
        let mut h = Hasher128::new();
        partition_facts::hash_partition_heap_slice(
            &mut h,
            pf,
            heap,
            ByteViewPlan::proxy_free_elide_scalar(),
            false,
            false,
        );
        h.finish()
    };
    let clean_without_quad = clean
        .clone()
        .with_unboxed_box_types(BTreeSet::from([box_node]));
    assert_ne!(
        hash_for(&clean_pf, &clean),
        hash_for(&clean_pf, &clean_without_quad),
        "partition heap slice hash must depend on referenced unboxed_box_types"
    );

    // Every single fail-closed disqualifier must exclude `box_node` (without poisoning `box_quad`).
    for case in [
        DisqCase::FieldIntoRaw,
        DisqCase::AggregateFromRaw,
        DisqCase::CastBox,
        DisqCase::RawViewDeref,
        DisqCase::PointeeBoxTracked,
    ] {
        let (plan, _) = run(case);
        assert!(
            !plan.is_unboxed_box_ty(&interns.types, box_node),
            "disqualified Box<Node> must fail closed for {case:?}"
        );
        assert!(
            plan.is_unboxed_box_ty(&interns.types, box_quad),
            "disqualifying Box<Node> must not poison unrelated Box<Quad> for {case:?}"
        );
    }

    // Disqualifying inner `Box<Leaf>` keeps `Box<Leaf>` boxed; outer `Box<Outer>` can still unbox
    // (its representation is independent of inner fields) while failing closed on drop-freeness so
    // `drop_in_place::<Box<Outer>>` still executes.
    let (inner_disq, _) = run(DisqCase::InnerBoxDisqualified);
    assert!(!inner_disq.is_unboxed_box_ty(&interns.types, box_leaf));
    assert!(inner_disq.is_unboxed_box_ty(&interns.types, box_outer));
    assert!(
        !is_drop_free_unboxed_box_ty(&interns.types, box_outer, &inner_disq),
        "outer Box<Outer> containing disqualified inner Box<Leaf> must NOT elide its drop glue"
    );

    // Raw allocator reachability disables unboxed boxes whole-program.
    let (raw_alloc, _) = run(DisqCase::RawAllocReachable);
    assert!(
        raw_alloc.unboxed_box_types().is_empty(),
        "raw-alloc reachability / BlkRegistered mode must disable unboxed_box_types"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies droppable recursive Box<AstNode> unboxing, real rustc Box::new/StdContainerDrop MIR shapes, drop_targets_unboxed_box soundness, ThinLTO parity, and fail-closed disqualifiers"
)]
fn unboxed_box_droppable_recursive_ast_and_real_box_new_fail_closed() {
    use mires_jir_ssa::repr::Proj;
    use mires_object::item::AllocatorProvider;
    use mires_object::jir::semantic::{CallSemantic, CastKind};
    use mires_object::jir::types::EnumBoundaryKind;
    use std::num::NonZeroU64;

    let mut interns = Interns::new();
    let unit_ty = TypeId(1);
    let u8_ty = TypeId(2);
    let u32_ty = TypeId(3);
    let str_ty = TypeId(4);
    let rc_u32_ty = TypeId(5);
    let dyn_ty = TypeId(6);

    // 1. Recursive droppable `AstNode` (DropKind::Structural containing String + Rc + Option<Box<AstNode>>).
    let ast_ty = TypeId(10);
    let ptr_mut_ast = TypeId(11);
    let ptr_const_ast = TypeId(12);
    let box_ast = TypeId(13);
    let opt_box_ast = TypeId(14);
    let ref_mut_box_ast = TypeId(15);
    let ref_mut_ast = TypeId(16);

    // 2. Recursive droppable `AstOwnDrop` (DropKind::Own + String + Option<Box<AstOwnDrop>>).
    let ast_own_ty = TypeId(20);
    let ptr_mut_ast_own = TypeId(21);
    let ptr_const_ast_own = TypeId(22);
    let box_ast_own = TypeId(23);
    let opt_box_ast_own = TypeId(24);

    // 3. Recursive drop-free `AstDropFree` (DropKind::Structural containing String + Option<Box<AstDropFree>>).
    let ast_free_ty = TypeId(30);
    let ptr_mut_ast_free = TypeId(31);
    let ptr_const_ast_free = TypeId(32);
    let box_ast_free = TypeId(33);
    let opt_box_ast_free = TypeId(34);

    // 4. Ineligible boxes: direct `Box<u32>`, unsized `Box<dyn Trait>`, custom-allocator `Box<AstNode, Custom>`.
    let ptr_mut_u32 = TypeId(40);
    let ptr_const_u32 = TypeId(41);
    let box_u32 = TypeId(42);
    let ptr_dyn = TypeId(43);
    let box_dyn = TypeId(44);
    let box_ast_custom_alloc = TypeId(45);
    let ptr_mut_u8 = TypeId(46);

    let s_box = interns.intern_str("Box");
    let s_string = interns.intern_str("String");
    let s_rc = interns.intern_str("Rc");
    let s_ast = interns.intern_str("AstNode");
    let s_name = interns.intern_str("name");
    let s_meta = interns.intern_str("meta");
    let s_child = interns.intern_str("child");
    let s_none = interns.intern_str("None");
    let s_some = interns.intern_str("Some");
    let s_box_new = interns.intern_str("mires_box_new");
    let s_dealloc_raw = interns.intern_str("mires_typed_dealloc_raw");
    let s_rc_from_box = interns.intern_str("rc_from_box");
    let s_std_drop = interns.intern_str("alloc$boxed$box_ast_drop");

    let nz1 = NonZeroU64::new(1).unwrap();
    let nz4 = NonZeroU64::new(4).unwrap();
    let mk_raw = |id: TypeId, pointee: TypeId, mutable: bool| TypeDescriptor {
        id,
        name: None,
        kind: TypeKind::RawPointer { pointee, mutable },
        layout: LayoutFacts::sized(4, nz4),
        js: JsFacts {
            shape: JsShape::Pointer(PointerForm::Slot),
            ..JsFacts::plain(id)
        },
    };
    let mk_ref = |id: TypeId, pointee: TypeId, form: PointerForm| TypeDescriptor {
        id,
        name: None,
        kind: TypeKind::Reference {
            pointee,
            mutable: true,
        },
        layout: LayoutFacts::sized(4, nz4),
        js: JsFacts {
            shape: JsShape::Pointer(form),
            ..JsFacts::plain(id)
        },
    };
    let mk_real_box =
        |id: TypeId, pointee: TypeId, peeled_const_ptr: TypeId, alloc: HeapAllocator, hash: u64| {
            TypeDescriptor {
                id,
                name: None,
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 2,
                        local_hash: hash,
                    },
                    args: vec![pointee],
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name: s_box,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Transparent,
                            ty: peeled_const_ptr,
                            offset: 0,
                        }]),
                        meta: StructMeta {
                            candidate: StructCandidate::Box(alloc),
                            boundary_kind: StructBoundaryKind::Box(alloc),
                            ..StructMeta::default()
                        },
                    },
                },
                layout: LayoutFacts::sized(4, nz4).with_drop(DropKind::Own),
                js: JsFacts {
                    peeled: peeled_const_ptr,
                    shape: JsShape::Pointer(PointerForm::Slot),
                    ..JsFacts::plain(id)
                },
            }
        };
    let mk_opt_box = |id: TypeId, inner_box: TypeId, hash: u64| TypeDescriptor {
        id,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: hash,
            },
            args: vec![inner_box],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Enum {
                variants: IndexVec::from(vec![
                    VariantDescriptor {
                        name: s_none,
                        logical_discr: 0,
                        fields: IndexVec::new(),
                    },
                    VariantDescriptor {
                        name: s_some,
                        logical_discr: 1,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Index(0),
                            ty: inner_box,
                            offset: 0,
                        }]),
                    },
                ]),
                tag_layout: EnumTagLayout::None,
                result_ok_variant: None,
                tag_key: None,
                meta: EnumMeta {
                    boundary_kind: EnumBoundaryKind::Option,
                    ..EnumMeta::default()
                },
            },
        },
        layout: LayoutFacts::sized(4, nz4).with_drop(DropKind::Structural),
        js: JsFacts {
            shape: JsShape::Enum(WireEnumRepr::Tag { fieldless: false }),
            ..JsFacts::plain(id)
        },
    };

    interns.types.insert(TypeDescriptor {
        id: unit_ty,
        name: None,
        kind: TypeKind::Tuple(Vec::new()),
        layout: LayoutFacts::zst(),
        js: JsFacts::plain(unit_ty),
    });
    interns.types.insert(TypeDescriptor {
        id: u8_ty,
        name: None,
        kind: TypeKind::Integer {
            signed: false,
            width: IntWidth::W8,
        },
        layout: LayoutFacts::sized(1, nz1),
        js: JsFacts::plain(u8_ty),
    });
    interns.types.insert(TypeDescriptor {
        id: u32_ty,
        name: None,
        kind: TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        layout: LayoutFacts::sized(4, nz4),
        js: JsFacts::plain(u32_ty),
    });
    interns.types.insert(TypeDescriptor {
        id: str_ty,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 1,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_string,
                fields: IndexVec::new(),
                meta: StructMeta {
                    candidate: StructCandidate::String,
                    boundary_kind: StructBoundaryKind::String,
                    ..StructMeta::default()
                },
            },
        },
        layout: LayoutFacts::sized(12, nz4).with_drop(DropKind::Own),
        js: JsFacts {
            is_indirect: true,
            ..JsFacts::plain(str_ty)
        },
    });
    interns.types.insert(TypeDescriptor {
        id: rc_u32_ty,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 2,
            },
            args: vec![u32_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_rc,
                fields: IndexVec::new(),
                meta: StructMeta {
                    candidate: StructCandidate::Rc(HeapAllocator::Global),
                    ..StructMeta::default()
                },
            },
        },
        layout: LayoutFacts::sized(4, nz4).with_drop(DropKind::Own),
        js: JsFacts::plain(rc_u32_ty),
    });
    interns.types.insert(TypeDescriptor {
        id: dyn_ty,
        name: None,
        kind: TypeKind::Dynamic {
            principal: Some(mires_object::jir::semantic::TraitRefKey::non_generic(
                DefinitionId {
                    crate_id: 7,
                    local_hash: 88,
                },
            )),
            auto: Vec::new(),
        },
        layout: LayoutFacts::unsized_layout(0, nz1),
        js: JsFacts {
            is_indirect: true,
            ..JsFacts::plain(dyn_ty)
        },
    });

    interns.types.insert(TypeDescriptor {
        id: ast_ty,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 7,
                local_hash: 201,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_ast,
                fields: IndexVec::from(vec![
                    FieldDescriptor {
                        key: FieldKey::Name(s_name),
                        ty: str_ty,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: FieldKey::Name(s_meta),
                        ty: rc_u32_ty,
                        offset: 12,
                    },
                    FieldDescriptor {
                        key: FieldKey::Name(s_child),
                        ty: opt_box_ast,
                        offset: 16,
                    },
                ]),
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(20, nz4).with_drop(DropKind::Structural),
        js: JsFacts {
            is_indirect: true,
            ..JsFacts::plain(ast_ty)
        },
    });
    interns.types.insert(TypeDescriptor {
        id: ast_own_ty,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 7,
                local_hash: 202,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_ast,
                fields: IndexVec::from(vec![
                    FieldDescriptor {
                        key: FieldKey::Name(s_name),
                        ty: str_ty,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: FieldKey::Name(s_child),
                        ty: opt_box_ast_own,
                        offset: 12,
                    },
                ]),
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(16, nz4).with_drop(DropKind::Own),
        js: JsFacts {
            is_indirect: true,
            ..JsFacts::plain(ast_own_ty)
        },
    });
    interns.types.insert(TypeDescriptor {
        id: ast_free_ty,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 7,
                local_hash: 203,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_ast,
                fields: IndexVec::from(vec![
                    FieldDescriptor {
                        key: FieldKey::Name(s_name),
                        ty: str_ty,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: FieldKey::Name(s_child),
                        ty: opt_box_ast_free,
                        offset: 12,
                    },
                ]),
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(16, nz4).with_drop(DropKind::Structural),
        js: JsFacts {
            is_indirect: true,
            ..JsFacts::plain(ast_free_ty)
        },
    });

    for (pid, pt, mutable) in [
        (ptr_mut_ast, ast_ty, true),
        (ptr_const_ast, ast_ty, false),
        (ptr_mut_ast_own, ast_own_ty, true),
        (ptr_const_ast_own, ast_own_ty, false),
        (ptr_mut_ast_free, ast_free_ty, true),
        (ptr_const_ast_free, ast_free_ty, false),
        (ptr_mut_u32, u32_ty, true),
        (ptr_const_u32, u32_ty, false),
        (ptr_mut_u8, u8_ty, true),
    ] {
        interns.types.insert(mk_raw(pid, pt, mutable));
    }
    interns.types.insert(TypeDescriptor {
        id: ptr_dyn,
        name: None,
        kind: TypeKind::RawPointer {
            pointee: dyn_ty,
            mutable: false,
        },
        layout: LayoutFacts::sized(8, nz4),
        js: JsFacts {
            shape: JsShape::Pointer(PointerForm::FatDyn),
            ..JsFacts::plain(ptr_dyn)
        },
    });
    for (bid, pt, cptr, alloc, hash) in [
        (
            box_ast,
            ast_ty,
            ptr_const_ast,
            HeapAllocator::Global,
            301u64,
        ),
        (
            box_ast_own,
            ast_own_ty,
            ptr_const_ast_own,
            HeapAllocator::Global,
            302,
        ),
        (
            box_ast_free,
            ast_free_ty,
            ptr_const_ast_free,
            HeapAllocator::Global,
            303,
        ),
        (box_u32, u32_ty, ptr_const_u32, HeapAllocator::Global, 304),
        (box_dyn, dyn_ty, ptr_dyn, HeapAllocator::Global, 305),
        (
            box_ast_custom_alloc,
            ast_ty,
            ptr_const_ast,
            HeapAllocator::Custom,
            306,
        ),
    ] {
        interns
            .types
            .insert(mk_real_box(bid, pt, cptr, alloc, hash));
    }
    for (oid, inner, hash) in [
        (opt_box_ast, box_ast, 401u64),
        (opt_box_ast_own, box_ast_own, 402),
        (opt_box_ast_free, box_ast_free, 403),
    ] {
        interns.types.insert(mk_opt_box(oid, inner, hash));
        interns.types.set_specialized_enum_repr(
            oid,
            SpecializedEnumRepr::NullNiche {
                none_variant: VariantIdx(0),
                some_variant: VariantIdx(1),
            },
        );
    }
    interns
        .types
        .insert(mk_ref(ref_mut_box_ast, box_ast, PointerForm::Slot));
    interns
        .types
        .insert(mk_ref(ref_mut_ast, ast_ty, PointerForm::Thin));

    let vdef = |ty: TypeId| ValueDef {
        ty,
        carrier: Carrier::Baseline,
        origin: OriginId(0),
    };
    let mk_box_new_pair =
        |raw_res: ValueId, box_res: ValueId, arg: ValueId, raw_ty: TypeId, box_ty: TypeId| {
            [
                Op {
                    result: Some(raw_res),
                    origin: OriginId(0),
                    kind: OpKind::Call {
                        callee: RCallee::Direct {
                            item: ItemId {
                                definition: DefinitionId {
                                    crate_id: 2,
                                    local_hash: 900,
                                },
                                instantiation: 0,
                            },
                            link_name: s_box_new,
                        },
                        args: vec![arg],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Standard(StandardOperation::BoxNew),
                    },
                },
                Op {
                    result: Some(box_res),
                    origin: OriginId(0),
                    kind: OpKind::Cast {
                        kind: CastKind::Transmute,
                        v: raw_res,
                        from: raw_ty,
                        to: box_ty,
                    },
                },
            ]
        };

    #[derive(Clone, Copy, Debug)]
    enum Case {
        Clean,
        IntoRawField,
        FromRawTransmute,
        MultiUseBoxNew,
        RcFromBox,
        MoveOutAndOverwrite,
    }

    let run = |case: Case| {
        let mut vals = vec![
            vdef(ast_ty),               // 0: ast param
            vdef(ast_own_ty),           // 1: ast_own param
            vdef(ast_free_ty),          // 2: ast_free param
            vdef(u32_ty),               // 3: u32 param
            vdef(ptr_mut_ast),          // 4: mires_box_new(ast) -> *mut AstNode
            vdef(box_ast),              // 5: transmute -> Box<AstNode>
            vdef(ptr_mut_ast_own),      // 6: mires_box_new(ast_own)
            vdef(box_ast_own),          // 7: transmute -> Box<AstOwnDrop>
            vdef(ptr_mut_ast_free),     // 8: mires_box_new(ast_free)
            vdef(box_ast_free),         // 9: transmute -> Box<AstDropFree>
            vdef(ptr_mut_u32),          // 10: mires_box_new(u32)
            vdef(box_u32),              // 11: transmute -> Box<u32>
            vdef(box_dyn),              // 12: Box<dyn Trait>
            vdef(box_ast_custom_alloc), // 13: Box<AstNode, Custom>
            vdef(ptr_mut_ast),          // 14: external raw *mut AstNode param
            vdef(ref_mut_box_ast),      // 15: &mut Box<AstNode> param for StdContainerDrop call
        ];
        let mut ops = Vec::new();
        ops.extend(mk_box_new_pair(
            ValueId(4),
            ValueId(5),
            ValueId(0),
            ptr_mut_ast,
            box_ast,
        ));
        ops.extend(mk_box_new_pair(
            ValueId(6),
            ValueId(7),
            ValueId(1),
            ptr_mut_ast_own,
            box_ast_own,
        ));
        ops.extend(mk_box_new_pair(
            ValueId(8),
            ValueId(9),
            ValueId(2),
            ptr_mut_ast_free,
            box_ast_free,
        ));
        ops.extend(mk_box_new_pair(
            ValueId(10),
            ValueId(11),
            ValueId(3),
            ptr_mut_u32,
            box_u32,
        ));
        ops.push(Op {
            result: Some(ValueId(12)),
            origin: OriginId(0),
            kind: OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 2,
                            local_hash: 901,
                        },
                        instantiation: 0,
                    },
                    link_name: s_box_new,
                },
                args: vec![ValueId(0)],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::BoxNew),
            },
        });
        ops.push(Op {
            result: Some(ValueId(13)),
            origin: OriginId(0),
            kind: OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 2,
                            local_hash: 902,
                        },
                        instantiation: 0,
                    },
                    link_name: s_box_new,
                },
                args: vec![ValueId(0)],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::BoxNew),
            },
        });
        ops.push(Op {
            result: None,
            origin: OriginId(0),
            kind: OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 2,
                            local_hash: 910,
                        },
                        instantiation: 0,
                    },
                    link_name: s_std_drop,
                },
                args: vec![ValueId(15)],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
        });
        let next = ValueId(vals.len() as u32);
        match case {
            Case::Clean => {}
            Case::IntoRawField => {
                vals.push(vdef(ptr_const_ast));
                ops.push(Op {
                    result: Some(next),
                    origin: OriginId(0),
                    kind: OpKind::Field {
                        base: ValueId(5),
                        variant: None,
                        field: 0,
                    },
                });
            }
            Case::FromRawTransmute => {
                vals.push(vdef(box_ast));
                ops.push(Op {
                    result: Some(next),
                    origin: OriginId(0),
                    kind: OpKind::Cast {
                        kind: CastKind::Transmute,
                        v: ValueId(14),
                        from: ptr_mut_ast,
                        to: box_ast,
                    },
                });
            }
            Case::MultiUseBoxNew => {
                vals.push(vdef(ptr_mut_ast));
                ops.push(Op {
                    result: Some(next),
                    origin: OriginId(0),
                    kind: OpKind::Copy(ValueId(4)),
                });
            }
            Case::RcFromBox => {
                ops.push(Op {
                    result: None,
                    origin: OriginId(0),
                    kind: OpKind::Call {
                        callee: RCallee::Direct {
                            item: ItemId {
                                definition: DefinitionId {
                                    crate_id: 2,
                                    local_hash: 903,
                                },
                                instantiation: 0,
                            },
                            link_name: s_rc_from_box,
                        },
                        args: vec![ValueId(5)],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Standard(StandardOperation::RcFromBox),
                    },
                });
            }
            Case::MoveOutAndOverwrite => {
                let moved = next;
                let dst_ref = ValueId(next.0 + 1);
                let out_ref = ValueId(next.0 + 2);
                vals.push(vdef(ast_ty));
                vals.push(vdef(ref_mut_ast));
                vals.push(vdef(ast_ty));
                // `let old = *b; *b = new_val; use(old)` -> must fail closed!
                ops.push(Op {
                    result: Some(moved),
                    origin: OriginId(0),
                    kind: OpKind::Deref(ValueId(5)),
                });
                ops.push(Op {
                    result: Some(dst_ref),
                    origin: OriginId(0),
                    kind: OpKind::BorrowView {
                        root: Root::Value(ValueId(5)),
                        path: vec![Proj::Deref],
                        mutable: true,
                    },
                });
                ops.push(Op {
                    result: None,
                    origin: OriginId(0),
                    kind: OpKind::StoreThrough {
                        ptr: dst_ref,
                        v: ValueId(0),
                    },
                });
                ops.push(Op {
                    result: Some(out_ref),
                    origin: OriginId(0),
                    kind: OpKind::Move(moved),
                });
            }
        }

        let entry_func = Func {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 9,
                    local_hash: 1,
                },
                instantiation: 0,
            },
            sig: Signature {
                arguments: vec![
                    ast_ty,
                    ast_own_ty,
                    ast_free_ty,
                    u32_ty,
                    ptr_mut_ast,
                    ref_mut_box_ast,
                ],
                result: unit_ty,
                abi: AbiSignature::default(),
            },
            cells: IndexVec::new(),
            values: IndexVec::from(vals),
            blocks: IndexVec::from(vec![RBlock {
                params: vec![
                    ValueId(0),
                    ValueId(1),
                    ValueId(2),
                    ValueId(3),
                    ValueId(14),
                    ValueId(15),
                ],
                plain_ops: ops,
                term: RTerm::Return(None),
            }]),
        };

        // Real rustc `<Box<AstNode, Global> as Drop>::drop` (`BodySemantic::StdContainerDrop`):
        // reads `self.0` (`Field 0`), casts `*const AstNode -> *mut u8`, calls `TypedDeallocRaw`.
        // Must NOT self-disqualify recursive `Box<AstNode>`!
        let std_box_drop_func = Func {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 2,
                    local_hash: 910,
                },
                instantiation: 0,
            },
            sig: Signature {
                arguments: vec![ref_mut_box_ast],
                result: unit_ty,
                abi: AbiSignature::default(),
            },
            cells: IndexVec::new(),
            values: IndexVec::from(vec![
                vdef(ref_mut_box_ast),
                vdef(box_ast),
                vdef(ptr_const_ast),
                vdef(ptr_mut_u8),
            ]),
            blocks: IndexVec::from(vec![RBlock {
                params: vec![ValueId(0)],
                plain_ops: vec![
                    Op {
                        result: Some(ValueId(1)),
                        origin: OriginId(0),
                        kind: OpKind::Deref(ValueId(0)),
                    },
                    Op {
                        result: Some(ValueId(2)),
                        origin: OriginId(0),
                        kind: OpKind::Field {
                            base: ValueId(1),
                            variant: None,
                            field: 0,
                        },
                    },
                    Op {
                        result: Some(ValueId(3)),
                        origin: OriginId(0),
                        kind: OpKind::Cast {
                            kind: CastKind::PtrToPtr,
                            v: ValueId(2),
                            from: ptr_const_ast,
                            to: ptr_mut_u8,
                        },
                    },
                    Op {
                        result: None,
                        origin: OriginId(0),
                        kind: OpKind::Call {
                            callee: RCallee::Direct {
                                item: ItemId {
                                    definition: DefinitionId {
                                        crate_id: 2,
                                        local_hash: 911,
                                    },
                                    instantiation: 0,
                                },
                                link_name: s_dealloc_raw,
                            },
                            args: vec![ValueId(3)],
                            track_caller: CallerLocation::None,
                            semantic: CallSemantic::Standard(StandardOperation::TypedDeallocRaw),
                        },
                    },
                ],
                term: RTerm::Return(None),
            }]),
        };

        let mut table = BTreeMap::new();
        let mut funcs = BTreeMap::new();
        for (name, exported, sem, func) in [
            ("entry", true, BodySemantic::Ordinary, entry_func),
            (
                "alloc$boxed$box_ast_drop",
                false,
                BodySemantic::StdContainerDrop,
                std_box_drop_func,
            ),
        ] {
            let jn = JsName::new(name.to_owned());
            table.insert(
                jn.clone(),
                make_item(
                    name,
                    name,
                    ItemKind::Fn,
                    exported,
                    AllocatorProvider::Default,
                    Some(interns.clone()),
                    sem,
                ),
            );
            funcs.insert(jn, Ok(func));
        }

        let opts = crate::opts::Opts::default()
            .with_optimized()
            .with_profile(Some(Profile::ReleaseSpeed));
        let whole = analyze_reachable(
            &table,
            &funcs,
            &BTreeMap::new(),
            &opts,
            ByteViewPlan::proxy_free_elide_scalar(),
        );
        let all_names: Vec<JsName> = table.keys().cloned().collect();
        let pf = partition_facts::scan_partition_heap_facts(
            &table,
            &funcs,
            &all_names,
            &BTreeSet::new(),
            None,
        );
        let wire = pf.to_wire_bytes();
        let decoded = partition_facts::PartitionHeapFacts::from_wire_bytes(&wire)
            .expect("wire round-trip must succeed");
        assert_eq!(decoded, pf);
        let solved = partition_facts::solve_heap_and_byte_views_from_partition_facts(
            &[&decoded],
            &opts,
            false,
            false,
            &BTreeMap::new(),
            None,
        );
        assert_eq!(
            solved.analysis.plan.unboxed_box_types(),
            whole.unboxed_box_types(),
            "ThinLTO partition_facts must match monolithic unboxed_box_types"
        );
        (whole, funcs.remove("entry").unwrap().unwrap())
    };

    let (clean, entry_func) = run(Case::Clean);
    assert!(
        clean.is_unboxed_box_ty(&interns.types, box_ast),
        "recursive droppable Box<AstNode> (Rc + String + BoundaryKind::Box + BoxNew->Transmute) must unbox"
    );
    assert!(
        clean.is_unboxed_box_ty(&interns.types, box_ast_own),
        "recursive DropKind::Own Box<AstOwnDrop> must unbox"
    );
    assert!(
        clean.is_unboxed_box_ty(&interns.types, box_ast_free),
        "recursive drop-free Box<AstDropFree> must unbox"
    );
    // Drop-elision guard: ONLY drop-free boxes may elide OpKind::Drop!
    assert!(
        !drop_targets_unboxed_box(
            &entry_func,
            &interns.types,
            &clean,
            &Root::Value(ValueId(5)),
            &[]
        ),
        "droppable Box<AstNode> must NOT elide OpKind::Drop"
    );
    assert!(
        !drop_targets_unboxed_box(
            &entry_func,
            &interns.types,
            &clean,
            &Root::Value(ValueId(7)),
            &[]
        ),
        "droppable Box<AstOwnDrop> must NOT elide OpKind::Drop"
    );
    assert!(
        drop_targets_unboxed_box(
            &entry_func,
            &interns.types,
            &clean,
            &Root::Value(ValueId(9)),
            &[]
        ),
        "drop-free Box<AstDropFree> should still elide OpKind::Drop"
    );
    // Ineligible boxes must always fail closed!
    assert!(!clean.is_unboxed_box_ty(&interns.types, box_u32));
    assert!(!clean.is_unboxed_box_ty(&interns.types, box_dyn));
    assert!(!clean.is_unboxed_box_ty(&interns.types, box_ast_custom_alloc));

    // Disqualifying `Box<AstNode>` via any unsafe pattern must fail closed without poisoning
    // unrelated `Box<AstOwnDrop>`.
    for case in [
        Case::IntoRawField,
        Case::FromRawTransmute,
        Case::MultiUseBoxNew,
        Case::RcFromBox,
        Case::MoveOutAndOverwrite,
    ] {
        let (plan, _) = run(case);
        assert!(
            !plan.is_unboxed_box_ty(&interns.types, box_ast),
            "Box<AstNode> must fail closed for {case:?}"
        );
        assert!(
            plan.is_unboxed_box_ty(&interns.types, box_ast_own),
            "disqualifying Box<AstNode> must not poison unrelated Box<AstOwnDrop> for {case:?}"
        );
    }
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies expanded packed_arr_vec_types eligibility (VecShrinkToFit, shrink_to cap guard, VecFromElem, copy-prim VecResize, pointer-bumping drop loop, BlockParam len, Cast RawView) and fail-closed negatives"
)]
fn packed_arr_vec_expanded_eligibility_shrink_from_elem_resize_and_drop_loops() {
    use mires_jir_ssa::repr::{BlockTarget, FuncBuilder, RBlockId, RTerm, SwitchCase};
    use mires_object::jir::semantic::DirectItemRef;
    use mires_object::jir::types::{
        EnumBoundaryKind, EnumMeta, EnumTagLayout, FieldDescriptor, FieldKey, StructCandidate,
        StructMeta, VariantDescriptor, VariantIdx, WireEnumRepr,
    };

    let nz1 = std::num::NonZeroU64::new(1).unwrap();
    let nz4 = std::num::NonZeroU64::new(4).unwrap();
    let nz8 = std::num::NonZeroU64::new(8).unwrap();
    let mut interns = Interns::new();
    let s_buf = interns.intern_str("buf");
    let s_len = interns.intern_str("len");
    let s_node = interns.intern_str("Node");
    let s_opt = interns.intern_str("Option");
    let s_none = interns.intern_str("None");
    let s_some = interns.intern_str("Some");
    let s_vec = interns.intern_str("Vec");
    let s_hook = interns.intern_str("mires_vec_hook");
    let s_fallback = interns.intern_str("vec_fallback");
    let s_drop_fn = interns.intern_str("alloc$rc$Rc$drop");
    let s_side_effect = interns.intern_str("user$side_effect");

    let unit_ty = TypeId(1);
    let usize_ty = TypeId(2);
    let bool_ty = TypeId(3);
    let node_ty = TypeId(4);
    let opt_node_ty = TypeId(5);
    let vec_opt_ty = TypeId(6);
    let ref_vec_opt = TypeId(7);
    let mut_vec_opt = TypeId(8);
    let vec_bool_ty = TypeId(9);
    let mut_vec_bool = TypeId(10);
    let raw_opt = TypeId(11);
    let raw_slice_opt = TypeId(12);
    let raw_usize = TypeId(13);
    let const_usize = TypeId(14);
    let slice_opt = TypeId(15);

    interns.intern_type(TypeDescriptor {
        id: unit_ty,
        name: None,
        kind: TypeKind::Tuple(Vec::new()),
        layout: LayoutFacts::zst(),
        js: JsFacts::plain(unit_ty),
    });
    interns.intern_type(TypeDescriptor {
        id: usize_ty,
        name: None,
        kind: TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        layout: LayoutFacts::sized(4, nz4),
        js: JsFacts::plain(usize_ty),
    });
    interns.intern_type(TypeDescriptor {
        id: bool_ty,
        name: None,
        kind: TypeKind::Bool,
        layout: LayoutFacts::sized(1, nz1),
        js: JsFacts::plain(bool_ty),
    });
    let mut node_js = JsFacts::plain(node_ty);
    node_js.is_indirect = true;
    interns.intern_type(TypeDescriptor {
        id: node_ty,
        name: Some(s_node),
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 10,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_node,
                fields: IndexVec::new(),
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(16, nz8),
        js: node_js,
    });
    let mut opt_js = JsFacts::plain(opt_node_ty);
    opt_js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
    interns.intern_type(TypeDescriptor {
        id: opt_node_ty,
        name: Some(s_opt),
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 11,
            },
            args: vec![node_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Enum {
                variants: IndexVec::from(vec![
                    VariantDescriptor {
                        name: s_none,
                        logical_discr: 0,
                        fields: IndexVec::new(),
                    },
                    VariantDescriptor {
                        name: s_some,
                        logical_discr: 1,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Index(0),
                            ty: node_ty,
                            offset: 0,
                        }]),
                    },
                ]),
                tag_layout: EnumTagLayout::None,
                result_ok_variant: None,
                tag_key: None,
                meta: EnumMeta {
                    structural_eq: false,
                    boundary_kind: EnumBoundaryKind::Option,
                },
            },
        },
        layout: LayoutFacts::sized(16, nz8).with_drop(DropKind::Own),
        js: opt_js,
    });
    interns.types.set_specialized_enum_repr(
        opt_node_ty,
        SpecializedEnumRepr::NullNiche {
            none_variant: VariantIdx(0),
            some_variant: VariantIdx(1),
        },
    );
    let mk_vec = |id: TypeId, elem: TypeId, hash: u64| {
        let mut js = JsFacts::plain(id);
        js.is_indirect = true;
        TypeDescriptor {
            id,
            name: Some(s_vec),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: hash,
                },
                args: vec![elem],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_vec,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(s_buf),
                            ty: usize_ty,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_len),
                            ty: usize_ty,
                            offset: 4,
                        },
                    ]),
                    meta: StructMeta {
                        candidate: StructCandidate::Vec(HeapAllocator::Global),
                        ..Default::default()
                    },
                },
            },
            layout: LayoutFacts::sized(12, nz4),
            js,
        }
    };
    interns.intern_type(mk_vec(vec_opt_ty, opt_node_ty, 100));
    interns.intern_type(mk_vec(vec_bool_ty, bool_ty, 101));
    let mk_ref = |id: TypeId, pointee: TypeId, mutable: bool| {
        let mut js = JsFacts::plain(id);
        js.shape = JsShape::Pointer(PointerForm::Thin);
        TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Reference { pointee, mutable },
            layout: LayoutFacts::sized(4, nz4),
            js,
        }
    };
    let mk_raw = |id: TypeId, pointee: TypeId, mutable: bool| {
        let mut js = JsFacts::plain(id);
        js.shape = JsShape::Pointer(PointerForm::Slot);
        TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::RawPointer { pointee, mutable },
            layout: LayoutFacts::sized(4, nz4),
            js,
        }
    };
    interns.intern_type(mk_ref(ref_vec_opt, vec_opt_ty, false));
    interns.intern_type(mk_ref(mut_vec_opt, vec_opt_ty, true));
    interns.intern_type(mk_ref(mut_vec_bool, vec_bool_ty, true));
    interns.intern_type(mk_raw(raw_opt, opt_node_ty, true));
    interns.intern_type(TypeDescriptor {
        id: slice_opt,
        name: None,
        kind: TypeKind::Slice(opt_node_ty),
        layout: LayoutFacts::unsized_layout(0, nz8),
        js: JsFacts::plain(slice_opt),
    });
    let mut raw_slice_js = JsFacts::plain(raw_slice_opt);
    raw_slice_js.shape = JsShape::Pointer(PointerForm::FatSlice);
    interns.intern_type(TypeDescriptor {
        id: raw_slice_opt,
        name: None,
        kind: TypeKind::RawPointer {
            pointee: slice_opt,
            mutable: true,
        },
        layout: LayoutFacts::sized(8, nz4),
        js: raw_slice_js,
    });
    interns.intern_type(mk_raw(raw_usize, usize_ty, true));
    interns.intern_type(mk_raw(const_usize, usize_ty, false));

    let item_id = |h: u64| ItemId {
        definition: DefinitionId {
            crate_id: 9,
            local_hash: h,
        },
        instantiation: 0,
    };
    let o = OriginId(0);

    // 1. `VecShrinkToFit`, `VecFromElem` (const None + bool), and copy-prim `VecResize` are all
    //    natively intercepted in `vec_method_intercept` and skip their fallback body in reachability.
    let mut b = FuncBuilder::new(
        item_id(1),
        Signature {
            arguments: vec![mut_vec_opt, mut_vec_bool, usize_ty, bool_ty],
            result: unit_ty,
            abi: AbiSignature::default(),
        },
    );
    let e0 = FuncBuilder::ENTRY;
    let p_vopt = b.param(mut_vec_opt, o);
    let p_vbool = b.param(mut_vec_bool, o);
    let p_n = b.param(usize_ty, o);
    let p_flag = b.param(bool_ty, o);
    let none_c = b.op(
        e0,
        OpKind::Const(ConstTree::Variant {
            variant: VariantIdx(0),
            fields: Vec::new(),
        }),
        opt_node_ty,
        o,
    );
    let _v1 = b.op(
        e0,
        OpKind::Call {
            callee: RCallee::Direct {
                item: item_id(2),
                link_name: s_fallback,
            },
            args: vec![none_c, p_n],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Standard(StandardOperation::VecFromElem),
        },
        vec_opt_ty,
        o,
    );
    b.effect(
        e0,
        OpKind::Call {
            callee: RCallee::Direct {
                item: item_id(2),
                link_name: s_fallback,
            },
            args: vec![p_vopt],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Standard(StandardOperation::VecShrinkToFit),
        },
        o,
    );
    b.effect(
        e0,
        OpKind::Call {
            callee: RCallee::Direct {
                item: item_id(2),
                link_name: s_fallback,
            },
            args: vec![p_vbool, p_n, p_flag],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Standard(StandardOperation::VecResize),
        },
        o,
    );
    b.terminate(e0, RTerm::Return(None));
    let entry_fn = b.finish();

    // Poisoning fallback body that disqualifies BOTH vecs if reachability enters it.
    let mut fb = FuncBuilder::new(
        item_id(2),
        Signature {
            arguments: vec![mut_vec_opt, mut_vec_bool],
            result: unit_ty,
            abi: AbiSignature::default(),
        },
    );
    let fe = FuncBuilder::ENTRY;
    let fp0 = fb.param(mut_vec_opt, o);
    let fp1 = fb.param(mut_vec_bool, o);
    fb.effect(
        fe,
        OpKind::Call {
            callee: RCallee::Direct {
                item: item_id(3),
                link_name: s_hook,
            },
            args: vec![fp0],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Standard(StandardOperation::NativeVecGrowOne),
        },
        o,
    );
    fb.effect(
        fe,
        OpKind::Call {
            callee: RCallee::Direct {
                item: item_id(3),
                link_name: s_hook,
            },
            args: vec![fp1],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Standard(StandardOperation::NativeVecGrowOne),
        },
        o,
    );
    fb.terminate(fe, RTerm::Return(None));
    let fallback_fn = fb.finish();

    let mut table = BTreeMap::new();
    let mut funcs = BTreeMap::new();
    let mut entry_item = make_item(
        "entry",
        "entry",
        ItemKind::Fn,
        true,
        AllocatorProvider::Default,
        Some(interns.clone()),
        BodySemantic::Ordinary,
    );
    entry_item.refs.insert(JsName::from("vec_fallback"));
    table.insert(JsName::from("entry"), entry_item);
    table.insert(
        JsName::from("vec_fallback"),
        make_item(
            "vec_fallback",
            "vec_fallback",
            ItemKind::Fn,
            false,
            AllocatorProvider::Default,
            Some(interns.clone()),
            BodySemantic::Ordinary,
        ),
    );
    funcs.insert(JsName::from("entry"), Ok(entry_fn));
    funcs.insert(JsName::from("vec_fallback"), Ok(fallback_fn));
    let opts = crate::opts::Opts::default()
        .with_optimized()
        .with_profile(Some(Profile::ReleaseSpeed));
    let plan = analyze_reachable(
        &table,
        &funcs,
        &BTreeMap::new(),
        &opts,
        ByteViewPlan::proxy_free_elide_scalar(),
    );
    assert!(
        plan.is_packed_arr_vec(&interns.types, vec_opt_ty),
        "VecFromElem(const None) + VecShrinkToFit must skip fallback and stay packed"
    );
    assert!(
        plan.is_packed_arr_vec(&interns.types, vec_bool_ty),
        "copy-primitive VecResize(Vec<bool>) must skip fallback and stay packed"
    );

    // 2. Direct `scan_func_for_packed_arr_vecs_cached` checks:
    let run_packed_scan = |f: &Func| -> (bool, bool) {
        let mut cands = BTreeSet::new();
        let mut disq = BTreeSet::new();
        let mut cache = EmbeddedArrVecCache::default();
        scan_func_for_packed_arr_vecs_cached(
            f,
            &interns.types,
            &interns,
            &mut cands,
            &mut disq,
            &mut cache,
        );
        (cands.contains(&vec_opt_ty), disq.contains(&vec_opt_ty))
    };

    // 2a. Inlined `shrink_to`: `if self.capacity() > min_cap { mires_vec_shrink_to(self, min_cap); }`
    let build_shrink_guard = |poison_branch: bool| -> Func {
        let mut sb = FuncBuilder::new(
            item_id(10),
            Signature {
                arguments: vec![mut_vec_opt, usize_ty],
                result: unit_ty,
                abi: AbiSignature::default(),
            },
        );
        let bb0 = FuncBuilder::ENTRY;
        let bb_shrink = sb.block();
        let bb_join = sb.block();
        let pv = sb.param(mut_vec_opt, o);
        let pmin = sb.param(usize_ty, o);
        let cap = sb.op(
            bb0,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item_id(11),
                    link_name: s_hook,
                },
                args: vec![pv],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::NativeVecCapacity),
            },
            usize_ty,
            o,
        );
        let cmp = sb.op(
            bb0,
            OpKind::Binary {
                op: BinaryOp::Gt,
                l: cap,
                r: pmin,
                ty: bool_ty,
            },
            bool_ty,
            o,
        );
        sb.terminate(
            bb0,
            RTerm::Switch {
                scrut: cmp,
                cases: vec![SwitchCase {
                    value: 0,
                    target: BlockTarget {
                        block: bb_join,
                        args: Vec::new(),
                    },
                }],
                default: BlockTarget {
                    block: bb_shrink,
                    args: Vec::new(),
                },
                scrut_ty: bool_ty,
            },
        );
        if poison_branch {
            sb.effect(
                bb_shrink,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item_id(12),
                        link_name: s_side_effect,
                    },
                    args: Vec::new(),
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                o,
            );
        } else {
            sb.effect(
                bb_shrink,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item_id(12),
                        link_name: s_hook,
                    },
                    args: vec![pv, pmin],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::NativeVecShrinkTo),
                },
                o,
            );
        }
        sb.terminate(
            bb_shrink,
            RTerm::Goto(BlockTarget {
                block: bb_join,
                args: Vec::new(),
            }),
        );
        sb.terminate(bb_join, RTerm::Return(None));
        sb.finish()
    };
    let (cand_shrink, disq_shrink) = run_packed_scan(&build_shrink_guard(false));
    assert!(
        cand_shrink && !disq_shrink,
        "capacity() > bound guarding only NativeVecShrinkTo must keep packed_arr_vec"
    );
    let (_, disq_poison_cmp) = run_packed_scan(&build_shrink_guard(true));
    assert!(
        disq_poison_cmp,
        "capacity() > bound guarding an observable call MUST fail closed and disqualify"
    );

    // 2b. Pointer-bumping drop loop (`while cur != end { drop(cur); cur = cur.offset(1); }`)
    //     + negative comparing against external pointer param!
    let build_ptr_bump_drop = |compare_external: bool| -> Func {
        let mut db = FuncBuilder::new(
            item_id(20),
            Signature {
                arguments: vec![mut_vec_opt, raw_opt],
                result: unit_ty,
                abi: AbiSignature::default(),
            },
        );
        let bb0 = FuncBuilder::ENTRY;
        let bb_hdr = db.block();
        let bb_body = db.block();
        let bb_exit = db.block();
        let pv = db.param(mut_vec_opt, o);
        let p_ext = db.param(raw_opt, o);
        let ptr0 = db.op(
            bb0,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item_id(21),
                    link_name: s_hook,
                },
                args: vec![pv],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::NativeVecAsMutPtr),
            },
            raw_opt,
            o,
        );
        let len_raw = db.op(
            bb0,
            OpKind::RawView {
                root: Root::Value(pv),
                path: vec![
                    Proj::Deref,
                    Proj::Field {
                        field: 1,
                        ty: usize_ty,
                    },
                ],
                mutable: false,
            },
            const_usize,
            o,
        );
        let len_cast = db.op(
            bb0,
            OpKind::Cast {
                kind: CastKind::PtrToPtr,
                v: len_raw,
                from: const_usize,
                to: raw_usize,
            },
            raw_usize,
            o,
        );
        let len_val = db.op(bb0, OpKind::Deref(len_cast), usize_ty, o);
        let end_ptr = db.op(
            bb0,
            OpKind::Binary {
                op: BinaryOp::Offset,
                l: ptr0,
                r: len_val,
                ty: raw_opt,
            },
            raw_opt,
            o,
        );
        db.terminate(
            bb0,
            RTerm::Goto(BlockTarget {
                block: bb_hdr,
                args: vec![ptr0],
            }),
        );
        let cur = db.block_param(bb_hdr, raw_opt, o);
        let cmp = db.op(
            bb_hdr,
            OpKind::Binary {
                op: BinaryOp::Ne,
                l: cur,
                r: if compare_external { p_ext } else { end_ptr },
                ty: bool_ty,
            },
            bool_ty,
            o,
        );
        db.terminate(
            bb_hdr,
            RTerm::Switch {
                scrut: cmp,
                cases: vec![SwitchCase {
                    value: 0,
                    target: BlockTarget {
                        block: bb_exit,
                        args: Vec::new(),
                    },
                }],
                default: BlockTarget {
                    block: bb_body,
                    args: Vec::new(),
                },
                scrut_ty: bool_ty,
            },
        );
        db.effect(
            bb_body,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item_id(22),
                    link_name: s_drop_fn,
                },
                args: vec![cur],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::RcDrop),
            },
            o,
        );
        let one = db.op(
            bb_body,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            usize_ty,
            o,
        );
        let next = db.op(
            bb_body,
            OpKind::Binary {
                op: BinaryOp::Offset,
                l: cur,
                r: one,
                ty: raw_opt,
            },
            raw_opt,
            o,
        );
        db.terminate(
            bb_body,
            RTerm::Goto(BlockTarget {
                block: bb_hdr,
                args: vec![next],
            }),
        );
        db.terminate(bb_exit, RTerm::Return(None));
        db.finish()
    };
    let (cand_bump, disq_bump) = run_packed_scan(&build_ptr_bump_drop(false));
    assert!(
        cand_bump && !disq_bump,
        "pointer-bumping drop loop + Cast(PtrToPtr) immutable RawView(len) must keep packed_arr_vec"
    );
    let (_, disq_ext_cmp) = run_packed_scan(&build_ptr_bump_drop(true));
    assert!(
        disq_ext_cmp,
        "comparing NativeVecAsMutPtr against an external pointer MUST disqualify packed_arr_vec"
    );

    // 2c. BlockParam-routed `len` feeding `SliceView(as_mut_ptr(), len_param)` in drop glue.
    let mut bp = FuncBuilder::new(
        item_id(30),
        Signature {
            arguments: vec![mut_vec_opt],
            result: unit_ty,
            abi: AbiSignature::default(),
        },
    );
    let b0 = FuncBuilder::ENTRY;
    let b1 = bp.block();
    let pv = bp.param(mut_vec_opt, o);
    let ptr0 = bp.op(
        b0,
        OpKind::Call {
            callee: RCallee::Direct {
                item: item_id(31),
                link_name: s_hook,
            },
            args: vec![pv],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Standard(StandardOperation::NativeVecAsMutPtr),
        },
        raw_opt,
        o,
    );
    let len0 = bp.op(
        b0,
        OpKind::Field {
            base: pv,
            variant: None,
            field: 1,
        },
        usize_ty,
        o,
    );
    bp.terminate(
        b0,
        RTerm::Goto(BlockTarget {
            block: b1,
            args: vec![len0],
        }),
    );
    let len_param = bp.block_param(b1, usize_ty, o);
    let sl = bp.op(
        b1,
        OpKind::SliceView {
            ptr: ptr0,
            len: len_param,
        },
        raw_slice_opt,
        o,
    );
    bp.effect(
        b1,
        OpKind::Drop {
            root: Root::Value(sl),
            path: vec![Proj::Deref],
            glue: DropGlue::Direct(DirectItemRef {
                item: item_id(32),
                link_name: s_drop_fn,
            }),
        },
        o,
    );
    bp.terminate(b1, RTerm::Return(None));
    let (cand_bp, disq_bp) = run_packed_scan(&bp.finish());
    assert!(
        cand_bp && !disq_bp,
        "BlockParam-routed Vec.len feeding SliceView drop must keep packed_arr_vec"
    );
    let _ = (ref_vec_opt, RBlockId(0));
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "exhaustively verifies bare_arr_vec_types admission, fail-closed disqualifiers, monolithic vs partition_facts parity, wire round-trip, and cache-slice hash sensitivity"
)]
fn bare_arr_vec_admission_disqualifiers_partition_parity_and_cache_hash() {
    use mires_jir_ssa::repr::{CellId, FuncBuilder, RTerm};
    use mires_marker_abi::descriptor::{
        BindingRoot, Descriptor, JsOp, ModuleSpecifier, ReturnKind, PREFIX as DESC_PREFIX,
    };
    use mires_object::jir::semantic::HostPayload;
    use mires_object::jir::types::{FieldDescriptor, FieldKey, StructCandidate, StructMeta};

    let nz4 = std::num::NonZeroU64::new(4).unwrap();
    let nz8 = std::num::NonZeroU64::new(8).unwrap();
    let mut interns = Interns::new();
    let s_buf = interns.intern_str("buf");
    let s_len = interns.intern_str("len");
    let s_obj_a = interns.intern_str("ObjA");
    let s_obj_b = interns.intern_str("ObjB");
    let s_obj_drop = interns.intern_str("DropObj");
    let s_vec = interns.intern_str("Vec");
    let s_hook = interns.intern_str("mires_vec_hook");
    let s_host = interns.intern_str("mires.host.vecarr");
    let react_desc = Descriptor {
        name: "c".to_owned(),
        op: JsOp::Call {
            root: BindingRoot::Module(
                ModuleSpecifier::new("react/compiler-runtime").expect("valid module"),
            ),
            return_kind: ReturnKind::Plain,
            variadic: false,
        },
        slots: BTreeMap::new(),
    }
    .encode();
    let s_ext_react = interns.intern_bytes(
        react_desc
            .strip_prefix(DESC_PREFIX)
            .expect("descriptor prefix")
            .as_bytes(),
    );

    let unit_ty = TypeId(1);
    let usize_ty = TypeId(2);
    let bool_ty = TypeId(3);
    let obj_a = TypeId(4);
    let obj_b = TypeId(5);
    let obj_drop = TypeId(6);
    let vec_a = TypeId(7);
    let vec_b = TypeId(8);
    let vec_drop = TypeId(9);
    let ref_vec_a = TypeId(10);
    let mut_vec_a = TypeId(11);
    let mut_vec_b = TypeId(12);
    let mut_vec_drop = TypeId(13);
    let raw_vec_a = TypeId(14);
    let ref_usize = TypeId(15);
    let slice_a = TypeId(16);
    let ref_slice_a = TypeId(17);

    interns.intern_type(TypeDescriptor {
        id: unit_ty,
        name: None,
        kind: TypeKind::Tuple(Vec::new()),
        layout: LayoutFacts::zst(),
        js: JsFacts::plain(unit_ty),
    });
    interns.intern_type(TypeDescriptor {
        id: usize_ty,
        name: None,
        kind: TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        layout: LayoutFacts::sized(4, nz4),
        js: JsFacts::plain(usize_ty),
    });
    interns.intern_type(TypeDescriptor {
        id: bool_ty,
        name: None,
        kind: TypeKind::Bool,
        layout: LayoutFacts::sized(1, std::num::NonZeroU64::new(1).unwrap()),
        js: JsFacts::plain(bool_ty),
    });
    let mk_obj = |id: TypeId, name: mires_object::jir::StrId, hash: u64, own_drop: bool| {
        let mut js = JsFacts::plain(id);
        js.is_indirect = true;
        let layout = if own_drop {
            LayoutFacts::sized(16, nz8).with_drop(DropKind::Own)
        } else {
            LayoutFacts::sized(16, nz8)
        };
        TypeDescriptor {
            id,
            name: Some(name),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: hash,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name,
                    fields: IndexVec::new(),
                    meta: StructMeta::default(),
                },
            },
            layout,
            js,
        }
    };
    interns.intern_type(mk_obj(obj_a, s_obj_a, 20, false));
    interns.intern_type(mk_obj(obj_b, s_obj_b, 21, false));
    interns.intern_type(mk_obj(obj_drop, s_obj_drop, 22, true));

    let mk_vec = |id: TypeId, elem: TypeId, hash: u64| {
        let mut js = JsFacts::plain(id);
        js.is_indirect = true;
        TypeDescriptor {
            id,
            name: Some(s_vec),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: hash,
                },
                args: vec![elem],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_vec,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(s_buf),
                            ty: usize_ty,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_len),
                            ty: usize_ty,
                            offset: 4,
                        },
                    ]),
                    meta: StructMeta {
                        candidate: StructCandidate::Vec(HeapAllocator::Global),
                        ..Default::default()
                    },
                },
            },
            layout: LayoutFacts::sized(12, nz4),
            js,
        }
    };
    interns.intern_type(mk_vec(vec_a, obj_a, 120));
    interns.intern_type(mk_vec(vec_b, obj_b, 121));
    interns.intern_type(mk_vec(vec_drop, obj_drop, 122));

    let mk_ptr = |id: TypeId, pointee: TypeId, raw: bool, mutable: bool, form: PointerForm| {
        let mut js = JsFacts::plain(id);
        js.shape = JsShape::Pointer(form);
        TypeDescriptor {
            id,
            name: None,
            kind: if raw {
                TypeKind::RawPointer { pointee, mutable }
            } else {
                TypeKind::Reference { pointee, mutable }
            },
            layout: LayoutFacts::sized(if form == PointerForm::FatSlice { 8 } else { 4 }, nz4),
            js,
        }
    };
    interns.intern_type(mk_ptr(ref_vec_a, vec_a, false, false, PointerForm::Thin));
    interns.intern_type(mk_ptr(mut_vec_a, vec_a, false, true, PointerForm::Thin));
    interns.intern_type(mk_ptr(mut_vec_b, vec_b, false, true, PointerForm::Thin));
    interns.intern_type(mk_ptr(
        mut_vec_drop,
        vec_drop,
        false,
        true,
        PointerForm::Thin,
    ));
    interns.intern_type(mk_ptr(raw_vec_a, vec_a, true, true, PointerForm::Slot));
    interns.intern_type(mk_ptr(ref_usize, usize_ty, false, false, PointerForm::Slot));
    interns.intern_type(TypeDescriptor {
        id: slice_a,
        name: None,
        kind: TypeKind::Slice(obj_a),
        layout: LayoutFacts::unsized_layout(0, nz8),
        js: JsFacts::plain(slice_a),
    });
    interns.intern_type(mk_ptr(
        ref_slice_a,
        slice_a,
        false,
        false,
        PointerForm::FatSlice,
    ));

    #[derive(Clone, Copy, Debug)]
    enum Case {
        Clean,
        FieldLen,
        BorrowLenImmut,
        RawViewVec,
        StoreThroughVec,
        MultiStoreBorrowedCell,
        VecMemSwap,
        RcFromVec,
        ClearNeedsDrop,
        HostOp,
        ExportedSig,
        ConstVec,
        CapacityObs,
        ReactMemoAnchor,
    }

    let o = OriginId(0);
    let item_id = |h: u64| ItemId {
        definition: DefinitionId {
            crate_id: 9,
            local_hash: h,
        },
        instantiation: 0,
    };

    let run = |case: Case| -> (HeapPlan, partition_facts::PartitionHeapFacts) {
        let sig_args = if matches!(case, Case::ExportedSig) {
            vec![vec_a]
        } else {
            vec![usize_ty, obj_a, obj_b]
        };
        let mut b = FuncBuilder::new(
            item_id(1),
            Signature {
                arguments: sig_args,
                result: unit_ty,
                abi: AbiSignature::default(),
            },
        );
        let e = FuncBuilder::ENTRY;
        let (p_cap, p_oa, p_ob) = if matches!(case, Case::ExportedSig) {
            let _ = b.param(vec_a, o);
            let c4 = b.op(
                e,
                OpKind::Const(ConstTree::Scalar {
                    bits: 4,
                    width: IntWidth::W32,
                }),
                usize_ty,
                o,
            );
            let oa = b.op(
                e,
                OpKind::Aggregate {
                    ty: obj_a,
                    variant: 0,
                    fields: Vec::new(),
                    active_field: None,
                },
                obj_a,
                o,
            );
            let ob = b.op(
                e,
                OpKind::Aggregate {
                    ty: obj_b,
                    variant: 0,
                    fields: Vec::new(),
                    active_field: None,
                },
                obj_b,
                o,
            );
            (c4, oa, ob)
        } else {
            (b.param(usize_ty, o), b.param(obj_a, o), b.param(obj_b, o))
        };

        // Construct `vec_a` via `with_capacity`, store in single-store cell (normal `let mut v`),
        // push, query len/is_empty/as_slice/clear/shrink_to_fit.
        let va0 = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item_id(2),
                    link_name: s_hook,
                },
                args: vec![p_cap],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::NativeVecWithCapacity),
            },
            vec_a,
            o,
        );
        let c_va = b.cell(vec_a, false, o);
        b.effect(e, OpKind::CellStore { cell: c_va, v: va0 }, o);
        let va_mut = b.op(
            e,
            OpKind::BorrowView {
                root: Root::Cell(c_va),
                path: Vec::new(),
                mutable: true,
            },
            mut_vec_a,
            o,
        );
        let va_ref = b.op(
            e,
            OpKind::BorrowView {
                root: Root::Cell(c_va),
                path: Vec::new(),
                mutable: false,
            },
            ref_vec_a,
            o,
        );
        b.effect(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item_id(3),
                    link_name: s_hook,
                },
                args: vec![va_mut, p_oa],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::NativeVecPush),
            },
            o,
        );
        let _len_call = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item_id(4),
                    link_name: s_hook,
                },
                args: vec![va_ref],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::VecLen),
            },
            usize_ty,
            o,
        );
        let _empty_call = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item_id(5),
                    link_name: s_hook,
                },
                args: vec![va_ref],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::VecIsEmpty),
            },
            bool_ty,
            o,
        );
        let _sl_call = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item_id(6),
                    link_name: s_hook,
                },
                args: vec![va_ref],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::NativeVecAsSlice),
            },
            ref_slice_a,
            o,
        );
        b.effect(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item_id(7),
                    link_name: s_hook,
                },
                args: vec![va_mut],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::VecClear),
            },
            o,
        );
        b.effect(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item_id(8),
                    link_name: s_hook,
                },
                args: vec![va_mut],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::VecShrinkToFit),
            },
            o,
        );

        // Unrelated clean `vec_b` (must stay bare when only `vec_a` is disqualified!).
        let vb0 = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item_id(9),
                    link_name: s_hook,
                },
                args: Vec::new(),
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::NativeVecNew),
            },
            vec_b,
            o,
        );
        let c_vb = b.cell(vec_b, false, o);
        b.effect(e, OpKind::CellStore { cell: c_vb, v: vb0 }, o);
        let vb_mut = b.op(
            e,
            OpKind::BorrowView {
                root: Root::Cell(c_vb),
                path: Vec::new(),
                mutable: true,
            },
            mut_vec_b,
            o,
        );
        b.effect(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item_id(10),
                    link_name: s_hook,
                },
                args: vec![vb_mut, p_ob],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::NativeVecPush),
            },
            o,
        );

        match case {
            Case::Clean | Case::ExportedSig => {}
            Case::FieldLen => {
                let _ = b.op(
                    e,
                    OpKind::Field {
                        base: va_ref,
                        variant: None,
                        field: 1,
                    },
                    usize_ty,
                    o,
                );
            }
            Case::BorrowLenImmut => {
                let _ = b.op(
                    e,
                    OpKind::BorrowView {
                        root: Root::Cell(c_va),
                        path: vec![Proj::Field {
                            field: 1,
                            ty: usize_ty,
                        }],
                        mutable: false,
                    },
                    ref_usize,
                    o,
                );
            }
            Case::RawViewVec => {
                let _ = b.op(
                    e,
                    OpKind::RawView {
                        root: Root::Cell(c_va),
                        path: Vec::new(),
                        mutable: true,
                    },
                    raw_vec_a,
                    o,
                );
            }
            Case::StoreThroughVec => {
                let va_new = b.op(
                    e,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: item_id(11),
                            link_name: s_hook,
                        },
                        args: Vec::new(),
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Standard(StandardOperation::NativeVecNew),
                    },
                    vec_a,
                    o,
                );
                b.effect(
                    e,
                    OpKind::StoreThrough {
                        ptr: va_mut,
                        v: va_new,
                    },
                    o,
                );
            }
            Case::MultiStoreBorrowedCell => {
                let va_new = b.op(
                    e,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: item_id(11),
                            link_name: s_hook,
                        },
                        args: Vec::new(),
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Standard(StandardOperation::NativeVecNew),
                    },
                    vec_a,
                    o,
                );
                b.effect(
                    e,
                    OpKind::CellStore {
                        cell: c_va,
                        v: va_new,
                    },
                    o,
                );
            }
            Case::VecMemSwap => {
                b.effect(
                    e,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: item_id(12),
                            link_name: s_hook,
                        },
                        args: vec![va_mut, va_mut],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Standard(StandardOperation::VecMemSwap),
                    },
                    o,
                );
            }
            Case::RcFromVec => {
                let loaded = b.op(e, OpKind::CellLoad(c_va), vec_a, o);
                b.effect(
                    e,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: item_id(13),
                            link_name: s_hook,
                        },
                        args: vec![loaded],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Standard(StandardOperation::RcFromVec),
                    },
                    o,
                );
            }
            Case::ClearNeedsDrop => {
                let vd = b.op(
                    e,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: item_id(14),
                            link_name: s_hook,
                        },
                        args: Vec::new(),
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Standard(StandardOperation::NativeVecNew),
                    },
                    vec_drop,
                    o,
                );
                let c_vd = b.cell(vec_drop, false, o);
                b.effect(e, OpKind::CellStore { cell: c_vd, v: vd }, o);
                let vd_mut = b.op(
                    e,
                    OpKind::BorrowView {
                        root: Root::Cell(c_vd),
                        path: Vec::new(),
                        mutable: true,
                    },
                    mut_vec_drop,
                    o,
                );
                b.effect(
                    e,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: item_id(15),
                            link_name: s_hook,
                        },
                        args: vec![vd_mut],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Standard(StandardOperation::VecClear),
                    },
                    o,
                );
            }
            Case::HostOp => {
                let loaded = b.op(e, OpKind::CellLoad(c_va), vec_a, o);
                b.effect(
                    e,
                    OpKind::Host {
                        payload: HostPayload::Marker {
                            section: s_host,
                            def: DefinitionId {
                                crate_id: 9,
                                local_hash: 99,
                            },
                            helpers: Vec::new(),
                        },
                        args: vec![loaded],
                    },
                    o,
                );
            }
            Case::ConstVec => {
                let _ = b.op(e, OpKind::Const(ConstTree::Unit), vec_a, o);
            }
            Case::CapacityObs => {
                let _ = b.op(
                    e,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: item_id(16),
                            link_name: s_hook,
                        },
                        args: vec![va_ref],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Standard(StandardOperation::NativeVecCapacity),
                    },
                    usize_ty,
                    o,
                );
            }
            Case::ReactMemoAnchor => {
                let c1 = b.op(
                    e,
                    OpKind::Const(ConstTree::Scalar {
                        bits: 1,
                        width: IntWidth::W32,
                    }),
                    usize_ty,
                    o,
                );
                b.effect(
                    e,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: item_id(17),
                            link_name: s_host,
                        },
                        args: vec![c1],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Host(HostPayload::Extern(s_ext_react)),
                    },
                    o,
                );
            }
        }
        b.terminate(e, RTerm::Return(None));
        let func = b.finish();

        let mut table = BTreeMap::new();
        let mut funcs = BTreeMap::new();
        let mut item = make_item(
            "entry",
            "entry",
            ItemKind::Fn,
            true,
            AllocatorProvider::Default,
            Some(interns.clone()),
            BodySemantic::Ordinary,
        );
        if matches!(case, Case::ExportedSig) {
            item.linkage = Linkage::exported(JsName::from("entry"));
        }
        table.insert(JsName::from("entry"), item);
        funcs.insert(JsName::from("entry"), Ok(func));

        let opts = crate::opts::Opts::default()
            .with_optimized()
            .with_profile(Some(Profile::ReleaseSpeed));
        let whole = analyze_reachable(
            &table,
            &funcs,
            &BTreeMap::new(),
            &opts,
            ByteViewPlan::proxy_free_elide_scalar(),
        );
        let all_names: Vec<JsName> = table.keys().cloned().collect();
        let pf = partition_facts::scan_partition_heap_facts(
            &table,
            &funcs,
            &all_names,
            &BTreeSet::new(),
            None,
        );
        let wire = pf.to_wire_bytes();
        let decoded = partition_facts::PartitionHeapFacts::from_wire_bytes(&wire)
            .expect("bare_arr_vec PartitionHeapFacts wire round-trip must succeed");
        assert_eq!(decoded, pf);
        let solved = partition_facts::solve_heap_and_byte_views_from_partition_facts(
            &[&decoded],
            &opts,
            false,
            false,
            &BTreeMap::new(),
            None,
        );
        assert_eq!(
            solved.analysis.plan.packed_arr_vec_types(),
            whole.packed_arr_vec_types(),
            "partition_facts packed_arr_vec_types mismatch for {case:?}"
        );
        assert_eq!(
            solved.analysis.plan.bare_arr_vec_types(),
            whole.bare_arr_vec_types(),
            "partition_facts bare_arr_vec_types must match monolithic for {case:?}"
        );
        (whole, decoded)
    };

    // Positive: clean Vec<ObjA> (including single-store cell, with_capacity, push, len, is_empty,
    // as_slice, clear, shrink_to_fit) and Vec<ObjB> are BOTH admitted to bare_arr_vec_types!
    let (clean, clean_pf) = run(Case::Clean);
    assert!(
        clean.is_bare_arr_vec(&interns.types, vec_a),
        "clean Vec<ObjA> must be admitted to bare_arr_vec_types"
    );
    assert!(
        clean.is_bare_arr_vec(&interns.types, vec_b),
        "clean Vec<ObjB> must be admitted to bare_arr_vec_types"
    );

    // Cache hash sensitivity: changing referenced `bare_arr_vec_types` changes slice hash;
    // adding an unreferenced TypeId does NOT bust the partition slice hash.
    let hash_for = |pf: &partition_facts::PartitionHeapFacts, heap: &HeapPlan| {
        let mut h = Hasher128::new();
        partition_facts::hash_partition_heap_slice(
            &mut h,
            pf,
            heap,
            ByteViewPlan::proxy_free_elide_scalar(),
            false,
            false,
        );
        h.finish()
    };
    let clean_no_a = clean
        .clone()
        .with_bare_arr_vec_types(BTreeSet::from([vec_b]));
    assert_ne!(
        hash_for(&clean_pf, &clean),
        hash_for(&clean_pf, &clean_no_a),
        "partition heap slice hash must depend on referenced bare_arr_vec_types"
    );
    let clean_with_unrelated =
        clean
            .clone()
            .with_bare_arr_vec_types(BTreeSet::from([vec_a, vec_b, TypeId(9999)]));
    assert_eq!(
        hash_for(&clean_pf, &clean),
        hash_for(&clean_pf, &clean_with_unrelated),
        "unreferenced bare_arr_vec_types must NOT bust narrow partition cache hash"
    );

    // Cases now supported directly on bare JS arrays (`FieldLen`, `BorrowLenImmut`, `RcFromVec`,
    // `ReactMemoAnchor`) keep `vec_a` admitted to `bare_arr_vec_types`!
    for case in [
        Case::FieldLen,
        Case::BorrowLenImmut,
        Case::RcFromVec,
        Case::ReactMemoAnchor,
    ] {
        let (plan, _) = run(case);
        assert!(
            plan.is_bare_arr_vec(&interns.types, vec_a),
            "Vec<ObjA> should stay admitted to bare_arr_vec_types for {case:?}"
        );
        assert!(
            plan.is_bare_arr_vec(&interns.types, vec_b),
            "Vec<ObjB> should stay admitted to bare_arr_vec_types for {case:?}"
        );
    }

    // Per-type fail-closed disqualifiers: `vec_a` disqualified, `vec_b` unaffected!
    for case in [
        Case::RawViewVec,
        Case::StoreThroughVec,
        Case::MultiStoreBorrowedCell,
        Case::VecMemSwap,
        Case::HostOp,
        Case::ExportedSig,
        Case::ConstVec,
        Case::CapacityObs,
    ] {
        let (plan, _) = run(case);
        assert!(
            !plan.is_bare_arr_vec(&interns.types, vec_a),
            "Vec<ObjA> MUST fail closed from bare_arr_vec_types for {case:?}"
        );
        assert!(
            plan.is_bare_arr_vec(&interns.types, vec_b),
            "disqualifying Vec<ObjA> must NOT poison unrelated Vec<ObjB> for {case:?}"
        );
    }

    // `VecClear` on needs_drop element stays packed, fails closed from bare (ThinLTO safety).
    let (clear_drop, _) = run(Case::ClearNeedsDrop);
    assert!(clear_drop.is_packed_arr_vec(&interns.types, vec_drop));
    assert!(
        !clear_drop.is_bare_arr_vec(&interns.types, vec_drop),
        "VecClear on needs_drop element must fail closed from bare_arr_vec_types"
    );
    assert!(clear_drop.is_bare_arr_vec(&interns.types, vec_a));
    let _ = CellId(0);
}

#[test]
fn packed_and_bare_arr_vecs_admit_direct_rc_and_opt_rc_with_fail_closed_guards() {
    use mires_jir_ssa::repr::{BlockTarget, FuncBuilder, OpKind, Proj, RCallee, RTerm, Root};
    use mires_object::index_vec::IndexVec;
    use mires_object::jir::interns::Interns;
    use mires_object::jir::origin::{CallerLocation, OriginId};
    use mires_object::jir::semantic::{
        AbiSignature, BodySemantic, CallSemantic, ConstTree, DefinitionId, ItemId, Signature,
        StandardOperation as SO,
    };
    use mires_object::jir::types::{
        AdtKind, DropKind, EnumBoundaryKind, EnumMeta, EnumTagLayout, FieldDescriptor, FieldIdx,
        FieldKey, HeapAllocator, IntWidth, JsFacts, JsShape, LayoutFacts, NominalAbi,
        PinnedBoundary, PointerForm, SpecializedEnumRepr, StructCandidate, StructMeta,
        TransparentField, TypeDescriptor, TypeId, TypeKind, VariantDescriptor, VariantIdx,
        WireEnumRepr,
    };
    use mires_object::opts::Profile;
    use std::num::NonZeroU64;

    let nz4 = NonZeroU64::new(4).unwrap();
    let nz8 = NonZeroU64::new(8).unwrap();

    let mut interns = Interns::new();
    let s_vec = interns.intern_str("Vec");
    let s_buf = interns.intern_str("buf");
    let s_len = interns.intern_str("len");
    let s_node = interns.intern_str("MapNode");
    let s_custom = interns.intern_str("CustomDrop");
    let s_rc = interns.intern_str("Rc");
    let s_arc = interns.intern_str("Arc");
    let s_rc_inner = interns.intern_str("RcInner");
    let s_arc_inner = interns.intern_str("ArcInner");
    let s_atomic = interns.intern_str("AtomicUsize");
    let s_wrap = interns.intern_str("UserRcWrap");
    let s_strong = interns.intern_str("strong");
    let s_weak = interns.intern_str("weak");
    let s_val = interns.intern_str("value");
    let s_v = interns.intern_str("v");
    let s_ptr = interns.intern_str("ptr");
    let s_none = interns.intern_str("None");
    let s_some = interns.intern_str("Some");
    let s_0 = interns.intern_str("0");
    let s_hook = interns.intern_str("hook");
    let s_fb_clone = interns.intern_str("fb_clone");
    let s_fb_extend = interns.intern_str("fb_extend");
    let s_fb_to_vec = interns.intern_str("fb_to_vec");
    let s_fb_insert = interns.intern_str("fb_insert");
    let s_fb_resize = interns.intern_str("fb_resize");
    let s_fb_truncate = interns.intern_str("fb_truncate");
    let s_fb_clear = interns.intern_str("fb_clear");
    let s_fb_clone_indirect = interns.intern_str("fb_clone_indirect");
    let s_fb_clone_wrap = interns.intern_str("fb_clone_wrap");
    let s_fb_resize_custom = interns.intern_str("fb_resize_custom");
    let s_drop_vec = interns.intern_str("drop_vec_len_raw");

    let unit_ty = TypeId(1);
    let usize_ty = TypeId(2);
    let node_ty = TypeId(3);
    let custom_ty = TypeId(4);
    let atomic_usize_ty = TypeId(5);
    let rc_inner_node = TypeId(6);
    let rc_inner_custom = TypeId(7);
    let arc_inner_node = TypeId(8);
    let ptr_rc_inner_node = TypeId(9);
    let ptr_rc_inner_custom = TypeId(10);
    let ptr_arc_inner_node = TypeId(11);
    let rc_node = TypeId(12);
    let opt_rc_node = TypeId(13);
    let arc_node = TypeId(14);
    let rc_custom = TypeId(15);
    let rc_indirect = TypeId(16);
    let user_wrap_rc = TypeId(17);

    let vec_rc = TypeId(20);
    let vec_opt_rc = TypeId(21);
    let vec_arc = TypeId(22);
    let vec_rc_custom = TypeId(23);
    let vec_rc_indirect = TypeId(24);
    let vec_user_wrap = TypeId(25);

    let ref_vec_rc = TypeId(30);
    let mut_vec_rc = TypeId(31);
    let ref_vec_opt_rc = TypeId(32);
    let mut_vec_opt_rc = TypeId(33);
    let ref_vec_arc = TypeId(34);
    let mut_vec_arc = TypeId(35);
    let mut_vec_rc_custom = TypeId(36);
    let ref_vec_rc_indirect = TypeId(37);
    let mut_vec_rc_indirect = TypeId(38);
    let ref_vec_user_wrap = TypeId(39);
    let mut_vec_user_wrap = TypeId(40);
    let raw_usize = TypeId(41);

    let slice_rc = TypeId(50);
    let ref_slice_rc = TypeId(51);
    let slice_opt_rc = TypeId(52);
    let ref_slice_opt_rc = TypeId(53);
    let slice_arc = TypeId(54);
    let ref_slice_arc = TypeId(55);

    interns.intern_type(TypeDescriptor {
        id: unit_ty,
        name: None,
        kind: TypeKind::Tuple(Vec::new()),
        layout: LayoutFacts::zst(),
        js: JsFacts::plain(unit_ty),
    });
    interns.intern_type(TypeDescriptor {
        id: usize_ty,
        name: None,
        kind: TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        layout: LayoutFacts::sized(4, nz4),
        js: JsFacts::plain(usize_ty),
    });

    let mk_struct = |id: TypeId,
                     name: mires_object::jir::StrId,
                     hash: u64,
                     abi: NominalAbi,
                     size: u64,
                     drop: DropKind,
                     fields: Vec<FieldDescriptor>| {
        let mut js = JsFacts::plain(id);
        js.is_indirect = true;
        TypeDescriptor {
            id,
            name: Some(name),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: hash,
                },
                args: Vec::new(),
                abi,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name,
                    fields: IndexVec::from(fields),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(size, nz4).with_drop(drop),
            js,
        }
    };
    interns.intern_type(mk_struct(
        node_ty,
        s_node,
        10,
        NominalAbi::Rust,
        16,
        DropKind::None,
        vec![FieldDescriptor {
            key: FieldKey::Name(s_val),
            ty: usize_ty,
            offset: 0,
        }],
    ));
    interns.intern_type(mk_struct(
        custom_ty,
        s_custom,
        11,
        NominalAbi::Rust,
        16,
        DropKind::Own,
        vec![FieldDescriptor {
            key: FieldKey::Name(s_val),
            ty: usize_ty,
            offset: 0,
        }],
    ));
    interns.intern_type(mk_struct(
        atomic_usize_ty,
        s_atomic,
        12,
        NominalAbi::C,
        4,
        DropKind::None,
        vec![FieldDescriptor {
            key: FieldKey::Name(s_v),
            ty: usize_ty,
            offset: 0,
        }],
    ));
    interns.intern_type(mk_struct(
        rc_inner_node,
        s_rc_inner,
        13,
        NominalAbi::C,
        24,
        DropKind::None,
        vec![
            FieldDescriptor {
                key: FieldKey::Name(s_strong),
                ty: usize_ty,
                offset: 0,
            },
            FieldDescriptor {
                key: FieldKey::Name(s_weak),
                ty: usize_ty,
                offset: 4,
            },
            FieldDescriptor {
                key: FieldKey::Name(s_val),
                ty: node_ty,
                offset: 8,
            },
        ],
    ));
    interns.intern_type(mk_struct(
        rc_inner_custom,
        s_rc_inner,
        14,
        NominalAbi::C,
        24,
        DropKind::Structural,
        vec![
            FieldDescriptor {
                key: FieldKey::Name(s_strong),
                ty: usize_ty,
                offset: 0,
            },
            FieldDescriptor {
                key: FieldKey::Name(s_weak),
                ty: usize_ty,
                offset: 4,
            },
            FieldDescriptor {
                key: FieldKey::Name(s_val),
                ty: custom_ty,
                offset: 8,
            },
        ],
    ));
    interns.intern_type(mk_struct(
        arc_inner_node,
        s_arc_inner,
        15,
        NominalAbi::C,
        24,
        DropKind::None,
        vec![
            FieldDescriptor {
                key: FieldKey::Name(s_strong),
                ty: atomic_usize_ty,
                offset: 0,
            },
            FieldDescriptor {
                key: FieldKey::Name(s_weak),
                ty: atomic_usize_ty,
                offset: 4,
            },
            FieldDescriptor {
                key: FieldKey::Name(s_val),
                ty: node_ty,
                offset: 8,
            },
        ],
    ));

    let mk_ptr = |id: TypeId, pointee: TypeId, raw: bool, mutable: bool, form: PointerForm| {
        let mut js = JsFacts::plain(id);
        js.shape = JsShape::Pointer(form);
        TypeDescriptor {
            id,
            name: None,
            kind: if raw {
                TypeKind::RawPointer { pointee, mutable }
            } else {
                TypeKind::Reference { pointee, mutable }
            },
            layout: LayoutFacts::sized(if form == PointerForm::FatSlice { 8 } else { 4 }, nz4),
            js,
        }
    };
    interns.intern_type(mk_ptr(
        ptr_rc_inner_node,
        rc_inner_node,
        true,
        false,
        PointerForm::Slot,
    ));
    interns.intern_type(mk_ptr(
        ptr_rc_inner_custom,
        rc_inner_custom,
        true,
        false,
        PointerForm::Slot,
    ));
    interns.intern_type(mk_ptr(
        ptr_arc_inner_node,
        arc_inner_node,
        true,
        false,
        PointerForm::Slot,
    ));
    interns.intern_type(mk_ptr(raw_usize, usize_ty, true, false, PointerForm::Slot));

    let mk_rc = |id: TypeId,
                 name: mires_object::jir::StrId,
                 hash: u64,
                 payload: TypeId,
                 ptr_ty: TypeId,
                 candidate: StructCandidate,
                 direct: bool| {
        let mut js = JsFacts::plain(id);
        js.is_indirect = !direct;
        js.needs_clone = !direct;
        if direct {
            js.peeled = ptr_ty;
            js.transparent = Some(TransparentField {
                field: FieldIdx(0),
                ty: ptr_ty,
            });
        }
        TypeDescriptor {
            id,
            name: Some(name),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: hash,
                },
                args: vec![payload],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_ptr),
                        ty: ptr_ty,
                        offset: 0,
                    }]),
                    meta: StructMeta {
                        candidate,
                        ..Default::default()
                    },
                },
            },
            layout: LayoutFacts::sized(4, nz4).with_drop(DropKind::Own),
            js,
        }
    };
    interns.intern_type(mk_rc(
        rc_node,
        s_rc,
        20,
        node_ty,
        ptr_rc_inner_node,
        StructCandidate::Rc(HeapAllocator::Global),
        true,
    ));
    interns.intern_type(mk_rc(
        arc_node,
        s_arc,
        21,
        node_ty,
        ptr_arc_inner_node,
        StructCandidate::Arc(HeapAllocator::Global),
        true,
    ));
    interns.intern_type(mk_rc(
        rc_custom,
        s_rc,
        22,
        custom_ty,
        ptr_rc_inner_custom,
        StructCandidate::Rc(HeapAllocator::Global),
        true,
    ));
    interns.intern_type(mk_rc(
        rc_indirect,
        s_rc,
        23,
        node_ty,
        ptr_rc_inner_node,
        StructCandidate::Rc(HeapAllocator::Global),
        false,
    ));
    // User `#[repr(transparent)] struct UserRcWrap(Rc<MapNode>)` — must NOT be treated as `Rc`!
    interns.intern_type(mk_rc(
        user_wrap_rc,
        s_wrap,
        24,
        rc_node,
        ptr_rc_inner_node,
        StructCandidate::None,
        true,
    ));

    // Direct `NullNiche Option<Rc<MapNode>>`.
    let mut opt_js = JsFacts::plain(opt_rc_node);
    opt_js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
    interns.intern_type(TypeDescriptor {
        id: opt_rc_node,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 0,
                local_hash: 25,
            },
            args: vec![rc_node],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Enum {
                variants: IndexVec::from(vec![
                    VariantDescriptor {
                        name: s_none,
                        fields: IndexVec::new(),
                        logical_discr: 0,
                    },
                    VariantDescriptor {
                        name: s_some,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Name(s_0),
                            ty: rc_node,
                            offset: 0,
                        }]),
                        logical_discr: 1,
                    },
                ]),
                tag_layout: EnumTagLayout::None,
                result_ok_variant: None,
                tag_key: None,
                meta: EnumMeta {
                    structural_eq: false,
                    boundary_kind: EnumBoundaryKind::Option,
                },
            },
        },
        layout: LayoutFacts::sized(4, nz4).with_drop(DropKind::Structural),
        js: opt_js,
    });
    interns.types.set_specialized_enum_repr(
        opt_rc_node,
        SpecializedEnumRepr::NullNiche {
            none_variant: VariantIdx(0),
            some_variant: VariantIdx(1),
        },
    );

    let mk_vec = |id: TypeId, elem: TypeId, hash: u64| {
        let mut js = JsFacts::plain(id);
        js.is_indirect = true;
        TypeDescriptor {
            id,
            name: Some(s_vec),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: hash,
                },
                args: vec![elem],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_vec,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(s_buf),
                            ty: usize_ty,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_len),
                            ty: usize_ty,
                            offset: 4,
                        },
                    ]),
                    meta: StructMeta {
                        candidate: StructCandidate::Vec(HeapAllocator::Global),
                        ..Default::default()
                    },
                },
            },
            layout: LayoutFacts::sized(12, nz4).with_drop(DropKind::Own),
            js,
        }
    };
    interns.intern_type(mk_vec(vec_rc, rc_node, 100));
    interns.intern_type(mk_vec(vec_opt_rc, opt_rc_node, 101));
    interns.intern_type(mk_vec(vec_arc, arc_node, 102));
    interns.intern_type(mk_vec(vec_rc_custom, rc_custom, 103));
    interns.intern_type(mk_vec(vec_rc_indirect, rc_indirect, 104));
    interns.intern_type(mk_vec(vec_user_wrap, user_wrap_rc, 105));

    for (id, pt, mutable) in [
        (ref_vec_rc, vec_rc, false),
        (mut_vec_rc, vec_rc, true),
        (ref_vec_opt_rc, vec_opt_rc, false),
        (mut_vec_opt_rc, vec_opt_rc, true),
        (ref_vec_arc, vec_arc, false),
        (mut_vec_arc, vec_arc, true),
        (mut_vec_rc_custom, vec_rc_custom, true),
        (ref_vec_rc_indirect, vec_rc_indirect, false),
        (mut_vec_rc_indirect, vec_rc_indirect, true),
        (ref_vec_user_wrap, vec_user_wrap, false),
        (mut_vec_user_wrap, vec_user_wrap, true),
    ] {
        interns.intern_type(mk_ptr(id, pt, false, mutable, PointerForm::Thin));
    }
    for (sl_id, ref_sl_id, el) in [
        (slice_rc, ref_slice_rc, rc_node),
        (slice_opt_rc, ref_slice_opt_rc, opt_rc_node),
        (slice_arc, ref_slice_arc, arc_node),
    ] {
        interns.intern_type(TypeDescriptor {
            id: sl_id,
            name: None,
            kind: TypeKind::Slice(el),
            layout: LayoutFacts::unsized_layout(0, nz8),
            js: JsFacts::plain(sl_id),
        });
        interns.intern_type(mk_ptr(
            ref_sl_id,
            sl_id,
            false,
            false,
            PointerForm::FatSlice,
        ));
    }

    #[derive(Clone, Copy, Debug)]
    enum Case {
        Clean,
        CustomDropClear,
        CustomDropTruncate,
        CustomDropInsert,
        CustomDropResize,
        IndirectRcClone,
        UserWrapClone,
        MutableLenRawView,
        CrossBlockLenRawView,
        InterveningDerefLenRawView,
        VecReplaceRc,
        SetFieldLenRc,
    }

    let o = OriginId(0);
    let item_id = |h: u64| ItemId {
        definition: DefinitionId {
            crate_id: 9,
            local_hash: h,
        },
        instantiation: 0,
    };

    // Builds a disqualifying fallback body (`NativeVecCapacity` + `SetField(v, len, 0)`) so that
    // if `vec_method_intercept` ever fails to intercept a call, reachability pulls this body in
    // and disqualifies the target `Vec` from BOTH `packed_arr_vec_types` and `bare_arr_vec_types`.
    let mk_disq_fallback = |h: u64, arg_ty: TypeId, ret_ty: TypeId| {
        let mut fb = FuncBuilder::new(
            item_id(h),
            Signature {
                arguments: vec![arg_ty],
                result: ret_ty,
                abi: AbiSignature::default(),
            },
        );
        let e = FuncBuilder::ENTRY;
        let p0 = fb.param(arg_ty, o);
        let _cap = fb.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item_id(999),
                    link_name: s_hook,
                },
                args: vec![p0],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(SO::NativeVecCapacity),
            },
            usize_ty,
            o,
        );
        if ret_ty == unit_ty {
            fb.terminate(e, RTerm::Return(None));
        } else {
            let v = fb.op(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: item_id(998),
                        link_name: s_hook,
                    },
                    args: Vec::new(),
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(SO::NativeVecNew),
                },
                ret_ty,
                o,
            );
            fb.terminate(e, RTerm::Return(Some(v)));
        }
        fb.finish()
    };

    let run = |case: Case| -> HeapPlan {
        let mut table = BTreeMap::new();
        let mut funcs = BTreeMap::new();
        let mut insert_fn = |name: &str, func: Func| {
            table.insert(
                JsName::from(name),
                make_item(
                    name,
                    name,
                    ItemKind::Fn,
                    name == "entry",
                    AllocatorProvider::Default,
                    Some(interns.clone()),
                    BodySemantic::Ordinary,
                ),
            );
            funcs.insert(JsName::from(name), Ok(func));
        };

        // Install disqualifying fallback bodies for all intercepted Vec methods.
        insert_fn("fb_clone", mk_disq_fallback(501, ref_vec_rc, vec_rc));
        insert_fn("fb_extend", mk_disq_fallback(502, mut_vec_rc, unit_ty));
        insert_fn("fb_to_vec", mk_disq_fallback(503, ref_vec_rc, vec_rc));
        insert_fn("fb_insert", mk_disq_fallback(504, mut_vec_rc, unit_ty));
        insert_fn("fb_resize", mk_disq_fallback(505, mut_vec_rc, unit_ty));
        insert_fn("fb_truncate", mk_disq_fallback(506, mut_vec_rc, unit_ty));
        insert_fn("fb_clear", mk_disq_fallback(507, mut_vec_rc, unit_ty));
        insert_fn(
            "fb_clone_indirect",
            mk_disq_fallback(508, ref_vec_rc_indirect, vec_rc_indirect),
        );
        insert_fn(
            "fb_clone_wrap",
            mk_disq_fallback(509, ref_vec_user_wrap, vec_user_wrap),
        );
        insert_fn(
            "fb_resize_custom",
            mk_disq_fallback(510, mut_vec_rc_custom, unit_ty),
        );

        // `Vec::drop`-style helper reading `Vec.len` via immutable same-block `RawView -> Deref`.
        {
            let mut db = FuncBuilder::new(
                item_id(520),
                Signature {
                    arguments: vec![mut_vec_rc, mut_vec_opt_rc],
                    result: unit_ty,
                    abi: AbiSignature::default(),
                },
            );
            let e = FuncBuilder::ENTRY;
            let p_rc = db.param(mut_vec_rc, o);
            let p_opt = db.param(mut_vec_opt_rc, o);
            let rv_rc = db.op(
                e,
                OpKind::RawView {
                    root: Root::Value(p_rc),
                    path: vec![
                        Proj::Deref,
                        Proj::Field {
                            field: 1,
                            ty: usize_ty,
                        },
                    ],
                    mutable: matches!(case, Case::MutableLenRawView),
                },
                raw_usize,
                o,
            );
            if matches!(case, Case::InterveningDerefLenRawView) {
                let rv_opt = db.op(
                    e,
                    OpKind::RawView {
                        root: Root::Value(p_opt),
                        path: vec![
                            Proj::Deref,
                            Proj::Field {
                                field: 1,
                                ty: usize_ty,
                            },
                        ],
                        mutable: false,
                    },
                    raw_usize,
                    o,
                );
                let _l2 = db.op(e, OpKind::Deref(rv_opt), usize_ty, o);
                let _l1 = db.op(e, OpKind::Deref(rv_rc), usize_ty, o);
                db.terminate(e, RTerm::Return(None));
            } else if matches!(case, Case::CrossBlockLenRawView) {
                let rv_opt = db.op(
                    e,
                    OpKind::RawView {
                        root: Root::Value(p_opt),
                        path: vec![
                            Proj::Deref,
                            Proj::Field {
                                field: 1,
                                ty: usize_ty,
                            },
                        ],
                        mutable: false,
                    },
                    raw_usize,
                    o,
                );
                let _l2 = db.op(e, OpKind::Deref(rv_opt), usize_ty, o);
                let bb1 = db.block();
                db.terminate(
                    e,
                    RTerm::Goto(BlockTarget {
                        block: bb1,
                        args: Vec::new(),
                    }),
                );
                let _l1 = db.op(bb1, OpKind::Deref(rv_rc), usize_ty, o);
                db.terminate(bb1, RTerm::Return(None));
            } else {
                let _l1 = db.op(e, OpKind::Deref(rv_rc), usize_ty, o);
                let rv_opt = db.op(
                    e,
                    OpKind::RawView {
                        root: Root::Value(p_opt),
                        path: vec![
                            Proj::Deref,
                            Proj::Field {
                                field: 1,
                                ty: usize_ty,
                            },
                        ],
                        mutable: false,
                    },
                    raw_usize,
                    o,
                );
                let _l2 = db.op(e, OpKind::Deref(rv_opt), usize_ty, o);
                db.terminate(e, RTerm::Return(None));
            }
            insert_fn("drop_vec_len_raw", db.finish());
        }

        // Main entry exercising `Vec<Rc<MapNode>>`, `Vec<Option<Rc<MapNode>>>`, `Vec<Arc<MapNode>>`
        // across clone/extend/to_vec/insert/resize/truncate/clear + case-specific hazards.
        let mut b = FuncBuilder::new(
            item_id(1),
            Signature {
                arguments: vec![
                    usize_ty,
                    rc_node,
                    opt_rc_node,
                    arc_node,
                    rc_custom,
                    rc_indirect,
                    user_wrap_rc,
                ],
                result: unit_ty,
                abi: AbiSignature::default(),
            },
        );
        let e = FuncBuilder::ENTRY;
        let p_n = b.param(usize_ty, o);
        let p_rc = b.param(rc_node, o);
        let p_opt_rc = b.param(opt_rc_node, o);
        let p_arc = b.param(arc_node, o);
        let p_rc_custom = b.param(rc_custom, o);
        let _p_rc_ind = b.param(rc_indirect, o);
        let _p_wrap = b.param(user_wrap_rc, o);

        let mk_direct = |h: u64, sym| RCallee::Direct {
            item: item_id(h),
            link_name: sym,
        };

        // 1. `Vec<Rc<MapNode>>` full HAMT operation suite.
        let v_rc0 = b.op(
            e,
            OpKind::Call {
                callee: mk_direct(10, s_hook),
                args: vec![p_n],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(SO::NativeVecWithCapacity),
            },
            vec_rc,
            o,
        );
        let c_rc = b.cell(vec_rc, false, o);
        b.effect(
            e,
            OpKind::CellStore {
                cell: c_rc,
                v: v_rc0,
            },
            o,
        );
        let v_rc_mut = b.op(
            e,
            OpKind::BorrowView {
                root: Root::Cell(c_rc),
                path: Vec::new(),
                mutable: true,
            },
            mut_vec_rc,
            o,
        );
        let v_rc_ref = b.op(
            e,
            OpKind::BorrowView {
                root: Root::Cell(c_rc),
                path: Vec::new(),
                mutable: false,
            },
            ref_vec_rc,
            o,
        );
        b.effect(
            e,
            OpKind::Call {
                callee: mk_direct(11, s_hook),
                args: vec![v_rc_mut, p_rc],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(SO::NativeVecPush),
            },
            o,
        );
        let _rc_cloned = b.op(
            e,
            OpKind::Call {
                callee: mk_direct(501, s_fb_clone),
                args: vec![v_rc_ref],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(SO::VecClone),
            },
            vec_rc,
            o,
        );
        let rc_sl = b.op(
            e,
            OpKind::Call {
                callee: mk_direct(12, s_hook),
                args: vec![v_rc_ref],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(SO::NativeVecAsSlice),
            },
            ref_slice_rc,
            o,
        );
        b.effect(
            e,
            OpKind::Call {
                callee: mk_direct(502, s_fb_extend),
                args: vec![v_rc_mut, rc_sl],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(SO::VecExtendFromSlice),
            },
            o,
        );
        let _rc_tovec = b.op(
            e,
            OpKind::Call {
                callee: mk_direct(503, s_fb_to_vec),
                args: vec![rc_sl],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(SO::SliceToVec),
            },
            vec_rc,
            o,
        );
        b.effect(
            e,
            OpKind::Call {
                callee: mk_direct(504, s_fb_insert),
                args: vec![v_rc_mut, p_n, p_rc],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(SO::VecInsert),
            },
            o,
        );
        b.effect(
            e,
            OpKind::Call {
                callee: mk_direct(505, s_fb_resize),
                args: vec![v_rc_mut, p_n, p_rc],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(SO::VecResize),
            },
            o,
        );
        b.effect(
            e,
            OpKind::Call {
                callee: mk_direct(506, s_fb_truncate),
                args: vec![v_rc_mut, p_n],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(SO::VecTruncate),
            },
            o,
        );
        b.effect(
            e,
            OpKind::Call {
                callee: mk_direct(507, s_fb_clear),
                args: vec![v_rc_mut],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(SO::VecClear),
            },
            o,
        );

        // 2. `Vec<Option<Rc<MapNode>>>` full HAMT/VNode suite (including const `None` resize).
        let none_v = b.op(
            e,
            OpKind::Const(ConstTree::Variant {
                variant: VariantIdx(0),
                fields: Vec::new(),
            }),
            opt_rc_node,
            o,
        );
        let v_opt0 = b.op(
            e,
            OpKind::Call {
                callee: mk_direct(20, s_hook),
                args: vec![none_v, p_n],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(SO::VecFromElem),
            },
            vec_opt_rc,
            o,
        );
        let c_opt = b.cell(vec_opt_rc, false, o);
        b.effect(
            e,
            OpKind::CellStore {
                cell: c_opt,
                v: v_opt0,
            },
            o,
        );
        let v_opt_mut = b.op(
            e,
            OpKind::BorrowView {
                root: Root::Cell(c_opt),
                path: Vec::new(),
                mutable: true,
            },
            mut_vec_opt_rc,
            o,
        );
        let v_opt_ref = b.op(
            e,
            OpKind::BorrowView {
                root: Root::Cell(c_opt),
                path: Vec::new(),
                mutable: false,
            },
            ref_vec_opt_rc,
            o,
        );
        let _opt_cloned = b.op(
            e,
            OpKind::Call {
                callee: mk_direct(501, s_fb_clone),
                args: vec![v_opt_ref],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(SO::VecClone),
            },
            vec_opt_rc,
            o,
        );
        let opt_sl = b.op(
            e,
            OpKind::Call {
                callee: mk_direct(21, s_hook),
                args: vec![v_opt_ref],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(SO::NativeVecAsSlice),
            },
            ref_slice_opt_rc,
            o,
        );
        b.effect(
            e,
            OpKind::Call {
                callee: mk_direct(502, s_fb_extend),
                args: vec![v_opt_mut, opt_sl],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(SO::VecExtendFromSlice),
            },
            o,
        );
        let _opt_tovec = b.op(
            e,
            OpKind::Call {
                callee: mk_direct(503, s_fb_to_vec),
                args: vec![opt_sl],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(SO::SliceToVec),
            },
            vec_opt_rc,
            o,
        );
        b.effect(
            e,
            OpKind::Call {
                callee: mk_direct(504, s_fb_insert),
                args: vec![v_opt_mut, p_n, p_opt_rc],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(SO::VecInsert),
            },
            o,
        );
        b.effect(
            e,
            OpKind::Call {
                callee: mk_direct(505, s_fb_resize),
                args: vec![v_opt_mut, p_n, none_v],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(SO::VecResize),
            },
            o,
        );
        b.effect(
            e,
            OpKind::Call {
                callee: mk_direct(505, s_fb_resize),
                args: vec![v_opt_mut, p_n, p_opt_rc],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(SO::VecResize),
            },
            o,
        );
        b.effect(
            e,
            OpKind::Call {
                callee: mk_direct(506, s_fb_truncate),
                args: vec![v_opt_mut, p_n],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(SO::VecTruncate),
            },
            o,
        );
        b.effect(
            e,
            OpKind::Call {
                callee: mk_direct(507, s_fb_clear),
                args: vec![v_opt_mut],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(SO::VecClear),
            },
            o,
        );

        // 3. `Vec<Arc<MapNode>>` suite.
        let v_arc0 = b.op(
            e,
            OpKind::Call {
                callee: mk_direct(30, s_hook),
                args: Vec::new(),
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(SO::NativeVecNew),
            },
            vec_arc,
            o,
        );
        let c_arc = b.cell(vec_arc, false, o);
        b.effect(
            e,
            OpKind::CellStore {
                cell: c_arc,
                v: v_arc0,
            },
            o,
        );
        let v_arc_mut = b.op(
            e,
            OpKind::BorrowView {
                root: Root::Cell(c_arc),
                path: Vec::new(),
                mutable: true,
            },
            mut_vec_arc,
            o,
        );
        let v_arc_ref = b.op(
            e,
            OpKind::BorrowView {
                root: Root::Cell(c_arc),
                path: Vec::new(),
                mutable: false,
            },
            ref_vec_arc,
            o,
        );
        let _arc_cloned = b.op(
            e,
            OpKind::Call {
                callee: mk_direct(501, s_fb_clone),
                args: vec![v_arc_ref],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(SO::VecClone),
            },
            vec_arc,
            o,
        );
        let arc_sl = b.op(
            e,
            OpKind::Call {
                callee: mk_direct(31, s_hook),
                args: vec![v_arc_ref],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(SO::NativeVecAsSlice),
            },
            ref_slice_arc,
            o,
        );
        b.effect(
            e,
            OpKind::Call {
                callee: mk_direct(502, s_fb_extend),
                args: vec![v_arc_mut, arc_sl],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(SO::VecExtendFromSlice),
            },
            o,
        );
        let _arc_tovec = b.op(
            e,
            OpKind::Call {
                callee: mk_direct(503, s_fb_to_vec),
                args: vec![arc_sl],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(SO::SliceToVec),
            },
            vec_arc,
            o,
        );
        b.effect(
            e,
            OpKind::Call {
                callee: mk_direct(505, s_fb_resize),
                args: vec![v_arc_mut, p_n, p_arc],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(SO::VecResize),
            },
            o,
        );

        // Call `Vec::drop`-style helper performing read-only `RawView(len) -> Deref`.
        b.effect(
            e,
            OpKind::Call {
                callee: mk_direct(520, s_drop_vec),
                args: vec![v_rc_mut, v_opt_mut],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            o,
        );

        // Case-specific fail-closed hazards.
        match case {
            Case::Clean
            | Case::MutableLenRawView
            | Case::CrossBlockLenRawView
            | Case::InterveningDerefLenRawView => {}
            Case::CustomDropClear
            | Case::CustomDropTruncate
            | Case::CustomDropInsert
            | Case::CustomDropResize => {
                let vc0 = b.op(
                    e,
                    OpKind::Call {
                        callee: mk_direct(40, s_hook),
                        args: Vec::new(),
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Standard(SO::NativeVecNew),
                    },
                    vec_rc_custom,
                    o,
                );
                let c_vc = b.cell(vec_rc_custom, false, o);
                b.effect(e, OpKind::CellStore { cell: c_vc, v: vc0 }, o);
                let vc_mut = b.op(
                    e,
                    OpKind::BorrowView {
                        root: Root::Cell(c_vc),
                        path: Vec::new(),
                        mutable: true,
                    },
                    mut_vec_rc_custom,
                    o,
                );
                let (std_op, fb_sym, fb_h, args) = match case {
                    Case::CustomDropClear => (SO::VecClear, s_hook, 41, vec![vc_mut]),
                    Case::CustomDropTruncate => (SO::VecTruncate, s_hook, 42, vec![vc_mut, p_n]),
                    Case::CustomDropInsert => {
                        (SO::VecInsert, s_hook, 43, vec![vc_mut, p_n, p_rc_custom])
                    }
                    Case::CustomDropResize => (
                        SO::VecResize,
                        s_fb_resize_custom,
                        510,
                        vec![vc_mut, p_n, p_rc_custom],
                    ),
                    _ => unreachable!(),
                };
                b.effect(
                    e,
                    OpKind::Call {
                        callee: mk_direct(fb_h, fb_sym),
                        args,
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Standard(std_op),
                    },
                    o,
                );
            }
            Case::IndirectRcClone => {
                let vi0 = b.op(
                    e,
                    OpKind::Call {
                        callee: mk_direct(50, s_hook),
                        args: Vec::new(),
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Standard(SO::NativeVecNew),
                    },
                    vec_rc_indirect,
                    o,
                );
                let c_vi = b.cell(vec_rc_indirect, false, o);
                b.effect(e, OpKind::CellStore { cell: c_vi, v: vi0 }, o);
                let vi_ref = b.op(
                    e,
                    OpKind::BorrowView {
                        root: Root::Cell(c_vi),
                        path: Vec::new(),
                        mutable: false,
                    },
                    ref_vec_rc_indirect,
                    o,
                );
                let _ = b.op(
                    e,
                    OpKind::Call {
                        callee: mk_direct(508, s_fb_clone_indirect),
                        args: vec![vi_ref],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Standard(SO::VecClone),
                    },
                    vec_rc_indirect,
                    o,
                );
            }
            Case::UserWrapClone => {
                let vw0 = b.op(
                    e,
                    OpKind::Call {
                        callee: mk_direct(60, s_hook),
                        args: Vec::new(),
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Standard(SO::NativeVecNew),
                    },
                    vec_user_wrap,
                    o,
                );
                let c_vw = b.cell(vec_user_wrap, false, o);
                b.effect(e, OpKind::CellStore { cell: c_vw, v: vw0 }, o);
                let vw_ref = b.op(
                    e,
                    OpKind::BorrowView {
                        root: Root::Cell(c_vw),
                        path: Vec::new(),
                        mutable: false,
                    },
                    ref_vec_user_wrap,
                    o,
                );
                let _ = b.op(
                    e,
                    OpKind::Call {
                        callee: mk_direct(509, s_fb_clone_wrap),
                        args: vec![vw_ref],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Standard(SO::VecClone),
                    },
                    vec_user_wrap,
                    o,
                );
            }
            Case::VecReplaceRc => {
                let v_other = b.op(
                    e,
                    OpKind::Call {
                        callee: mk_direct(70, s_hook),
                        args: Vec::new(),
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Standard(SO::NativeVecNew),
                    },
                    vec_rc,
                    o,
                );
                let _ = b.op(
                    e,
                    OpKind::Call {
                        callee: mk_direct(71, s_hook),
                        args: vec![v_rc_mut, v_other],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Standard(SO::VecReplace),
                    },
                    vec_rc,
                    o,
                );
            }
            Case::SetFieldLenRc => {
                b.effect(
                    e,
                    OpKind::SetField {
                        base: v_rc_mut,
                        variant: None,
                        field: 1,
                        v: p_n,
                    },
                    o,
                );
            }
        }
        b.terminate(e, RTerm::Return(None));
        insert_fn("entry", b.finish());

        let opts = crate::opts::Opts::default()
            .with_optimized()
            .with_profile(Some(Profile::ReleaseSpeed));
        let whole = analyze_reachable(
            &table,
            &funcs,
            &BTreeMap::new(),
            &opts,
            ByteViewPlan::proxy_free_elide_scalar(),
        );
        let all_names: Vec<JsName> = table.keys().cloned().collect();
        let pf = partition_facts::scan_partition_heap_facts(
            &table,
            &funcs,
            &all_names,
            &BTreeSet::new(),
            None,
        );
        let wire = pf.to_wire_bytes();
        let decoded = partition_facts::PartitionHeapFacts::from_wire_bytes(&wire)
            .expect("wire round-trip must succeed");
        assert_eq!(decoded, pf);
        let solved = partition_facts::solve_heap_and_byte_views_from_partition_facts(
            &[&decoded],
            &opts,
            false,
            false,
            &BTreeMap::new(),
            None,
        );
        assert_eq!(
            solved.analysis.plan.packed_arr_vec_types(),
            whole.packed_arr_vec_types(),
            "partition_facts packed_arr_vec_types mismatch for {case:?}"
        );
        assert_eq!(
            solved.analysis.plan.bare_arr_vec_types(),
            whole.bare_arr_vec_types(),
            "partition_facts bare_arr_vec_types mismatch for {case:?}"
        );
        whole
    };

    // Positive: `Vec<Rc<MapNode>>`, `Vec<Option<Rc<MapNode>>>`, and `Vec<Arc<MapNode>>` are ALL
    // admitted to BOTH `packed_arr_vec_types` and `bare_arr_vec_types` across the full HAMT
    // operation suite (`clone`, `extend_from_slice`, `to_vec`, `insert`, `resize`, `truncate`,
    // `clear`, and `Vec::drop`'s read-only same-block `RawView(len) -> Deref`).
    let clean = run(Case::Clean);
    for (label, ty) in [
        ("Vec<Rc<MapNode>>", vec_rc),
        ("Vec<Option<Rc<MapNode>>>", vec_opt_rc),
        ("Vec<Arc<MapNode>>", vec_arc),
    ] {
        assert!(
            clean.is_packed_arr_vec(&interns.types, ty),
            "{label} must be admitted to packed_arr_vec_types"
        );
        assert!(
            clean.is_bare_arr_vec(&interns.types, ty),
            "{label} must be admitted to bare_arr_vec_types"
        );
    }

    // Fail-closed: custom `Drop` payload (`Vec<Rc<CustomDrop>>`) disqualifies `bare_arr_vec_types`
    // on `clear`, `truncate`, `insert`, and `resize` (and disqualifies `packed_arr_vec_types` on
    // `resize` via fallback reachability), without poisoning clean `Vec<Rc<MapNode>>`.
    for case in [
        Case::CustomDropClear,
        Case::CustomDropTruncate,
        Case::CustomDropInsert,
        Case::CustomDropResize,
    ] {
        let plan = run(case);
        assert!(
            !plan.is_bare_arr_vec(&interns.types, vec_rc_custom),
            "Vec<Rc<CustomDrop>> MUST fail closed from bare_arr_vec_types for {case:?}"
        );
        if matches!(case, Case::CustomDropResize) {
            assert!(
                !plan.is_packed_arr_vec(&interns.types, vec_rc_custom),
                "Vec<Rc<CustomDrop>> resize MUST fail closed from packed_arr_vec_types"
            );
        }
        assert!(
            plan.is_bare_arr_vec(&interns.types, vec_rc),
            "clean Vec<Rc<MapNode>> must stay bare when Vec<Rc<CustomDrop>> fails ({case:?})"
        );
    }

    // Fail-closed: indirect `Rc` and user `#[repr(transparent)]` wrapper around `Rc` must NOT be
    // intercepted for `VecClone`, so their disqualifying fallback bodies disqualify both packed & bare.
    let ind_plan = run(Case::IndirectRcClone);
    assert!(!ind_plan.is_packed_arr_vec(&interns.types, vec_rc_indirect));
    assert!(!ind_plan.is_bare_arr_vec(&interns.types, vec_rc_indirect));
    assert!(ind_plan.is_bare_arr_vec(&interns.types, vec_rc));

    let wrap_plan = run(Case::UserWrapClone);
    assert!(!wrap_plan.is_packed_arr_vec(&interns.types, vec_user_wrap));
    assert!(!wrap_plan.is_bare_arr_vec(&interns.types, vec_user_wrap));
    assert!(wrap_plan.is_bare_arr_vec(&interns.types, vec_rc));

    // Fail-closed: mutable `RawView` on `Vec.len`, cross-block `RawView` on `Vec.len`, `VecReplace`,
    // and `SetField` on `Vec` still disqualify `bare_arr_vec_types` without affecting `vec_opt_rc`.
    for case in [
        Case::MutableLenRawView,
        Case::CrossBlockLenRawView,
        Case::InterveningDerefLenRawView,
        Case::VecReplaceRc,
        Case::SetFieldLenRc,
    ] {
        let plan = run(case);
        assert!(
            !plan.is_bare_arr_vec(&interns.types, vec_rc),
            "Vec<Rc<MapNode>> MUST fail closed from bare_arr_vec_types for {case:?}"
        );
        assert!(
            plan.is_bare_arr_vec(&interns.types, vec_opt_rc),
            "unrelated Vec<Option<Rc<MapNode>>> must stay bare for {case:?}"
        );
    }
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end HeapPlan + partition_facts test for enum-inlined Vec::drop, slice::iter, Rc::drop_slow, and fail-closed pointer/transmute hazards"
)]
fn bare_arr_vec_survives_enum_drop_slice_iter_and_rc_drop_slow_with_fail_closed_casts() {
    use crate::analysis::heap::partition_facts;
    use mires_jir_ssa::repr::FuncBuilder;
    use mires_object::index_vec::IndexVec;
    use mires_object::jir::origin::CallerLocation;
    use mires_object::jir::semantic::{
        AbiSignature, BinaryOp, CallSemantic, DirectItemRef, DropGlue, Signature,
        StandardOperation as SO,
    };
    use mires_object::jir::types::{
        AdtKind, DropKind, EnumBoundaryKind, EnumMeta, EnumTagLayout, FieldDescriptor, FieldIdx,
        FieldKey, HeapAllocator, IntWidth, JsFacts, JsShape, LayoutFacts, NominalAbi,
        PinnedBoundary, PointerForm, SpecializedEnumRepr, StructCandidate, StructMeta,
        TransparentField, TypeDescriptor, TypeKind, VariantDescriptor, VariantIdx, WireEnumRepr,
    };

    let nz1 = std::num::NonZeroU64::new(1).unwrap();
    let nz4 = std::num::NonZeroU64::new(4).unwrap();
    let mut interns = Interns::new();
    let s_buf = interns.intern_str("buf");
    let s_len = interns.intern_str("len");
    let s_strong = interns.intern_str("strong");
    let s_value = interns.intern_str("value");
    let s_ptr = interns.intern_str("ptr");
    let s_tag = interns.intern_str("tag");
    let s_nodes = interns.intern_str("nodes");
    let s_leaf = interns.intern_str("Leaf");
    let s_branch = interns.intern_str("Branch");
    let s_none = interns.intern_str("None");
    let s_some = interns.intern_str("Some");
    let s_f0 = interns.intern_str("_0");
    let s_hook = interns.intern_str("mires_vec_hook");
    let s_rc_drop = interns.intern_str("alloc$rc$Rc$drop");
    let s_dealloc = interns.intern_str("__rust_dealloc");
    let s_transmute = interns.intern_str("transmute");

    let unit_ty = TypeId(1);
    let usize_ty = TypeId(2);
    let u8_ty = TypeId(3);
    let node_ty = TypeId(10);
    let rc_inner_ty = TypeId(11);
    let raw_rc_inner_const = TypeId(12);
    let raw_rc_inner_mut = TypeId(13);
    let nonnull_rc_inner = TypeId(14);
    let rc_node = TypeId(15);
    let opt_rc_node = TypeId(16);
    let vec_rc = TypeId(17);
    let vec_opt_rc = TypeId(18);
    let mut_vec_rc = TypeId(19);
    let ref_vec_rc = TypeId(20);
    let mut_vec_opt = TypeId(21);
    let raw_rc = TypeId(22);
    let raw_mut_rc = TypeId(23);
    let nonnull_rc = TypeId(24);
    let slice_rc = TypeId(25);
    let raw_slice_rc_const = TypeId(26);
    let raw_slice_rc_mut = TypeId(27);
    let raw_node_mut = TypeId(28);
    let raw_node_const = TypeId(29);
    let raw_unit_const = TypeId(30);
    let raw_u8_mut = TypeId(31);
    let nonnull_u8 = TypeId(32);
    let other_ty = TypeId(33);
    let raw_other_const = TypeId(34);
    let fake_vec_ty = TypeId(35);
    let raw_vec_rc_const = TypeId(36);
    let raw_vec_rc_mut = TypeId(37);
    let bool_ty = TypeId(38);

    interns.intern_type(TypeDescriptor {
        id: unit_ty,
        name: None,
        kind: TypeKind::Tuple(Vec::new()),
        layout: LayoutFacts::zst(),
        js: JsFacts::plain(unit_ty),
    });
    interns.intern_type(TypeDescriptor {
        id: usize_ty,
        name: None,
        kind: TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        layout: LayoutFacts::sized(4, nz4),
        js: JsFacts::plain(usize_ty),
    });
    interns.intern_type(TypeDescriptor {
        id: u8_ty,
        name: None,
        kind: TypeKind::Integer {
            signed: false,
            width: IntWidth::W8,
        },
        layout: LayoutFacts::sized(1, nz1),
        js: JsFacts::plain(u8_ty),
    });
    interns.intern_type(TypeDescriptor {
        id: bool_ty,
        name: None,
        kind: TypeKind::Bool,
        layout: LayoutFacts::sized(1, nz1),
        js: JsFacts::plain(bool_ty),
    });
    // `enum Node { Leaf(usize), Branch { tag: usize, nodes: Vec<Rc<Node>> } }`
    let mut node_js = JsFacts::plain(node_ty);
    node_js.is_indirect = true;
    node_js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
    interns.intern_type(TypeDescriptor {
        id: node_ty,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 10,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Enum {
                variants: IndexVec::from(vec![
                    VariantDescriptor {
                        name: s_leaf,
                        logical_discr: 0,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Name(s_f0),
                            ty: usize_ty,
                            offset: 0,
                        }]),
                    },
                    VariantDescriptor {
                        name: s_branch,
                        logical_discr: 1,
                        fields: IndexVec::from(vec![
                            FieldDescriptor {
                                key: FieldKey::Name(s_tag),
                                ty: usize_ty,
                                offset: 0,
                            },
                            FieldDescriptor {
                                key: FieldKey::Name(s_nodes),
                                ty: vec_rc,
                                offset: 4,
                            },
                        ]),
                    },
                ]),
                tag_layout: EnumTagLayout::None,
                result_ok_variant: None,
                tag_key: None,
                meta: EnumMeta::default(),
            },
        },
        layout: LayoutFacts::sized(16, nz4).with_drop(DropKind::Structural),
        js: node_js,
    });
    let mut inner_js = JsFacts::plain(rc_inner_ty);
    inner_js.is_indirect = true;
    interns.intern_type(TypeDescriptor {
        id: rc_inner_ty,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 11,
            },
            args: vec![node_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_value,
                fields: IndexVec::from(vec![
                    FieldDescriptor {
                        key: FieldKey::Name(s_strong),
                        ty: usize_ty,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: FieldKey::Name(s_value),
                        ty: node_ty,
                        offset: 4,
                    },
                ]),
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(20, nz4).with_drop(DropKind::Structural),
        js: inner_js,
    });
    let ptr_slot = |interns: &mut Interns, id: TypeId, pointee: TypeId, mutable: bool| {
        let mut js = JsFacts::plain(id);
        js.shape = JsShape::Pointer(PointerForm::Slot);
        interns.intern_type(TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::RawPointer { pointee, mutable },
            layout: LayoutFacts::sized(4, nz4),
            js,
        });
    };
    let ptr_thin =
        |interns: &mut Interns, id: TypeId, pointee: TypeId, mutable: bool, is_ref: bool| {
            let mut js = JsFacts::plain(id);
            js.shape = JsShape::Pointer(PointerForm::Thin);
            interns.intern_type(TypeDescriptor {
                id,
                name: None,
                kind: if is_ref {
                    TypeKind::Reference { pointee, mutable }
                } else {
                    TypeKind::RawPointer { pointee, mutable }
                },
                layout: LayoutFacts::sized(4, nz4),
                js,
            });
        };
    ptr_slot(&mut interns, raw_rc_inner_const, rc_inner_ty, false);
    ptr_slot(&mut interns, raw_rc_inner_mut, rc_inner_ty, true);
    ptr_slot(&mut interns, raw_rc, rc_node, false);
    ptr_slot(&mut interns, raw_mut_rc, rc_node, true);
    ptr_thin(&mut interns, raw_node_mut, node_ty, true, false);
    ptr_thin(&mut interns, raw_node_const, node_ty, false, false);
    ptr_thin(&mut interns, raw_unit_const, unit_ty, false, false);
    ptr_thin(&mut interns, raw_u8_mut, u8_ty, true, false);
    ptr_thin(&mut interns, raw_other_const, other_ty, false, false);
    ptr_thin(&mut interns, mut_vec_rc, vec_rc, true, true);
    ptr_thin(&mut interns, ref_vec_rc, vec_rc, false, true);
    ptr_thin(&mut interns, mut_vec_opt, vec_opt_rc, true, true);
    ptr_thin(&mut interns, raw_vec_rc_const, vec_rc, false, false);
    ptr_thin(&mut interns, raw_vec_rc_mut, vec_rc, true, false);

    // Transparent `NonNull<T>` wrappers peeling to their raw pointers.
    for (id, hash, raw_ty) in [
        (nonnull_rc_inner, 14, raw_rc_inner_const),
        (nonnull_rc, 24, raw_rc),
        (nonnull_u8, 32, raw_u8_mut),
    ] {
        let mut js = JsFacts::plain(id);
        js.peeled = raw_ty;
        js.transparent = Some(TransparentField {
            field: FieldIdx(0),
            ty: raw_ty,
        });
        js.shape = JsShape::Pointer(PointerForm::Slot);
        interns.intern_type(TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 3,
                    local_hash: hash,
                },
                args: Vec::new(),
                abi: NominalAbi::Transparent,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_ptr,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_ptr),
                        ty: raw_ty,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(4, nz4),
            js,
        });
    }

    // `Rc<Node>` (peels to `raw_rc_inner_const`).
    let mut rc_js = JsFacts::plain(rc_node);
    rc_js.peeled = raw_rc_inner_const;
    rc_js.transparent = Some(TransparentField {
        field: FieldIdx(0),
        ty: nonnull_rc_inner,
    });
    rc_js.shape = JsShape::Pointer(PointerForm::Slot);
    interns.intern_type(TypeDescriptor {
        id: rc_node,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 15,
            },
            args: vec![node_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_ptr,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Name(s_ptr),
                    ty: nonnull_rc_inner,
                    offset: 0,
                }]),
                meta: StructMeta {
                    candidate: StructCandidate::Rc(HeapAllocator::Global),
                    ..StructMeta::default()
                },
            },
        },
        layout: LayoutFacts::sized(4, nz4).with_drop(DropKind::Own),
        js: rc_js,
    });

    let mut opt_js = JsFacts::plain(opt_rc_node);
    opt_js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
    interns.intern_type(TypeDescriptor {
        id: opt_rc_node,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 3,
                local_hash: 16,
            },
            args: vec![rc_node],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Enum {
                variants: IndexVec::from(vec![
                    VariantDescriptor {
                        name: s_none,
                        logical_discr: 0,
                        fields: IndexVec::new(),
                    },
                    VariantDescriptor {
                        name: s_some,
                        logical_discr: 1,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Name(s_f0),
                            ty: rc_node,
                            offset: 0,
                        }]),
                    },
                ]),
                tag_layout: EnumTagLayout::None,
                result_ok_variant: None,
                tag_key: None,
                meta: EnumMeta {
                    boundary_kind: EnumBoundaryKind::Option,
                    ..EnumMeta::default()
                },
            },
        },
        layout: LayoutFacts::sized(4, nz4).with_drop(DropKind::Structural),
        js: opt_js,
    });
    interns.types.set_specialized_enum_repr(
        opt_rc_node,
        SpecializedEnumRepr::NullNiche {
            none_variant: VariantIdx(0),
            some_variant: VariantIdx(1),
        },
    );

    for (id, hash, elem_ty) in [(vec_rc, 17, rc_node), (vec_opt_rc, 18, opt_rc_node)] {
        let mut js = JsFacts::plain(id);
        js.is_indirect = true;
        interns.intern_type(TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: hash,
                },
                args: vec![elem_ty],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_buf,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(s_buf),
                            ty: raw_rc,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_len),
                            ty: usize_ty,
                            offset: 4,
                        },
                    ]),
                    meta: StructMeta {
                        candidate: StructCandidate::Vec(HeapAllocator::Global),
                        ..StructMeta::default()
                    },
                },
            },
            layout: LayoutFacts::sized(12, nz4).with_drop(DropKind::Own),
            js,
        });
    }

    interns.intern_type(TypeDescriptor {
        id: slice_rc,
        name: None,
        kind: TypeKind::Slice(rc_node),
        layout: LayoutFacts::unsized_layout(0, nz4),
        js: JsFacts::plain(slice_rc),
    });
    for (id, mutable) in [(raw_slice_rc_const, false), (raw_slice_rc_mut, true)] {
        let mut js = JsFacts::plain(id);
        js.shape = JsShape::Pointer(PointerForm::FatSlice);
        interns.intern_type(TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::RawPointer {
                pointee: slice_rc,
                mutable,
            },
            layout: LayoutFacts::sized(8, nz4),
            js,
        });
    }
    for (id, hash) in [(other_ty, 33), (fake_vec_ty, 35)] {
        let mut js = JsFacts::plain(id);
        js.is_indirect = true;
        interns.intern_type(TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: hash,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_buf,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(s_buf),
                            ty: usize_ty,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_len),
                            ty: usize_ty,
                            offset: 4,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(12, nz4),
            js,
        });
    }

    #[derive(Clone, Copy, Debug)]
    enum Case {
        Clean,
        EnumDropVariantMismatch,
        DirectVecPtrToPtr,
        BytePtrDeref,
        ZstPtrRoundTrip,
        CrossTypePtrCast,
        ByValueTransmuteVec,
    }

    let item_id = |h: u64| ItemId {
        definition: DefinitionId {
            crate_id: 9,
            local_hash: h,
        },
        instantiation: 0,
    };

    let run = |case: Case| {
        let o = OriginId(0);
        let mut b = FuncBuilder::new(
            item_id(1),
            Signature {
                arguments: vec![raw_node_mut, nonnull_rc_inner, raw_slice_rc_const, usize_ty],
                result: unit_ty,
                abi: AbiSignature::default(),
            },
        );
        let e = FuncBuilder::ENTRY;
        let p_node = b.param(raw_node_mut, o);
        let p_nn_inner = b.param(nonnull_rc_inner, o);
        let p_slice = b.param(raw_slice_rc_const, o);
        let p_layout = b.param(usize_ty, o);

        // Candidate admission for both `Vec<Rc<Node>>` and `Vec<Option<Rc<Node>>>`.
        let v_rc = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item_id(10),
                    link_name: s_hook,
                },
                args: Vec::new(),
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(SO::NativeVecNew),
            },
            vec_rc,
            o,
        );
        let c_rc = b.cell(vec_rc, false, o);
        b.effect(
            e,
            OpKind::CellStore {
                cell: c_rc,
                v: v_rc,
            },
            o,
        );
        let v_rc_ref = b.op(
            e,
            OpKind::BorrowView {
                root: Root::Cell(c_rc),
                path: Vec::new(),
                mutable: false,
            },
            ref_vec_rc,
            o,
        );
        let _ = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item_id(11),
                    link_name: s_hook,
                },
                args: vec![v_rc_ref],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(SO::VecLen),
            },
            usize_ty,
            o,
        );
        let v_opt = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item_id(12),
                    link_name: s_hook,
                },
                args: Vec::new(),
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(SO::NativeVecNew),
            },
            vec_opt_rc,
            o,
        );
        let c_opt = b.cell(vec_opt_rc, false, o);
        b.effect(
            e,
            OpKind::CellStore {
                cell: c_opt,
                v: v_opt,
            },
            o,
        );
        let v_opt_mut = b.op(
            e,
            OpKind::BorrowView {
                root: Root::Cell(c_opt),
                path: Vec::new(),
                mutable: true,
            },
            mut_vec_opt,
            o,
        );
        b.effect(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item_id(13),
                    link_name: s_hook,
                },
                args: vec![v_opt_mut],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(SO::VecClear),
            },
            o,
        );

        // 1. Inlined `Vec::drop` inside `Node::Branch { tag, nodes: Vec<Rc<Node>> }`.
        let vec_ref = b.op(
            e,
            OpKind::BorrowView {
                root: Root::Value(p_node),
                path: vec![
                    Proj::Deref,
                    Proj::Downcast { variant: 1 },
                    Proj::Field {
                        field: 1,
                        ty: vec_rc,
                    },
                ],
                mutable: true,
            },
            mut_vec_rc,
            o,
        );
        let drop_ptr = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item_id(14),
                    link_name: s_hook,
                },
                args: vec![vec_ref],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(SO::NativeVecAsMutPtr),
            },
            raw_mut_rc,
            o,
        );
        let deref_node = b.op(e, OpKind::Deref(p_node), node_ty, o);
        let len_var = if matches!(case, Case::EnumDropVariantMismatch) {
            0
        } else {
            1
        };
        let branch_nodes = b.op(
            e,
            OpKind::Field {
                base: deref_node,
                variant: Some(len_var),
                field: 1,
            },
            vec_rc,
            o,
        );
        let branch_len = b.op(
            e,
            OpKind::Field {
                base: branch_nodes,
                variant: None,
                field: 1,
            },
            usize_ty,
            o,
        );
        let drop_sl = b.op(
            e,
            OpKind::SliceView {
                ptr: drop_ptr,
                len: branch_len,
            },
            raw_slice_rc_mut,
            o,
        );
        let idx0 = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            usize_ty,
            o,
        );
        b.effect(
            e,
            OpKind::Drop {
                root: Root::Value(drop_sl),
                path: vec![Proj::Deref, Proj::Index(idx0)],
                glue: DropGlue::Direct(DirectItemRef {
                    item: item_id(15),
                    link_name: s_rc_drop,
                }),
            },
            o,
        );

        // 2. `slice::iter()` pointer idiom: `*const [Rc<Node>] -> *const Rc<Node> -> NonNull<Rc<Node>>`.
        let elem_ptr = b.op(
            e,
            OpKind::Cast {
                kind: CastKind::PtrToPtr,
                v: p_slice,
                from: raw_slice_rc_const,
                to: raw_rc,
            },
            raw_rc,
            o,
        );
        let _nn_elem = b.op(
            e,
            OpKind::Cast {
                kind: CastKind::Transmute,
                v: elem_ptr,
                from: raw_rc,
                to: nonnull_rc,
            },
            nonnull_rc,
            o,
        );

        // 3. `Rc::drop_slow` idioms:
        //    - `NonNull<RcInner<Node>> -> *mut RcInner<Node>` (via both Cast and intrinsic)
        //    - `*const RcInner<Node> -> *const () -> usize` (addr/null check)
        //    - `*mut RcInner<Node> -> *mut u8 -> NonNull<u8> -> *mut u8 -> TypedDeallocRaw`
        let inner_mut = b.op(
            e,
            OpKind::Cast {
                kind: CastKind::Transmute,
                v: p_nn_inner,
                from: nonnull_rc_inner,
                to: raw_rc_inner_mut,
            },
            raw_rc_inner_mut,
            o,
        );
        let _inner_mut_intr = b.op(
            e,
            OpKind::Intrinsic {
                name: s_transmute,
                types: vec![nonnull_rc_inner, raw_rc_inner_mut],
                fallback: None,
                args: vec![p_nn_inner],
                track_caller: CallerLocation::None,
            },
            raw_rc_inner_mut,
            o,
        );
        let inner_const = b.op(
            e,
            OpKind::Cast {
                kind: CastKind::Transmute,
                v: p_nn_inner,
                from: nonnull_rc_inner,
                to: raw_rc_inner_const,
            },
            raw_rc_inner_const,
            o,
        );
        let unit_ptr = b.op(
            e,
            OpKind::Cast {
                kind: CastKind::PtrToPtr,
                v: inner_const,
                from: raw_rc_inner_const,
                to: raw_unit_const,
            },
            raw_unit_const,
            o,
        );
        let addr = b.op(
            e,
            OpKind::Cast {
                kind: CastKind::Transmute,
                v: unit_ptr,
                from: raw_unit_const,
                to: usize_ty,
            },
            usize_ty,
            o,
        );
        let _is_zero = b.op(
            e,
            OpKind::Binary {
                op: BinaryOp::Eq,
                l: addr,
                r: idx0,
                ty: usize_ty,
            },
            bool_ty,
            o,
        );
        let raw_bytes = b.op(
            e,
            OpKind::Cast {
                kind: CastKind::PtrToPtr,
                v: inner_mut,
                from: raw_rc_inner_mut,
                to: raw_u8_mut,
            },
            raw_u8_mut,
            o,
        );
        let nn_bytes = b.op(
            e,
            OpKind::Cast {
                kind: CastKind::Transmute,
                v: raw_bytes,
                from: raw_u8_mut,
                to: nonnull_u8,
            },
            nonnull_u8,
            o,
        );
        let raw_bytes2 = b.op(
            e,
            OpKind::Cast {
                kind: CastKind::Transmute,
                v: nn_bytes,
                from: nonnull_u8,
                to: raw_u8_mut,
            },
            raw_u8_mut,
            o,
        );
        b.effect(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item_id(16),
                    link_name: s_dealloc,
                },
                args: vec![raw_bytes2, p_layout],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(SO::TypedDeallocRaw),
            },
            o,
        );

        // Case-specific fail-closed hazards.
        match case {
            Case::Clean | Case::EnumDropVariantMismatch => {}
            Case::DirectVecPtrToPtr => {
                let p_v = b.op(
                    e,
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: v_rc_ref,
                        from: raw_vec_rc_const,
                        to: raw_vec_rc_mut,
                    },
                    raw_vec_rc_mut,
                    o,
                );
                let _ = p_v;
            }
            Case::BytePtrDeref => {
                let _byte = b.op(e, OpKind::Deref(raw_bytes), u8_ty, o);
            }
            Case::ZstPtrRoundTrip => {
                let node_c = b.op(
                    e,
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: p_node,
                        from: raw_node_mut,
                        to: raw_node_const,
                    },
                    raw_node_const,
                    o,
                );
                let z = b.op(
                    e,
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: node_c,
                        from: raw_node_const,
                        to: raw_unit_const,
                    },
                    raw_unit_const,
                    o,
                );
                let _other = b.op(
                    e,
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: z,
                        from: raw_unit_const,
                        to: raw_other_const,
                    },
                    raw_other_const,
                    o,
                );
            }
            Case::CrossTypePtrCast => {
                let _other = b.op(
                    e,
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: p_node,
                        from: raw_node_mut,
                        to: raw_other_const,
                    },
                    raw_other_const,
                    o,
                );
            }
            Case::ByValueTransmuteVec => {
                let loaded = b.op(e, OpKind::CellLoad(c_rc), vec_rc, o);
                let _fake = b.op(
                    e,
                    OpKind::Cast {
                        kind: CastKind::Transmute,
                        v: loaded,
                        from: vec_rc,
                        to: fake_vec_ty,
                    },
                    fake_vec_ty,
                    o,
                );
            }
        }
        b.terminate(e, RTerm::Return(None));

        let mut table = BTreeMap::new();
        let mut funcs = BTreeMap::new();
        table.insert(
            JsName::from("entry"),
            make_item(
                "entry",
                "entry",
                ItemKind::Fn,
                true,
                AllocatorProvider::Default,
                Some(interns.clone()),
                BodySemantic::Ordinary,
            ),
        );
        funcs.insert(JsName::from("entry"), Ok(b.finish()));

        let opts = crate::opts::Opts::default()
            .with_optimized()
            .with_profile(Some(Profile::ReleaseSpeed));
        let whole = analyze_reachable(
            &table,
            &funcs,
            &BTreeMap::new(),
            &opts,
            ByteViewPlan::proxy_free_elide_scalar(),
        );
        let all_names: Vec<JsName> = table.keys().cloned().collect();
        let pf = partition_facts::scan_partition_heap_facts(
            &table,
            &funcs,
            &all_names,
            &BTreeSet::new(),
            None,
        );
        let wire = pf.to_wire_bytes();
        let decoded = partition_facts::PartitionHeapFacts::from_wire_bytes(&wire)
            .expect("wire round-trip must succeed");
        assert_eq!(decoded, pf);
        let solved = partition_facts::solve_heap_and_byte_views_from_partition_facts(
            &[&decoded],
            &opts,
            false,
            false,
            &BTreeMap::new(),
            None,
        );
        assert_eq!(
            solved.analysis.plan.packed_arr_vec_types(),
            whole.packed_arr_vec_types(),
            "partition_facts packed_arr_vec_types mismatch for {case:?}"
        );
        assert_eq!(
            solved.analysis.plan.bare_arr_vec_types(),
            whole.bare_arr_vec_types(),
            "partition_facts bare_arr_vec_types mismatch for {case:?}"
        );
        whole
    };

    let clean = run(Case::Clean);
    assert!(
        clean.is_packed_arr_vec(&interns.types, vec_rc)
            && clean.is_bare_arr_vec(&interns.types, vec_rc),
        "Vec<Rc<Node>> inside enum with inlined drop + slice::iter + Rc::drop_slow must be packed AND bare"
    );
    assert!(
        clean.is_packed_arr_vec(&interns.types, vec_opt_rc)
            && clean.is_bare_arr_vec(&interns.types, vec_opt_rc),
        "Vec<Option<Rc<Node>>> must be packed AND bare"
    );

    let bad_drop = run(Case::EnumDropVariantMismatch);
    assert!(
        !bad_drop.is_packed_arr_vec(&interns.types, vec_rc)
            && !bad_drop.is_bare_arr_vec(&interns.types, vec_rc),
        "mismatched enum variant drop MUST disqualify Vec<Rc<Node>> from packed AND bare"
    );
    assert!(bad_drop.is_bare_arr_vec(&interns.types, vec_opt_rc));

    for case in [
        Case::DirectVecPtrToPtr,
        Case::BytePtrDeref,
        Case::ZstPtrRoundTrip,
        Case::CrossTypePtrCast,
        Case::ByValueTransmuteVec,
    ] {
        let plan = run(case);
        assert!(
            !plan.is_bare_arr_vec(&interns.types, vec_rc),
            "Vec<Rc<Node>> MUST fail closed from bare_arr_vec_types for {case:?}"
        );
        assert!(
            plan.is_bare_arr_vec(&interns.types, vec_opt_rc),
            "unrelated Vec<Option<Rc<Node>>> must stay bare for {case:?}"
        );
    }
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies BoundaryKind::Vec admission for smi_arr_vec_types, Goto-propagated NativeVecCapacity into IntoIter/dealloc, and read-only IntoIter<Vec<i32>> pointer casts with fail-closed guards and partition_facts parity"
)]
fn smi_arr_vec_boundary_kind_goto_cap_and_into_iter_elem_ptr_parity() {
    use crate::analysis::heap::partition_facts;
    use mires_jir_ssa::repr::{BlockTarget, FuncBuilder};
    use mires_object::index_vec::IndexVec;
    use mires_object::jir::origin::CallerLocation;
    use mires_object::jir::semantic::{
        AbiSignature, CallSemantic, Signature, StandardOperation as SO,
    };
    use mires_object::jir::types::{
        AdtKind, DropKind, FieldDescriptor, FieldIdx, FieldKey, HeapAllocator, IntFacts, IntWidth,
        JsFacts, JsShape, LayoutFacts, NominalAbi, PinnedBoundary, PointerForm, StructBoundaryKind,
        StructCandidate, StructMeta, TransparentField, TypeDescriptor, TypeKind,
    };

    let nz4 = std::num::NonZeroU64::new(4).unwrap();
    let mut interns = Interns::new();
    let s_buf = interns.intern_str("buf");
    let s_cap = interns.intern_str("cap");
    let s_pos = interns.intern_str("pos");
    let s_end = interns.intern_str("end");
    let s_len = interns.intern_str("len");
    let s_ptr = interns.intern_str("ptr");
    let s_vals = interns.intern_str("vals");
    let s_into_iter = interns.intern_str("IntoIter");
    let s_hook = interns.intern_str("mires_vec_hook");
    let s_dealloc = interns.intern_str("__rust_dealloc");

    let unit_ty = TypeId(1);
    let usize_ty = TypeId(2);
    let i32_ty = TypeId(3);
    let vec_i32 = TypeId(10);
    let ref_vec_i32 = TypeId(11);
    let raw_vec_i32_mut = TypeId(12);
    let nonnull_vec_i32 = TypeId(13);
    let raw_vec_i32_const = TypeId(14);
    let raw_i32_mut = TypeId(15);
    let nonnull_i32 = TypeId(16);
    let into_iter_i32 = TypeId(17);
    let into_iter_vec_i32 = TypeId(18);
    let rc_leaf = TypeId(19);
    let leaf_ty = TypeId(20);
    let raw_leaf = TypeId(21);

    interns.intern_type(TypeDescriptor {
        id: unit_ty,
        name: None,
        kind: TypeKind::Tuple(Vec::new()),
        layout: LayoutFacts::zst(),
        js: JsFacts::plain(unit_ty),
    });
    for (id, signed) in [(usize_ty, false), (i32_ty, true)] {
        interns.intern_type(TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Integer {
                signed,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, nz4),
            js: JsFacts {
                shape: JsShape::Int(IntFacts {
                    signed,
                    width: IntWidth::W32,
                }),
                ..JsFacts::plain(id)
            },
        });
    }

    // Real `alloc::vec::Vec<i32, Global>` carries `StructBoundaryKind::Vec(Global)`
    // (`BoundaryKind::Vec`), NOT `BoundaryKind::None`.
    let mut vec_js = JsFacts::plain(vec_i32);
    vec_js.is_indirect = true;
    interns.intern_type(TypeDescriptor {
        id: vec_i32,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 10,
            },
            args: vec![i32_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_buf,
                fields: IndexVec::from(vec![
                    FieldDescriptor {
                        key: FieldKey::Name(s_buf),
                        ty: raw_i32_mut,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: FieldKey::Name(s_len),
                        ty: usize_ty,
                        offset: 4,
                    },
                ]),
                meta: StructMeta {
                    candidate: StructCandidate::Vec(HeapAllocator::Global),
                    boundary_kind: StructBoundaryKind::Vec(HeapAllocator::Global),
                    ..StructMeta::default()
                },
            },
        },
        layout: LayoutFacts::sized(12, nz4).with_drop(DropKind::Own),
        js: vec_js,
    });

    let mut leaf_js = JsFacts::plain(leaf_ty);
    leaf_js.is_indirect = true;
    interns.intern_type(TypeDescriptor {
        id: leaf_ty,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 20,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_vals,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Name(s_vals),
                    ty: vec_i32,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(12, nz4).with_drop(DropKind::Structural),
        js: leaf_js,
    });

    let add_ptr = |interns: &mut Interns,
                   id: TypeId,
                   pointee: TypeId,
                   mutable: bool,
                   is_ref: bool,
                   form: PointerForm| {
        let mut js = JsFacts::plain(id);
        js.shape = JsShape::Pointer(form);
        interns.intern_type(TypeDescriptor {
            id,
            name: None,
            kind: if is_ref {
                TypeKind::Reference { pointee, mutable }
            } else {
                TypeKind::RawPointer { pointee, mutable }
            },
            layout: LayoutFacts::sized(4, nz4),
            js,
        });
    };
    add_ptr(
        &mut interns,
        ref_vec_i32,
        vec_i32,
        false,
        true,
        PointerForm::Thin,
    );
    add_ptr(
        &mut interns,
        raw_vec_i32_mut,
        vec_i32,
        true,
        false,
        PointerForm::Slot,
    );
    add_ptr(
        &mut interns,
        raw_vec_i32_const,
        vec_i32,
        false,
        false,
        PointerForm::Slot,
    );
    add_ptr(
        &mut interns,
        raw_i32_mut,
        i32_ty,
        true,
        false,
        PointerForm::Slot,
    );
    add_ptr(
        &mut interns,
        raw_leaf,
        leaf_ty,
        false,
        false,
        PointerForm::Slot,
    );

    for (id, hash, raw_ty) in [
        (nonnull_vec_i32, 13, raw_vec_i32_const),
        (nonnull_i32, 16, raw_i32_mut),
    ] {
        let mut js = JsFacts::plain(id);
        js.peeled = raw_ty;
        js.transparent = Some(TransparentField {
            field: FieldIdx(0),
            ty: raw_ty,
        });
        js.shape = JsShape::Pointer(PointerForm::Slot);
        interns.intern_type(TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 3,
                    local_hash: hash,
                },
                args: Vec::new(),
                abi: NominalAbi::Transparent,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_ptr,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_ptr),
                        ty: raw_ty,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(4, nz4),
            js,
        });
    }

    // `Rc<Leaf>` makes `Vec<i32>` ADT-contained for `smi_arr_vec_types`.
    let mut rc_js = JsFacts::plain(rc_leaf);
    rc_js.peeled = raw_leaf;
    rc_js.transparent = Some(TransparentField {
        field: FieldIdx(0),
        ty: raw_leaf,
    });
    rc_js.shape = JsShape::Pointer(PointerForm::Slot);
    interns.intern_type(TypeDescriptor {
        id: rc_leaf,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 19,
            },
            args: vec![leaf_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_ptr,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Name(s_ptr),
                    ty: raw_leaf,
                    offset: 0,
                }]),
                meta: StructMeta {
                    candidate: StructCandidate::Rc(HeapAllocator::Global),
                    ..StructMeta::default()
                },
            },
        },
        layout: LayoutFacts::sized(4, nz4).with_drop(DropKind::Own),
        js: rc_js,
    });

    for (id, hash, elem_ty, buf_ty) in [
        (into_iter_i32, 17, i32_ty, nonnull_i32),
        (into_iter_vec_i32, 18, vec_i32, nonnull_vec_i32),
    ] {
        let mut js = JsFacts::plain(id);
        js.is_indirect = true;
        interns.intern_type(TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: hash,
                },
                args: vec![elem_ty],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_into_iter,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(s_buf),
                            ty: buf_ty,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_cap),
                            ty: usize_ty,
                            offset: 4,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_pos),
                            ty: usize_ty,
                            offset: 8,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_end),
                            ty: usize_ty,
                            offset: 12,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(16, nz4),
            js,
        });
    }

    #[derive(Clone, Copy, Debug)]
    enum Case {
        Clean,
        DeadGotoCapFailsClosed,
        ReturnedCapFailsClosed,
        EscapingVecElemPtrFailsClosed,
    }

    let item_id = |h: u64| ItemId {
        definition: DefinitionId {
            crate_id: 8,
            local_hash: h,
        },
        instantiation: 0,
    };

    let run = |case: Case| {
        let o = OriginId(0);
        let ret_ty = if matches!(case, Case::ReturnedCapFailsClosed) {
            usize_ty
        } else {
            unit_ty
        };
        let mut b = FuncBuilder::new(
            item_id(1),
            Signature {
                arguments: vec![raw_vec_i32_mut, nonnull_i32, usize_ty],
                result: ret_ty,
                abi: AbiSignature::default(),
            },
        );
        let e = FuncBuilder::ENTRY;
        let p_vec_ptr = b.param(raw_vec_i32_mut, o);
        let p_nn_i32 = b.param(nonnull_i32, o);
        let p_cap = b.param(usize_ty, o);

        let v0 = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item_id(10),
                    link_name: s_hook,
                },
                args: Vec::new(),
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(SO::NativeVecNew),
            },
            vec_i32,
            o,
        );
        let c_v = b.cell(vec_i32, false, o);
        b.effect(e, OpKind::CellStore { cell: c_v, v: v0 }, o);
        let v_ref = b.op(
            e,
            OpKind::BorrowView {
                root: Root::Cell(c_v),
                path: Vec::new(),
                mutable: false,
            },
            ref_vec_i32,
            o,
        );
        let _cloned = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item_id(11),
                    link_name: s_hook,
                },
                args: vec![v_ref],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(SO::VecClone),
            },
            vec_i32,
            o,
        );

        // `Transmute(*mut Vec<i32> -> NonNull<Vec<i32>>)` stored into `IntoIter<Vec<i32>>.buf`.
        let nn_vec = b.op(
            e,
            OpKind::Cast {
                kind: CastKind::Transmute,
                v: p_vec_ptr,
                from: raw_vec_i32_mut,
                to: nonnull_vec_i32,
            },
            nonnull_vec_i32,
            o,
        );
        if !matches!(case, Case::EscapingVecElemPtrFailsClosed) {
            let _iter_outer = b.op(
                e,
                OpKind::Aggregate {
                    ty: into_iter_vec_i32,
                    variant: 0,
                    active_field: None,
                    fields: vec![nn_vec, p_cap, p_cap, p_cap],
                },
                into_iter_vec_i32,
                o,
            );
        }

        // `NativeVecCapacity` flowing across a `Goto` block argument into `IntoIter<i32>.cap`
        // (and `TypedDeallocRaw`).
        let cap_v = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: item_id(12),
                    link_name: s_hook,
                },
                args: vec![v_ref],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(SO::NativeVecCapacity),
            },
            usize_ty,
            o,
        );
        let join_bb = b.block();
        let cap_param = b.block_param(join_bb, usize_ty, o);
        b.terminate(
            e,
            RTerm::Goto(BlockTarget {
                block: join_bb,
                args: vec![cap_v],
            }),
        );
        match case {
            Case::Clean | Case::EscapingVecElemPtrFailsClosed => {
                let _iter_inner = b.op(
                    join_bb,
                    OpKind::Aggregate {
                        ty: into_iter_i32,
                        variant: 0,
                        active_field: None,
                        fields: vec![p_nn_i32, cap_param, p_cap, p_cap],
                    },
                    into_iter_i32,
                    o,
                );
                b.effect(
                    join_bb,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: item_id(13),
                            link_name: s_dealloc,
                        },
                        args: vec![p_nn_i32, cap_param],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Standard(SO::TypedDeallocRaw),
                    },
                    o,
                );
                b.terminate(join_bb, RTerm::Return(None));
            }
            Case::DeadGotoCapFailsClosed => {
                // Unused `cap_param` has no safe terminal -> must fail closed.
                b.terminate(join_bb, RTerm::Return(None));
            }
            Case::ReturnedCapFailsClosed => {
                b.terminate(join_bb, RTerm::Return(Some(cap_param)));
            }
        }

        let mut table = BTreeMap::new();
        let mut funcs = BTreeMap::new();
        table.insert(
            JsName::from("entry"),
            make_item(
                "entry",
                "entry",
                ItemKind::Fn,
                true,
                AllocatorProvider::Default,
                Some(interns.clone()),
                BodySemantic::Ordinary,
            ),
        );
        funcs.insert(JsName::from("entry"), Ok(b.finish()));

        let opts = crate::opts::Opts::default()
            .with_optimized()
            .with_profile(Some(Profile::ReleaseSpeed));
        let whole = analyze_reachable(
            &table,
            &funcs,
            &BTreeMap::new(),
            &opts,
            ByteViewPlan::proxy_free_elide_scalar(),
        );
        let all_names: Vec<JsName> = table.keys().cloned().collect();
        let pf = partition_facts::scan_partition_heap_facts(
            &table,
            &funcs,
            &all_names,
            &BTreeSet::new(),
            None,
        );
        let wire = pf.to_wire_bytes();
        let decoded = partition_facts::PartitionHeapFacts::from_wire_bytes(&wire)
            .expect("wire round-trip must succeed");
        assert_eq!(decoded, pf);
        let solved = partition_facts::solve_heap_and_byte_views_from_partition_facts(
            &[&decoded],
            &opts,
            false,
            false,
            &BTreeMap::new(),
            None,
        );
        assert_eq!(
            solved.analysis.plan.smi_arr_vec_types(),
            whole.smi_arr_vec_types(),
            "partition_facts smi_arr_vec_types mismatch for {case:?}"
        );
        assert_eq!(
            solved.analysis.plan.bare_arr_vec_types(),
            whole.bare_arr_vec_types(),
            "partition_facts bare_arr_vec_types mismatch for {case:?}"
        );
        whole
    };

    let clean = run(Case::Clean);
    assert!(
        clean.is_smi_arr_vec(&interns.types, vec_i32)
            && clean.is_bare_arr_vec(&interns.types, vec_i32),
        "Vec<i32> with BoundaryKind::Vec, Goto-propagated IntoIter/dealloc cap, and IntoIter<Vec<i32>>.buf cast must be admitted to BOTH smi_arr_vec_types and bare_arr_vec_types"
    );

    for case in [
        Case::DeadGotoCapFailsClosed,
        Case::ReturnedCapFailsClosed,
        Case::EscapingVecElemPtrFailsClosed,
    ] {
        let plan = run(case);
        assert!(
            !plan.is_smi_arr_vec(&interns.types, vec_i32)
                && !plan.is_bare_arr_vec(&interns.types, vec_i32),
            "Vec<i32> MUST fail closed from smi_arr_vec_types AND bare_arr_vec_types for {case:?}"
        );
    }
}

struct NativeRcFixture {
    interns: Interns,
    u32_ty: TypeId,
    slice_u32: TypeId,
    #[expect(dead_code, reason = "fixture TypeId kept for symmetric slice coverage")]
    slice_u16: TypeId,
    str_ty: TypeId,
    dyn_ty: TypeId,
    rc_u32: TypeId,
    arc_u32: TypeId,
    rc_slice_u32: TypeId,
    rc_slice_u16: TypeId,
    rc_str: TypeId,
    rc_dyn: TypeId,
    rc_custom_alloc: TypeId,
    rc_custom_dst: TypeId,
    weak_u32: TypeId,
    arc_weak_u32: TypeId,
    weak_slice_u32: TypeId,
    weak_dyn: TypeId,
    weak_custom_alloc: TypeId,
    weak_custom_dst: TypeId,
    rc_i32: TypeId,
    weak_i32: TypeId,
    rc_inner_i32: TypeId,
    ref_rc_u32: TypeId,
    ref_mut_rc_u32: TypeId,
    ref_mut_rc_i32: TypeId,
    ref_rc_inner_i32: TypeId,
    ptr_mut_u32: TypeId,
    unit_ty: TypeId,
}

fn build_native_rc_fixture() -> NativeRcFixture {
    let mut interns = Interns::new();
    let alloc_crate = 2u64;
    let user_crate = 99u64;
    let s_global = interns.intern_str("Global");
    let s_my_alloc = interns.intern_str("MyAlloc");
    let s_cell = interns.intern_str("Cell");
    let s_align4 = interns.intern_str("Align4");
    let s_atomic = interns.intern_str("Atomic");
    let s_rc_inner = interns.intern_str("RcInner");
    let s_arc_inner = interns.intern_str("ArcInner");
    let s_rc = interns.intern_str("Rc");
    let s_arc = interns.intern_str("Arc");
    let s_weak = interns.intern_str("Weak");
    let s_my_dst = interns.intern_str("MyDst");
    let s_ptr = interns.intern_str("ptr");
    let s_alloc = interns.intern_str("alloc");
    let s_strong = interns.intern_str("strong");
    let s_weak_f = interns.intern_str("weak");
    let s_value = interns.intern_str("value");
    let s_hdr = interns.intern_str("hdr");
    let s_tail = interns.intern_str("tail");

    let unit_ty = TypeId(1);
    let u8_ty = TypeId(2);
    let u16_ty = TypeId(3);
    let u32_ty = TypeId(4);
    let i32_ty = TypeId(5);
    let slice_u8 = TypeId(6);
    let slice_u16 = TypeId(7);
    let slice_u32 = TypeId(8);
    let str_ty = TypeId(9);
    let dyn_ty = TypeId(10);
    let global_ty = TypeId(11);
    let my_alloc_ty = TypeId(12);
    let cell_usize_ty = TypeId(13);
    let align4_usize_ty = TypeId(14);
    let atomic_usize_ty = TypeId(15);
    let custom_dst_ty = TypeId(16);

    interns
        .types
        .insert(make_desc(unit_ty.0, TypeKind::Tuple(Vec::new()), 0, false));
    interns.types.insert(make_desc(
        u8_ty.0,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W8,
        },
        1,
        false,
    ));
    interns.types.insert(make_desc(
        u16_ty.0,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W16,
        },
        2,
        false,
    ));
    interns.types.insert(make_desc(
        u32_ty.0,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        4,
        false,
    ));
    interns.types.insert(make_desc(
        i32_ty.0,
        TypeKind::Integer {
            signed: true,
            width: IntWidth::W32,
        },
        4,
        false,
    ));

    let mk_unsized = |id: TypeId, kind: TypeKind, align: u64| {
        let mut d = TypeDescriptor {
            id,
            name: None,
            kind,
            layout: LayoutFacts::unsized_layout(0, std::num::NonZeroU64::new(align).unwrap()),
            js: JsFacts::plain(id),
        };
        d.js.is_indirect = true;
        d
    };
    interns
        .types
        .insert(mk_unsized(slice_u8, TypeKind::Slice(u8_ty), 1));
    interns
        .types
        .insert(mk_unsized(slice_u16, TypeKind::Slice(u16_ty), 2));
    interns
        .types
        .insert(mk_unsized(slice_u32, TypeKind::Slice(u32_ty), 4));
    interns.types.insert(mk_unsized(str_ty, TypeKind::Str, 1));
    interns.types.insert(mk_unsized(
        dyn_ty,
        TypeKind::Dynamic {
            principal: Some(mires_object::jir::semantic::TraitRefKey::non_generic(
                DefinitionId {
                    crate_id: user_crate,
                    local_hash: 500,
                },
            )),
            auto: Vec::new(),
        },
        1,
    ));

    let mk_zst_alloc = |id: TypeId, crate_id: u64, local_hash: u64, name| TypeDescriptor {
        id,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id,
                local_hash,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name,
                fields: IndexVec::new(),
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(0, std::num::NonZeroU64::new(1).unwrap()),
        js: JsFacts::plain(id),
    };
    interns
        .types
        .insert(mk_zst_alloc(global_ty, alloc_crate, 100, s_global));
    interns
        .types
        .insert(mk_zst_alloc(my_alloc_ty, user_crate, 101, s_my_alloc));

    // 1-layer `Cell<usize>` and 2-layer `#[repr(C)]` `Atomic<usize>` (`Align4<usize>` -> `usize`).
    let mk_wrap = |id: TypeId, abi: NominalAbi, local_hash: u64, name, inner: TypeId| {
        make_desc(
            id.0,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash,
                },
                args: vec![inner],
                abi,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Index(0),
                        ty: inner,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            4,
            false,
        )
    };
    interns.types.insert(mk_wrap(
        cell_usize_ty,
        NominalAbi::Transparent,
        110,
        s_cell,
        u32_ty,
    ));
    interns.types.insert(mk_wrap(
        align4_usize_ty,
        NominalAbi::C,
        111,
        s_align4,
        u32_ty,
    ));
    interns.types.insert(mk_wrap(
        atomic_usize_ty,
        NominalAbi::C,
        112,
        s_atomic,
        align4_usize_ty,
    ));

    // Custom DST tail struct `struct MyDst { hdr: u32, tail: [u8] }`.
    let mut dst_desc = TypeDescriptor {
        id: custom_dst_ty,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: user_crate,
                local_hash: 120,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_my_dst,
                fields: IndexVec::from(vec![
                    FieldDescriptor {
                        key: FieldKey::Name(s_hdr),
                        ty: u32_ty,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: FieldKey::Name(s_tail),
                        ty: slice_u8,
                        offset: 4,
                    },
                ]),
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::unsized_layout(4, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts::plain(custom_dst_ty),
    };
    dst_desc.js.is_indirect = true;
    interns.types.insert(dst_desc);

    let mut next_id = 100u128;
    let mut alloc_family = |interns: &mut Interns,
                            pointee: TypeId,
                            is_arc: bool,
                            alloc: TypeId,
                            heap_alloc: HeapAllocator|
     -> (TypeId, TypeId, TypeId) {
        let inner_id = TypeId(next_id);
        let ptr_inner_id = TypeId(next_id + 1);
        let rc_id = TypeId(next_id + 2);
        let weak_id = TypeId(next_id + 3);
        next_id += 4;

        let word_ty = if is_arc {
            atomic_usize_ty
        } else {
            cell_usize_ty
        };
        let inner_name = if is_arc { s_arc_inner } else { s_rc_inner };
        let inner_hash = if is_arc { 201 } else { 200 };
        let pointee_sized = interns
            .types
            .get(pointee)
            .is_some_and(|d| d.layout.is_sized());
        let inner_layout = if pointee_sized {
            LayoutFacts::sized(12, std::num::NonZeroU64::new(4).unwrap())
        } else {
            LayoutFacts::unsized_layout(8, std::num::NonZeroU64::new(4).unwrap())
        };
        let mut inner_desc = TypeDescriptor {
            id: inner_id,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: alloc_crate,
                    local_hash: inner_hash,
                },
                args: vec![pointee],
                abi: NominalAbi::C,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: inner_name,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(s_strong),
                            ty: word_ty,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_weak_f),
                            ty: word_ty,
                            offset: 4,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_value),
                            ty: pointee,
                            offset: 8,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            layout: inner_layout,
            js: JsFacts::plain(inner_id),
        };
        inner_desc.js.is_indirect = true;
        interns.types.insert(inner_desc);

        let mut ptr_desc = make_ptr_desc(ptr_inner_id.0, inner_id, true, false);
        if !pointee_sized {
            ptr_desc.layout = LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap());
        }
        interns.types.insert(ptr_desc);

        let rc_size = if pointee_sized { 4 } else { 8 };
        let mut rc_desc = make_desc(
            rc_id.0,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: alloc_crate,
                    local_hash: if is_arc { 211 } else { 210 },
                },
                args: vec![pointee, alloc],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: if is_arc { s_arc } else { s_rc },
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(s_ptr),
                            ty: ptr_inner_id,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_alloc),
                            ty: alloc,
                            offset: rc_size,
                        },
                    ]),
                    meta: StructMeta {
                        candidate: if is_arc {
                            StructCandidate::Arc(heap_alloc)
                        } else {
                            StructCandidate::Rc(heap_alloc)
                        },
                        ..StructMeta::default()
                    },
                },
            },
            rc_size,
            true,
        );
        rc_desc.layout.drop = DropKind::Own;
        interns.types.insert(rc_desc);

        let mut weak_desc = make_desc(
            weak_id.0,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: alloc_crate,
                    local_hash: if is_arc { 221 } else { 220 },
                },
                args: vec![pointee, alloc],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_weak,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(s_ptr),
                            ty: ptr_inner_id,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_alloc),
                            ty: alloc,
                            offset: rc_size,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            rc_size,
            true,
        );
        weak_desc.layout.drop = DropKind::Own;
        interns.types.insert(weak_desc);

        (rc_id, weak_id, inner_id)
    };

    let (rc_u32, weak_u32, _) = alloc_family(
        &mut interns,
        u32_ty,
        false,
        global_ty,
        HeapAllocator::Global,
    );
    let (arc_u32, arc_weak_u32, _) =
        alloc_family(&mut interns, u32_ty, true, global_ty, HeapAllocator::Global);
    let (rc_slice_u32, weak_slice_u32, _) = alloc_family(
        &mut interns,
        slice_u32,
        false,
        global_ty,
        HeapAllocator::Global,
    );
    let (rc_slice_u16, _, _) = alloc_family(
        &mut interns,
        slice_u16,
        false,
        global_ty,
        HeapAllocator::Global,
    );
    let (rc_str, _, _) = alloc_family(
        &mut interns,
        str_ty,
        false,
        global_ty,
        HeapAllocator::Global,
    );
    let (rc_dyn, weak_dyn, _) = alloc_family(
        &mut interns,
        dyn_ty,
        false,
        global_ty,
        HeapAllocator::Global,
    );
    let (rc_custom_alloc, weak_custom_alloc, _) = alloc_family(
        &mut interns,
        u32_ty,
        false,
        my_alloc_ty,
        HeapAllocator::Custom,
    );
    let (rc_custom_dst, weak_custom_dst, _) = alloc_family(
        &mut interns,
        custom_dst_ty,
        false,
        global_ty,
        HeapAllocator::Global,
    );
    let (rc_i32, weak_i32, rc_inner_i32) = alloc_family(
        &mut interns,
        i32_ty,
        false,
        global_ty,
        HeapAllocator::Global,
    );

    let ref_rc_u32 = TypeId(400);
    let ref_mut_rc_u32 = TypeId(401);
    let ref_mut_rc_i32 = TypeId(402);
    let ref_rc_inner_i32 = TypeId(403);
    let ptr_mut_u32 = TypeId(404);
    interns
        .types
        .insert(make_ptr_desc(ref_rc_u32.0, rc_u32, false, false));
    interns
        .types
        .insert(make_ptr_desc(ref_mut_rc_u32.0, rc_u32, false, true));
    interns
        .types
        .insert(make_ptr_desc(ref_mut_rc_i32.0, rc_i32, false, true));
    interns.types.insert(make_ptr_desc(
        ref_rc_inner_i32.0,
        rc_inner_i32,
        false,
        false,
    ));
    interns
        .types
        .insert(make_ptr_desc(ptr_mut_u32.0, u32_ty, true, true));

    NativeRcFixture {
        interns,
        u32_ty,
        slice_u32,
        slice_u16,
        str_ty,
        dyn_ty,
        rc_u32,
        arc_u32,
        rc_slice_u32,
        rc_slice_u16,
        rc_str,
        rc_dyn,
        rc_custom_alloc,
        rc_custom_dst,
        weak_u32,
        arc_weak_u32,
        weak_slice_u32,
        weak_dyn,
        weak_custom_alloc,
        weak_custom_dst,
        rc_i32,
        weak_i32,
        rc_inner_i32,
        ref_rc_u32,
        ref_mut_rc_u32,
        ref_mut_rc_i32,
        ref_rc_inner_i32,
        ptr_mut_u32,
        unit_ty,
    }
}

#[test]
fn native_rc_and_weak_type_classification_positive_and_negative() {
    let fx = build_native_rc_fixture();
    let table = &fx.interns.types;

    // Raw structural classification (`is_global_rc_or_arc_ty` / `is_global_weak_ty`).
    for ty in [
        fx.rc_u32,
        fx.arc_u32,
        fx.rc_slice_u32,
        fx.rc_slice_u16,
        fx.rc_str,
        fx.rc_dyn,
        fx.rc_custom_dst,
    ] {
        assert!(is_global_rc_or_arc_ty(table, ty), "expected global Rc/Arc");
        assert!(!is_global_weak_ty(table, ty), "Rc/Arc must not match Weak");
    }
    for ty in [
        fx.weak_u32,
        fx.arc_weak_u32,
        fx.weak_slice_u32,
        fx.weak_dyn,
        fx.weak_custom_dst,
    ] {
        assert!(is_global_weak_ty(table, ty), "expected global Weak");
        assert!(!is_global_rc_or_arc_ty(table, ty), "Weak must not match Rc");
    }
    assert!(
        !is_global_rc_or_arc_ty(table, fx.rc_custom_alloc),
        "custom-allocator Rc must be rejected"
    );
    assert!(
        !is_global_weak_ty(table, fx.weak_custom_alloc),
        "custom-allocator Weak must be rejected"
    );

    // Enabled `HeapPlan` queries: positive sized/slice/str/dyn, negative custom alloc & custom DST.
    let plan = HeapPlan::test_unregistered();
    assert!(plan.native_rc_enabled());
    for (ty, expected_pt) in [
        (fx.rc_u32, fx.u32_ty),
        (fx.arc_u32, fx.u32_ty),
        (fx.rc_slice_u32, fx.slice_u32),
        (fx.rc_str, fx.str_ty),
        (fx.rc_dyn, fx.dyn_ty),
    ] {
        assert!(plan.is_native_rc_ty(table, ty), "Rc/Arc should be NativeRc");
        assert_eq!(plan.native_rc_or_weak_pointee(table, ty), Some(expected_pt));
    }
    for (ty, expected_pt) in [
        (fx.weak_u32, fx.u32_ty),
        (fx.arc_weak_u32, fx.u32_ty),
        (fx.weak_slice_u32, fx.slice_u32),
        (fx.weak_dyn, fx.dyn_ty),
    ] {
        assert!(
            plan.is_native_weak_ty(table, ty),
            "Weak (Cell & 2-layer Atomic) should be NativeWeak"
        );
        assert_eq!(plan.native_rc_or_weak_pointee(table, ty), Some(expected_pt));
    }
    for rejected in [
        fx.rc_custom_alloc,
        fx.weak_custom_alloc,
        fx.rc_custom_dst,
        fx.weak_custom_dst,
    ] {
        assert!(!plan.is_native_rc_ty(table, rejected));
        assert!(!plan.is_native_weak_ty(table, rejected));
        assert_eq!(plan.native_rc_or_weak_pointee(table, rejected), None);
    }

    // `Utf16StrPlan` claims `Rc<[u16]>`; `fat_str` declines `Rc<str>` while keeping other types.
    let mut utf16_plan = plan.clone();
    utf16_plan.set_utf16_str_enabled(true);
    assert!(plan.is_native_rc_ty(table, fx.rc_slice_u16));
    assert!(!utf16_plan.is_native_rc_ty(table, fx.rc_slice_u16));
    assert!(utf16_plan.is_native_rc_ty(table, fx.rc_slice_u32));

    let fat_plan = plan.clone().with_fat_str(true);
    assert!(!fat_plan.is_native_rc_ty(table, fx.rc_str));
    assert!(fat_plan.is_native_rc_ty(table, fx.rc_u32));

    // Disabled / missing-ext fail closed.
    let disabled = plan.with_native_rc(false);
    assert!(!disabled.native_rc_enabled());
    assert!(!disabled.is_native_rc_ty(table, fx.rc_u32));
    assert!(!disabled.is_native_weak_ty(table, fx.weak_u32));
    assert_eq!(disabled.native_rc_or_weak_pointee(table, fx.rc_u32), None);

    let default_no_ext = HeapPlan::default();
    assert!(!default_no_ext.native_rc_enabled());
    assert!(!default_no_ext.is_native_rc_ty(table, fx.rc_u32));
    assert!(!default_no_ext.is_native_weak_ty(table, fx.weak_u32));

    // `MIRES_NATIVE_RC=0` env kill-switch parser.
    assert!(native_rc::parse_native_rc_env(None));
    assert!(native_rc::parse_native_rc_env(Some("1")));
    assert!(native_rc::parse_native_rc_env(Some("true")));
    assert!(!native_rc::parse_native_rc_env(Some("0")));
    assert!(!native_rc::parse_native_rc_env(Some("false")));
    assert!(!native_rc::parse_native_rc_env(Some(" off ")));
}

#[test]
fn native_rc_layout_escape_disqualifies_family_and_prunes_active_hooks_while_keeping_drop_glue() {
    use mires_object::jir::semantic::DropGlueLoop;

    let mut fx = build_native_rc_fixture();
    let s_drop_u32_hook = fx.interns.intern_str("mires_rc_drop_u32");
    let s_drop_i32_hook = fx.interns.intern_str("mires_rc_drop_i32");
    let s_ptr_eq_u32 = fx.interns.intern_str("mires_rc_ptr_eq_u32");
    let s_escape_i32 = fx.interns.intern_str("escape_i32");
    let s_raw_alloc = fx.interns.intern_str("__rust_alloc");
    let o = OriginId(0);
    let iid = |h: u64| ItemId {
        definition: DefinitionId {
            crate_id: 99,
            local_hash: h,
        },
        instantiation: 1,
    };

    let make_sig_item = |name: &str,
                         root: bool,
                         sig: Signature,
                         semantic: BodySemantic,
                         refs: &[&str],
                         interns: &Interns| {
        let mut item = make_item(
            name,
            name,
            ItemKind::Fn,
            root,
            AllocatorProvider::Default,
            Some(interns.clone()),
            semantic,
        );
        let body = Body::Function(FnBody {
            item: iid(1),
            locals: IndexVec::new(),
            blocks: IndexVec::new(),
            semantic,
            signature: sig,
        });
        let summary = crate::jir::summary::ItemSummary::synthetic_available(
            JsName::from(name),
            Some(body.item()),
        )
        .with_kind(ItemKind::Fn)
        .with_linkage(item.linkage.clone());
        item.jir = LinkJir::from_decoded(
            summary,
            body,
            crate::jir::origin::OriginTable::empty(crate::jir::interns::StrId(0)),
            std::sync::Arc::new(interns.clone()),
        );
        item.refs = refs.iter().map(|r| JsName::from(*r)).collect();
        item
    };

    // Root `entry` calls `mires_rc_drop_u32`, `mires_rc_ptr_eq_u32`, `mires_rc_drop_i32`, and
    // `escape_i32` (which reads `RcInner<i32>.strong` and coerces `Rc<i32> -> Rc<dyn Trait>`).
    let entry_sig = Signature {
        arguments: vec![
            fx.ref_mut_rc_u32,
            fx.ref_rc_u32,
            fx.ref_mut_rc_i32,
            fx.ref_rc_inner_i32,
            fx.rc_i32,
        ],
        result: fx.unit_ty,
        abi: AbiSignature::default(),
    };
    use crate::jir::repr::FuncBuilder;
    let mut b_entry = FuncBuilder::new(iid(1), entry_sig.clone());
    let e = FuncBuilder::ENTRY;
    let p_rc_u32_mut = b_entry.param(fx.ref_mut_rc_u32, o);
    let p_rc_u32 = b_entry.param(fx.ref_rc_u32, o);
    let p_rc_i32_mut = b_entry.param(fx.ref_mut_rc_i32, o);
    let p_inner_i32 = b_entry.param(fx.ref_rc_inner_i32, o);
    let p_rc_i32 = b_entry.param(fx.rc_i32, o);
    b_entry.effect(
        e,
        OpKind::Call {
            callee: RCallee::Direct {
                item: iid(2),
                link_name: s_drop_u32_hook,
            },
            args: vec![p_rc_u32_mut],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Standard(StandardOperation::NativeRcDrop),
        },
        o,
    );
    b_entry.effect(
        e,
        OpKind::Call {
            callee: RCallee::Direct {
                item: iid(3),
                link_name: s_ptr_eq_u32,
            },
            args: vec![p_rc_u32, p_rc_u32],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Standard(StandardOperation::RcPtrEq),
        },
        o,
    );
    b_entry.effect(
        e,
        OpKind::Call {
            callee: RCallee::Direct {
                item: iid(4),
                link_name: s_drop_i32_hook,
            },
            args: vec![p_rc_i32_mut],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Standard(StandardOperation::NativeRcDrop),
        },
        o,
    );
    b_entry.effect(
        e,
        OpKind::Call {
            callee: RCallee::Direct {
                item: iid(5),
                link_name: s_escape_i32,
            },
            args: vec![p_inner_i32, p_rc_i32],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        },
        o,
    );
    b_entry.terminate(e, RTerm::Return(None));

    // `mires_rc_ptr_eq_u32` reads `this.ptr` on `&Rc<u32>` — must NOT disqualify `Rc<u32>`.
    let ptr_eq_sig = Signature {
        arguments: vec![fx.ref_rc_u32, fx.ref_rc_u32],
        result: fx.unit_ty,
        abi: AbiSignature::default(),
    };
    let mut b_ptr_eq = FuncBuilder::new(iid(3), ptr_eq_sig.clone());
    let pe_a = b_ptr_eq.param(fx.ref_rc_u32, o);
    let _pe_b = b_ptr_eq.param(fx.ref_rc_u32, o);
    let pe_rc = b_ptr_eq.op(FuncBuilder::ENTRY, OpKind::Deref(pe_a), fx.rc_u32, o);
    let _pe_field = b_ptr_eq.op(
        FuncBuilder::ENTRY,
        OpKind::Field {
            base: pe_rc,
            variant: None,
            field: 0,
        },
        fx.u32_ty,
        o,
    );
    b_ptr_eq.terminate(FuncBuilder::ENTRY, RTerm::Return(None));

    // `escape_i32` directly observes `RcInner<i32>` field 0 AND coerces `Rc<i32> -> Rc<dyn Trait>`.
    let escape_sig = Signature {
        arguments: vec![fx.ref_rc_inner_i32, fx.rc_i32],
        result: fx.rc_dyn,
        abi: AbiSignature::default(),
    };
    let mut b_escape = FuncBuilder::new(iid(5), escape_sig.clone());
    let esc_inner_ref = b_escape.param(fx.ref_rc_inner_i32, o);
    let esc_rc = b_escape.param(fx.rc_i32, o);
    let esc_inner = b_escape.op(
        FuncBuilder::ENTRY,
        OpKind::Deref(esc_inner_ref),
        fx.rc_inner_i32,
        o,
    );
    let _obs = b_escape.op(
        FuncBuilder::ENTRY,
        OpKind::Field {
            base: esc_inner,
            variant: None,
            field: 0,
        },
        fx.u32_ty,
        o,
    );
    let coerced = b_escape.op(
        FuncBuilder::ENTRY,
        OpKind::Cast {
            kind: CastKind::PointerCoercion,
            v: esc_rc,
            from: fx.rc_i32,
            to: fx.rc_dyn,
        },
        fx.rc_dyn,
        o,
    );
    b_escape.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(coerced)));

    // Fallback bodies for `mires_rc_drop_u32` (calls `__rust_alloc` if NOT skipped!) and
    // `mires_rc_drop_i32`.
    let drop_u32_sig = Signature {
        arguments: vec![fx.ref_mut_rc_u32],
        result: fx.unit_ty,
        abi: AbiSignature::default(),
    };
    let mut b_drop_u32 = FuncBuilder::new(iid(2), drop_u32_sig.clone());
    let _p = b_drop_u32.param(fx.ref_mut_rc_u32, o);
    b_drop_u32.effect(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Foreign {
                definition: DefinitionId {
                    crate_id: 3,
                    local_hash: 1,
                },
                symbol: s_raw_alloc,
            },
            args: Vec::new(),
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        },
        o,
    );
    b_drop_u32.terminate(FuncBuilder::ENTRY, RTerm::Return(None));

    let drop_i32_sig = Signature {
        arguments: vec![fx.ref_mut_rc_i32],
        result: fx.unit_ty,
        abi: AbiSignature::default(),
    };
    let mut b_drop_i32 = FuncBuilder::new(iid(4), drop_i32_sig.clone());
    let _p = b_drop_i32.param(fx.ref_mut_rc_i32, o);
    b_drop_i32.terminate(FuncBuilder::ENTRY, RTerm::Return(None));

    let glue_u32_sig = Signature {
        arguments: vec![fx.ptr_mut_u32],
        result: fx.unit_ty,
        abi: AbiSignature::default(),
    };
    let mut b_glue_u32 = FuncBuilder::new(iid(6), glue_u32_sig.clone());
    let _p = b_glue_u32.param(fx.ptr_mut_u32, o);
    b_glue_u32.terminate(FuncBuilder::ENTRY, RTerm::Return(None));

    let mut table = BTreeMap::new();
    let mut funcs = BTreeMap::new();
    table.insert(
        JsName::from("entry"),
        make_sig_item(
            "entry",
            true,
            entry_sig,
            BodySemantic::Ordinary,
            &[
                "mires_rc_drop_u32",
                "mires_rc_ptr_eq_u32",
                "mires_rc_drop_i32",
                "escape_i32",
            ],
            &fx.interns,
        ),
    );
    table.insert(
        JsName::from("mires_rc_drop_u32"),
        make_sig_item(
            "mires_rc_drop_u32",
            false,
            drop_u32_sig,
            BodySemantic::Standard(StandardOperation::NativeRcDrop),
            &["__rust_alloc"],
            &fx.interns,
        ),
    );
    table.insert(
        JsName::from("mires_rc_ptr_eq_u32"),
        make_sig_item(
            "mires_rc_ptr_eq_u32",
            false,
            ptr_eq_sig,
            BodySemantic::Standard(StandardOperation::RcPtrEq),
            &[],
            &fx.interns,
        ),
    );
    table.insert(
        JsName::from("mires_rc_drop_i32"),
        make_sig_item(
            "mires_rc_drop_i32",
            false,
            drop_i32_sig,
            BodySemantic::Standard(StandardOperation::NativeRcDrop),
            &[],
            &fx.interns,
        ),
    );
    table.insert(
        JsName::from("escape_i32"),
        make_sig_item(
            "escape_i32",
            false,
            escape_sig,
            BodySemantic::Ordinary,
            &[],
            &fx.interns,
        ),
    );
    table.insert(
        JsName::from("drop_glue_u32"),
        make_sig_item(
            "drop_glue_u32",
            false,
            glue_u32_sig,
            BodySemantic::DropGlue {
                ty: fx.u32_ty,
                loop_bound: DropGlueLoop::General,
            },
            &[],
            &fx.interns,
        ),
    );
    table.insert(
        JsName::from("__rust_alloc"),
        make_item(
            "__rust_alloc",
            "__rust_alloc",
            ItemKind::Alloc,
            false,
            AllocatorProvider::Default,
            None,
            BodySemantic::Ordinary,
        ),
    );

    funcs.insert(JsName::from("entry"), Ok(b_entry.finish()));
    funcs.insert(JsName::from("mires_rc_drop_u32"), Ok(b_drop_u32.finish()));
    funcs.insert(JsName::from("mires_rc_ptr_eq_u32"), Ok(b_ptr_eq.finish()));
    funcs.insert(JsName::from("mires_rc_drop_i32"), Ok(b_drop_i32.finish()));
    funcs.insert(JsName::from("escape_i32"), Ok(b_escape.finish()));
    funcs.insert(JsName::from("drop_glue_u32"), Ok(b_glue_u32.finish()));

    let opts = crate::opts::Opts::default()
        .with_optimized()
        .with_profile(Some(Profile::ReleaseSpeed));
    let plan = analyze_reachable(
        &table,
        &funcs,
        &BTreeMap::new(),
        &opts,
        ByteViewPlan::proxy_free_elide_scalar(),
    );

    assert!(plan.native_rc_enabled(), "NativeRc must stay enabled");
    assert!(
        !plan.raw_alloc_reachable(),
        "skipped mires_rc_drop_u32 fallback body must NOT pull __rust_alloc into reachability"
    );
    assert!(
        !plan.rc_retype_reachable(),
        "per-type NativeRc disqualification must NOT flip rc_retype_reachable"
    );

    // Clean `(Rc<u32>, Weak<u32>)` stays active even with `RcPtrEq`.
    assert!(plan.is_native_rc_ty(&fx.interns.types, fx.rc_u32));
    assert!(plan.is_native_weak_ty(&fx.interns.types, fx.weak_u32));

    // Escaping `RcInner<i32>` disqualifies `Rc<i32>`, `Weak<i32>`, AND coerced `Rc<dyn Trait>`
    // + `Weak<dyn Trait>` in lockstep.
    assert!(!plan.is_native_rc_ty(&fx.interns.types, fx.rc_i32));
    assert!(!plan.is_native_weak_ty(&fx.interns.types, fx.weak_i32));
    assert!(!plan.is_native_rc_ty(&fx.interns.types, fx.rc_dyn));
    assert!(!plan.is_native_weak_ty(&fx.interns.types, fx.weak_dyn));

    // `is_dead_native_hook_item` prunes active `Rc<u32>` hook and retains disqualified `Rc<i32>` hook.
    assert!(is_dead_native_hook_item(
        &plan,
        table.get("mires_rc_drop_u32").unwrap()
    ));
    assert!(!is_dead_native_hook_item(
        &plan,
        table.get("mires_rc_drop_i32").unwrap()
    ));

    // `filter_live_for_repr` prunes `mires_rc_drop_u32` while keeping `mires_rc_drop_i32` AND
    // forwarding `drop_glue_u32` live.
    let all_live: BTreeSet<JsName> = table.keys().cloned().collect();
    let filtered = filter_live_for_repr(&table, &funcs, &all_live, &opts, &plan);
    assert!(!filtered.contains("mires_rc_drop_u32"));
    assert!(filtered.contains("mires_rc_drop_i32"));
    assert!(
        filtered.contains("drop_glue_u32"),
        "skipping NativeRcDrop must keep DropGlue(T) alive in filter_live_for_repr"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "comprehensive positive and fail-closed NativeRc disqualifier JIR fixture"
)]
fn native_rc_false_positive_fixes_and_fail_closed_checks() {
    use crate::jir::repr::FuncBuilder;
    use mires_object::jir::types::{EnumBoundaryKind, Niche, TransparentField};

    let mut fx = build_native_rc_fixture();
    let user_crate = 99u64;
    let alloc_crate = 2u64;
    let o = OriginId(0);
    let iid = |h: u64| ItemId {
        definition: DefinitionId {
            crate_id: user_crate,
            local_hash: h,
        },
        instantiation: 1,
    };

    let s_wrap = fx.interns.intern_str("Wrap");
    let s_nonnull = fx.interns.intern_str("NonNull");
    let s_md = fx.interns.intern_str("ManuallyDrop");
    let s_mu = fx.interns.intern_str("MaybeUninit");
    let s_hostbox = fx.interns.intern_str("HostBox");
    let s_phantom = fx.interns.intern_str("PhantomData");
    let s_none = fx.interns.intern_str("None");
    let s_some = fx.interns.intern_str("Some");
    let s_f0 = fx.interns.intern_str("f0");
    let s_ptr_eq_fn = fx.interns.intern_str("mires_rc_ptr_eq_u32");
    let s_export_hostbox = fx.interns.intern_str("export_hostbox");
    let s_export_direct = fx.interns.intern_str("export_direct_rc");
    let s_ptr_inner_u32 = TypeId(101); // `alloc_family` layout: 100=inner, 101=ptr_inner, 102=rc, 103=weak

    let u8_ty = TypeId(500);
    let arr_u8_4 = TypeId(501);
    let ptr_unit = TypeId(502);
    let wrap_u32 = TypeId(503);
    let ptr_mut_wrap_u32 = TypeId(504);
    let nonnull_wrap_u32 = TypeId(505);
    let opt_nonnull_wrap_u32 = TypeId(506);
    let md_wrap_u32 = TypeId(507);
    let mu_rc_u32 = TypeId(508);
    let arr_rc_u32_2 = TypeId(509);
    let arr_mu_rc_u32_2 = TypeId(510);
    let opt_weak_u32 = TypeId(511);
    let hostbox_rc_u32 = TypeId(512);
    let phantom_rc_u32 = TypeId(513);
    let wrap_phantom_u32 = TypeId(514);
    let nonnull_inner_i32 = TypeId(515);
    let opt_rc_i32 = TypeId(516);
    let ptr_mut_rc_i32 = TypeId(517);
    let ptr_mut_nonnull_inner_i32 = TypeId(518);
    let wrap_i32 = TypeId(519);
    let ptr_mut_inner_i32 = TypeId(520);
    let ptr_const_inner_i32 = TypeId(521);

    fx.interns.types.insert(make_desc(
        u8_ty.0,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W8,
        },
        1,
        false,
    ));
    fx.interns.types.insert(make_desc(
        arr_u8_4.0,
        TypeKind::Array {
            element: u8_ty,
            length: 4,
        },
        4,
        true,
    ));
    fx.interns
        .types
        .insert(make_ptr_desc(ptr_unit.0, fx.unit_ty, true, false));

    let mk_single_field = |id: TypeId,
                           crate_id: u64,
                           hash: u64,
                           name,
                           inner_ty: TypeId,
                           size: u64,
                           transparent: bool,
                           boundary_kind: StructBoundaryKind| {
        let mut d = make_desc(
            id.0,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id,
                    local_hash: hash,
                },
                args: vec![inner_ty],
                abi: if transparent {
                    NominalAbi::Transparent
                } else {
                    NominalAbi::Rust
                },
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_f0),
                        ty: inner_ty,
                        offset: 0,
                    }]),
                    meta: StructMeta {
                        boundary_kind,
                        ..StructMeta::default()
                    },
                },
            },
            size,
            size > 0 && !transparent,
        );
        if transparent {
            d.js.transparent = Some(TransparentField {
                field: FieldIdx(0),
                ty: inner_ty,
            });
        }
        d
    };

    let mk_option_niche = |id: TypeId, hash: u64, payload_ty: TypeId| {
        make_desc(
            id.0,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: hash,
                },
                args: vec![payload_ty],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Enum {
                    variants: IndexVec::from(vec![
                        VariantDescriptor {
                            name: s_none,
                            fields: IndexVec::new(),
                            logical_discr: 0,
                        },
                        VariantDescriptor {
                            name: s_some,
                            fields: IndexVec::from(vec![FieldDescriptor {
                                key: FieldKey::Index(0),
                                ty: payload_ty,
                                offset: 0,
                            }]),
                            logical_discr: 1,
                        },
                    ]),
                    tag_layout: EnumTagLayout::Niche(Niche {
                        untagged_variant: VariantIdx(1),
                        niche_field: vec![FieldIdx(0)],
                        niche_start: 0,
                        valid_range: (1, u128::from(u32::MAX)),
                    }),
                    result_ok_variant: None,
                    tag_key: None,
                    meta: EnumMeta {
                        structural_eq: false,
                        boundary_kind: EnumBoundaryKind::Option,
                    },
                },
            },
            4,
            false,
        )
    };

    fx.interns.types.insert(mk_single_field(
        wrap_u32,
        user_crate,
        503,
        s_wrap,
        fx.rc_u32,
        4,
        false,
        StructBoundaryKind::None,
    ));
    fx.interns
        .types
        .insert(make_ptr_desc(ptr_mut_wrap_u32.0, wrap_u32, true, true));
    fx.interns.types.insert(mk_single_field(
        nonnull_wrap_u32,
        1,
        505,
        s_nonnull,
        ptr_mut_wrap_u32,
        4,
        true,
        StructBoundaryKind::None,
    ));
    fx.interns
        .types
        .insert(mk_option_niche(opt_nonnull_wrap_u32, 506, nonnull_wrap_u32));
    fx.interns.types.insert(mk_single_field(
        md_wrap_u32,
        1,
        507,
        s_md,
        wrap_u32,
        4,
        true,
        StructBoundaryKind::None,
    ));
    fx.interns.types.insert(mk_single_field(
        mu_rc_u32,
        1,
        508,
        s_mu,
        fx.rc_u32,
        4,
        true,
        StructBoundaryKind::None,
    ));
    fx.interns.types.insert(make_desc(
        arr_rc_u32_2.0,
        TypeKind::Array {
            element: fx.rc_u32,
            length: 2,
        },
        8,
        true,
    ));
    fx.interns.types.insert(make_desc(
        arr_mu_rc_u32_2.0,
        TypeKind::Array {
            element: mu_rc_u32,
            length: 2,
        },
        8,
        true,
    ));
    fx.interns
        .types
        .insert(mk_option_niche(opt_weak_u32, 511, fx.weak_u32));
    fx.interns.types.insert(mk_single_field(
        hostbox_rc_u32,
        user_crate,
        512,
        s_hostbox,
        fx.rc_u32,
        4,
        false,
        StructBoundaryKind::HostBox,
    ));
    let phantom_desc = make_desc(
        phantom_rc_u32.0,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 513,
            },
            args: vec![fx.rc_u32],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_phantom,
                fields: IndexVec::new(),
                meta: StructMeta::default(),
            },
        },
        0,
        false,
    );
    fx.interns.types.insert(phantom_desc);
    fx.interns.types.insert(mk_single_field(
        wrap_phantom_u32,
        user_crate,
        514,
        s_wrap,
        phantom_rc_u32,
        0,
        false,
        StructBoundaryKind::None,
    ));

    fx.interns.types.insert(make_ptr_desc(
        ptr_const_inner_i32.0,
        fx.rc_inner_i32,
        true,
        false,
    ));
    fx.interns.types.insert(make_ptr_desc(
        ptr_mut_inner_i32.0,
        fx.rc_inner_i32,
        true,
        true,
    ));
    fx.interns.types.insert(mk_single_field(
        nonnull_inner_i32,
        1,
        515,
        s_nonnull,
        ptr_const_inner_i32,
        4,
        true,
        StructBoundaryKind::None,
    ));
    fx.interns
        .types
        .insert(mk_option_niche(opt_rc_i32, 516, fx.rc_i32));
    fx.interns
        .types
        .insert(make_ptr_desc(ptr_mut_rc_i32.0, fx.rc_i32, true, true));
    fx.interns.types.insert(make_ptr_desc(
        ptr_mut_nonnull_inner_i32.0,
        nonnull_inner_i32,
        true,
        true,
    ));
    fx.interns.types.insert(mk_single_field(
        wrap_i32,
        user_crate,
        519,
        s_wrap,
        fx.rc_i32,
        4,
        false,
        StructBoundaryKind::None,
    ));

    let make_sig_item = |name: &str,
                         linkage: Linkage,
                         sig: Signature,
                         semantic: BodySemantic,
                         refs: &[&str],
                         interns: &Interns| {
        let mut item = make_item(
            name,
            name,
            ItemKind::Fn,
            linkage.is_root(),
            AllocatorProvider::Default,
            Some(interns.clone()),
            semantic,
        );
        item.linkage = linkage.clone();
        let body = Body::Function(FnBody {
            item: iid(1),
            locals: IndexVec::new(),
            blocks: IndexVec::new(),
            semantic,
            signature: sig,
        });
        let summary = crate::jir::summary::ItemSummary::synthetic_available(
            JsName::from(name),
            Some(body.item()),
        )
        .with_kind(ItemKind::Fn)
        .with_linkage(linkage);
        item.jir = LinkJir::from_decoded(
            summary,
            body,
            crate::jir::origin::OriginTable::empty(crate::jir::interns::StrId(0)),
            std::sync::Arc::new(interns.clone()),
        );
        item.refs = refs.iter().map(|r| JsName::from(*r)).collect();
        item
    };

    // Part 1: Positive cases — ALL must keep `Rc<u32>` and `Weak<u32>` active!
    let pos_sig = Signature {
        arguments: vec![
            fx.ref_rc_u32,
            nonnull_wrap_u32,
            opt_nonnull_wrap_u32,
            arr_rc_u32_2,
            md_wrap_u32,
            hostbox_rc_u32,
            wrap_phantom_u32,
        ],
        result: fx.unit_ty,
        abi: AbiSignature::default(),
    };
    let mut b_pos = FuncBuilder::new(iid(1), pos_sig.clone());
    let e = FuncBuilder::ENTRY;
    let p_ref_rc = b_pos.param(fx.ref_rc_u32, o);
    let p_nn_wrap = b_pos.param(nonnull_wrap_u32, o);
    let p_opt_nn = b_pos.param(opt_nonnull_wrap_u32, o);
    let p_arr_rc = b_pos.param(arr_rc_u32_2, o);
    let p_md_wrap = b_pos.param(md_wrap_u32, o);
    let p_hostbox = b_pos.param(hostbox_rc_u32, o);
    let p_phantom = b_pos.param(wrap_phantom_u32, o);
    // Call `RcPtrEq` (which uses `PtrToPtr` on `*const RcInner<u32> -> *const ()`).
    b_pos.effect(
        e,
        OpKind::Call {
            callee: RCallee::Direct {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id: alloc_crate,
                        local_hash: 2,
                    },
                    instantiation: 1,
                },
                link_name: s_ptr_eq_fn,
            },
            args: vec![p_ref_rc, p_ref_rc],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Standard(StandardOperation::RcPtrEq),
        },
        o,
    );
    // Call exported function taking `HostBox<Rc<u32>>` + `PhantomData<Rc<u32>>`.
    b_pos.effect(
        e,
        OpKind::Call {
            callee: RCallee::Direct {
                item: iid(3),
                link_name: s_export_hostbox,
            },
            args: vec![p_hostbox, p_phantom],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        },
        o,
    );
    // Representation-preserving transmutes.
    let _t1 = b_pos.op(
        e,
        OpKind::Cast {
            kind: CastKind::Transmute,
            v: p_nn_wrap,
            from: nonnull_wrap_u32,
            to: ptr_mut_wrap_u32,
        },
        ptr_mut_wrap_u32,
        o,
    );
    let _t2 = b_pos.op(
        e,
        OpKind::Cast {
            kind: CastKind::Transmute,
            v: p_opt_nn,
            from: opt_nonnull_wrap_u32,
            to: ptr_mut_wrap_u32,
        },
        ptr_mut_wrap_u32,
        o,
    );
    let _t3 = b_pos.op(
        e,
        OpKind::Cast {
            kind: CastKind::Transmute,
            v: p_arr_rc,
            from: arr_rc_u32_2,
            to: arr_mu_rc_u32_2,
        },
        arr_mu_rc_u32_2,
        o,
    );
    let _t4 = b_pos.op(
        e,
        OpKind::Cast {
            kind: CastKind::Transmute,
            v: p_md_wrap,
            from: md_wrap_u32,
            to: wrap_u32,
        },
        wrap_u32,
        o,
    );
    // Dangling `Weak::<u32>::new()` constants (Address, Scalar, Aggregate, and Option niche).
    let _c1 = b_pos.op(
        e,
        OpKind::Const(ConstTree::Address(u64::from(u32::MAX))),
        fx.weak_u32,
        o,
    );
    let _c2 = b_pos.op(
        e,
        OpKind::Const(ConstTree::Scalar {
            bits: u128::from(u32::MAX),
            width: IntWidth::W32,
        }),
        fx.weak_u32,
        o,
    );
    let _c3 = b_pos.op(
        e,
        OpKind::Const(ConstTree::Aggregate(vec![
            ConstTree::Address(u64::from(u32::MAX)),
            ConstTree::Unit,
        ])),
        fx.weak_u32,
        o,
    );
    let _c4 = b_pos.op(
        e,
        OpKind::Const(ConstTree::Scalar {
            bits: 0,
            width: IntWidth::W32,
        }),
        opt_weak_u32,
        o,
    );
    let _c5 = b_pos.op(
        e,
        OpKind::Const(ConstTree::Scalar {
            bits: u128::from(u32::MAX),
            width: IntWidth::W32,
        }),
        opt_weak_u32,
        o,
    );
    b_pos.terminate(e, RTerm::Return(None));

    // `mires_rc_ptr_eq_u32` performs `Field` + `PtrToPtr(*const RcInner<u32> -> *const ())`.
    let ptr_eq_sig = Signature {
        arguments: vec![fx.ref_rc_u32, fx.ref_rc_u32],
        result: fx.unit_ty,
        abi: AbiSignature::default(),
    };
    let mut b_ptr_eq = FuncBuilder::new(iid(2), ptr_eq_sig.clone());
    let pe_a = b_ptr_eq.param(fx.ref_rc_u32, o);
    let _pe_b = b_ptr_eq.param(fx.ref_rc_u32, o);
    let pe_rc = b_ptr_eq.op(FuncBuilder::ENTRY, OpKind::Deref(pe_a), fx.rc_u32, o);
    let pe_ptr = b_ptr_eq.op(
        FuncBuilder::ENTRY,
        OpKind::Field {
            base: pe_rc,
            variant: None,
            field: 0,
        },
        s_ptr_inner_u32,
        o,
    );
    let _pe_cast = b_ptr_eq.op(
        FuncBuilder::ENTRY,
        OpKind::Cast {
            kind: CastKind::PtrToPtr,
            v: pe_ptr,
            from: s_ptr_inner_u32,
            to: ptr_unit,
        },
        ptr_unit,
        o,
    );
    b_ptr_eq.terminate(FuncBuilder::ENTRY, RTerm::Return(None));

    // Exported function with opaque `HostBox<Rc<u32>>` & ZST `PhantomData<Rc<u32>>`.
    let export_hb_sig = Signature {
        arguments: vec![hostbox_rc_u32, wrap_phantom_u32],
        result: fx.unit_ty,
        abi: AbiSignature::default(),
    };
    let mut b_hb = FuncBuilder::new(iid(3), export_hb_sig.clone());
    let _hb0 = b_hb.param(hostbox_rc_u32, o);
    let _hb1 = b_hb.param(wrap_phantom_u32, o);
    b_hb.terminate(FuncBuilder::ENTRY, RTerm::Return(None));

    let opts = crate::opts::Opts::default()
        .with_optimized()
        .with_profile(Some(Profile::ReleaseSpeed));

    let mut pos_table = BTreeMap::new();
    let mut pos_funcs = BTreeMap::new();
    pos_table.insert(
        JsName::from("entry"),
        make_sig_item(
            "entry",
            Linkage::rooted(JsName::from("entry")),
            pos_sig,
            BodySemantic::Ordinary,
            &["mires_rc_ptr_eq_u32", "export_hostbox"],
            &fx.interns,
        ),
    );
    pos_table.insert(
        JsName::from("mires_rc_ptr_eq_u32"),
        make_sig_item(
            "mires_rc_ptr_eq_u32",
            Linkage::internal(),
            ptr_eq_sig,
            BodySemantic::Standard(StandardOperation::RcPtrEq),
            &[],
            &fx.interns,
        ),
    );
    pos_table.insert(
        JsName::from("export_hostbox"),
        make_sig_item(
            "export_hostbox",
            Linkage::exported(JsName::from("export_hostbox")),
            export_hb_sig,
            BodySemantic::Ordinary,
            &[],
            &fx.interns,
        ),
    );
    pos_funcs.insert(JsName::from("entry"), Ok(b_pos.finish()));
    pos_funcs.insert(JsName::from("mires_rc_ptr_eq_u32"), Ok(b_ptr_eq.finish()));
    pos_funcs.insert(JsName::from("export_hostbox"), Ok(b_hb.finish()));

    let pos_plan = analyze_reachable(
        &pos_table,
        &pos_funcs,
        &BTreeMap::new(),
        &opts,
        ByteViewPlan::proxy_free_elide_scalar(),
    );
    assert!(pos_plan.native_rc_enabled());
    assert!(
        pos_plan.is_native_rc_ty(&fx.interns.types, fx.rc_u32),
        "safe transmutes, RcPtrEq PtrToPtr, dangling Weak::new(), and HostBox export must keep Rc<u32> active"
    );
    assert!(
        pos_plan.is_native_weak_ty(&fx.interns.types, fx.weak_u32),
        "dangling Weak::<u32>::new() constants and Option<Weak<u32>> niche must keep Weak<u32> active"
    );

    // Part 2: Fail-closed adversarial cases — EVERY one must disqualify `Rc<i32>` & `Weak<i32>`.
    #[derive(Clone, Copy, Debug)]
    enum NegCase {
        RcToNonNullInner,
        OptionRcToRc,
        PtrRcToPtrNonNullInner,
        WrapRcToBytes,
        NonHookPtrToPtrInner,
        NonDanglingWeakConst,
        DirectExportedRc,
    }
    for case in [
        NegCase::RcToNonNullInner,
        NegCase::OptionRcToRc,
        NegCase::PtrRcToPtrNonNullInner,
        NegCase::WrapRcToBytes,
        NegCase::NonHookPtrToPtrInner,
        NegCase::NonDanglingWeakConst,
        NegCase::DirectExportedRc,
    ] {
        let mut tbl = BTreeMap::new();
        let mut fns = BTreeMap::new();
        let neg_sig = Signature {
            arguments: vec![
                fx.rc_i32,
                opt_rc_i32,
                ptr_mut_rc_i32,
                wrap_i32,
                ptr_const_inner_i32,
            ],
            result: fx.unit_ty,
            abi: AbiSignature::default(),
        };
        let mut b = FuncBuilder::new(iid(50), neg_sig.clone());
        let en = FuncBuilder::ENTRY;
        let a_rc = b.param(fx.rc_i32, o);
        let a_opt = b.param(opt_rc_i32, o);
        let a_prc = b.param(ptr_mut_rc_i32, o);
        let a_wrap = b.param(wrap_i32, o);
        let a_pinner = b.param(ptr_const_inner_i32, o);
        let mut refs: Vec<&str> = Vec::new();
        match case {
            NegCase::RcToNonNullInner => {
                let _ = b.op(
                    en,
                    OpKind::Cast {
                        kind: CastKind::Transmute,
                        v: a_rc,
                        from: fx.rc_i32,
                        to: nonnull_inner_i32,
                    },
                    nonnull_inner_i32,
                    o,
                );
            }
            NegCase::OptionRcToRc => {
                let _ = b.op(
                    en,
                    OpKind::Cast {
                        kind: CastKind::Transmute,
                        v: a_opt,
                        from: opt_rc_i32,
                        to: fx.rc_i32,
                    },
                    fx.rc_i32,
                    o,
                );
            }
            NegCase::PtrRcToPtrNonNullInner => {
                let _ = b.op(
                    en,
                    OpKind::Cast {
                        kind: CastKind::Transmute,
                        v: a_prc,
                        from: ptr_mut_rc_i32,
                        to: ptr_mut_nonnull_inner_i32,
                    },
                    ptr_mut_nonnull_inner_i32,
                    o,
                );
            }
            NegCase::WrapRcToBytes => {
                let _ = b.op(
                    en,
                    OpKind::Cast {
                        kind: CastKind::Transmute,
                        v: a_wrap,
                        from: wrap_i32,
                        to: arr_u8_4,
                    },
                    arr_u8_4,
                    o,
                );
            }
            NegCase::NonHookPtrToPtrInner => {
                let _ = b.op(
                    en,
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: a_pinner,
                        from: ptr_const_inner_i32,
                        to: ptr_mut_inner_i32,
                    },
                    ptr_mut_inner_i32,
                    o,
                );
            }
            NegCase::NonDanglingWeakConst => {
                let _ = b.op(en, OpKind::Const(ConstTree::Address(16)), fx.weak_i32, o);
            }
            NegCase::DirectExportedRc => {
                refs.push("export_direct_rc");
                b.effect(
                    en,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: iid(51),
                            link_name: s_export_direct,
                        },
                        args: vec![a_rc],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                    o,
                );
                let exp_sig = Signature {
                    arguments: vec![fx.rc_i32],
                    result: fx.unit_ty,
                    abi: AbiSignature::default(),
                };
                let mut be = FuncBuilder::new(iid(51), exp_sig.clone());
                let _ = be.param(fx.rc_i32, o);
                be.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
                tbl.insert(
                    JsName::from("export_direct_rc"),
                    make_sig_item(
                        "export_direct_rc",
                        Linkage::exported(JsName::from("export_direct_rc")),
                        exp_sig,
                        BodySemantic::Ordinary,
                        &[],
                        &fx.interns,
                    ),
                );
                fns.insert(JsName::from("export_direct_rc"), Ok(be.finish()));
            }
        }
        b.terminate(en, RTerm::Return(None));
        tbl.insert(
            JsName::from("entry"),
            make_sig_item(
                "entry",
                Linkage::rooted(JsName::from("entry")),
                neg_sig,
                BodySemantic::Ordinary,
                &refs,
                &fx.interns,
            ),
        );
        fns.insert(JsName::from("entry"), Ok(b.finish()));
        let neg_plan = analyze_reachable(
            &tbl,
            &fns,
            &BTreeMap::new(),
            &opts,
            ByteViewPlan::proxy_free_elide_scalar(),
        );
        assert!(
            !neg_plan.is_native_rc_ty(&fx.interns.types, fx.rc_i32)
                && !neg_plan.is_native_weak_ty(&fx.interns.types, fx.weak_i32),
            "fail-closed negative case {case:?} MUST disqualify Rc<i32> and Weak<i32>"
        );
    }
}
