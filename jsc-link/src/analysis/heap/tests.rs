use super::boxes::{scan_func_for_boxes, BoxScanAcc};
use super::*;
use mires_jir_ssa::repr::{Carrier, Func, Op, RBlock, RBlockId, RTerm, Root, ValueDef, ValueId};
use rcgjs_object::index_vec::IndexVec;
use rcgjs_object::jir::origin::{CallerLocation, OriginId};
use rcgjs_object::jir::semantic::{
    AbiSignature, BinaryOp, Body, BodyKind, BodySemantic, ConstTree, DefinitionId, ItemId,
    Signature, StandardOperation,
};
use rcgjs_object::jir::types::{
    AllocatorIdentity, FieldDescriptor, FieldKey, IntFacts, IntRepr, JsFacts, LayoutFacts,
    NominalForm, PointerForm, RepresentationCandidate, TypeDescriptor, TypeMeta, VariantDescriptor,
};
use rcgjs_object::object::Linkage;

use crate::item::LinkJir;
use crate::opts::{OptimizerMode, Profile};

fn make_desc(id: u128, kind: TypeKind, size: u64, is_indirect: bool) -> TypeDescriptor {
    let id = TypeId(id);
    let int = match kind {
        TypeKind::Integer { signed, bits } => Some(IntFacts {
            signed,
            bits,
            repr: if bits > 32 {
                IntRepr::BigInt
            } else {
                IntRepr::Number
            },
        }),
        _ => None,
    };
    TypeDescriptor {
        id,
        name: None,
        kind,
        layout: LayoutFacts {
            size: Some(size),
            align: Some(size.max(1)),
            sized: true,
            zst: size == 0,
            ..LayoutFacts::default()
        },
        js: JsFacts {
            int,
            is_indirect,
            needs_clone: is_indirect,
            peeled: id,
            transparent: None,
            crosses_transparent_union: false,
            enum_repr: None,
            is_primitive_enum: false,
            unsized_tail: None,
            byte_element: false,
            pointer_form: None,
            fields: Vec::new(),
        },
        meta: TypeMeta::default(),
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
    let mut jir = LinkJir::default();
    if let Some(interns) = interns {
        jir.use_interns(interns);
        jir.body = Some(Body {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 1,
                },
                instantiation: 1,
            },
            kind: BodyKind::Function {
                locals: IndexVec::new(),
                blocks: IndexVec::new(),
            },
            semantic,
            signature: Signature {
                arguments: Vec::new(),
                result: TypeId(1),
                abi: AbiSignature::default(),
            },
        });
    }
    let mut linkage = Linkage::internal();
    linkage.root = root;
    LinkItem {
        name: JsName::new(name.to_owned()),
        kind,
        crate_name: "test".to_owned(),
        debug_path: debug_path.to_owned(),
        js: String::new(),
        refs: BTreeSet::new(),
        zombies: Vec::new(),
        linkage,
        order: None,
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
        params: Vec::new(),
        cells: IndexVec::new(),
        values: IndexVec::from(values),
        blocks: IndexVec::from(vec![RBlock {
            id: RBlockId(0),
            params: Vec::new(),
            plain_ops: ops,
            term: RTerm::Return(None),
        }]),
    }
}

#[test]
fn typed_heap_plan_gates_profile_allocator_and_two_colour_rc_reachability() {
    let mut interns = Interns::new();
    let hook_sym = interns.intern_str("alloc$alloc$rcgjs_typed_alloc$h1");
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
                    callee: Callee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 2,
                                local_hash: 10,
                            },
                            instantiation: 1,
                        },
                        link_name: hook_sym,
                    },
                    function: None,
                    args: Vec::new(),
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::TypedAlloc),
                    host: None,
                },
            },
            Op {
                result: None,
                origin: OriginId(0),
                kind: OpKind::Call {
                    callee: Callee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 2,
                                local_hash: 11,
                            },
                            instantiation: 1,
                        },
                        link_name: rc_sym,
                    },
                    function: None,
                    args: Vec::new(),
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                    host: None,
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
                callee: Callee::Foreign {
                    definition: DefinitionId {
                        crate_id: 3,
                        local_hash: 1,
                    },
                    symbol: raw_alloc_sym,
                },
                function: None,
                args: Vec::new(),
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
                host: None,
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
                callee: Callee::Foreign {
                    definition: DefinitionId {
                        crate_id: 3,
                        local_hash: 1,
                    },
                    symbol: raw_alloc_sym,
                },
                function: None,
                args: Vec::new(),
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
                host: None,
            },
        }],
        Vec::new(),
    );

    let mut table = BTreeMap::new();
    let root_name = JsName::new("entry".to_owned());
    let rc_name = JsName::new("alloc$rc$allocate_for_layout$h2".to_owned());
    let hook_name = JsName::new("alloc$alloc$rcgjs_typed_alloc$h1".to_owned());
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
            "alloc$alloc$rcgjs_typed_alloc$h1",
            "alloc::alloc::rcgjs_typed_alloc",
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
    let bv_clean = ByteViewPlan {
        raw_byte_derefs: false,
        elide_scale_scalar: true,
    };
    let speed_opts = Opts {
        optimizer: OptimizerMode::On,
        profile: Some(Profile::ReleaseSpeed),
        ..Opts::default()
    };
    let plan = analyze_reachable(&table, &funcs, &native, &speed_opts, bv_clean);
    assert!(plan.typed_heap_enabled);
    assert!(plan.raw_alloc_reachable);
    assert!(
        !plan.non_rc_raw_alloc_reachable,
        "RC-only raw alloc must leave non_rc_raw_alloc_reachable false"
    );
    assert!(!plan.any_boxed);

    // ReleaseSize also uses Gen-2 universal Tier A when optimized; OptimizerMode::Off disables
    // Tier A even if a release profile is set (`js-profile=release-speed js-opt=off`).
    let size_opts = Opts {
        optimizer: OptimizerMode::On,
        profile: Some(Profile::ReleaseSize),
        ..Opts::default()
    };
    let size_plan = analyze_reachable(&table, &funcs, &native, &size_opts, bv_clean);
    assert!(size_plan.typed_heap_enabled);
    assert!(!size_plan.non_rc_raw_alloc_reachable);

    let dev_opts = Opts {
        optimizer: OptimizerMode::Off,
        profile: Some(Profile::Dev),
        ..Opts::default()
    };
    let dev_plan = analyze_reachable(&table, &funcs, &native, &dev_opts, bv_clean);
    assert!(!dev_plan.typed_heap_enabled);
    assert!(dev_plan.non_rc_raw_alloc_reachable);

    let opt_off_speed_opts = Opts {
        optimizer: OptimizerMode::Off,
        profile: Some(Profile::ReleaseSpeed),
        ..Opts::default()
    };
    let opt_off_plan = analyze_reachable(&table, &funcs, &native, &opt_off_speed_opts, bv_clean);
    assert!(!opt_off_plan.typed_heap_enabled);
    assert!(opt_off_plan.non_rc_raw_alloc_reachable);

    // Scalar byte views / raw_byte_derefs WITHOUT Tier-A-incompatible byte-to-non-scalar
    // retypes keep Tier A enabled when optimized.
    let bv_dirty = ByteViewPlan {
        raw_byte_derefs: true,
        elide_scale_scalar: false,
    };
    let dirty_plan = analyze_reachable(&table, &funcs, &native, &speed_opts, bv_dirty);
    assert!(dirty_plan.typed_heap_enabled);
    assert!(dirty_plan.native_vec_enabled);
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
            bits: 32,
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
    let variant = VariantDescriptor {
        name: x_key,
        fields: vec![field],
        logical_discr: 0,
        physical_tag: None,
        result_ok: false,
        saved_local_keys: Vec::new(),
    };
    interns.types.insert(make_desc(
        20,
        TypeKind::Adt {
            def: def_boxed,
            form: NominalForm::Struct,
            args: Vec::new(),
            variants: vec![variant.clone()],
            niche: None,
        },
        4,
        true,
    ));
    interns.types.insert(make_desc(
        21,
        TypeKind::Adt {
            def: def_plain,
            form: NominalForm::Struct,
            args: Vec::new(),
            variants: vec![variant],
            niche: None,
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
    rp_boxed.js.pointer_form = Some(PointerForm::Slot);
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
    rp_arr.js.pointer_form = Some(PointerForm::Slot);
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
        typed_heap_enabled: true,
        native_string_enabled: false,
        native_vec_enabled: false,
        raw_alloc_reachable: false,
        non_rc_raw_alloc_reachable: false,
        any_boxed: acc.boxed.any_boxed(),
        boxed_defs: acc.boxed.boxed_defs,
        boxed_non_adt_keys: acc.boxed.boxed_non_adt_keys,
        all_non_adt_boxed: acc.boxed.all_non_adt_boxed,
        all_adts_boxed: acc.boxed.all_adts_boxed,
        raw_field_projected_defs: acc.raw_field_projected.boxed_defs,
        raw_field_projected_non_adt_keys: acc.raw_field_projected.boxed_non_adt_keys,
        smi_u32_fields: BTreeSet::new(),
        packed_arr_vec_types: BTreeSet::new(),
        fat_str: false,
        identity_free_array_params: BTreeMap::new(),
        observed_zst_fields: BTreeSet::new(),
        all_zst_fields_observed: false,
    };
    assert!(plan.needs_box_tracking(&interns.types, boxed_adt));
    assert!(!plan.needs_box_tracking(&interns.types, plain_adt));
    assert!(
        !plan.all_non_adt_boxed && plan.boxed_non_adt_keys.is_empty(),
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
            bits: 32,
        },
        4,
        false,
    ));
    interns.types.insert(make_desc(
        11,
        TypeKind::Integer {
            signed: false,
            bits: 64,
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
    let variant = VariantDescriptor {
        name: x_key,
        fields: vec![FieldDescriptor {
            key: FieldKey::Name(x_key),
            ty: u32_ty,
            offset: 0,
        }],
        logical_discr: 0,
        physical_tag: None,
        result_ok: false,
        saved_local_keys: Vec::new(),
    };
    interns.types.insert(make_desc(
        20,
        TypeKind::Adt {
            def: adt_def,
            form: NominalForm::Struct,
            args: Vec::new(),
            variants: vec![variant],
            niche: None,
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
    raw_adt.js.pointer_form = Some(PointerForm::Slot);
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
    raw_tup_a.js.pointer_form = Some(PointerForm::Slot);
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
        origin: OriginId(0),
    });

    let mut acc = BoxScanAcc::default();
    scan_func_for_boxes(&func, &interns.types, &interns, false, &mut acc);
    let plan = HeapPlan {
        typed_heap_enabled: true,
        native_string_enabled: false,
        native_vec_enabled: false,
        raw_alloc_reachable: false,
        non_rc_raw_alloc_reachable: false,
        any_boxed: true,
        boxed_defs: acc.boxed.boxed_defs,
        boxed_non_adt_keys: acc.boxed.boxed_non_adt_keys,
        all_non_adt_boxed: acc.boxed.all_non_adt_boxed,
        all_adts_boxed: acc.boxed.all_adts_boxed,
        raw_field_projected_defs: acc.raw_field_projected.boxed_defs,
        raw_field_projected_non_adt_keys: acc.raw_field_projected.boxed_non_adt_keys,
        smi_u32_fields: BTreeSet::new(),
        packed_arr_vec_types: BTreeSet::new(),
        fat_str: false,
        identity_free_array_params: BTreeMap::new(),
        observed_zst_fields: BTreeSet::new(),
        all_zst_fields_observed: false,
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
    let hook_sym = interns.intern_str("alloc$vec$rcgjs_vec_hook$h1");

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
            bits: 32,
        },
        4,
        false,
    ));
    interns.types.insert(make_desc(
        3,
        TypeKind::Integer {
            signed: false,
            bits: 32,
        },
        4,
        false,
    ));
    interns.types.insert(make_desc(4, TypeKind::Bool, 1, false));

    let mk_obj = |interns: &mut Interns, id: u128, hash: u64| {
        let v = VariantDescriptor {
            name: x_key,
            fields: vec![FieldDescriptor {
                key: FieldKey::Name(x_key),
                ty: u32_ty,
                offset: 0,
            }],
            logical_discr: 0,
            physical_tag: None,
            result_ok: false,
            saved_local_keys: Vec::new(),
        };
        interns.types.insert(make_desc(
            id,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 7,
                    local_hash: hash,
                },
                form: NominalForm::Struct,
                args: Vec::new(),
                variants: vec![v],
                niche: None,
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
                form: NominalForm::Struct,
                args: vec![elem],
                variants: vec![VariantDescriptor {
                    name: len_key,
                    fields: vec![FieldDescriptor {
                        key: FieldKey::Name(len_key),
                        ty: usize_ty,
                        offset: 0,
                    }],
                    logical_discr: 0,
                    physical_tag: None,
                    result_ok: false,
                    saved_local_keys: Vec::new(),
                }],
                niche: None,
            },
            12,
            true,
        );
        desc.meta.candidate = RepresentationCandidate::Vec;
        desc.meta.allocator = AllocatorIdentity::Global;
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
        rdesc.js.pointer_form = Some(PointerForm::Thin);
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
            callee: Callee::Direct {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id: 2,
                        local_hash: 50,
                    },
                    instantiation: 1,
                },
                link_name: hook_sym,
            },
            function: None,
            args,
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Standard(op),
            host: None,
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
        &Opts {
            optimizer: OptimizerMode::On,
            profile: Some(Profile::ReleaseSpeed),
            ..Opts::default()
        },
        ByteViewPlan {
            raw_byte_derefs: false,
            elide_scale_scalar: true,
        },
    );
    assert!(plan.native_vec_enabled);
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
    let hook_sym = interns.intern_str("alloc$alloc$rcgjs_typed_alloc$h1");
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
                    callee: Callee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 2,
                                local_hash: 10,
                            },
                            instantiation: 1,
                        },
                        link_name: hook_sym,
                    },
                    function: None,
                    args: Vec::new(),
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::TypedAlloc),
                    host: None,
                },
            },
            Op {
                result: None,
                origin: OriginId(0),
                kind: OpKind::Call {
                    callee: Callee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 1,
                                local_hash: 11,
                            },
                            instantiation: 1,
                        },
                        link_name: user_sym,
                    },
                    function: None,
                    args: Vec::new(),
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                    host: None,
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
                callee: Callee::Foreign {
                    definition: DefinitionId {
                        crate_id: 3,
                        local_hash: 2,
                    },
                    symbol: raw_dealloc_sym,
                },
                function: None,
                args: Vec::new(),
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
                host: None,
            },
        }],
        Vec::new(),
    );
    let hook_func = empty_func(3, Vec::new(), Vec::new());

    let mut table = BTreeMap::new();
    let root_name = JsName::new("entry".to_owned());
    let user_name = JsName::new("app$manual_dealloc$h2".to_owned());
    let hook_name = JsName::new("alloc$alloc$rcgjs_typed_alloc$h1".to_owned());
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
            "alloc$alloc$rcgjs_typed_alloc$h1",
            "alloc::alloc::rcgjs_typed_alloc",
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

    let bv_clean = ByteViewPlan {
        raw_byte_derefs: false,
        elide_scale_scalar: true,
    };
    let speed_opts = Opts {
        optimizer: OptimizerMode::On,
        profile: Some(Profile::ReleaseSpeed),
        ..Opts::default()
    };
    let plan = analyze_reachable(&table, &funcs, &BTreeMap::new(), &speed_opts, bv_clean);
    assert!(plan.non_rc_raw_alloc_reachable);
    assert!(
        !plan.typed_heap_enabled,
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
            bits: 32,
        },
        4,
        false,
    ));
    let make_adt = |id: TypeId, def: DefinitionId, name_key, field_key: FieldKey, fty: TypeId| {
        make_desc(
            id.0,
            TypeKind::Adt {
                def,
                form: NominalForm::Struct,
                args: Vec::new(),
                variants: vec![VariantDescriptor {
                    name: name_key,
                    fields: vec![FieldDescriptor {
                        key: field_key,
                        ty: fty,
                        offset: 0,
                    }],
                    logical_discr: 0,
                    physical_tag: None,
                    result_ok: false,
                    saved_local_keys: Vec::new(),
                }],
                niche: None,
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
        d.js.pointer_form = Some(PointerForm::Slot);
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
    d.js.pointer_form = Some(if raw {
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
            bits: 8,
        },
        1,
        false,
    ));
    interns.types.insert(make_desc(
        2,
        TypeKind::Integer {
            signed: false,
            bits: 32,
        },
        4,
        false,
    ));
    interns.types.insert(make_desc(
        3,
        TypeKind::Adt {
            def: pair_def,
            form: NominalForm::Struct,
            args: Vec::new(),
            variants: vec![VariantDescriptor {
                name: a_key,
                fields: vec![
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
                ],
                logical_discr: 0,
                physical_tag: None,
                result_ok: false,
                saved_local_keys: Vec::new(),
            }],
            niche: None,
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
    func.params = vec![ValueId(0), ValueId(1)];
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

    let speed_opts = Opts {
        optimizer: OptimizerMode::On,
        profile: Some(Profile::ReleaseSpeed),
        ..Opts::default()
    };
    let bv_clean = ByteViewPlan {
        raw_byte_derefs: false,
        elide_scale_scalar: true,
    };
    let clean_plan = analyze_reachable(&table, &funcs, &BTreeMap::new(), &speed_opts, bv_clean);
    assert!(clean_plan.typed_heap_enabled);
    assert!(clean_plan.native_vec_enabled);
    assert!(clean_plan.native_string_enabled);
    assert!(
        !clean_plan.boxed_defs.contains(&pair_def),
        "clean byte views elide copy_one_boxed"
    );

    let bv_scalar = ByteViewPlan {
        raw_byte_derefs: false,
        elide_scale_scalar: false,
    };
    let scalar_plan = analyze_reachable(&table, &funcs, &BTreeMap::new(), &speed_opts, bv_scalar);
    assert!(
        scalar_plan.typed_heap_enabled
            && scalar_plan.native_vec_enabled
            && scalar_plan.native_string_enabled,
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
            bits: 8,
        },
        1,
        false,
    ));
    interns.types.insert(make_desc(
        2,
        TypeKind::Integer {
            signed: false,
            bits: 32,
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
            form: NominalForm::Struct,
            args: Vec::new(),
            variants: vec![VariantDescriptor {
                name: a_key,
                fields: vec![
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
                ],
                logical_discr: 0,
                physical_tag: None,
                result_ok: false,
                saved_local_keys: Vec::new(),
            }],
            niche: None,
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
            form: NominalForm::Struct,
            args: Vec::new(),
            variants: vec![VariantDescriptor {
                name: a_key,
                fields: vec![FieldDescriptor {
                    key: FieldKey::Name(a_key),
                    ty: u8_ty,
                    offset: 0,
                }],
                logical_discr: 0,
                physical_tag: None,
                result_ok: false,
                saved_local_keys: Vec::new(),
            }],
            niche: None,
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

    let speed_opts = Opts {
        optimizer: OptimizerMode::On,
        profile: Some(Profile::ReleaseSpeed),
        ..Opts::default()
    };
    let bv_raw = ByteViewPlan {
        raw_byte_derefs: true,
        elide_scale_scalar: false,
    };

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
        func.params = vec![ValueId(0)];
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
            !plan.typed_heap_enabled && !plan.native_vec_enabled,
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
    let from_raw_sym = interns.intern_str("alloc$vec$rcgjs_vec_from_raw_parts$h3");

    interns.types.insert(make_desc(
        1,
        TypeKind::Integer {
            signed: false,
            bits: 8,
        },
        1,
        false,
    ));
    interns.types.insert(make_desc(
        2,
        TypeKind::Integer {
            signed: false,
            bits: 32,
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
                form: NominalForm::Struct,
                args: Vec::new(),
                variants: vec![VariantDescriptor {
                    name: mask_key,
                    fields: vec![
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
                    ],
                    logical_discr: 0,
                    physical_tag: None,
                    result_ok: false,
                    saved_local_keys: Vec::new(),
                }],
                niche: None,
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
            form: NominalForm::Struct,
            args: Vec::new(),
            variants: vec![VariantDescriptor {
                name: k_key,
                fields: vec![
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
                ],
                logical_discr: 0,
                physical_tag: None,
                result_ok: false,
                saved_local_keys: Vec::new(),
            }],
            niche: None,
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
                callee: Callee::Foreign {
                    definition: DefinitionId {
                        crate_id: 3,
                        local_hash: 1,
                    },
                    symbol: alloc_sym,
                },
                function: None,
                args: Vec::new(),
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
                host: None,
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
            kind: OpKind::Const(ConstTree::Scalar { bits: 7, bytes: 4 }),
        },
        Op {
            result: Some(ValueId(2)),
            origin: OriginId(0),
            kind: OpKind::Call {
                callee: Callee::Direct {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 9,
                            local_hash: 2,
                        },
                        instantiation: 1,
                    },
                    link_name: do_alloc_sym,
                },
                function: None,
                args: Vec::new(),
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
                host: None,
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
            callee: Callee::Foreign {
                definition: DefinitionId {
                    crate_id: 3,
                    local_hash: 2,
                },
                symbol: dealloc_sym,
            },
            function: None,
            args: vec![ValueId(4)],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
            host: None,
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
                callee: Callee::Direct {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 2,
                            local_hash: 3,
                        },
                        instantiation: 1,
                    },
                    link_name: from_raw_sym,
                },
                function: None,
                args: Vec::new(),
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::NativeVecFromRawParts),
                host: None,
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
    entry_fn.params = vec![ValueId(0)];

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

    let speed_opts = Opts {
        optimizer: OptimizerMode::On,
        profile: Some(Profile::ReleaseSpeed),
        ..Opts::default()
    };
    analyze_reachable(&table, &funcs, &BTreeMap::new(), &speed_opts, bv)
}

#[test]
fn isolated_raw_alloc_adt_unlocks_tier_a_and_fails_closed_on_violations() {
    let bv_raw = ByteViewPlan {
        raw_byte_derefs: true,
        elide_scale_scalar: false,
    };
    let bv_clean = ByteViewPlan {
        raw_byte_derefs: false,
        elide_scale_scalar: true,
    };

    // Self-contained raw-alloc ADT (like `hashbrown::RawTableInner`): isolated!
    let iso = run_raw_table_scenario(RawTableScenario::Isolated, bv_raw);
    assert!(
        iso.raw_alloc_reachable,
        "raw_alloc_reachable must stay true so Box::drop uses t_dealloc_maybe"
    );
    assert!(
        !iso.non_rc_raw_alloc_reachable,
        "isolated raw-alloc ADT must clear non_rc_raw_alloc_reachable"
    );
    assert!(
        iso.typed_heap_enabled && iso.native_vec_enabled && iso.native_string_enabled,
        "isolated raw-alloc ADT must keep typed_heap, native_vec, and native_string ON"
    );

    // Violation A: writing an arbitrary pointer into the ADT's raw-alloc field fails closed.
    let poisoned = run_raw_table_scenario(RawTableScenario::PoisonedWrite, bv_raw);
    assert!(poisoned.non_rc_raw_alloc_reachable);
    assert!(!poisoned.typed_heap_enabled && !poisoned.native_vec_enabled);

    // Violation B: `Vec::from_raw_parts` alongside non-RC raw alloc fails closed.
    let from_raw = run_raw_table_scenario(RawTableScenario::WithVecFromRawParts, bv_raw);
    assert!(from_raw.non_rc_raw_alloc_reachable);
    assert!(!from_raw.typed_heap_enabled && !from_raw.native_vec_enabled);

    // Violation C: transmuting a forged struct into the raw-alloc ADT fails closed.
    let forged = run_raw_table_scenario(RawTableScenario::TransmuteForge, bv_raw);
    assert!(forged.non_rc_raw_alloc_reachable);
    assert!(!forged.typed_heap_enabled && !forged.native_vec_enabled);

    // Violation D: defense-in-depth requires `raw_byte_derefs == true` when isolating raw allocs.
    let no_bv = run_raw_table_scenario(RawTableScenario::Isolated, bv_clean);
    assert!(no_bv.non_rc_raw_alloc_reachable);
    assert!(!no_bv.typed_heap_enabled && !no_bv.native_vec_enabled);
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
                callee: Callee::Foreign {
                    definition: DefinitionId {
                        crate_id: 3,
                        local_hash: 2,
                    },
                    symbol: dealloc_sym,
                },
                function: None,
                args: Vec::new(),
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
                host: None,
            },
        }];
        let mut values = Vec::new();
        if let Some(std_op) = extra_op {
            ops.push(Op {
                result: Some(ValueId(0)),
                origin: OriginId(0),
                kind: OpKind::Call {
                    callee: Callee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 2,
                                local_hash: 5,
                            },
                            instantiation: 1,
                        },
                        link_name: hook_sym,
                    },
                    function: None,
                    args: Vec::new(),
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(std_op),
                    host: None,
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
        let speed_opts = Opts {
            optimizer: OptimizerMode::On,
            profile: Some(Profile::ReleaseSpeed),
            ..Opts::default()
        };
        analyze_reachable(
            &table,
            &funcs,
            &BTreeMap::new(),
            &speed_opts,
            ByteViewPlan {
                raw_byte_derefs: false,
                elide_scale_scalar: true,
            },
        )
    };

    let decoupled = run_case(None);
    assert!(!decoupled.typed_heap_enabled && !decoupled.native_vec_enabled);
    assert!(
        decoupled.native_string_enabled,
        "native_string stays ON when typed_heap/native_vec are off and no String<->Vec conversion is reached"
    );

    let into_bytes = run_case(Some(StandardOperation::NativeStrIntoBytes));
    assert!(
        !into_bytes.native_string_enabled,
        "NativeStrIntoBytes without typed_heap/native_vec must fail closed to avoid unregistered nstr_into_vec"
    );

    let from_vec = run_case(Some(StandardOperation::NativeStrFromVec));
    assert!(
        !from_vec.native_string_enabled,
        "NativeStrFromVec with unisolated non_rc_raw_alloc_reachable must fail closed"
    );
}

#[test]
fn ty_effectively_needs_drop_preserves_erased_newtype_and_zst_field_drops() {
    use rcgjs_object::jir::types::TransparentField;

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

    let mk_variant = |fields: Vec<FieldDescriptor>| VariantDescriptor {
        name: v_name,
        fields,
        logical_discr: 0,
        physical_tag: None,
        result_ok: false,
        saved_local_keys: Vec::new(),
    };

    table.insert(make_desc(
        1,
        TypeKind::Integer {
            signed: false,
            bits: 32,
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
            form: NominalForm::Struct,
            args: Vec::new(),
            variants: Vec::new(),
            niche: None,
        },
        12,
        true,
    );
    str_desc.layout.needs_drop = true;
    str_desc.meta.candidate = RepresentationCandidate::String;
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
            form: NominalForm::Struct,
            args: vec![u32_ty],
            variants: vec![mk_variant(vec![FieldDescriptor {
                key: FieldKey::Index(0),
                ty: raw_ptr_ty,
                offset: 0,
            }])],
            niche: None,
        },
        8,
        false,
    );
    box_desc.layout.needs_drop = true;
    box_desc.layout.has_own_drop = true;
    box_desc.js.peeled = raw_ptr_ty;
    box_desc.js.transparent = Some(TransparentField {
        field: 0,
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
            form: NominalForm::Struct,
            args: Vec::new(),
            variants: vec![mk_variant(Vec::new())],
            niche: None,
        },
        0,
        false,
    );
    zst_desc.layout.needs_drop = true;
    zst_desc.layout.has_own_drop = true;
    table.insert(zst_desc);

    // Transparent wrapper `{ x: u32, _z: ZstDrop }` with no own `Drop` impl.
    let mut wrap_zst = make_desc(
        7,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 13,
            },
            form: NominalForm::Struct,
            args: Vec::new(),
            variants: vec![mk_variant(vec![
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
            ])],
            niche: None,
        },
        4,
        false,
    );
    wrap_zst.layout.needs_drop = true;
    wrap_zst.layout.has_own_drop = false;
    wrap_zst.js.peeled = u32_ty;
    wrap_zst.js.transparent = Some(TransparentField {
        field: 0,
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
            form: NominalForm::Struct,
            args: Vec::new(),
            variants: vec![mk_variant(vec![FieldDescriptor {
                key: FieldKey::Index(0),
                ty: str_ty,
                offset: 0,
            }])],
            niche: None,
        },
        12,
        true,
    );
    wrap_str.layout.needs_drop = true;
    wrap_str.layout.has_own_drop = false;
    wrap_str.js.peeled = str_ty;
    wrap_str.js.transparent = Some(TransparentField {
        field: 0,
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
            form: NominalForm::Struct,
            args: vec![box_dyn_ty],
            variants: vec![mk_variant(vec![FieldDescriptor {
                key: FieldKey::Index(0),
                ty: box_dyn_ty,
                offset: 0,
            }])],
            niche: None,
        },
        8,
        false,
    );
    md_desc.layout.needs_drop = false;
    md_desc.js.peeled = raw_ptr_ty;
    md_desc.js.transparent = Some(TransparentField {
        field: 0,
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
                form: NominalForm::Struct,
                args: vec![elem_ty],
                variants: Vec::new(),
                niche: None,
            },
            12,
            true,
        );
        v.layout.needs_drop = true;
        v.layout.has_own_drop = true;
        v.meta.candidate = RepresentationCandidate::Vec;
        v.meta.allocator = AllocatorIdentity::Global;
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

    let opts = Opts {
        optimizer: OptimizerMode::On,
        profile: Some(Profile::ReleaseSpeed),
        str_repr: crate::opts::StrRepr::Bytes,
        ..Opts::default()
    };
    let bv = ByteViewPlan::default();

    let decoupled =
        analyze_reachable_with_str_prov(&table, &funcs, &BTreeMap::new(), &opts, bv, true, false);
    assert!(decoupled.fat_str);
    assert!(
        decoupled.native_string_enabled,
        "fat_str=true with unobserved String provenance must keep native_string enabled"
    );

    let observed =
        analyze_reachable_with_str_prov(&table, &funcs, &BTreeMap::new(), &opts, bv, true, true);
    assert!(observed.fat_str);
    assert!(
        !observed.native_string_enabled,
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
                bits: 32,
            },
            4,
            false,
        ));
        let s_vname = interns.intern_str("StrObj");
        interns.types.insert(make_desc(
            10,
            TypeKind::Adt {
                def: s_def,
                form: NominalForm::Struct,
                args: Vec::new(),
                variants: vec![VariantDescriptor {
                    name: s_vname,
                    fields: Vec::new(),
                    logical_discr: 0,
                    physical_tag: None,
                    result_ok: false,
                    saved_local_keys: Vec::new(),
                }],
                niche: None,
            },
            12,
            true,
        ));
        interns.types.insert(make_ptr_desc(11, s_ty, false, false));
        interns.types.insert(make_ptr_desc(12, s_ty, true, false));
        interns
            .types
            .insert(make_ptr_desc(13, unit_ty, true, false));

        let map_variants = if mode == "enum_boxed" {
            vec![
                VariantDescriptor {
                    name: interns.intern_str("A"),
                    fields: Vec::new(),
                    logical_discr: 0,
                    physical_tag: None,
                    result_ok: false,
                    saved_local_keys: Vec::new(),
                },
                VariantDescriptor {
                    name: interns.intern_str("B"),
                    fields: Vec::new(),
                    logical_discr: 1,
                    physical_tag: None,
                    result_ok: false,
                    saved_local_keys: Vec::new(),
                },
            ]
        } else {
            vec![VariantDescriptor {
                name: interns.intern_str("Map"),
                fields: Vec::new(),
                logical_discr: 0,
                physical_tag: None,
                result_ok: false,
                saved_local_keys: Vec::new(),
            }]
        };
        interns.types.insert(make_desc(
            20,
            TypeKind::Adt {
                def: map_def,
                form: if mode == "enum_boxed" {
                    NominalForm::Enum
                } else {
                    NominalForm::Struct
                },
                args: Vec::new(),
                variants: map_variants,
                niche: None,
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
        dyn_desc.layout.sized = false;
        dyn_desc.layout.zst = false;
        interns.types.insert(dyn_desc);
        let mut ref_dyn = make_ptr_desc(31, dyn_ty, false, false);
        ref_dyn.js.pointer_form = Some(PointerForm::FatDyn);
        interns.types.insert(ref_dyn);
        let mut ptr_dyn = make_ptr_desc(32, dyn_ty, true, false);
        ptr_dyn.js.pointer_form = Some(PointerForm::FatDyn);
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
        root_func.params = vec![ValueId(0), ValueId(1), ValueId(2)];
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

        let opts = Opts {
            optimizer: OptimizerMode::On,
            profile: Some(Profile::ReleaseSpeed),
            str_repr: crate::opts::StrRepr::Bytes,
            ..Opts::default()
        };
        analyze_reachable_with_str_prov_ex(
            &table,
            &funcs,
            &BTreeMap::new(),
            &opts,
            ByteViewPlan {
                raw_byte_derefs: false,
                elide_scale_scalar: true,
            },
            false,
            false,
        )
    };

    let clean = build_analysis("clean");
    assert!(
        clean.plain_box_only && !clean.plan.any_boxed && clean.plan.boxed_defs.is_empty(),
        "clean ZST ref-erasure + read-only DormantMutRef struct + unref-free dyn must enable plain_box_only"
    );

    let zst_cmp = build_analysis("zst_cmp");
    assert!(
        !zst_cmp.plain_box_only && zst_cmp.plan.any_boxed,
        "comparing *const () must fail closed and retain ZST-erased refs in boxed_defs"
    );

    let dyn_unref = build_analysis("dyn_unref");
    assert!(
        !dyn_unref.plain_box_only && dyn_unref.plan.any_boxed,
        "coercing &dyn Trait -> *const dyn Trait (unref) must fail closed"
    );

    let store = build_analysis("store_through");
    assert!(
        !store.plain_box_only && store.plan.any_boxed,
        "StoreThrough on *mut Map must require WeakMap box tracking"
    );

    let ptr_eq = build_analysis("ptr_eq");
    assert!(
        !ptr_eq.plain_box_only && ptr_eq.plan.any_boxed,
        "pointer equality on *mut Map must require WeakMap box tracking"
    );

    let enum_boxed = build_analysis("enum_boxed");
    assert!(
        !enum_boxed.plain_box_only && enum_boxed.plan.any_boxed,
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
                bits: 32,
            },
            4,
            false,
        ));
        interns.types.insert(make_desc(
            2,
            TypeKind::Integer {
                signed: false,
                bits: 32,
            },
            4,
            false,
        ));
        let mut str_desc = make_desc(3, TypeKind::Str, 0, false);
        str_desc.layout.sized = false;
        interns.types.insert(str_desc);
        interns.types.insert(make_ptr_desc(4, str_ty, false, false));

        let v_vacant = interns.intern_str("Vacant");
        let v_occupied = interns.intern_str("Occupied");
        let mut entry_desc = make_desc(
            10,
            TypeKind::Adt {
                def: entry_def,
                form: NominalForm::Enum,
                args: vec![payload_ty],
                variants: vec![
                    VariantDescriptor {
                        name: v_vacant,
                        fields: vec![FieldDescriptor {
                            key: FieldKey::Index(0),
                            ty: usize_ty,
                            offset: 4,
                        }],
                        logical_discr: 0,
                        physical_tag: None,
                        result_ok: false,
                        saved_local_keys: Vec::new(),
                    },
                    VariantDescriptor {
                        name: v_occupied,
                        fields: vec![FieldDescriptor {
                            key: FieldKey::Index(0),
                            ty: payload_ty,
                            offset: 4,
                        }],
                        logical_discr: 1,
                        physical_tag: None,
                        result_ok: false,
                        saved_local_keys: Vec::new(),
                    },
                ],
                niche: None,
            },
            8,
            true,
        );
        entry_desc.js.enum_repr =
            Some(rcgjs_object::jir::types::EnumRepr::IntTag { fieldless: false });
        interns.types.insert(entry_desc);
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
        root_func.params = vec![ValueId(0)];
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

        let opts = Opts {
            optimizer: OptimizerMode::On,
            profile: Some(Profile::ReleaseSpeed),
            str_repr: crate::opts::StrRepr::Bytes,
            ..Opts::default()
        };
        analyze_reachable_with_str_prov_ex(
            &table,
            &funcs,
            &BTreeMap::new(),
            &opts,
            ByteViewPlan {
                raw_byte_derefs: false,
                elide_scale_scalar: true,
            },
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
                bits: 64,
            },
            8,
            false,
        ));
        let z_name = interns.intern_str("ZstMarker");
        let mut zst_desc = make_desc(
            2,
            TypeKind::Adt {
                def: zst_def,
                form: NominalForm::Struct,
                args: vec![],
                variants: vec![VariantDescriptor {
                    name: z_name,
                    fields: vec![],
                    logical_discr: 0,
                    physical_tag: None,
                    result_ok: false,
                    saved_local_keys: Vec::new(),
                }],
                niche: None,
            },
            0,
            false,
        );
        zst_desc.layout.zst = true;
        interns.types.insert(zst_desc);

        let v_vacant = interns.intern_str("Vacant");
        let v_tag = interns.intern_str("Tag");
        let mut entry_desc = make_desc(
            10,
            TypeKind::Adt {
                def: entry_def,
                form: NominalForm::Enum,
                args: vec![],
                variants: vec![
                    VariantDescriptor {
                        name: v_vacant,
                        fields: vec![FieldDescriptor {
                            key: FieldKey::Index(0),
                            ty: usize_ty,
                            offset: 8,
                        }],
                        logical_discr: 0,
                        physical_tag: None,
                        result_ok: false,
                        saved_local_keys: Vec::new(),
                    },
                    VariantDescriptor {
                        name: v_tag,
                        fields: vec![FieldDescriptor {
                            key: FieldKey::Index(0),
                            ty: zst_ty,
                            offset: 0,
                        }],
                        logical_discr: 1,
                        physical_tag: None,
                        result_ok: false,
                        saved_local_keys: Vec::new(),
                    },
                ],
                niche: None,
            },
            16,
            true,
        );
        entry_desc.js.enum_repr =
            Some(rcgjs_object::jir::types::EnumRepr::IntTag { fieldless: false });
        interns.types.insert(entry_desc);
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
        root_func.params = vec![ValueId(0)];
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

        let opts = Opts {
            optimizer: OptimizerMode::On,
            profile: Some(Profile::ReleaseSpeed),
            str_repr: crate::opts::StrRepr::Bytes,
            ..Opts::default()
        };
        let analysis = analyze_reachable_with_str_prov_ex(
            &table,
            &funcs,
            &BTreeMap::new(),
            &opts,
            ByteViewPlan {
                raw_byte_derefs: false,
                elide_scale_scalar: true,
            },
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
    use rcgjs_object::jir::interns::StrId;
    use rcgjs_object::jir::types::{
        BoundaryKind, EnumRepr, FieldDescriptor, FieldKey, IntFacts, IntRepr, JsFacts, LayoutFacts,
        NominalDiscriminant, NominalForm, PinnedBoundary, RepresentationCandidate,
        TransparentField, TypeMeta, VariantDescriptor,
    };

    let base_js = |peeled: TypeId| JsFacts {
        int: None,
        is_indirect: false,
        needs_clone: false,
        crosses_transparent_union: false,
        transparent: None,
        peeled,
        pointer_form: None,
        byte_element: false,
        enum_repr: None,
        unsized_tail: None,
        fields: Vec::new(),
        is_primitive_enum: false,
    };

    let mut interns = Interns::new();
    let s_f0 = interns.intern_str("_0");
    let s_a = interns.intern_str("A");
    let s_b = interns.intern_str("B");
    let s_unsafe_cell = interns.intern_str("UnsafeCell");
    let s_sync_unsafe = interns.intern_str("SyncUnsafeCell");
    let s_opaque_cell = interns.intern_str("std::cell::UnsafeCell<u32>");

    let mk_prim = |id: u32, kind: TypeKind, size: u64| {
        let mut js = base_js(TypeId(id as u128));
        if let TypeKind::Integer { signed, bits } = kind {
            js.int = Some(IntFacts {
                signed,
                bits,
                repr: if bits > 32 {
                    IntRepr::BigInt
                } else {
                    IntRepr::Number
                },
            });
        }
        TypeDescriptor {
            id: TypeId(id as u128),
            name: None,
            kind,
            layout: LayoutFacts {
                size: Some(size),
                align: Some(size),
                sized: true,
                ..Default::default()
            },
            meta: TypeMeta::default(),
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
            bits: 8,
        },
        1,
    ));
    interns.types.insert(mk_prim(
        2,
        TypeKind::Integer {
            signed: false,
            bits: 16,
        },
        2,
    ));
    interns.types.insert(mk_prim(
        3,
        TypeKind::Integer {
            signed: false,
            bits: 32,
        },
        4,
    ));
    interns.types.insert(mk_prim(
        4,
        TypeKind::Integer {
            signed: true,
            bits: 32,
        },
        4,
    ));
    interns
        .types
        .insert(mk_prim(5, TypeKind::Float { bits: 32 }, 4));
    interns
        .types
        .insert(mk_prim(6, TypeKind::Float { bits: 64 }, 8));
    interns.types.insert(mk_prim(
        7,
        TypeKind::Integer {
            signed: false,
            bits: 64,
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
                    form: NominalForm::Struct,
                    variants: vec![VariantDescriptor {
                        name: vname,
                        fields: vec![FieldDescriptor {
                            key: FieldKey::Transparent,
                            ty: inner,
                            offset: 0,
                        }],
                        logical_discr: 0,
                        physical_tag: None,
                        result_ok: false,
                        saved_local_keys: Vec::new(),
                    }],
                    niche: None,
                },
                layout: LayoutFacts {
                    size: Some(size),
                    align: Some(align),
                    sized: true,
                    ..Default::default()
                },
                meta: TypeMeta::default(),
                js: {
                    let mut js = base_js(peeled);
                    js.transparent = Some(TransparentField {
                        field: 0,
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

    let mk_enum = |id: TypeId, size: u64, repr: EnumRepr, tags: &[(i128, u128)], payload: bool| {
        let variants = tags
            .iter()
            .enumerate()
            .map(|(i, &(logical, phys))| VariantDescriptor {
                name: if i == 0 { s_a } else { s_b },
                fields: if payload && i == 1 {
                    vec![FieldDescriptor {
                        key: FieldKey::Name(s_f0),
                        ty: t_u32,
                        offset: 4,
                    }]
                } else {
                    Vec::new()
                },
                logical_discr: logical,
                physical_tag: Some(NominalDiscriminant {
                    bits: phys,
                    bytes: size as u8,
                }),
                result_ok: false,
                saved_local_keys: Vec::new(),
            })
            .collect();
        TypeDescriptor {
            id,
            name: Some(s_a),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: id.0 as u64,
                },
                args: Vec::new(),
                form: NominalForm::Enum,
                variants,
                niche: None,
            },
            layout: LayoutFacts {
                size: Some(size),
                align: Some(size),
                sized: true,
                ..Default::default()
            },
            meta: TypeMeta::default(),
            js: {
                let mut js = base_js(id);
                js.enum_repr = Some(repr);
                js
            },
        }
    };

    interns.types.insert(mk_enum(
        t_num_i16,
        2,
        EnumRepr::Number {
            bits: 16,
            signed: true,
        },
        &[(0, 0), (1, 1)],
        false,
    ));
    interns.types.insert(mk_enum(
        t_num_u64,
        8,
        EnumRepr::Number {
            bits: 64,
            signed: false,
        },
        &[(0, 0), (1, 1)],
        false,
    ));
    interns.types.insert(mk_enum(
        t_inttag_u8,
        1,
        EnumRepr::IntTag { fieldless: true },
        &[(0, 0), (1, 1)],
        false,
    ));
    // Variant 0 has physical tag 1, variant 1 has physical tag 0 -> zeroed bytes map to variant 1!
    interns.types.insert(mk_enum(
        t_inttag_nonzero,
        1,
        EnumRepr::IntTag { fieldless: true },
        &[(1, 1), (0, 0)],
        false,
    ));
    interns.types.insert(mk_enum(
        t_inttag_payload,
        8,
        EnumRepr::IntTag { fieldless: false },
        &[(0, 0), (1, 1)],
        true,
    ));
    interns.types.insert(mk_enum(
        t_null_niche,
        4,
        EnumRepr::NullNiche {
            none_variant: 0,
            some_variant: 1,
        },
        &[(0, 0), (1, 1)],
        true,
    ));

    let mut d_host = mk_wrap(t_host, t_u32, t_u32, s_a, 4, 4);
    d_host.meta.boundary = PinnedBoundary::Host;
    interns.types.insert(d_host);

    let mut d_bk = mk_wrap(t_boundary_kind, t_u32, t_u32, s_a, 4, 4);
    d_bk.meta.boundary_kind = BoundaryKind::Option;
    interns.types.insert(d_bk);

    let mut d_cand = mk_wrap(t_candidate, t_u32, t_u32, s_a, 4, 4);
    d_cand.meta.candidate = RepresentationCandidate::Vec;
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
    if let TypeKind::Adt { variants, .. } = &mut d_empty_cell.kind {
        variants.clear();
    }
    interns.types.insert(d_empty_cell);
    interns
        .types
        .insert(mk_wrap(t_wrap_unsafe_cell, t_unsafe_cell, t_u32, s_a, 4, 4));

    let mut d_nd = mk_wrap(t_needs_drop, t_u32, t_u32, s_a, 4, 4);
    d_nd.layout.needs_drop = true;
    interns.types.insert(d_nd);

    let mut d_od = mk_wrap(t_own_drop, t_u32, t_u32, s_a, 4, 4);
    d_od.layout.has_own_drop = true;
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
    let run_case = |cast_param_ref: bool| {
        let mut interns = Interns::default();
        let u8_ty = TypeId(1);
        let slice_u8_ty = TypeId(2);
        let ref_slice_u8_ty = TypeId(3);
        let ref_u8_ty = TypeId(4);
        let ptr_u8_ty = TypeId(5);
        let usize_ty = TypeId(6);
        let change_ty = TypeId(7);
        let ref_change_ty = TypeId(8);
        interns.types.insert(make_desc(
            1,
            TypeKind::Integer {
                signed: false,
                bits: 8,
            },
            1,
            false,
        ));
        let mut slice_desc = make_desc(2, TypeKind::Slice(u8_ty), 0, true);
        slice_desc.layout.size = None;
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
                bits: 32,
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
                form: NominalForm::Struct,
                args: vec![],
                variants: vec![VariantDescriptor {
                    name: c_name,
                    fields: vec![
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
                    ],
                    logical_discr: 0,
                    physical_tag: None,
                    result_ok: false,
                    saved_local_keys: Vec::new(),
                }],
                niche: None,
            },
            8,
            true,
        ));
        interns
            .types
            .insert(make_ptr_desc(8, change_ty, false, false));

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
        let values = vec![
            mk_val(ref_change_ty),
            mk_val(ref_slice_u8_ty),
            mk_val(ref_u8_ty),
            mk_val(ref_u8_ty),
            mk_val(ptr_u8_ty),
            mk_val(usize_ty),
        ];
        if cast_param_ref {
            ops.push(mk_op(
                Some(4),
                OpKind::Cast {
                    kind: CastKind::PointerCoercion,
                    v: ValueId(2),
                    from: ref_u8_ty,
                    to: ptr_u8_ty,
                },
            ));
        } else {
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
        }
        ops.push(mk_op(
            Some(5),
            OpKind::Cast {
                kind: CastKind::PointerExposeProvenance,
                v: ValueId(4),
                from: ptr_u8_ty,
                to: usize_ty,
            },
        ));
        let mut root_func = empty_func(1, ops, values);
        root_func.params = vec![ValueId(0), ValueId(1), ValueId(2)];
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
        let opts = Opts {
            optimizer: OptimizerMode::On,
            profile: Some(Profile::ReleaseSpeed),
            str_repr: crate::opts::StrRepr::Bytes,
            ..Opts::default()
        };
        (
            analyze_reachable_with_str_prov_ex(
                &table,
                &funcs,
                &BTreeMap::new(),
                &opts,
                ByteViewPlan {
                    raw_byte_derefs: false,
                    elide_scale_scalar: true,
                },
                false,
                false,
            ),
            change_def,
        )
    };

    let (slice_only, change_def) = run_case(false);
    assert!(
        !slice_only.plan.boxed_defs.contains(&change_def),
        "&raw const slice[0] address observation must NOT poison unrelated struct with a u8 field"
    );
    let (param_cast, change_def2) = run_case(true);
    assert!(
        param_cast.plan.boxed_defs.contains(&change_def2),
        "opaque &u8 parameter cast to *const u8 and address-observed MUST keep struct boxed"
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
                bits: 8,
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
                    callee: Callee::Foreign {
                        definition: DefinitionId {
                            crate_id: 3,
                            local_hash: 1,
                        },
                        symbol: alloc_sym,
                    },
                    function: None,
                    args: Vec::new(),
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                    host: None,
                },
            }]
        } else {
            Vec::new()
        };
        blocks.push(RBlock {
            id: RBlockId(0),
            params: Vec::new(),
            plain_ops: entry_ops,
            term: RTerm::Goto(RBlockId(HOPS as u32), vec![ValueId(0)]),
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
                        callee: Callee::Foreign {
                            definition: DefinitionId {
                                crate_id: 3,
                                local_hash: 2,
                            },
                            symbol: dealloc_sym,
                        },
                        function: None,
                        args: vec![copy_v],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                        host: None,
                    },
                });
                RTerm::Return(None)
            } else {
                RTerm::Goto(RBlockId((b - 1) as u32), vec![copy_v])
            };
            blocks.push(RBlock {
                id: RBlockId(b as u32),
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
            params: if from_raw_alloc {
                Vec::new()
            } else {
                vec![ValueId(0)]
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
        let opts = Opts {
            optimizer: OptimizerMode::On,
            profile: Some(Profile::ReleaseSpeed),
            ..Opts::default()
        };
        analyze_reachable(
            &table,
            &funcs,
            &BTreeMap::new(),
            &opts,
            ByteViewPlan {
                raw_byte_derefs: true,
                elide_scale_scalar: false,
            },
        )
    };

    let clean = run_case(true);
    assert!(
        clean.typed_heap_enabled && !clean.non_rc_raw_alloc_reachable,
        "12-hop raw-alloc chain to __rust_dealloc must converge and keep Tier A enabled"
    );

    let unverified = run_case(false);
    assert!(
        !unverified.typed_heap_enabled && unverified.non_rc_raw_alloc_reachable,
        "12-hop external parameter chain to __rust_dealloc must converge and fail closed"
    );
}
