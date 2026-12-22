use super::discover::extract_candidate_shape;
use super::*;
use crate::item::{ItemKind, ItemMap, Linkage};
use crate::jir::interns::{Interns, StrId};
use crate::jir::origin::OriginId;
use crate::jir::repr::{
    Carrier, FuncBuilder, Op, OpKind, Proj, RBlockId, RCallee, RTerm, Root, ValueId,
};
use crate::jir::semantic::{
    AbiSignature, Body, BodySemantic, CallSemantic, CastKind, ConstTree, DefinitionId, ItemId,
    Signature, StandardOperation,
};
use crate::jir::summary::ItemSummary;
use crate::jir::types::{
    AdtKind, EnumMeta, FieldDescriptor, FieldIdx, FieldKey, HeapAllocator, IntFacts, IntWidth,
    IteratorIdentity, JsFacts, JsShape, LayoutFacts, NominalAbi, PinnedBoundary, PointerForm,
    StructCandidate, StructMeta, TransparentField, TypeDescriptor, TypeKind, VariantDescriptor,
    VariantIdx,
};
use crate::opts::Profile;
use mires_object::index_vec::IndexVec;

fn base_facts(id: TypeId) -> JsFacts {
    JsFacts::plain(id)
}

#[expect(
    dead_code,
    reason = "test fixture fields retained for scenario variations"
)]
struct Fixture {
    interns: Interns,
    t_unit: TypeId,
    t_bool: TypeId,
    t_u32: TypeId,
    t_i32: TypeId,
    t_f64: TypeId,
    t_node: TypeId,
    t_vec: TypeId,
    t_ref_vec: TypeId,
    t_mut_vec: TypeId,
    t_slice: TypeId,
    t_ref_slice: TypeId,
    t_mut_slice: TypeId,
    t_ref_node: TypeId,
    t_mut_node: TypeId,
    t_ptr_node: TypeId,
    t_mut_ptr_node: TypeId,
    t_ref_bool: TypeId,
    t_mut_bool: TypeId,
    t_opt_node: TypeId,
    t_arr2_node: TypeId,
    t_ref_arr2_node: TypeId,
}

fn build_node_fixture() -> Fixture {
    let mut interns = Interns::new();
    let s_x = interns.intern_str("x");
    let s_prev = interns.intern_str("prev");
    let s_z = interns.intern_str("z");
    let s_steiner = interns.intern_str("steiner");
    let s_node = interns.intern_str("Node");
    let s_vec = interns.intern_str("Vec");
    let s_buf = interns.intern_str("buf");
    let s_len = interns.intern_str("len");
    let s_none = interns.intern_str("None");
    let s_some = interns.intern_str("Some");
    let s_f0 = interns.intern_str("_0");

    let t_unit = TypeId(1);
    let t_bool = TypeId(2);
    let t_u32 = TypeId(3);
    let t_i32 = TypeId(4);
    let t_f64 = TypeId(5);
    let t_node = TypeId(6);
    let t_vec = TypeId(7);
    let t_ref_vec = TypeId(8);
    let t_mut_vec = TypeId(9);
    let t_slice = TypeId(10);
    let t_ref_slice = TypeId(11);
    let t_mut_slice = TypeId(12);
    let t_ref_node = TypeId(13);
    let t_mut_node = TypeId(14);
    let t_ptr_node = TypeId(15);
    let t_mut_ptr_node = TypeId(16);
    let t_ref_bool = TypeId(17);
    let t_mut_bool = TypeId(18);
    let t_opt_node = TypeId(19);
    let t_arr2_node = TypeId(20);
    let t_ref_arr2_node = TypeId(21);

    // ()
    interns.types.insert(TypeDescriptor {
        id: t_unit,
        name: None,
        kind: TypeKind::Tuple(Vec::new()),
        layout: LayoutFacts::zst(),
        js: base_facts(t_unit),
    });
    // bool
    interns.types.insert(TypeDescriptor {
        id: t_bool,
        name: None,
        kind: TypeKind::Bool,
        layout: LayoutFacts::sized(1, std::num::NonZeroU64::MIN),
        js: base_facts(t_bool),
    });
    // u32 / usize
    let mut u32_d = TypeDescriptor {
        id: t_u32,
        name: None,
        kind: TypeKind::Integer {
            signed: false,
            width: mires_object::jir::types::IntWidth::W32,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: base_facts(t_u32),
    };
    u32_d.js.shape = JsShape::Int(IntFacts {
        signed: false,
        width: IntWidth::W32,
    });
    interns.types.insert(u32_d);
    // i32
    let mut i32_d = TypeDescriptor {
        id: t_i32,
        name: None,
        kind: TypeKind::Integer {
            signed: true,
            width: IntWidth::W32,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: base_facts(t_i32),
    };
    i32_d.js.shape = JsShape::Int(IntFacts {
        signed: true,
        width: IntWidth::W32,
    });
    interns.types.insert(i32_d);
    // f64
    interns.types.insert(TypeDescriptor {
        id: t_f64,
        name: None,
        kind: TypeKind::Float(mires_object::jir::types::FloatWidth::F64),
        layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(8).unwrap()),
        js: base_facts(t_f64),
    });
    // Node { x: f64, prev: u32, z: i32, steiner: bool }
    let node_fields = vec![
        FieldDescriptor {
            key: FieldKey::Name(s_x),
            ty: t_f64,
            offset: 0,
        },
        FieldDescriptor {
            key: FieldKey::Name(s_prev),
            ty: t_u32,
            offset: 8,
        },
        FieldDescriptor {
            key: FieldKey::Name(s_z),
            ty: t_i32,
            offset: 12,
        },
        FieldDescriptor {
            key: FieldKey::Name(s_steiner),
            ty: t_bool,
            offset: 16,
        },
    ];
    let mut node_d = TypeDescriptor {
        id: t_node,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 100,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_node,
                fields: IndexVec::from(node_fields),
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(24, std::num::NonZeroU64::new(8).unwrap()),
        js: base_facts(t_node),
    };
    node_d.js.is_indirect = true;
    node_d.js.needs_clone = true;
    interns.types.insert(node_d);

    // Vec<Node, Global>
    let vec_fields = vec![
        FieldDescriptor {
            key: FieldKey::Name(s_buf),
            ty: t_u32,
            offset: 0,
        },
        FieldDescriptor {
            key: FieldKey::Name(s_len),
            ty: t_u32,
            offset: 4,
        },
    ];
    let mut vec_d = TypeDescriptor {
        id: t_vec,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 200,
            },
            args: vec![t_node],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_vec,
                fields: IndexVec::from(vec_fields),
                meta: StructMeta {
                    candidate: StructCandidate::Vec(HeapAllocator::Global),
                    iterator: IteratorIdentity::None,
                    ..StructMeta::default()
                },
            },
        },
        layout: LayoutFacts::sized(12, std::num::NonZeroU64::new(4).unwrap())
            .with_drop(mires_object::jir::types::DropKind::Structural),
        js: base_facts(t_vec),
    };
    vec_d.js.is_indirect = true;
    vec_d.js.needs_clone = true;
    interns.types.insert(vec_d);

    // &Vec<Node> / &mut Vec<Node>
    for (id, mutable) in [(t_ref_vec, false), (t_mut_vec, true)] {
        let mut d = TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Reference {
                pointee: t_vec,
                mutable,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: base_facts(id),
        };
        d.js.shape = JsShape::Pointer(PointerForm::Thin);
        interns.types.insert(d);
    }

    // [Node], &[Node], &mut [Node]
    let mut slice_d = TypeDescriptor {
        id: t_slice,
        name: None,
        kind: TypeKind::Slice(t_node),
        layout: LayoutFacts::unsized_layout(0, std::num::NonZeroU64::new(8).unwrap()),
        js: base_facts(t_slice),
    };
    slice_d.js.is_indirect = true;
    interns.types.insert(slice_d);
    for (id, mutable) in [(t_ref_slice, false), (t_mut_slice, true)] {
        let mut d = TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Reference {
                pointee: t_slice,
                mutable,
            },
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
            js: base_facts(id),
        };
        d.js.shape = JsShape::Pointer(PointerForm::FatSlice);
        interns.types.insert(d);
    }

    // &Node, &mut Node, *const Node, *mut Node
    for (id, raw, mutable, form) in [
        (t_ref_node, false, false, PointerForm::Thin),
        (t_mut_node, false, true, PointerForm::Thin),
        (t_ptr_node, true, false, PointerForm::Slot),
        (t_mut_ptr_node, true, true, PointerForm::Slot),
    ] {
        let mut d = TypeDescriptor {
            id,
            name: None,
            kind: if raw {
                TypeKind::RawPointer {
                    pointee: t_node,
                    mutable,
                }
            } else {
                TypeKind::Reference {
                    pointee: t_node,
                    mutable,
                }
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: base_facts(id),
        };
        d.js.shape = JsShape::Pointer(form);
        interns.types.insert(d);
    }

    // &bool, &mut bool
    for (id, mutable) in [(t_ref_bool, false), (t_mut_bool, true)] {
        let mut d = TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Reference {
                pointee: t_bool,
                mutable,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: base_facts(id),
        };
        d.js.shape = JsShape::Pointer(PointerForm::Slot);
        interns.types.insert(d);
    }

    // Option<Node>
    let mut opt_d = TypeDescriptor {
        id: t_opt_node,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 201,
            },
            args: vec![t_node],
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
                            key: FieldKey::Name(s_f0),
                            ty: t_node,
                            offset: 0,
                        }]),
                        logical_discr: 1,
                    },
                ]),
                tag_layout: mires_object::jir::types::EnumTagLayout::Direct(IntWidth::W8),
                result_ok_variant: None,
                tag_key: None,
                meta: EnumMeta::default(),
            },
        },
        layout: LayoutFacts::sized(24, std::num::NonZeroU64::new(8).unwrap()),
        js: base_facts(t_opt_node),
    };
    opt_d.js.is_indirect = true;
    opt_d.js.needs_clone = true;
    opt_d.js.shape =
        JsShape::Enum(mires_object::jir::types::WireEnumRepr::Tag { fieldless: false });
    interns.types.insert(opt_d);
    interns.types.set_specialized_enum_repr(
        t_opt_node,
        mires_object::jir::types::SpecializedEnumRepr::NullNiche {
            none_variant: VariantIdx(0),
            some_variant: VariantIdx(1),
        },
    );

    // [Node; 2], &[Node; 2]
    let mut arr_d = TypeDescriptor {
        id: t_arr2_node,
        name: None,
        kind: TypeKind::Array {
            element: t_node,
            length: 2,
        },
        layout: LayoutFacts::sized(48, std::num::NonZeroU64::new(8).unwrap()),
        js: base_facts(t_arr2_node),
    };
    arr_d.js.is_indirect = true;
    arr_d.js.needs_clone = true;
    interns.types.insert(arr_d);

    let mut ref_arr_d = TypeDescriptor {
        id: t_ref_arr2_node,
        name: None,
        kind: TypeKind::Reference {
            pointee: t_arr2_node,
            mutable: false,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: base_facts(t_ref_arr2_node),
    };
    ref_arr_d.js.shape = JsShape::Pointer(PointerForm::Thin);
    interns.types.insert(ref_arr_d);

    Fixture {
        interns,
        t_unit,
        t_bool,
        t_u32,
        t_i32,
        t_f64,
        t_node,
        t_vec,
        t_ref_vec,
        t_mut_vec,
        t_slice,
        t_ref_slice,
        t_mut_slice,
        t_ref_node,
        t_mut_node,
        t_ptr_node,
        t_mut_ptr_node,
        t_ref_bool,
        t_mut_bool,
        t_opt_node,
        t_arr2_node,
        t_ref_arr2_node,
    }
}

fn speed_opts() -> Opts {
    crate::opts::Opts::default()
        .with_optimized()
        .with_profile(Some(Profile::ReleaseSpeed))
}

fn enabled_heap(smi_node_prev: Option<TypeId>) -> HeapPlan {
    let mut heap = HeapPlan::default()
        .with_typed_heap_mode(crate::analysis::heap::TypedHeapMode::Unregistered)
        .with_native_vec(true);
    if let Some(ty) = smi_node_prev {
        heap.set_smi_u32_fields(BTreeSet::from([(ty, 1)]));
    }
    heap
}

fn make_link_item(name: &str, interns: Interns, exported: bool) -> LinkItem {
    let linkage = if exported {
        Linkage::exported(name.into())
    } else {
        Linkage::internal()
    };
    let summary =
        ItemSummary::synthetic_available(JsName::from(name), None).with_linkage(linkage.clone());
    LinkItem {
        js: String::new(),
        name: JsName::new(name.to_owned()),
        kind: ItemKind::Fn,
        refs: BTreeSet::new(),
        zombies: Vec::new(),
        linkage,
        debug_path: name.to_owned(),
        crate_name: "test".to_owned(),
        synthesized: None,
        map: ItemMap::default(),
        dts: None,
        optimization: Default::default(),
        allocator_provider: Default::default(),
        jir: crate::item::LinkJir::from_summary_with_interns(summary, std::sync::Arc::new(interns)),
    }
}

fn build_clean_func(f: &mut Fixture) -> Func {
    let s_vec_new = f.interns.intern_str("mires_vec_new");
    let s_vec_push = f.interns.intern_str("mires_vec_push");
    let s_vec_slice = f.interns.intern_str("mires_vec_as_mut_slice");

    let mut b = FuncBuilder::new(
        ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 1,
            },
            instantiation: 0,
        },
        Signature {
            arguments: vec![f.t_f64],
            result: f.t_f64,
            abi: AbiSignature {
                parameters: 1,
                ..AbiSignature::default()
            },
        },
    );
    let x_in = b.param(f.t_f64, OriginId(0));
    let v_cell = b.cell(f.t_vec, false, OriginId(0));
    b.effect(FuncBuilder::ENTRY, OpKind::CellAlloc(v_cell), OriginId(0));
    let v_new = b.op(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id: 2,
                        local_hash: 1,
                    },
                    instantiation: 0,
                },
                link_name: s_vec_new,
            },
            args: Vec::new(),
            track_caller: crate::jir::origin::CallerLocation::None,
            semantic: CallSemantic::Standard(StandardOperation::NativeVecNew),
        },
        f.t_vec,
        OriginId(0),
    );
    b.effect(
        FuncBuilder::ENTRY,
        OpKind::CellStore {
            cell: v_cell,
            v: v_new,
        },
        OriginId(0),
    );
    let c_max = b.op(
        FuncBuilder::ENTRY,
        OpKind::Const(ConstTree::Scalar {
            bits: u128::from(u32::MAX),
            width: IntWidth::W32,
        }),
        f.t_u32,
        OriginId(0),
    );
    let c_z = b.op(
        FuncBuilder::ENTRY,
        OpKind::Const(ConstTree::Scalar {
            bits: 7,
            width: IntWidth::W32,
        }),
        f.t_i32,
        OriginId(0),
    );
    let c_true = b.op(
        FuncBuilder::ENTRY,
        OpKind::Const(ConstTree::Scalar {
            bits: 1,
            width: IntWidth::W8,
        }),
        f.t_bool,
        OriginId(0),
    );
    let node_val = b.op(
        FuncBuilder::ENTRY,
        OpKind::Aggregate {
            ty: f.t_node,
            variant: 0,
            active_field: None,
            fields: vec![x_in, c_max, c_z, c_true],
        },
        f.t_node,
        OriginId(0),
    );
    let v_mut = b.op(
        FuncBuilder::ENTRY,
        OpKind::BorrowView {
            root: Root::Cell(v_cell),
            path: Vec::new(),
            mutable: true,
        },
        f.t_mut_vec,
        OriginId(0),
    );
    b.op(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id: 2,
                        local_hash: 2,
                    },
                    instantiation: 0,
                },
                link_name: s_vec_push,
            },
            args: vec![v_mut, node_val],
            track_caller: crate::jir::origin::CallerLocation::None,
            semantic: CallSemantic::Standard(StandardOperation::NativeVecPush),
        },
        f.t_unit,
        OriginId(0),
    );
    let v_mut2 = b.op(
        FuncBuilder::ENTRY,
        OpKind::BorrowView {
            root: Root::Cell(v_cell),
            path: Vec::new(),
            mutable: true,
        },
        f.t_mut_vec,
        OriginId(0),
    );
    let slice = b.op(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id: 2,
                        local_hash: 3,
                    },
                    instantiation: 0,
                },
                link_name: s_vec_slice,
            },
            args: vec![v_mut2],
            track_caller: crate::jir::origin::CallerLocation::None,
            semantic: CallSemantic::Standard(StandardOperation::NativeVecAsMutSlice),
        },
        f.t_mut_slice,
        OriginId(0),
    );
    let c0 = b.op(
        FuncBuilder::ENTRY,
        OpKind::Const(ConstTree::Scalar {
            bits: 0,
            width: IntWidth::W32,
        }),
        f.t_u32,
        OriginId(0),
    );
    // Direct bool field read (allowed!)
    let steiner_ref = b.op(
        FuncBuilder::ENTRY,
        OpKind::BorrowView {
            root: Root::Value(slice),
            path: vec![
                Proj::Deref,
                Proj::Index(c0),
                Proj::Field {
                    field: 3,
                    ty: f.t_bool,
                },
            ],
            mutable: false,
        },
        f.t_ref_bool,
        OriginId(0),
    );
    let _steiner_v = b.op(
        FuncBuilder::ENTRY,
        OpKind::Deref(steiner_ref),
        f.t_bool,
        OriginId(0),
    );
    // Direct f64 field read via local &Node borrow
    let node_ref = b.op(
        FuncBuilder::ENTRY,
        OpKind::BorrowView {
            root: Root::Value(slice),
            path: vec![Proj::Deref, Proj::Index(c0)],
            mutable: false,
        },
        f.t_ref_node,
        OriginId(0),
    );
    let x_ref = b.op(
        FuncBuilder::ENTRY,
        OpKind::BorrowView {
            root: Root::Value(node_ref),
            path: vec![
                Proj::Deref,
                Proj::Field {
                    field: 0,
                    ty: f.t_f64,
                },
            ],
            mutable: false,
        },
        f.t_f64,
        OriginId(0),
    );
    let x_out = b.op(
        FuncBuilder::ENTRY,
        OpKind::Deref(x_ref),
        f.t_f64,
        OriginId(0),
    );
    b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(x_out)));
    b.finish()
}

fn run_plan(func: Func, interns: Interns, opts: &Opts, heap: &HeapPlan, exported: bool) -> SoaPlan {
    let name = JsName::new("main".to_owned());
    let mut table = BTreeMap::new();
    table.insert(name.clone(), make_link_item("main", interns, exported));
    let mut funcs = BTreeMap::new();
    funcs.insert(name.clone(), Ok(func));
    let repr_bodies: BTreeMap<JsName, ()> = BTreeMap::new();
    let live = BTreeSet::from([name]);
    plan(&table, &funcs, &repr_bodies, &live, opts, heap)
}

#[test]
fn selects_eligible_flat_struct_with_smi_u32_and_bool() {
    let mut f = build_node_fixture();
    let func = build_clean_func(&mut f);
    let heap = enabled_heap(Some(f.t_node));
    let soa = run_plan(func, f.interns, &speed_opts(), &heap, true);
    let layout = soa.layouts.get(&f.t_node).expect("Node must be selected");
    assert_eq!(layout.fields.len(), 4);
    assert_eq!(layout.fields[SoaColIdx(0)].scalar, SoaScalar::F64);
    assert_eq!(layout.fields[SoaColIdx(1)].scalar, SoaScalar::SmiU32);
    assert_eq!(layout.fields[SoaColIdx(1)].scalar.ta_ctor(), "Int32Array");
    assert_eq!(layout.fields[SoaColIdx(2)].scalar, SoaScalar::I32);
    assert_eq!(layout.fields[SoaColIdx(3)].scalar, SoaScalar::Bool);
    assert_eq!(layout.fields[SoaColIdx(3)].scalar.ta_ctor(), "Uint8Array");
}

#[test]
fn respects_optimizer_profile_and_native_vec_gates() {
    let mut f = build_node_fixture();
    let func = build_clean_func(&mut f);
    let heap = enabled_heap(Some(f.t_node));

    let off_opts = speed_opts().with_optimizer(crate::opts::OptimizerConfig::default());
    assert!(run_plan(func.clone(), f.interns.clone(), &off_opts, &heap, true).is_empty());

    let size_opts = speed_opts().with_profile(Some(Profile::ReleaseSize));
    assert!(!run_plan(func.clone(), f.interns.clone(), &size_opts, &heap, true).is_empty());

    let disabled_heap = heap.with_native_vec(false);
    assert!(run_plan(func, f.interns, &speed_opts(), &disabled_heap, true).is_empty());
}

fn replace_type(types: &mut TypeTable, updated: TypeDescriptor) {
    let mut rebuilt = TypeTable::new();
    for d in types.iter() {
        if d.id == updated.id {
            rebuilt.insert(updated.clone());
        } else {
            rebuilt.insert(d.clone());
        }
    }
    *types = rebuilt;
}

#[test]
fn rejects_needs_drop_and_interior_mutability_and_pinned_boundary() {
    // 1. needs_drop == true
    {
        let mut f = build_node_fixture();
        let func = build_clean_func(&mut f);
        let mut d = f.interns.types.get(f.t_node).unwrap().clone();
        d.layout.drop = mires_object::jir::types::DropKind::Structural;
        replace_type(&mut f.interns.types, d);
        let heap = enabled_heap(None);
        assert!(run_plan(func, f.interns, &speed_opts(), &heap, true).is_empty());
    }
    // 2. PinnedBoundary::Host on element struct
    {
        let mut f = build_node_fixture();
        let func = build_clean_func(&mut f);
        let mut d = f.interns.types.get(f.t_node).unwrap().clone();
        if let TypeKind::Adt { boundary, .. } = &mut d.kind {
            *boundary = PinnedBoundary::Host;
        }
        replace_type(&mut f.interns.types, d);
        let heap = enabled_heap(None);
        assert!(run_plan(func, f.interns, &speed_opts(), &heap, true).is_empty());
    }
    // 3. Interior mutability / transparent wrapper field (`UnsafeCell<u32>`-shaped)
    {
        let mut f = build_node_fixture();
        let t_cell_u32 = TypeId(99);
        let mut cell_d = TypeDescriptor {
            id: t_cell_u32,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 9,
                    local_hash: 9,
                },
                args: vec![f.t_u32],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: mires_object::jir::StrId(0),
                    fields: IndexVec::new(),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: base_facts(t_cell_u32),
        };
        cell_d.js.transparent = Some(TransparentField {
            field: FieldIdx(0),
            ty: f.t_u32,
        });
        cell_d.js.peeled = f.t_u32;
        f.interns.types.insert(cell_d);
        let mut node_d = f.interns.types.get(f.t_node).unwrap().clone();
        if let TypeKind::Adt {
            kind: AdtKind::Struct { ref mut fields, .. },
            ..
        } = node_d.kind
        {
            fields[FieldIdx(1)].ty = t_cell_u32;
        }
        replace_type(&mut f.interns.types, node_d);
        let func = build_clean_func(&mut f);
        let heap = enabled_heap(None);
        assert!(run_plan(func, f.interns, &speed_opts(), &heap, true).is_empty());
    }
}

#[test]
fn rejects_stack_ref_escape_and_unsizing_and_raw_parts_and_export_and_escaping_bool() {
    let heap = enabled_heap(None);

    // 1a. Standalone stack `&Node` / `&mut Node` borrow on a local cell IS accepted (1-elem SoaCols).
    {
        let mut f = build_node_fixture();
        let mut func = build_clean_func(&mut f);
        let c = crate::jir::repr::CellId(func.cells.len() as u32);
        func.cells.push(crate::jir::repr::CellDef {
            ty: f.t_node,
            boxed: false,
            origin: OriginId(0),
        });
        let res = ValueId(func.values.len() as u32);
        func.values.push(crate::jir::repr::ValueDef {
            ty: f.t_ref_node,
            carrier: Carrier::Baseline,
            origin: OriginId(0),
        });
        func.blocks[RBlockId(0)].plain_ops.push(Op {
            result: Some(res),
            kind: OpKind::BorrowView {
                root: Root::Cell(c),
                path: Vec::new(),
                mutable: false,
            },
            origin: OriginId(0),
        });
        assert!(!run_plan(func, f.interns, &speed_opts(), &heap, true).is_empty());
    }

    // 1b. Non-empty field-projected `&outer.node` (taking `&T` into a field of an outer struct)
    //     is STILL rejected because `outer` keeps plain JS object layout.
    {
        let mut f = build_node_fixture();
        let s_outer = f.interns.intern_str("Outer");
        let s_n = f.interns.intern_str("n");
        let t_outer = TypeId(100);
        let outer_fields = vec![FieldDescriptor {
            key: FieldKey::Name(s_n),
            ty: f.t_node,
            offset: 0,
        }];
        let mut outer_d = TypeDescriptor {
            id: t_outer,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 777,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_outer,
                    fields: IndexVec::from(outer_fields),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(24, std::num::NonZeroU64::new(8).unwrap()),
            js: base_facts(t_outer),
        };
        outer_d.js.is_indirect = true;
        f.interns.types.insert(outer_d);
        let mut func = build_clean_func(&mut f);
        let c = crate::jir::repr::CellId(func.cells.len() as u32);
        func.cells.push(crate::jir::repr::CellDef {
            ty: t_outer,
            boxed: false,
            origin: OriginId(0),
        });
        let res = ValueId(func.values.len() as u32);
        func.values.push(crate::jir::repr::ValueDef {
            ty: f.t_ref_node,
            carrier: Carrier::Baseline,
            origin: OriginId(0),
        });
        func.blocks[RBlockId(0)].plain_ops.push(Op {
            result: Some(res),
            kind: OpKind::BorrowView {
                root: Root::Cell(c),
                path: vec![Proj::Field {
                    field: 0,
                    ty: f.t_node,
                }],
                mutable: false,
            },
            origin: OriginId(0),
        });
        assert!(run_plan(func, f.interns, &speed_opts(), &heap, true).is_empty());
    }

    // 2a. Array-to-slice unsizing `&[Node; 2] -> &[Node]` IS accepted (`[T; N]` uses SoaCols).
    {
        let mut f = build_node_fixture();
        let mut func = build_clean_func(&mut f);
        let arr_v = ValueId(func.values.len() as u32);
        func.values.push(crate::jir::repr::ValueDef {
            ty: f.t_ref_arr2_node,
            carrier: Carrier::Baseline,
            origin: OriginId(0),
        });
        let res = ValueId(func.values.len() as u32);
        func.values.push(crate::jir::repr::ValueDef {
            ty: f.t_ref_slice,
            carrier: Carrier::Baseline,
            origin: OriginId(0),
        });
        func.blocks[RBlockId(0)].plain_ops.push(Op {
            result: Some(res),
            kind: OpKind::Cast {
                kind: CastKind::PointerCoercion,
                v: arr_v,
                from: f.t_ref_arr2_node,
                to: f.t_ref_slice,
            },
            origin: OriginId(0),
        });
        assert!(!run_plan(func, f.interns, &speed_opts(), &heap, true).is_empty());
    }

    // 2b. Direct trait-object unsizing `&Node -> &dyn Trait` is STILL rejected.
    {
        let mut f = build_node_fixture();
        let t_dyn = TypeId(101);
        let t_ref_dyn = TypeId(102);
        f.interns.types.insert(TypeDescriptor {
            id: t_dyn,
            name: None,
            kind: TypeKind::Dynamic {
                principal: None,
                auto: Vec::new(),
            },
            layout: LayoutFacts::unsized_layout(0, std::num::NonZeroU64::MIN),
            js: base_facts(t_dyn),
        });
        let mut ref_dyn_d = TypeDescriptor {
            id: t_ref_dyn,
            name: None,
            kind: TypeKind::Reference {
                pointee: t_dyn,
                mutable: false,
            },
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
            js: base_facts(t_ref_dyn),
        };
        ref_dyn_d.js.shape = JsShape::Pointer(PointerForm::FatTail);
        f.interns.types.insert(ref_dyn_d);
        let mut func = build_clean_func(&mut f);
        let node_ref_v = ValueId(func.values.len() as u32);
        func.values.push(crate::jir::repr::ValueDef {
            ty: f.t_ref_node,
            carrier: Carrier::Baseline,
            origin: OriginId(0),
        });
        let res = ValueId(func.values.len() as u32);
        func.values.push(crate::jir::repr::ValueDef {
            ty: t_ref_dyn,
            carrier: Carrier::Baseline,
            origin: OriginId(0),
        });
        func.blocks[RBlockId(0)].plain_ops.push(Op {
            result: Some(res),
            kind: OpKind::Cast {
                kind: CastKind::PointerCoercion,
                v: node_ref_v,
                from: f.t_ref_node,
                to: t_ref_dyn,
            },
            origin: OriginId(0),
        });
        assert!(run_plan(func, f.interns, &speed_opts(), &heap, true).is_empty());
    }

    // 3. `NativeVecFromRawParts` / `SliceSort` escape
    {
        let mut f = build_node_fixture();
        let mut func = build_clean_func(&mut f);
        let s_frp = f.interns.intern_str("from_raw_parts");
        let res = ValueId(func.values.len() as u32);
        func.values.push(crate::jir::repr::ValueDef {
            ty: f.t_vec,
            carrier: Carrier::Baseline,
            origin: OriginId(0),
        });
        func.blocks[RBlockId(0)].plain_ops.push(Op {
            result: Some(res),
            kind: OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 2,
                            local_hash: 99,
                        },
                        instantiation: 0,
                    },
                    link_name: s_frp,
                },
                args: Vec::new(),
                track_caller: crate::jir::origin::CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::NativeVecFromRawParts),
            },
            origin: OriginId(0),
        });
        assert!(run_plan(func, f.interns, &speed_opts(), &heap, true).is_empty());
    }

    // 4. Exported signature carrying `Vec<Node>`
    {
        let mut f = build_node_fixture();
        let mut func = build_clean_func(&mut f);
        func.sig.arguments.push(f.t_vec);
        assert!(run_plan(func, f.interns, &speed_opts(), &heap, true).is_empty());
    }

    // 5. Escaping `&bool` field borrow into an external call
    {
        let mut f = build_node_fixture();
        let mut func = build_clean_func(&mut f);
        let s_ext = f.interns.intern_str("takes_bool_ref");
        let bool_view = func.blocks[RBlockId(0)]
            .all_ops()
            .find_map(|op| {
                if let OpKind::BorrowView { path, .. } = &op.kind {
                    if matches!(path.last(), Some(Proj::Field { field: 3, .. })) {
                        return op.result;
                    }
                }
                None
            })
            .expect("steiner borrow");
        func.blocks[RBlockId(0)].plain_ops.push(Op {
            result: None,
            kind: OpKind::Call {
                callee: RCallee::Runtime {
                    member: s_ext,
                    sysroot: false,
                },
                args: vec![bool_view],
                track_caller: crate::jir::origin::CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            origin: OriginId(0),
        });
        assert!(run_plan(func, f.interns, &speed_opts(), &heap, true).is_empty());
    }
}

#[test]
fn end_to_end_soa_lowering_executes_in_node_with_zero_node_allocs() {
    use crate::lower::js::soa::needed_helper_items;
    use crate::lower::js::JsCx;

    let mut f = build_node_fixture();
    let s_vec_new = f.interns.intern_str("mires_vec_new");
    let s_vec_push = f.interns.intern_str("mires_vec_push");
    let s_vec_slice = f.interns.intern_str("mires_vec_as_mut_slice");
    let s_vec_pop = f.interns.intern_str("mires_vec_pop");
    let s_vec_cap = f.interns.intern_str("mires_vec_capacity");
    let s_vec_as_mut_ptr = f.interns.intern_str("mires_vec_as_mut_ptr");
    let s_swap = f.interns.intern_str("typed_swap_nonoverlapping");

    let mut b = FuncBuilder::new(
        ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 50,
            },
            instantiation: 0,
        },
        Signature {
            arguments: vec![f.t_f64],
            result: f.t_f64,
            abi: AbiSignature {
                parameters: 1,
                ..AbiSignature::default()
            },
        },
    );
    let x0 = b.param(f.t_f64, OriginId(0));
    let v_cell = b.cell(f.t_vec, false, OriginId(0));
    b.effect(FuncBuilder::ENTRY, OpKind::CellAlloc(v_cell), OriginId(0));
    let v_new = b.op(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id: 2,
                        local_hash: 1,
                    },
                    instantiation: 0,
                },
                link_name: s_vec_new,
            },
            args: Vec::new(),
            track_caller: crate::jir::origin::CallerLocation::None,
            semantic: CallSemantic::Standard(StandardOperation::NativeVecNew),
        },
        f.t_vec,
        OriginId(0),
    );
    b.effect(
        FuncBuilder::ENTRY,
        OpKind::CellStore {
            cell: v_cell,
            v: v_new,
        },
        OriginId(0),
    );

    // Push 5 nodes (triggers growth past min_cap = 4!)
    for idx in 0..5u32 {
        let cx = if idx == 0 {
            x0
        } else {
            b.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Scalar {
                    bits: (f64::from(idx) * 10.0).to_bits() as u128,
                    width: IntWidth::W64,
                }),
                f.t_f64,
                OriginId(0),
            )
        };
        let prev_bits = if idx == 0 {
            u128::from(u32::MAX)
        } else {
            u128::from(idx - 1)
        };
        let c_prev = b.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Scalar {
                bits: prev_bits,
                width: IntWidth::W32,
            }),
            f.t_u32,
            OriginId(0),
        );
        let c_z = b.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Scalar {
                bits: u128::from(idx),
                width: IntWidth::W32,
            }),
            f.t_i32,
            OriginId(0),
        );
        let c_b = b.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Scalar {
                bits: u128::from(idx % 2 == 0),
                width: IntWidth::W8,
            }),
            f.t_bool,
            OriginId(0),
        );
        let node = b.op(
            FuncBuilder::ENTRY,
            OpKind::Aggregate {
                ty: f.t_node,
                variant: 0,
                active_field: None,
                fields: vec![cx, c_prev, c_z, c_b],
            },
            f.t_node,
            OriginId(0),
        );
        let vm = b.op(
            FuncBuilder::ENTRY,
            OpKind::BorrowView {
                root: Root::Cell(v_cell),
                path: Vec::new(),
                mutable: true,
            },
            f.t_mut_vec,
            OriginId(0),
        );
        b.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 2,
                            local_hash: 2,
                        },
                        instantiation: 0,
                    },
                    link_name: s_vec_push,
                },
                args: vec![vm, node],
                track_caller: crate::jir::origin::CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::NativeVecPush),
            },
            f.t_unit,
            OriginId(0),
        );
    }

    // Swap nodes[0] and nodes[1] via typed_swap_nonoverlapping
    let vm_ptr = b.op(
        FuncBuilder::ENTRY,
        OpKind::BorrowView {
            root: Root::Cell(v_cell),
            path: Vec::new(),
            mutable: true,
        },
        f.t_mut_vec,
        OriginId(0),
    );
    let p0 = b.op(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id: 2,
                        local_hash: 4,
                    },
                    instantiation: 0,
                },
                link_name: s_vec_as_mut_ptr,
            },
            args: vec![vm_ptr],
            track_caller: crate::jir::origin::CallerLocation::None,
            semantic: CallSemantic::Standard(StandardOperation::NativeVecAsMutPtr),
        },
        f.t_mut_ptr_node,
        OriginId(0),
    );
    let c1 = b.op(
        FuncBuilder::ENTRY,
        OpKind::Const(ConstTree::Scalar {
            bits: 1,
            width: IntWidth::W32,
        }),
        f.t_u32,
        OriginId(0),
    );
    let p1 = b.op(
        FuncBuilder::ENTRY,
        OpKind::Binary {
            op: crate::jir::semantic::BinaryOp::Offset,
            l: p0,
            r: c1,
            ty: f.t_mut_ptr_node,
        },
        f.t_mut_ptr_node,
        OriginId(0),
    );
    b.op(
        FuncBuilder::ENTRY,
        OpKind::Intrinsic {
            name: s_swap,
            types: vec![f.t_node],
            fallback: None,
            args: vec![p0, p1],
            track_caller: crate::jir::origin::CallerLocation::None,
        },
        f.t_unit,
        OriginId(0),
    );

    // Read back through scalarized local `&Node` (`let np = &slice[1]`) + capacity + pop
    let vm_s = b.op(
        FuncBuilder::ENTRY,
        OpKind::BorrowView {
            root: Root::Cell(v_cell),
            path: Vec::new(),
            mutable: true,
        },
        f.t_mut_vec,
        OriginId(0),
    );
    let slice = b.op(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id: 2,
                        local_hash: 3,
                    },
                    instantiation: 0,
                },
                link_name: s_vec_slice,
            },
            args: vec![vm_s],
            track_caller: crate::jir::origin::CallerLocation::None,
            semantic: CallSemantic::Standard(StandardOperation::NativeVecAsMutSlice),
        },
        f.t_mut_slice,
        OriginId(0),
    );
    // Multi-use local borrow `np = &slice[1]` (original node 0 after swap: x=x0, prev=u32::MAX, steiner=true)
    let np = b.op(
        FuncBuilder::ENTRY,
        OpKind::BorrowView {
            root: Root::Value(slice),
            path: vec![Proj::Deref, Proj::Index(c1)],
            mutable: false,
        },
        f.t_ref_node,
        OriginId(0),
    );
    let rx_p = b.op(
        FuncBuilder::ENTRY,
        OpKind::BorrowView {
            root: Root::Value(np),
            path: vec![
                Proj::Deref,
                Proj::Field {
                    field: 0,
                    ty: f.t_f64,
                },
            ],
            mutable: false,
        },
        f.t_f64,
        OriginId(0),
    );
    let rx = b.op(
        FuncBuilder::ENTRY,
        OpKind::Deref(rx_p),
        f.t_f64,
        OriginId(0),
    );
    let rprev_p = b.op(
        FuncBuilder::ENTRY,
        OpKind::BorrowView {
            root: Root::Value(np),
            path: vec![
                Proj::Deref,
                Proj::Field {
                    field: 1,
                    ty: f.t_u32,
                },
            ],
            mutable: false,
        },
        f.t_u32,
        OriginId(0),
    );
    let rprev = b.op(
        FuncBuilder::ENTRY,
        OpKind::Deref(rprev_p),
        f.t_u32,
        OriginId(0),
    );
    let rbool_p = b.op(
        FuncBuilder::ENTRY,
        OpKind::BorrowView {
            root: Root::Value(np),
            path: vec![
                Proj::Deref,
                Proj::Field {
                    field: 3,
                    ty: f.t_bool,
                },
            ],
            mutable: false,
        },
        f.t_ref_bool,
        OriginId(0),
    );
    let rbool = b.op(
        FuncBuilder::ENTRY,
        OpKind::Deref(rbool_p),
        f.t_bool,
        OriginId(0),
    );
    let rbool_f = b.op(
        FuncBuilder::ENTRY,
        OpKind::Cast {
            kind: CastKind::IntToInt,
            v: rbool,
            from: f.t_bool,
            to: f.t_u32,
        },
        f.t_u32,
        OriginId(0),
    );
    let rprev_f = b.op(
        FuncBuilder::ENTRY,
        OpKind::Cast {
            kind: CastKind::IntToFloat,
            v: rprev,
            from: f.t_u32,
            to: f.t_f64,
        },
        f.t_f64,
        OriginId(0),
    );
    let rbool_d = b.op(
        FuncBuilder::ENTRY,
        OpKind::Cast {
            kind: CastKind::IntToFloat,
            v: rbool_f,
            from: f.t_u32,
            to: f.t_f64,
        },
        f.t_f64,
        OriginId(0),
    );
    // Check capacity (should be 8 after pushing 5 items with min_cap=4)
    let vr_cap = b.op(
        FuncBuilder::ENTRY,
        OpKind::BorrowView {
            root: Root::Cell(v_cell),
            path: Vec::new(),
            mutable: false,
        },
        f.t_ref_vec,
        OriginId(0),
    );
    let cap_u = b.op(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id: 2,
                        local_hash: 5,
                    },
                    instantiation: 0,
                },
                link_name: s_vec_cap,
            },
            args: vec![vr_cap],
            track_caller: crate::jir::origin::CallerLocation::None,
            semantic: CallSemantic::Standard(StandardOperation::NativeVecCapacity),
        },
        f.t_u32,
        OriginId(0),
    );
    let cap_f = b.op(
        FuncBuilder::ENTRY,
        OpKind::Cast {
            kind: CastKind::IntToFloat,
            v: cap_u,
            from: f.t_u32,
            to: f.t_f64,
        },
        f.t_f64,
        OriginId(0),
    );
    // Pop last node (idx 4: x = 40.0)
    let vm_pop = b.op(
        FuncBuilder::ENTRY,
        OpKind::BorrowView {
            root: Root::Cell(v_cell),
            path: Vec::new(),
            mutable: true,
        },
        f.t_mut_vec,
        OriginId(0),
    );
    let popped = b.op(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id: 2,
                        local_hash: 6,
                    },
                    instantiation: 0,
                },
                link_name: s_vec_pop,
            },
            args: vec![vm_pop],
            track_caller: crate::jir::origin::CallerLocation::None,
            semantic: CallSemantic::Standard(StandardOperation::NativeVecPop),
        },
        f.t_opt_node,
        OriginId(0),
    );
    let popped_node = b.op(
        FuncBuilder::ENTRY,
        OpKind::Field {
            base: popped,
            variant: Some(1),
            field: 0,
        },
        f.t_node,
        OriginId(0),
    );
    let pop_x = b.op(
        FuncBuilder::ENTRY,
        OpKind::Field {
            base: popped_node,
            variant: None,
            field: 0,
        },
        f.t_f64,
        OriginId(0),
    );
    let s1 = b.op(
        FuncBuilder::ENTRY,
        OpKind::Binary {
            op: crate::jir::semantic::BinaryOp::Add,
            l: rx,
            r: cap_f,
            ty: f.t_f64,
        },
        f.t_f64,
        OriginId(0),
    );
    let s2 = b.op(
        FuncBuilder::ENTRY,
        OpKind::Binary {
            op: crate::jir::semantic::BinaryOp::Add,
            l: s1,
            r: pop_x,
            ty: f.t_f64,
        },
        f.t_f64,
        OriginId(0),
    );
    let s3 = b.op(
        FuncBuilder::ENTRY,
        OpKind::Binary {
            op: crate::jir::semantic::BinaryOp::Add,
            l: s2,
            r: rbool_d,
            ty: f.t_f64,
        },
        f.t_f64,
        OriginId(0),
    );
    // Check rprev == u32::MAX (4294967295.0)
    let s4 = b.op(
        FuncBuilder::ENTRY,
        OpKind::Binary {
            op: crate::jir::semantic::BinaryOp::Add,
            l: s3,
            r: rprev_f,
            ty: f.t_f64,
        },
        f.t_f64,
        OriginId(0),
    );
    b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(s4)));
    let func = b.finish();

    let opts = speed_opts();
    let heap = enabled_heap(Some(f.t_node));
    let soa = run_plan(func.clone(), f.interns.clone(), &opts, &heap, true);
    assert!(soa.layouts.contains_key(&f.t_node));

    let plan_fn = crate::lower::fuse::plan_raw(&func, None, &f.interns.types, &f.interns, &opts);
    let structured = crate::lower::structure::structure_raw(&func, &plan_fn, &f.interns.types)
        .expect("structure");
    let summary = ItemSummary::synthetic_available(JsName::from("run_soa"), None);
    let plans = crate::lower::WholeProgramPlans {
        heap: &heap,
        soa: Some(&soa),
        ..crate::lower::WholeProgramPlans::default()
    };
    let mut cx = JsCx::for_test(
        &func,
        &plan_fn,
        &f.interns.types,
        &f.interns,
        &opts,
        &summary,
        crate::lower::js::TestLowerConfig {
            plans: &plans,
            ..crate::lower::js::TestLowerConfig::default()
        },
    );
    let (body, _tmps) = crate::lower::js::emit::emit(&mut cx, structured.region).expect("emit");
    let mut prelude = Vec::new();
    for v in &plan_fn.declared_order {
        if let Some(n) = plan_fn.names.get(v) {
            prelude.push(mires_jsast::jsast::Stmt::Let(n.clone(), None));
        }
    }
    for n in plan_fn.cell_names.values() {
        prelude.push(mires_jsast::jsast::Stmt::Let(n.clone(), None));
    }
    for n in cx.temps() {
        prelude.push(mires_jsast::jsast::Stmt::Let(n, None));
    }
    prelude.extend(body);
    let params = func
        .params()
        .iter()
        .map(|v| plan_fn.names.get(v).cloned().unwrap_or_default())
        .collect();
    let decl = mires_jsast::jsast::function("run_soa".to_owned(), params, prelude);
    let js_fn = mires_jsast::jsast::stmt_to_string(&decl);

    // Verify SoA columns and zero per-node object literals on push!
    assert!(
        js_fn.contains("$__mires_soa_e0") && js_fn.contains("$__mires_soa_grow_0"),
        "expected SoA empty & grow helpers in:\n{js_fn}"
    );
    // Only `NativeVecPop` materializes a `Node` object (1 occurrence); all 5 pushes write
    // directly to SoA TypedArray columns with zero intermediate Node object allocations, and
    // the multi-use local `&Node` borrow (`np`) is scalarized with zero `{ buf, off }` object.
    assert_eq!(
        js_fn.matches("steiner:").count(),
        1,
        "expected only pop to materialize a Node object:\n{js_fn}"
    );

    let refs: BTreeSet<JsName> = soa.all_helper_names().into_iter().collect();
    let helpers = needed_helper_items(&soa, &refs, &BTreeSet::new());
    let mut program = String::from("const __rt = { js_abort(m) { throw new Error(m); } };\n");
    for h in &helpers {
        program.push_str(&h.js);
    }
    program.push_str(&js_fn);
    program.push_str(
        "\nconst got = run_soa(3.5);\n\
         const expected = 3.5 + 8 + 40 + 1 + 4294967295;\n\
         if (got !== expected) { throw new Error(`mismatch: ${got} !== ${expected}`); }\n\
         console.log('SOA_OK:' + got);\n",
    );
    let output = std::process::Command::new("node")
        .arg("-e")
        .arg(&program)
        .output()
        .expect("run node");
    assert!(
        output.status.success(),
        "node execution failed:\nstdout: {}\nstderr: {}\nprogram:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
        program
    );
    assert!(
        String::from_utf8_lossy(&output.stdout).contains("SOA_OK:"),
        "unexpected output: {}",
        String::from_utf8_lossy(&output.stdout)
    );
}

#[test]
fn unrelated_static_vtable_const_and_declined_fn_in_same_crate_do_not_disqualify() {
    let mut f = build_node_fixture();
    let main_func = build_clean_func(&mut f);

    let item_id = ItemId {
        definition: DefinitionId {
            crate_id: 1,
            local_hash: 77,
        },
        instantiation: 1,
    };
    let make_fn_body = |semantic: BodySemantic, result: TypeId| {
        Body::Function(mires_object::jir::semantic::FnBody {
            item: item_id,
            locals: mires_object::index_vec::IndexVec::new(),
            blocks: mires_object::index_vec::IndexVec::new(),
            semantic,
            signature: Signature {
                arguments: vec![],
                result,
                abi: AbiSignature::default(),
            },
        })
    };

    let make_extra = |name: &str, kind: ItemKind, body: Option<Body>| {
        let mut item = make_link_item(name, f.interns.clone(), false);
        item.kind = kind;
        if let Some(body) = body {
            let summary = ItemSummary::synthetic_available(JsName::from(name), Some(body.item()))
                .with_kind(kind);
            item.jir = crate::item::LinkJir::from_decoded(
                summary,
                body,
                crate::jir::origin::OriginTable::empty(StrId(0)),
                std::sync::Arc::new(f.interns.clone()),
            );
        }
        item
    };

    let mut table = BTreeMap::new();
    let mut funcs: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::new();
    let mut repr_bodies: BTreeMap<JsName, ()> = BTreeMap::new();
    let mut live = BTreeSet::new();

    let main_name = JsName::new("main".to_owned());
    table.insert(
        main_name.clone(),
        make_link_item("main", f.interns.clone(), false),
    );
    funcs.insert(main_name.clone(), Ok(main_func));
    live.insert(main_name);

    // Unrelated items sharing the exact same crate-wide `Interns` (which contains `Node`):
    for (nm, kind, body) in [
        (
            "unrelated_static",
            ItemKind::Static,
            Some(Body::Static(mires_object::jir::semantic::StaticBody {
                item: item_id,
                ty: f.t_u32,
                init: ConstTree::Unit,
                mutable: false,
            })),
        ),
        (
            "unrelated_vtable",
            ItemKind::Vtable,
            Some(Body::Vtable(mires_object::jir::semantic::VtableBody {
                item: item_id,
                concrete: f.t_u32,
                trait_ref: None,
                drop_in_place: None,
                size: 4,
                align: std::num::NonZeroU64::new(4).unwrap(),
                methods: vec![],
            })),
        ),
        ("unrelated_const", ItemKind::Const, None),
        ("unrelated_alloc", ItemKind::Alloc, None),
        ("unrelated_import", ItemKind::Import, None),
        (
            "unrelated_declined_fn",
            ItemKind::Fn,
            Some(make_fn_body(BodySemantic::Ordinary, f.t_u32)),
        ),
        (
            "unrelated_repr_body",
            ItemKind::Fn,
            Some(make_fn_body(BodySemantic::Ordinary, f.t_u32)),
        ),
    ] {
        let jn = JsName::new(nm.to_owned());
        table.insert(jn.clone(), make_extra(nm, kind, body));
        if nm == "unrelated_repr_body" {
            repr_bodies.insert(jn.clone(), ());
        }
        live.insert(jn);
    }

    let opts = speed_opts();
    let heap = enabled_heap(Some(f.t_node));
    let p = plan(&table, &funcs, &repr_bodies, &live, &opts, &heap);
    assert!(
        p.layouts.contains_key(&f.t_node),
        "unrelated crate-mates sharing Interns must not disqualify clean Vec<Node>"
    );

    // Now add a `Static` that ACTUALLY holds `Node` -> MUST disqualify!
    let bad_static = JsName::new("node_static".to_owned());
    table.insert(
        bad_static.clone(),
        make_extra(
            "node_static",
            ItemKind::Static,
            Some(Body::Static(mires_object::jir::semantic::StaticBody {
                item: item_id,
                ty: f.t_node,
                init: ConstTree::Unit,
                mutable: false,
            })),
        ),
    );
    live.insert(bad_static);
    let p_bad = plan(&table, &funcs, &repr_bodies, &live, &opts, &heap);
    assert!(
        !p_bad.layouts.contains_key(&f.t_node),
        "static holding Node must disqualify SoA"
    );
}

#[test]
fn oncelock_like_static_does_not_poison_soa_while_exported_or_nonempty_static_does() {
    let mut f = build_node_fixture();
    // `Holder { v: Vec<Node> }`, `MaybeUninit<Holder>` (`crosses_transparent_union`),
    // `OnceLock<Holder> { state: u32, value: MaybeUninit<Holder> }`.
    let s_holder = f.interns.intern_str("Holder");
    let s_v = f.interns.intern_str("v");
    let s_mu = f.interns.intern_str("MaybeUninit");
    let s_oncelock = f.interns.intern_str("OnceLock");
    let s_state = f.interns.intern_str("state");
    let s_value = f.interns.intern_str("value");

    let t_holder = TypeId(700);
    let t_mu_holder = TypeId(701);
    let t_oncelock = TypeId(702);

    let holder_fields = vec![FieldDescriptor {
        key: FieldKey::Name(s_v),
        ty: f.t_vec,
        offset: 0,
    }];
    let mut holder_d = TypeDescriptor {
        id: t_holder,
        name: Some(s_holder),
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 7,
                local_hash: 700,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_holder,
                fields: IndexVec::from(holder_fields),
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(12, std::num::NonZeroU64::new(4).unwrap()),
        js: base_facts(t_holder),
    };
    holder_d.js.is_indirect = true;
    holder_d.js.needs_clone = true;
    f.interns.types.insert(holder_d);

    let mut mu_d = TypeDescriptor {
        id: t_mu_holder,
        name: Some(s_mu),
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 7,
                local_hash: 701,
            },
            args: vec![t_holder],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Union {
                name: s_mu,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Transparent,
                    ty: t_holder,
                    offset: 0,
                }]),
                opaque: false,
            },
        },
        layout: LayoutFacts::sized(12, std::num::NonZeroU64::new(4).unwrap()),
        js: base_facts(t_mu_holder),
    };
    mu_d.js.transparent = Some(TransparentField {
        field: FieldIdx(0),
        ty: t_holder,
    });
    mu_d.js.peeled = t_holder;
    mu_d.js.crosses_transparent_union = true;
    f.interns.types.insert(mu_d);

    let ol_fields = vec![
        FieldDescriptor {
            key: FieldKey::Name(s_state),
            ty: f.t_u32,
            offset: 0,
        },
        FieldDescriptor {
            key: FieldKey::Name(s_value),
            ty: t_mu_holder,
            offset: 4,
        },
    ];
    let mut ol_d = TypeDescriptor {
        id: t_oncelock,
        name: Some(s_oncelock),
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 7,
                local_hash: 702,
            },
            args: vec![t_holder],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_oncelock,
                fields: IndexVec::from(ol_fields),
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(16, std::num::NonZeroU64::new(4).unwrap()),
        js: base_facts(t_oncelock),
    };
    ol_d.js.is_indirect = true;
    f.interns.types.insert(ol_d);

    let main_func = build_clean_func(&mut f);
    let mk_static_item = |name: &str, init: ConstTree, res: TypeId, exported: bool| {
        let mut item = make_link_item(name, f.interns.clone(), exported);
        item.kind = ItemKind::Static;
        let body = Body::Static(mires_object::jir::semantic::StaticBody {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 88,
                },
                instantiation: 1,
            },
            ty: res,
            init,
            mutable: false,
        });
        let summary = ItemSummary::synthetic_available(JsName::from(name), Some(body.item()))
            .with_kind(ItemKind::Static)
            .with_linkage(item.linkage.clone());
        item.jir = crate::item::LinkJir::from_decoded(
            summary,
            body,
            crate::jir::origin::OriginTable::empty(StrId(0)),
            std::sync::Arc::new(f.interns.clone()),
        );
        item
    };

    let opts = speed_opts();
    let heap = enabled_heap(Some(f.t_node));
    let main_name = JsName::new("main".to_owned());
    let ol_name = JsName::new("PATS".to_owned());

    // 1. Non-exported `static PATS: OnceLock<Holder> = OnceLock::new()` (`{ state: 0, value: uninit }`)
    //    MUST NOT poison `Vec<Node>` SoA!
    let mut table = BTreeMap::new();
    let mut funcs = BTreeMap::new();
    let mut live = BTreeSet::new();
    table.insert(
        main_name.clone(),
        make_link_item("main", f.interns.clone(), false),
    );
    funcs.insert(main_name.clone(), Ok(main_func));
    live.insert(main_name);
    table.insert(
        ol_name.clone(),
        mk_static_item(
            "PATS",
            ConstTree::Aggregate(vec![
                ConstTree::Scalar {
                    bits: 0,
                    width: IntWidth::W32,
                },
                ConstTree::Unit,
            ]),
            t_oncelock,
            false,
        ),
    );
    live.insert(ol_name.clone());
    let p_ok = plan(
        &table,
        &funcs,
        &BTreeMap::<JsName, ()>::new(),
        &live,
        &opts,
        &heap,
    );
    assert!(
        p_ok.layouts.contains_key(&f.t_node),
        "non-exported OnceLock<Holder> with uninit MaybeUninit must NOT poison Vec<Node> SoA"
    );

    // 2. Exported `OnceLock<Holder>` static MUST disqualify!
    table.insert(
        ol_name.clone(),
        mk_static_item(
            "PATS",
            ConstTree::Aggregate(vec![
                ConstTree::Scalar {
                    bits: 0,
                    width: IntWidth::W32,
                },
                ConstTree::Unit,
            ]),
            t_oncelock,
            true,
        ),
    );
    let p_exp = plan(
        &table,
        &funcs,
        &BTreeMap::<JsName, ()>::new(),
        &live,
        &opts,
        &heap,
    );
    assert!(
        !p_exp.layouts.contains_key(&f.t_node),
        "exported static mentioning Vec<Node> must disqualify SoA"
    );

    // 3. Non-exported static directly initializing a `Holder { v: Vec<Node> }` with a
    //    non-empty/unknown Vec ConstTree MUST disqualify!
    table.insert(
        ol_name,
        mk_static_item(
            "PATS",
            ConstTree::Aggregate(vec![ConstTree::Aggregate(vec![
                ConstTree::Scalar {
                    bits: 1,
                    width: IntWidth::W32,
                },
                ConstTree::Scalar {
                    bits: 1,
                    width: IntWidth::W32,
                },
            ])]),
            t_holder,
            false,
        ),
    );
    let p_nonempty = plan(
        &table,
        &funcs,
        &BTreeMap::<JsName, ()>::new(),
        &live,
        &opts,
        &heap,
    );
    assert!(
        !p_nonempty.layouts.contains_key(&f.t_node),
        "static holding non-empty Vec<Node> init must disqualify SoA"
    );
}

#[test]
fn broadened_columns_transparent_pattern_char_enums_and_cross_crate_strid_equality() {
    let mut interns_a = Interns::new();
    // Deliberately intern extra padding strings in `interns_b` so every StrId differs!
    let mut interns_b = Interns::new();
    let _ = interns_b.intern_str("pad_0");
    let _ = interns_b.intern_str("pad_1");
    let _ = interns_b.intern_str("pad_2");

    let build_interns = |interns: &mut Interns| {
        let s_state_id = interns.intern_str("StateID");
        let s_f0 = interns.intern_str("_0");
        let s_a = interns.intern_str("A");
        let s_b = interns.intern_str("B");
        let s_el = interns.intern_str("BroadEl");
        let s_sid = interns.intern_str("sid");
        let s_pat = interns.intern_str("pat");
        let s_ch = interns.intern_str("ch");
        let s_num = interns.intern_str("num_e");
        let s_tag = interns.intern_str("tag_e");
        let s_vec = interns.intern_str("Vec");
        let s_buf = interns.intern_str("buf");
        let s_len = interns.intern_str("len");

        let t_u32 = TypeId(1);
        let t_char = TypeId(2);
        let t_pattern = TypeId(3);
        let t_state_id = TypeId(4);
        let t_num_enum = TypeId(5);
        let t_inttag_nonzero = TypeId(6);
        let t_el = TypeId(7);
        let t_vec_el = TypeId(8);
        let t_unit = TypeId(9);

        interns.types.insert(TypeDescriptor {
            id: t_unit,
            name: None,
            kind: TypeKind::Tuple(Vec::new()),
            layout: LayoutFacts::zst(),
            js: base_facts(t_unit),
        });
        interns.types.insert(TypeDescriptor {
            id: t_u32,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: mires_object::jir::types::IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: base_facts(t_u32),
        });
        interns.types.insert(TypeDescriptor {
            id: t_char,
            name: None,
            kind: TypeKind::Char,
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: base_facts(t_char),
        });
        interns.types.insert(TypeDescriptor {
            id: t_pattern,
            name: None,
            kind: TypeKind::Pattern(t_u32),
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: base_facts(t_pattern),
        });
        let mut sid_d = TypeDescriptor {
            id: t_state_id,
            name: Some(s_state_id),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 4,
                    local_hash: 400,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_state_id,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Transparent,
                        ty: t_u32,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: base_facts(t_state_id),
        };
        sid_d.js.transparent = Some(TransparentField {
            field: FieldIdx(0),
            ty: t_u32,
        });
        sid_d.js.peeled = t_u32;
        interns.types.insert(sid_d);

        let mut num_d = TypeDescriptor {
            id: t_num_enum,
            name: Some(s_a),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 4,
                    local_hash: 401,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Enum {
                    variants: IndexVec::from(vec![
                        VariantDescriptor {
                            name: s_a,
                            fields: IndexVec::new(),
                            logical_discr: 0,
                        },
                        VariantDescriptor {
                            name: s_b,
                            fields: IndexVec::new(),
                            logical_discr: 32,
                        },
                    ]),
                    tag_layout: mires_object::jir::types::EnumTagLayout::Direct(IntWidth::W8),
                    result_ok_variant: None,
                    tag_key: None,
                    meta: EnumMeta::default(),
                },
            },
            layout: LayoutFacts::sized(1, std::num::NonZeroU64::MIN),
            js: base_facts(t_num_enum),
        };
        num_d.js.shape = JsShape::Enum(mires_object::jir::types::WireEnumRepr::Number {
            width: IntWidth::W8,
            signed: false,
        });
        interns.types.insert(num_d);

        // Fieldless IntTag whose zero-byte variant is index 1 -> requires `.fill(1)` on zeroed!
        let mut tag_d = TypeDescriptor {
            id: t_inttag_nonzero,
            name: Some(s_b),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 4,
                    local_hash: 402,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Enum {
                    variants: IndexVec::from(vec![
                        VariantDescriptor {
                            name: s_a,
                            fields: IndexVec::new(),
                            logical_discr: 1,
                        },
                        VariantDescriptor {
                            name: s_b,
                            fields: IndexVec::new(),
                            logical_discr: 0,
                        },
                    ]),
                    tag_layout: mires_object::jir::types::EnumTagLayout::Direct(IntWidth::W8),
                    result_ok_variant: None,
                    tag_key: None,
                    meta: EnumMeta::default(),
                },
            },
            layout: LayoutFacts::sized(1, std::num::NonZeroU64::MIN),
            js: base_facts(t_inttag_nonzero),
        };
        tag_d.js.shape =
            JsShape::Enum(mires_object::jir::types::WireEnumRepr::Tag { fieldless: true });
        interns.types.insert(tag_d);
        interns.types.set_specialized_enum_repr(
            t_inttag_nonzero,
            mires_object::jir::types::SpecializedEnumRepr::IntTag { fieldless: true },
        );

        let el_fields = vec![
            FieldDescriptor {
                key: FieldKey::Name(s_sid),
                ty: t_state_id,
                offset: 0,
            },
            FieldDescriptor {
                key: FieldKey::Name(s_pat),
                ty: t_pattern,
                offset: 4,
            },
            FieldDescriptor {
                key: FieldKey::Name(s_ch),
                ty: t_char,
                offset: 8,
            },
            FieldDescriptor {
                key: FieldKey::Name(s_num),
                ty: t_num_enum,
                offset: 12,
            },
            FieldDescriptor {
                key: FieldKey::Name(s_tag),
                ty: t_inttag_nonzero,
                offset: 13,
            },
        ];
        let mut el_d = TypeDescriptor {
            id: t_el,
            name: Some(s_el),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 4,
                    local_hash: 403,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_el,
                    fields: IndexVec::from(el_fields),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(16, std::num::NonZeroU64::new(4).unwrap()),
            js: base_facts(t_el),
        };
        el_d.js.is_indirect = true;
        el_d.js.needs_clone = true;
        interns.types.insert(el_d);

        let vec_fields = vec![
            FieldDescriptor {
                key: FieldKey::Name(s_buf),
                ty: t_u32,
                offset: 0,
            },
            FieldDescriptor {
                key: FieldKey::Name(s_len),
                ty: t_u32,
                offset: 4,
            },
        ];
        let mut vec_d = TypeDescriptor {
            id: t_vec_el,
            name: Some(s_vec),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 4,
                    local_hash: 404,
                },
                args: vec![t_el],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_vec,
                    fields: IndexVec::from(vec_fields),
                    meta: StructMeta {
                        candidate: StructCandidate::Vec(HeapAllocator::Global),
                        ..StructMeta::default()
                    },
                },
            },
            layout: LayoutFacts::sized(12, std::num::NonZeroU64::new(4).unwrap()),
            js: base_facts(t_vec_el),
        };
        vec_d.js.is_indirect = true;
        vec_d.js.needs_clone = true;
        let _ = s_f0;
        interns.types.insert(vec_d);
        (t_el, t_vec_el, t_unit)
    };

    let (t_el, t_vec_el, _t_unit) = build_interns(&mut interns_a);
    let _ = build_interns(&mut interns_b);

    let mk_vec_fn = |hash: u64, interns: &mut Interns| {
        let s_new = interns.intern_str("vec_new");
        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: hash,
                },
                instantiation: 1,
            },
            Signature {
                arguments: Vec::new(),
                result: t_vec_el,
                abi: AbiSignature::default(),
            },
        );
        let e = RBlockId(0);
        let v = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 2,
                            local_hash: 1,
                        },
                        instantiation: 1,
                    },
                    link_name: s_new,
                },
                args: Vec::new(),
                track_caller: crate::jir::origin::CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::NativeVecNew),
            },
            t_vec_el,
            OriginId(0),
        );
        b.terminate(e, RTerm::Return(Some(v)));
        b.finish()
    };

    let fn_a = mk_vec_fn(1, &mut interns_a);
    let fn_b = mk_vec_fn(2, &mut interns_b);

    let mut table = BTreeMap::new();
    let mut funcs = BTreeMap::new();
    let mut live = BTreeSet::new();
    for (nm, ins, func) in [("crate_a", interns_a, fn_a), ("crate_b", interns_b, fn_b)] {
        let jn = JsName::new(nm.to_owned());
        table.insert(jn.clone(), make_link_item(nm, ins, false));
        funcs.insert(jn.clone(), Ok(func));
        live.insert(jn);
    }

    let opts = speed_opts();
    let heap = enabled_heap(None);
    let p = plan(
        &table,
        &funcs,
        &BTreeMap::<JsName, ()>::new(),
        &live,
        &opts,
        &heap,
    );
    let layout = p.layouts.get(&t_el).expect(
        "BroadEl with transparent/pattern/char/Number/IntTag columns must survive across crates with distinct StrIds",
    );
    let scalars: Vec<SoaScalar> = layout.fields.iter().map(|f| f.scalar).collect();
    assert_eq!(
        scalars,
        vec![
            SoaScalar::U32,
            SoaScalar::U32,
            SoaScalar::U32,
            SoaScalar::U8,
            SoaScalar::U8,
        ]
    );
    assert_eq!(layout.fields[SoaColIdx(4)].non_zero_zeroed, Some(1));

    // Verify the synthesized zeroed helper fills column f4 with 1!
    let refs: BTreeSet<JsName> = p.all_helper_names().into_iter().collect();
    let helpers = crate::lower::js::soa::needed_helper_items(&p, &refs, &BTreeSet::new());
    let zeroed_js = helpers
        .iter()
        .find(|h| h.name == layout.zeroed_name)
        .expect("zeroed helper")
        .js
        .clone();
    assert!(
        zeroed_js.contains("f4.fill(1)"),
        "zeroed SoA helper must fill non-zero-zeroed IntTag column with 1:\n{zeroed_js}"
    );
}

#[test]
fn nested_flat_struct_flattening_lowers_and_executes_zero_alloc_in_node() {
    let mut interns = Interns::new();
    let s_tok = interns.intern_str("Token");
    let s_kind = interns.intern_str("kind");
    let s_span = interns.intern_str("span");
    let s_span_ty = interns.intern_str("Span");
    let s_start = interns.intern_str("start");
    let s_end = interns.intern_str("end");
    let s_vec = interns.intern_str("Vec");
    let s_buf = interns.intern_str("buf");
    let s_len = interns.intern_str("len");
    let s_new = interns.intern_str("vec_new");
    let s_push = interns.intern_str("vec_push");
    let s_as_mut_slice = interns.intern_str("vec_as_mut_slice");

    let t_unit = TypeId(1);
    let t_u8 = TypeId(2);
    let t_u32 = TypeId(3);
    let t_span = TypeId(4);
    let t_tok = TypeId(5);
    let t_vec_tok = TypeId(6);
    let t_mut_vec_tok = TypeId(7);
    let t_slice_tok = TypeId(8);
    let t_ref_slice_tok = TypeId(9);
    let t_mut_slice_tok = TypeId(10);
    let t_ref_tok = TypeId(11);
    let t_mut_span = TypeId(12);
    let t_arr0_tok = TypeId(13);
    let t_ref_arr0_tok = TypeId(14);
    let t_ref_u32 = TypeId(15);

    let mk_prim = |id: TypeId, kind: TypeKind, size: u64| {
        let mut js = base_facts(id);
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
    };
    interns
        .types
        .insert(mk_prim(t_unit, TypeKind::Tuple(Vec::new()), 0));
    interns.types.insert(mk_prim(
        t_u8,
        TypeKind::Integer {
            signed: false,
            width: mires_object::jir::types::IntWidth::W8,
        },
        1,
    ));
    interns.types.insert(mk_prim(
        t_u32,
        TypeKind::Integer {
            signed: false,
            width: mires_object::jir::types::IntWidth::W32,
        },
        4,
    ));

    let span_fields = vec![
        FieldDescriptor {
            key: FieldKey::Name(s_start),
            ty: t_u32,
            offset: 0,
        },
        FieldDescriptor {
            key: FieldKey::Name(s_end),
            ty: t_u32,
            offset: 4,
        },
    ];
    let mut span_d = TypeDescriptor {
        id: t_span,
        name: Some(s_span_ty),
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 5,
                local_hash: 500,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_span_ty,
                fields: IndexVec::from(span_fields),
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
        js: base_facts(t_span),
    };
    span_d.js.is_indirect = true;
    span_d.js.needs_clone = true;
    interns.types.insert(span_d);

    let tok_fields = vec![
        FieldDescriptor {
            key: FieldKey::Name(s_kind),
            ty: t_u8,
            offset: 0,
        },
        FieldDescriptor {
            key: FieldKey::Name(s_span),
            ty: t_span,
            offset: 4,
        },
    ];
    let mut tok_d = TypeDescriptor {
        id: t_tok,
        name: Some(s_tok),
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 5,
                local_hash: 501,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_tok,
                fields: IndexVec::from(tok_fields),
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(12, std::num::NonZeroU64::new(4).unwrap()),
        js: base_facts(t_tok),
    };
    tok_d.js.is_indirect = true;
    tok_d.js.needs_clone = true;
    interns.types.insert(tok_d);

    let vec_fields = vec![
        FieldDescriptor {
            key: FieldKey::Name(s_buf),
            ty: t_u32,
            offset: 0,
        },
        FieldDescriptor {
            key: FieldKey::Name(s_len),
            ty: t_u32,
            offset: 4,
        },
    ];
    let mut vec_d = TypeDescriptor {
        id: t_vec_tok,
        name: Some(s_vec),
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 5,
                local_hash: 502,
            },
            args: vec![t_tok],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_vec,
                fields: IndexVec::from(vec_fields),
                meta: StructMeta {
                    candidate: StructCandidate::Vec(HeapAllocator::Global),
                    ..StructMeta::default()
                },
            },
        },
        layout: LayoutFacts::sized(12, std::num::NonZeroU64::new(4).unwrap()),
        js: base_facts(t_vec_tok),
    };
    vec_d.js.is_indirect = true;
    vec_d.js.needs_clone = true;
    interns.types.insert(vec_d);

    let mk_ref = |id: TypeId, pointee: TypeId, mutable: bool, form: PointerForm, size: u64| {
        let mut d = TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Reference { pointee, mutable },
            layout: LayoutFacts::sized(size, std::num::NonZeroU64::new(4).unwrap()),
            js: base_facts(id),
        };
        d.js.shape = JsShape::Pointer(form);
        d
    };
    interns
        .types
        .insert(mk_ref(t_mut_vec_tok, t_vec_tok, true, PointerForm::Thin, 4));
    interns.types.insert(TypeDescriptor {
        id: t_slice_tok,
        name: None,
        kind: TypeKind::Slice(t_tok),
        layout: LayoutFacts::unsized_layout(0, std::num::NonZeroU64::new(4).unwrap()),
        js: base_facts(t_slice_tok),
    });
    interns.types.insert(mk_ref(
        t_ref_slice_tok,
        t_slice_tok,
        false,
        PointerForm::FatSlice,
        8,
    ));
    interns.types.insert(mk_ref(
        t_mut_slice_tok,
        t_slice_tok,
        true,
        PointerForm::FatSlice,
        8,
    ));
    interns
        .types
        .insert(mk_ref(t_ref_tok, t_tok, false, PointerForm::Thin, 4));
    interns
        .types
        .insert(mk_ref(t_mut_span, t_span, true, PointerForm::Thin, 4));
    interns.types.insert(TypeDescriptor {
        id: t_arr0_tok,
        name: None,
        kind: TypeKind::Array {
            element: t_tok,
            length: 0,
        },
        layout: LayoutFacts::sized(0, std::num::NonZeroU64::new(4).unwrap()),
        js: base_facts(t_arr0_tok),
    });
    interns.types.insert(mk_ref(
        t_ref_arr0_tok,
        t_arr0_tok,
        false,
        PointerForm::Thin,
        4,
    ));
    interns
        .types
        .insert(mk_ref(t_ref_u32, t_u32, false, PointerForm::Slot, 4));

    // Build function:
    //   let mut v = Vec::new();
    //   v.push(Token { kind: 32, span: Span { start: 10, end: 25 } });
    //   let sp: &mut Span = &mut v.as_mut_slice()[0].span;
    //   *sp = Span { start: 12, end: 99 };
    //   let tok_ref: &Token = &v.as_mut_slice()[0];
    //   let k = (*tok_ref).kind as u32;        // inlined Deref + Field(0) -> direct f0 read!
    //   let st = (*tok_ref).span.start;        // inlined Deref + Field(1) + Field(0) -> direct f1 read!
    //   let whole_span: Span = (*tok_ref).span; // materializes ONLY { start, end }!
    //   let _empty: &[Token] = &[Token; 0] as &[Token]; // Drain::drop empty slice coercion!
    //   return k + st + whole_span.end;        // 32 + 12 + 99 = 143
    let mut b = FuncBuilder::new(
        ItemId {
            definition: DefinitionId {
                crate_id: 5,
                local_hash: 600,
            },
            instantiation: 1,
        },
        Signature {
            arguments: Vec::new(),
            result: t_u32,
            abi: AbiSignature::default(),
        },
    );
    let e = RBlockId(0);
    let cell_v = b.cell(t_vec_tok, false, OriginId(0));
    b.effect(e, OpKind::CellAlloc(cell_v), OriginId(0));
    let v_new = b.op(
        e,
        OpKind::Call {
            callee: RCallee::Direct {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id: 2,
                        local_hash: 1,
                    },
                    instantiation: 1,
                },
                link_name: s_new,
            },
            args: Vec::new(),
            track_caller: crate::jir::origin::CallerLocation::None,
            semantic: CallSemantic::Standard(StandardOperation::NativeVecNew),
        },
        t_vec_tok,
        OriginId(0),
    );
    b.effect(
        e,
        OpKind::CellStore {
            cell: cell_v,
            v: v_new,
        },
        OriginId(0),
    );
    let c_32 = b.op(
        e,
        OpKind::Const(ConstTree::Scalar {
            bits: 32,
            width: IntWidth::W8,
        }),
        t_u8,
        OriginId(0),
    );
    let c_10 = b.op(
        e,
        OpKind::Const(ConstTree::Scalar {
            bits: 10,
            width: IntWidth::W32,
        }),
        t_u32,
        OriginId(0),
    );
    let c_25 = b.op(
        e,
        OpKind::Const(ConstTree::Scalar {
            bits: 25,
            width: IntWidth::W32,
        }),
        t_u32,
        OriginId(0),
    );
    let span_lit = b.op(
        e,
        OpKind::Aggregate {
            ty: t_span,
            variant: 0,
            active_field: None,
            fields: vec![c_10, c_25],
        },
        t_span,
        OriginId(0),
    );
    let tok_lit = b.op(
        e,
        OpKind::Aggregate {
            ty: t_tok,
            variant: 0,
            active_field: None,
            fields: vec![c_32, span_lit],
        },
        t_tok,
        OriginId(0),
    );
    let v_ref1 = b.op(
        e,
        OpKind::BorrowView {
            root: Root::Cell(cell_v),
            path: Vec::new(),
            mutable: true,
        },
        t_mut_vec_tok,
        OriginId(0),
    );
    b.effect(
        e,
        OpKind::Call {
            callee: RCallee::Direct {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id: 2,
                        local_hash: 2,
                    },
                    instantiation: 1,
                },
                link_name: s_push,
            },
            args: vec![v_ref1, tok_lit],
            track_caller: crate::jir::origin::CallerLocation::None,
            semantic: CallSemantic::Standard(StandardOperation::NativeVecPush),
        },
        OriginId(0),
    );
    let v_ref2 = b.op(
        e,
        OpKind::BorrowView {
            root: Root::Cell(cell_v),
            path: Vec::new(),
            mutable: true,
        },
        t_mut_vec_tok,
        OriginId(0),
    );
    let slice_m = b.op(
        e,
        OpKind::Call {
            callee: RCallee::Direct {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id: 2,
                        local_hash: 3,
                    },
                    instantiation: 1,
                },
                link_name: s_as_mut_slice,
            },
            args: vec![v_ref2],
            track_caller: crate::jir::origin::CallerLocation::None,
            semantic: CallSemantic::Standard(StandardOperation::NativeVecAsMutSlice),
        },
        t_mut_slice_tok,
        OriginId(0),
    );
    let c_0 = b.op(
        e,
        OpKind::Const(ConstTree::Scalar {
            bits: 0,
            width: IntWidth::W32,
        }),
        t_u32,
        OriginId(0),
    );
    // Local scalarized `&mut slice[0].span`, overwritten via whole sub-struct write.
    let sp_ref = b.op(
        e,
        OpKind::BorrowView {
            root: Root::Value(slice_m),
            path: vec![
                Proj::Deref,
                Proj::Index(c_0),
                Proj::Field {
                    field: 1,
                    ty: t_span,
                },
            ],
            mutable: true,
        },
        t_mut_span,
        OriginId(0),
    );
    let c_12 = b.op(
        e,
        OpKind::Const(ConstTree::Scalar {
            bits: 12,
            width: IntWidth::W32,
        }),
        t_u32,
        OriginId(0),
    );
    let c_99 = b.op(
        e,
        OpKind::Const(ConstTree::Scalar {
            bits: 99,
            width: IntWidth::W32,
        }),
        t_u32,
        OriginId(0),
    );
    let span_new = b.op(
        e,
        OpKind::Aggregate {
            ty: t_span,
            variant: 0,
            active_field: None,
            fields: vec![c_12, c_99],
        },
        t_span,
        OriginId(0),
    );
    b.effect(
        e,
        OpKind::StoreThrough {
            ptr: sp_ref,
            v: span_new,
        },
        OriginId(0),
    );

    // Borrow `&slice[0]` and read via inlined Deref + Field chains!
    let tok_ref = b.op(
        e,
        OpKind::BorrowView {
            root: Root::Value(slice_m),
            path: vec![Proj::Deref, Proj::Index(c_0)],
            mutable: false,
        },
        t_ref_tok,
        OriginId(0),
    );
    let d1 = b.op(e, OpKind::Deref(tok_ref), t_tok, OriginId(0));
    let k_u8 = b.op(
        e,
        OpKind::Field {
            base: d1,
            variant: None,
            field: 0,
        },
        t_u8,
        OriginId(0),
    );
    let k_u32 = b.op(
        e,
        OpKind::Cast {
            kind: CastKind::IntToInt,
            v: k_u8,
            from: t_u8,
            to: t_u32,
        },
        t_u32,
        OriginId(0),
    );
    let d2 = b.op(e, OpKind::Deref(tok_ref), t_tok, OriginId(0));
    let sp_inlined = b.op(
        e,
        OpKind::Field {
            base: d2,
            variant: None,
            field: 1,
        },
        t_span,
        OriginId(0),
    );
    let st_u32 = b.op(
        e,
        OpKind::Field {
            base: sp_inlined,
            variant: None,
            field: 0,
        },
        t_u32,
        OriginId(0),
    );
    let d3 = b.op(e, OpKind::Deref(tok_ref), t_tok, OriginId(0));
    let whole_span = b.op(
        e,
        OpKind::Field {
            base: d3,
            variant: None,
            field: 1,
        },
        t_span,
        OriginId(0),
    );
    let end_u32 = b.op(
        e,
        OpKind::Field {
            base: whole_span,
            variant: None,
            field: 1,
        },
        t_u32,
        OriginId(0),
    );

    // Also test `&[Token; 0] -> &[Token]` empty slice coercion (`Drain::drop` pattern).
    let arr0_ref = b.op(
        e,
        OpKind::Const(ConstTree::Reference(Box::new(ConstTree::Aggregate(
            Vec::new(),
        )))),
        t_ref_arr0_tok,
        OriginId(0),
    );
    let _empty_slice = b.op(
        e,
        OpKind::Cast {
            kind: CastKind::PointerCoercion,
            v: arr0_ref,
            from: t_ref_arr0_tok,
            to: t_ref_slice_tok,
        },
        t_ref_slice_tok,
        OriginId(0),
    );

    let sum1 = b.op(
        e,
        OpKind::Binary {
            op: crate::jir::semantic::BinaryOp::Add,
            l: k_u32,
            r: st_u32,
            ty: t_u32,
        },
        t_u32,
        OriginId(0),
    );
    let sum2 = b.op(
        e,
        OpKind::Binary {
            op: crate::jir::semantic::BinaryOp::Add,
            l: sum1,
            r: end_u32,
            ty: t_u32,
        },
        t_u32,
        OriginId(0),
    );
    b.terminate(e, RTerm::Return(Some(sum2)));
    let func = b.finish();

    let mut table = BTreeMap::new();
    let mut funcs = BTreeMap::new();
    let mut live = BTreeSet::new();
    let main_name = JsName::new("run_nested_soa".to_owned());
    table.insert(
        main_name.clone(),
        make_link_item("run_nested_soa", interns.clone(), false),
    );
    funcs.insert(main_name.clone(), Ok(func.clone()));
    live.insert(main_name);

    let opts = speed_opts();
    let heap = enabled_heap(None);
    let soa = plan(
        &table,
        &funcs,
        &BTreeMap::<JsName, ()>::new(),
        &live,
        &opts,
        &heap,
    );
    let layout = soa
        .layouts
        .get(&t_tok)
        .expect("Token with nested flat Span must select 3-column SoA");
    assert_eq!(layout.fields.len(), 3);
    assert_eq!(layout.fields[SoaColIdx(0)].field_path, vec![0]);
    assert_eq!(layout.fields[SoaColIdx(1)].field_path, vec![1, 0]);
    assert_eq!(layout.fields[SoaColIdx(2)].field_path, vec![1, 1]);
    assert!(soa.contains_sub_agg(&interns.types, t_span));

    // Lower to JS and execute in Node!
    let plan_fn = crate::lower::fuse::plan_raw(&func, None, &interns.types, &interns, &opts);
    let structured =
        crate::lower::structure::structure_raw(&func, &plan_fn, &interns.types).expect("structure");
    let summary = mires_object::jir::summary::ItemSummary::synthetic_available(
        JsName::from("run_nested_soa"),
        None,
    );
    let plans = crate::lower::WholeProgramPlans {
        heap: &heap,
        soa: Some(&soa),
        ..crate::lower::WholeProgramPlans::default()
    };
    let mut cx = crate::lower::js::JsCx::for_test(
        &func,
        &plan_fn,
        &interns.types,
        &interns,
        &opts,
        &summary,
        crate::lower::js::TestLowerConfig {
            plans: &plans,
            ..crate::lower::js::TestLowerConfig::default()
        },
    );
    let (body, _tmps) = crate::lower::js::emit::emit(&mut cx, structured.region).expect("emit");
    let mut prelude = Vec::new();
    for v in &plan_fn.declared_order {
        if let Some(n) = plan_fn.names.get(v) {
            prelude.push(mires_jsast::jsast::Stmt::Let(n.clone(), None));
        }
    }
    for n in plan_fn.cell_names.values() {
        prelude.push(mires_jsast::jsast::Stmt::Let(n.clone(), None));
    }
    for n in cx.temps() {
        prelude.push(mires_jsast::jsast::Stmt::Let(n, None));
    }
    prelude.extend(body);
    let decl = mires_jsast::jsast::function("run_nested_soa".to_owned(), Vec::new(), prelude);
    let js_fn = mires_jsast::jsast::stmt_to_string(&decl);

    assert!(
        !js_fn.contains("kind:"),
        "nested SoA push & field reads must NEVER materialize a full Token object:\n{js_fn}"
    );
    assert!(
        !js_fn.contains("start:"),
        "nested SoA push, direct span.start read, and inlined span.end read must allocate ZERO Span objects:\n{js_fn}"
    );

    let refs: BTreeSet<JsName> = soa.all_helper_names().into_iter().collect();
    let helpers = crate::lower::js::soa::needed_helper_items(&soa, &refs, &BTreeSet::new());
    let mut program = String::from("const __rt = { js_abort(m) { throw new Error(m); } };\n");
    for h in &helpers {
        program.push_str(&h.js);
    }
    program.push_str(&js_fn);
    program.push_str(
        "\nconst got = run_nested_soa();\n\
         if (got !== 143) { throw new Error(`expected 143, got ${got}`); }\n\
         console.log('NESTED_SOA_OK:' + got);\n",
    );
    let output = std::process::Command::new("node")
        .arg("-e")
        .arg(&program)
        .output()
        .expect("run node");
    assert!(
        output.status.success()
            && String::from_utf8_lossy(&output.stdout).contains("NESTED_SOA_OK:143"),
        "node execution failed:\nstdout: {}\nstderr: {}\nprogram:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
        program
    );
}

#[test]
fn nested_flat_struct_fails_closed_on_escaping_sub_borrow_depth_and_column_limit() {
    // 1. Escaping `&mut tokens[0].span` passed to a function call must disqualify `Token`!
    let mut interns = Interns::new();
    let s_tok = interns.intern_str("Token");
    let s_kind = interns.intern_str("kind");
    let s_span = interns.intern_str("span");
    let s_span_ty = interns.intern_str("Span");
    let s_start = interns.intern_str("start");
    let s_end = interns.intern_str("end");
    let s_vec = interns.intern_str("Vec");
    let s_buf = interns.intern_str("buf");
    let s_len = interns.intern_str("len");
    let s_sink = interns.intern_str("sink_span");

    let t_unit = TypeId(1);
    let t_u8 = TypeId(2);
    let t_u32 = TypeId(3);
    let t_span = TypeId(4);
    let t_tok = TypeId(5);
    let t_vec_tok = TypeId(6);
    let t_slice_tok = TypeId(7);
    let t_mut_slice_tok = TypeId(8);
    let t_mut_span = TypeId(9);

    for (id, kind, size) in [
        (t_unit, TypeKind::Tuple(Vec::new()), 0u64),
        (
            t_u8,
            TypeKind::Integer {
                signed: false,
                width: mires_object::jir::types::IntWidth::W8,
            },
            1,
        ),
        (
            t_u32,
            TypeKind::Integer {
                signed: false,
                width: mires_object::jir::types::IntWidth::W32,
            },
            4,
        ),
    ] {
        interns.types.insert(TypeDescriptor {
            id,
            name: None,
            kind,
            layout: LayoutFacts::sized(size, std::num::NonZeroU64::new(size.max(1)).unwrap()),
            js: base_facts(id),
        });
    }
    let mk_struct =
        |id: TypeId, hash: u64, name: StrId, fields: Vec<FieldDescriptor>, size: u64| {
            let mut d = TypeDescriptor {
                id,
                name: Some(name),
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 6,
                        local_hash: hash,
                    },
                    args: Vec::new(),
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name,
                        fields: IndexVec::from(fields),
                        meta: StructMeta::default(),
                    },
                },
                layout: LayoutFacts::sized(size, std::num::NonZeroU64::new(4).unwrap()),
                js: base_facts(id),
            };
            d.js.is_indirect = true;
            d.js.needs_clone = true;
            d
        };
    interns.types.insert(mk_struct(
        t_span,
        601,
        s_span_ty,
        vec![
            FieldDescriptor {
                key: FieldKey::Name(s_start),
                ty: t_u32,
                offset: 0,
            },
            FieldDescriptor {
                key: FieldKey::Name(s_end),
                ty: t_u32,
                offset: 4,
            },
        ],
        8,
    ));
    interns.types.insert(mk_struct(
        t_tok,
        602,
        s_tok,
        vec![
            FieldDescriptor {
                key: FieldKey::Name(s_kind),
                ty: t_u8,
                offset: 0,
            },
            FieldDescriptor {
                key: FieldKey::Name(s_span),
                ty: t_span,
                offset: 4,
            },
        ],
        12,
    ));
    let mut vec_d = mk_struct(
        t_vec_tok,
        603,
        s_vec,
        vec![
            FieldDescriptor {
                key: FieldKey::Name(s_buf),
                ty: t_u32,
                offset: 0,
            },
            FieldDescriptor {
                key: FieldKey::Name(s_len),
                ty: t_u32,
                offset: 4,
            },
        ],
        12,
    );
    if let TypeKind::Adt { args, .. } = &mut vec_d.kind {
        *args = vec![t_tok];
    }
    vec_d.struct_meta_mut().unwrap().candidate = StructCandidate::Vec(HeapAllocator::Global);
    interns.types.insert(vec_d);
    interns.types.insert(TypeDescriptor {
        id: t_slice_tok,
        name: None,
        kind: TypeKind::Slice(t_tok),
        layout: LayoutFacts::unsized_layout(0, std::num::NonZeroU64::new(4).unwrap()),
        js: base_facts(t_slice_tok),
    });
    let mut ms_d = TypeDescriptor {
        id: t_mut_slice_tok,
        name: None,
        kind: TypeKind::Reference {
            pointee: t_slice_tok,
            mutable: true,
        },
        layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
        js: base_facts(t_mut_slice_tok),
    };
    ms_d.js.shape = JsShape::Pointer(PointerForm::FatSlice);
    interns.types.insert(ms_d);
    let mut msp_d = TypeDescriptor {
        id: t_mut_span,
        name: None,
        kind: TypeKind::Reference {
            pointee: t_span,
            mutable: true,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: base_facts(t_mut_span),
    };
    msp_d.js.shape = JsShape::Pointer(PointerForm::Thin);
    interns.types.insert(msp_d);

    // `escape_fn(s: &mut [Token], _v: Vec<Token>) { sink_span(&mut s[0].span); }`
    let mut b = FuncBuilder::new(
        ItemId {
            definition: DefinitionId {
                crate_id: 6,
                local_hash: 610,
            },
            instantiation: 1,
        },
        Signature {
            arguments: vec![t_mut_slice_tok, t_vec_tok],
            result: t_unit,
            abi: AbiSignature::default(),
        },
    );
    let e = RBlockId(0);
    let p_slice = b.param(t_mut_slice_tok, OriginId(0));
    let _p_vec = b.param(t_vec_tok, OriginId(0));
    let c_0 = b.op(
        e,
        OpKind::Const(ConstTree::Scalar {
            bits: 0,
            width: IntWidth::W32,
        }),
        t_u32,
        OriginId(0),
    );
    let sub_ref = b.op(
        e,
        OpKind::BorrowView {
            root: Root::Value(p_slice),
            path: vec![
                Proj::Deref,
                Proj::Index(c_0),
                Proj::Field {
                    field: 1,
                    ty: t_span,
                },
            ],
            mutable: true,
        },
        t_mut_span,
        OriginId(0),
    );
    b.effect(
        e,
        OpKind::Call {
            callee: RCallee::Direct {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id: 6,
                        local_hash: 611,
                    },
                    instantiation: 1,
                },
                link_name: s_sink,
            },
            args: vec![sub_ref],
            track_caller: crate::jir::origin::CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        },
        OriginId(0),
    );
    b.terminate(e, RTerm::Return(None));
    let escape_fn = b.finish();

    // `sink_span(_: &mut Span) {}`
    let mut sb = FuncBuilder::new(
        ItemId {
            definition: DefinitionId {
                crate_id: 6,
                local_hash: 611,
            },
            instantiation: 1,
        },
        Signature {
            arguments: vec![t_mut_span],
            result: t_unit,
            abi: AbiSignature::default(),
        },
    );
    let _sp = sb.param(t_mut_span, OriginId(0));
    sb.terminate(RBlockId(0), RTerm::Return(None));
    let sink_fn = sb.finish();

    let mut table = BTreeMap::new();
    let mut funcs = BTreeMap::new();
    let mut live = BTreeSet::new();
    for (nm, func) in [("escape_fn", escape_fn), ("sink_span", sink_fn)] {
        let jn = JsName::new(nm.to_owned());
        table.insert(jn.clone(), make_link_item(nm, interns.clone(), false));
        funcs.insert(jn.clone(), Ok(func));
        live.insert(jn);
    }
    let opts = speed_opts();
    let heap = enabled_heap(None);
    let p = plan(
        &table,
        &funcs,
        &BTreeMap::<JsName, ()>::new(),
        &live,
        &opts,
        &heap,
    );
    assert!(
        !p.layouts.contains_key(&t_tok),
        "escaping &mut tokens[0].span to a call must disqualify Token SoA"
    );

    // 2. Depth > MAX_SOA_DEPTH (depth 3 nesting: L0 -> L1 -> L2 -> L3) must be rejected.
    let s_l = interns.intern_str("L");
    let t_l3 = TypeId(70);
    let t_l2 = TypeId(71);
    let t_l1 = TypeId(72);
    let t_l0 = TypeId(73);
    interns.types.insert(mk_struct(
        t_l3,
        703,
        s_l,
        vec![
            FieldDescriptor {
                key: FieldKey::Name(s_start),
                ty: t_u32,
                offset: 0,
            },
            FieldDescriptor {
                key: FieldKey::Name(s_end),
                ty: t_u32,
                offset: 4,
            },
        ],
        8,
    ));
    interns.types.insert(mk_struct(
        t_l2,
        702,
        s_l,
        vec![FieldDescriptor {
            key: FieldKey::Name(s_span),
            ty: t_l3,
            offset: 0,
        }],
        8,
    ));
    interns.types.insert(mk_struct(
        t_l1,
        701,
        s_l,
        vec![FieldDescriptor {
            key: FieldKey::Name(s_span),
            ty: t_l2,
            offset: 0,
        }],
        8,
    ));
    interns.types.insert(mk_struct(
        t_l0,
        700,
        s_l,
        vec![FieldDescriptor {
            key: FieldKey::Name(s_span),
            ty: t_l1,
            offset: 0,
        }],
        8,
    ));
    assert!(
        extract_candidate_shape(&interns.types, &interns, t_l0, &heap).is_none(),
        "nesting depth exceeding MAX_SOA_DEPTH must be rejected"
    );

    // 3. Total flattened columns > MAX_SOA_FIELDS (7 * Span = 14 cols > 12) must be rejected.
    let t_wide = TypeId(74);
    let wide_fields: Vec<FieldDescriptor> = (0..7)
        .map(|i| {
            let nm = interns.intern_str(&format!("s{i}"));
            FieldDescriptor {
                key: FieldKey::Name(nm),
                ty: t_span,
                offset: i * 8,
            }
        })
        .collect();
    interns
        .types
        .insert(mk_struct(t_wide, 704, s_l, wide_fields, 56));
    assert!(
        extract_candidate_shape(&interns.types, &interns, t_wide, &heap).is_none(),
        "flattened column count > MAX_SOA_FIELDS must be rejected"
    );
}

#[test]
fn non_intercepted_standard_vec_call_delegates_to_audited_callee_body() {
    let mut f = build_node_fixture();
    let s_with_cap = f.interns.intern_str("alloc$vec$with_capacity");
    let s_native_with_cap = f.interns.intern_str("mires_vec_with_capacity");
    let s_typed_alloc = f.interns.intern_str("mires_typed_alloc");

    // Caller invokes `alloc$vec$with_capacity` tagged `Standard(VecWithCapacity)` (not intercepted).
    let mut b_caller = FuncBuilder::new(
        ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 10,
            },
            instantiation: 0,
        },
        Signature {
            arguments: vec![f.t_u32],
            result: f.t_unit,
            abi: AbiSignature {
                parameters: 1,
                ..AbiSignature::default()
            },
        },
    );
    let cap_in = b_caller.param(f.t_u32, OriginId(0));
    let _v = b_caller.op(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id: 2,
                        local_hash: 10,
                    },
                    instantiation: 0,
                },
                link_name: s_with_cap,
            },
            args: vec![cap_in],
            track_caller: crate::jir::CallerLocation::None,
            semantic: CallSemantic::Standard(StandardOperation::VecWithCapacity),
        },
        f.t_vec,
        OriginId(0),
    );
    b_caller.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
    let caller_fn = b_caller.finish();

    // Safe callee body: calls `NativeVecWithCapacity`.
    let mut b_safe = FuncBuilder::new(
        ItemId {
            definition: DefinitionId {
                crate_id: 2,
                local_hash: 10,
            },
            instantiation: 0,
        },
        Signature {
            arguments: vec![f.t_u32],
            result: f.t_vec,
            abi: AbiSignature {
                parameters: 1,
                ..AbiSignature::default()
            },
        },
    );
    let cap_p = b_safe.param(f.t_u32, OriginId(0));
    let vec_res = b_safe.op(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id: 3,
                        local_hash: 1,
                    },
                    instantiation: 0,
                },
                link_name: s_native_with_cap,
            },
            args: vec![cap_p],
            track_caller: crate::jir::CallerLocation::None,
            semantic: CallSemantic::Standard(StandardOperation::NativeVecWithCapacity),
        },
        f.t_vec,
        OriginId(0),
    );
    b_safe.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(vec_res)));
    let safe_callee = b_safe.finish();

    let caller_name = JsName::new("caller".to_owned());
    let callee_name = JsName::new("alloc$vec$with_capacity".to_owned());

    let mut table = BTreeMap::new();
    let mut caller_item = make_link_item("caller", f.interns.clone(), true);
    caller_item.refs.insert(callee_name.clone());
    table.insert(caller_name.clone(), caller_item);
    table.insert(
        callee_name.clone(),
        make_link_item("alloc$vec$with_capacity", f.interns.clone(), false),
    );

    let live: BTreeSet<JsName> = [caller_name.clone(), callee_name.clone()].into();
    let empty_repr: BTreeMap<JsName, ()> = BTreeMap::new();
    let heap = enabled_heap(None);
    let opts = speed_opts();

    // 1. Safe callee in `live` + `funcs`: `Node` survives Phase 2 SoA audit.
    let mut funcs = BTreeMap::new();
    funcs.insert(caller_name.clone(), Ok(caller_fn));
    funcs.insert(callee_name.clone(), Ok(safe_callee));
    let soa_ok = plan(&table, &funcs, &empty_repr, &live, &opts, &heap);
    assert!(
        soa_ok.get(&f.interns.types, f.t_node).is_some(),
        "non-intercepted Standard(VecWithCapacity) with SoA-safe callee body must qualify for SoA"
    );

    // 2. Unsafe callee body (e.g. calls `TypedAlloc` mentioning `Vec<Node>`): must disqualify.
    let mut b_unsafe = FuncBuilder::new(
        ItemId {
            definition: DefinitionId {
                crate_id: 2,
                local_hash: 10,
            },
            instantiation: 0,
        },
        Signature {
            arguments: vec![f.t_u32],
            result: f.t_vec,
            abi: AbiSignature {
                parameters: 1,
                ..AbiSignature::default()
            },
        },
    );
    let cap_u = b_unsafe.param(f.t_u32, OriginId(0));
    let bad_res = b_unsafe.op(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id: 3,
                        local_hash: 2,
                    },
                    instantiation: 0,
                },
                link_name: s_typed_alloc,
            },
            args: vec![cap_u],
            track_caller: crate::jir::CallerLocation::None,
            semantic: CallSemantic::Standard(StandardOperation::TypedAlloc),
        },
        f.t_vec,
        OriginId(0),
    );
    b_unsafe.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(bad_res)));
    funcs.insert(callee_name, Ok(b_unsafe.finish()));
    let soa_unsafe = plan(&table, &funcs, &empty_repr, &live, &opts, &heap);
    assert!(
        soa_unsafe.get(&f.interns.types, f.t_node).is_none(),
        "unsafe callee body behind non-intercepted Standard(VecWithCapacity) must disqualify SoA"
    );

    // 3. Missing / un-audited callee (not in `live`): must still disqualify fail-closed.
    let live_caller_only: BTreeSet<JsName> = [caller_name].into();
    let soa_missing = plan(&table, &funcs, &empty_repr, &live_caller_only, &opts, &heap);
    assert!(
        soa_missing.get(&f.interns.types, f.t_node).is_none(),
        "callee missing from effective_live must disqualify fail-closed"
    );
}

#[test]
fn soa_v2_accepts_internal_repr_c_boxed_slice_and_rejects_box_t_custom_alloc_and_subslice() {
    let heap = enabled_heap(None);
    let opts = speed_opts();

    // 1. Internal `#[repr(C)]` flat struct (not host-boundary/UnsafeCell) is accepted.
    {
        let mut f = build_node_fixture();
        if let Some(d) = f.interns.types.get_mut(f.t_node) {
            if let TypeKind::Adt { abi, .. } = &mut d.kind {
                *abi = NominalAbi::C;
            }
        }
        let func = build_clean_func(&mut f);
        let soa = run_plan(func, f.interns, &opts, &heap, true);
        assert!(
            !soa.is_empty(),
            "internal #[repr(C)] struct must be SoA-eligible"
        );
    }

    // 2. `Box<[Node], Global>` is accepted, while `Box<Node, Global>` and `Box<[Node], Custom>`
    //    are rejected fail-closed.
    for (label, inner_is_slice, alloc, expect_selected) in [
        ("Box<[Node], Global>", true, HeapAllocator::Global, true),
        ("Box<Node, Global>", false, HeapAllocator::Global, false),
        ("Box<[Node], Custom>", true, HeapAllocator::Custom, false),
    ] {
        let mut f = build_node_fixture();
        let s_box = f.interns.intern_str("Box");
        let t_box = TypeId(200);
        let mut box_d = TypeDescriptor {
            id: t_box,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 901,
                },
                args: vec![if inner_is_slice { f.t_slice } else { f.t_node }],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_box,
                    fields: IndexVec::new(),
                    meta: StructMeta {
                        candidate: StructCandidate::Box(alloc),
                        iterator: IteratorIdentity::None,
                        ..StructMeta::default()
                    },
                },
            },
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
            js: base_facts(t_box),
        };
        box_d.js.shape = JsShape::Pointer(if inner_is_slice {
            PointerForm::FatSlice
        } else {
            PointerForm::Thin
        });
        f.interns.types.insert(box_d);
        let mut func = build_clean_func(&mut f);
        func.values.push(crate::jir::repr::ValueDef {
            ty: t_box,
            carrier: Carrier::Baseline,
            origin: OriginId(0),
        });
        let soa = run_plan(func, f.interns, &opts, &heap, true);
        assert_eq!(
            !soa.is_empty(),
            expect_selected,
            "{label}: expected selected={expect_selected}"
        );
    }

    // 3. Non-full `Proj::Subslice` on `[Node; 2]` (`arr[1..2]`) must disqualify fail-closed.
    {
        let mut f = build_node_fixture();
        let mut func = build_clean_func(&mut f);
        let c = crate::jir::repr::CellId(func.cells.len() as u32);
        func.cells.push(crate::jir::repr::CellDef {
            ty: f.t_arr2_node,
            boxed: false,
            origin: OriginId(0),
        });
        let res = ValueId(func.values.len() as u32);
        func.values.push(crate::jir::repr::ValueDef {
            ty: f.t_ref_arr2_node,
            carrier: Carrier::Baseline,
            origin: OriginId(0),
        });
        func.blocks[RBlockId(0)].plain_ops.push(Op {
            result: Some(res),
            kind: OpKind::BorrowView {
                root: Root::Cell(c),
                path: vec![Proj::Subslice {
                    from: 1,
                    to: 2,
                    from_end: false,
                }],
                mutable: false,
            },
            origin: OriginId(0),
        });
        assert!(
            run_plan(func, f.interns, &opts, &heap, true).is_empty(),
            "non-full Subslice on SoA [T; N] must disqualify fail-closed"
        );
    }
}

#[test]
fn profitability_rejects_small_vec_churn_and_retains_bulk_and_mixed_cold_literal() {
    use crate::jir::repr::{BlockTarget, SwitchCase};
    use crate::jir::semantic::BinaryOp;

    let opts = speed_opts();
    let heap = enabled_heap(Some(TypeId(6)));

    let run_multi = |entries: Vec<(&str, Func, Interns, bool)>, run_opts: &Opts| -> SoaPlan {
        let mut table = BTreeMap::new();
        let mut funcs = BTreeMap::new();
        let mut live = BTreeSet::new();
        for (name, func, interns, exported) in entries {
            let js = JsName::new(name.to_owned());
            table.insert(js.clone(), make_link_item(name, interns, exported));
            funcs.insert(js.clone(), Ok(func));
            live.insert(js);
        }
        let repr_bodies: BTreeMap<JsName, ()> = BTreeMap::new();
        plan(&table, &funcs, &repr_bodies, &live, run_opts, &heap)
    };

    let make_node_val = |b: &mut FuncBuilder, blk: RBlockId, f: &Fixture, x_bits: u128| {
        let x = b.op(
            blk,
            OpKind::Const(ConstTree::Scalar {
                bits: x_bits,
                width: IntWidth::W64,
            }),
            f.t_f64,
            OriginId(0),
        );
        let prev = b.op(
            blk,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            f.t_u32,
            OriginId(0),
        );
        let z = b.op(
            blk,
            OpKind::Const(ConstTree::Scalar {
                bits: 2,
                width: IntWidth::W32,
            }),
            f.t_i32,
            OriginId(0),
        );
        let st = b.op(
            blk,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W8,
            }),
            f.t_bool,
            OriginId(0),
        );
        b.op(
            blk,
            OpKind::Aggregate {
                ty: f.t_node,
                variant: 0,
                active_field: None,
                fields: vec![x, prev, z, st],
            },
            f.t_node,
            OriginId(0),
        )
    };

    let emit_from_arr2 =
        |b: &mut FuncBuilder, blk: RBlockId, f: &Fixture, s_from_arr: StrId| -> ValueId {
            let n0 = make_node_val(b, blk, f, 1.0f64.to_bits() as u128);
            let n1 = make_node_val(b, blk, f, 2.0f64.to_bits() as u128);
            let arr = b.op(
                blk,
                OpKind::Aggregate {
                    ty: f.t_arr2_node,
                    variant: 0,
                    active_field: None,
                    fields: vec![n0, n1],
                },
                f.t_arr2_node,
                OriginId(0),
            );
            b.op(
                blk,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 2,
                                local_hash: 20,
                            },
                            instantiation: 0,
                        },
                        link_name: s_from_arr,
                    },
                    args: vec![arr],
                    track_caller: crate::jir::origin::CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::NativeVecFromArray),
                },
                f.t_vec,
                OriginId(0),
            )
        };

    let emit_with_cap =
        |b: &mut FuncBuilder, blk: RBlockId, f: &Fixture, s_wcap: StrId, cap: ValueId| -> ValueId {
            b.op(
                blk,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 2,
                                local_hash: 21,
                            },
                            instantiation: 0,
                        },
                        link_name: s_wcap,
                    },
                    args: vec![cap],
                    track_caller: crate::jir::origin::CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::NativeVecWithCapacity),
                },
                f.t_vec,
                OriginId(0),
            )
        };

    let build_loop_fn = |local_hash: u64,
                         f: &Fixture,
                         body_fn: &dyn Fn(&mut FuncBuilder, RBlockId, ValueId)|
     -> Func {
        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash,
                },
                instantiation: 0,
            },
            Signature {
                arguments: vec![f.t_u32],
                result: f.t_unit,
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
            },
        );
        let n_in = b.param(f.t_u32, OriginId(0));
        let header = b.block();
        let body = b.block();
        let exit = b.block();
        let c0 = b.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            f.t_u32,
            OriginId(0),
        );
        b.terminate(
            FuncBuilder::ENTRY,
            RTerm::Goto(BlockTarget::new(header, vec![c0])),
        );
        let i = b.block_param(header, f.t_u32, OriginId(0));
        let cond = b.op(
            header,
            OpKind::Binary {
                op: BinaryOp::Lt,
                l: i,
                r: n_in,
                ty: f.t_u32,
            },
            f.t_bool,
            OriginId(0),
        );
        b.terminate(
            header,
            RTerm::Switch {
                scrut: cond,
                scrut_ty: f.t_bool,
                cases: vec![SwitchCase {
                    value: 1,
                    target: BlockTarget::bare(body),
                }],
                default: BlockTarget::bare(exit),
            },
        );
        body_fn(&mut b, body, n_in);
        let c1 = b.op(
            body,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            f.t_u32,
            OriginId(0),
        );
        let next_i = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: i,
                r: c1,
                ty: f.t_u32,
            },
            f.t_u32,
            OriginId(0),
        );
        b.terminate(body, RTerm::Goto(BlockTarget::new(header, vec![next_i])));
        b.terminate(exit, RTerm::Return(None));
        b.finish()
    };

    // 1. Small fixed-literal `vec![a, b]` directly inside a loop -> disqualified.
    {
        let mut f = build_node_fixture();
        let s_from_arr = f.interns.intern_str("mires_vec_from_array");
        let func = build_loop_fn(101, &f, &|b, body, _| {
            let _ = emit_from_arr2(b, body, &f, s_from_arr);
        });
        assert!(
            run_plan(func, f.interns, &opts, &heap, true).is_empty(),
            "looped NativeVecFromArray(len=2) must be disqualified by profitability model"
        );
    }

    // 2. Small fixed-literal helper called from inside a loop in caller (inter-procedural
    //    call-loop churn, matching `extend` called from `enclose`) -> disqualified.
    {
        let mut f = build_node_fixture();
        let s_from_arr = f.interns.intern_str("mires_vec_from_array");
        let s_helper = f.interns.intern_str("make_pair");
        let mut bh = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 102,
                },
                instantiation: 0,
            },
            Signature {
                arguments: Vec::new(),
                result: f.t_vec,
                abi: AbiSignature::default(),
            },
        );
        let v = emit_from_arr2(&mut bh, FuncBuilder::ENTRY, &f, s_from_arr);
        bh.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(v)));
        let helper_fn = bh.finish();

        let driver_fn = build_loop_fn(103, &f, &|b, body, _| {
            b.op(
                body,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 1,
                                local_hash: 102,
                            },
                            instantiation: 0,
                        },
                        link_name: s_helper,
                    },
                    args: Vec::new(),
                    track_caller: crate::jir::origin::CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                f.t_vec,
                OriginId(0),
            );
        });
        let soa = run_multi(
            vec![
                ("driver", driver_fn, f.interns.clone(), true),
                ("make_pair", helper_fn, f.interns, false),
            ],
            &opts,
        );
        assert!(
            soa.is_empty(),
            "small-literal helper called from a loop must be disqualified"
        );
    }

    // 3. `Vec::with_capacity(const 4)` inside a loop with no bulk constructors -> disqualified.
    {
        let mut f = build_node_fixture();
        let s_wcap = f.interns.intern_str("mires_vec_with_capacity");
        let func = build_loop_fn(104, &f, &|b, body, _| {
            let c4 = b.op(
                body,
                OpKind::Const(ConstTree::Scalar {
                    bits: 4,
                    width: IntWidth::W32,
                }),
                f.t_u32,
                OriginId(0),
            );
            let _ = emit_with_cap(b, body, &f, s_wcap, c4);
        });
        assert!(
            run_plan(func, f.interns, &opts, &heap, true).is_empty(),
            "looped NativeVecWithCapacity(const 4) must be disqualified"
        );
    }

    // 4. Cold-only small fixed-literal `vec![a, b]` (no bulk, no Vec::new, no loop growth) -> disqualified.
    {
        let mut f = build_node_fixture();
        let s_from_arr = f.interns.intern_str("mires_vec_from_array");
        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 105,
                },
                instantiation: 0,
            },
            Signature {
                arguments: Vec::new(),
                result: f.t_unit,
                abi: AbiSignature::default(),
            },
        );
        let _ = emit_from_arr2(&mut b, FuncBuilder::ENTRY, &f, s_from_arr);
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
        assert!(
            run_plan(b.finish(), f.interns, &opts, &heap, true).is_empty(),
            "cold-only small fixed-literal Vec with no bulk or loop growth must be disqualified"
        );
    }

    // 5. Bulk `Vec::with_capacity(dynamic_n)` (even inside a loop) -> retained!
    {
        let mut f = build_node_fixture();
        let s_wcap = f.interns.intern_str("mires_vec_with_capacity");
        let func = build_loop_fn(106, &f, &|b, body, n_in| {
            let _ = emit_with_cap(b, body, &f, s_wcap, n_in);
        });
        assert!(
            run_plan(func, f.interns, &opts, &heap, true)
                .layouts
                .contains_key(&f.t_node),
            "bulk Vec::with_capacity(dynamic) must retain SoA"
        );
    }

    // 6. Bulk `Vec::with_capacity(const 64)` (> SMALL_CONST_VEC_MAX) inside a loop -> retained!
    {
        let mut f = build_node_fixture();
        let s_wcap = f.interns.intern_str("mires_vec_with_capacity");
        let func = build_loop_fn(107, &f, &|b, body, _| {
            let c64 = b.op(
                body,
                OpKind::Const(ConstTree::Scalar {
                    bits: 64,
                    width: IntWidth::W32,
                }),
                f.t_u32,
                OriginId(0),
            );
            let _ = emit_with_cap(b, body, &f, s_wcap, c64);
        });
        assert!(
            run_plan(func, f.interns, &opts, &heap, true)
                .layouts
                .contains_key(&f.t_node),
            "large constant Vec::with_capacity(64) must retain SoA"
        );
    }

    // 7. Mixed cold `vec![a, b]` (depth 0) + bulk `Vec::with_capacity(dynamic_n)` (depth 0),
    //    even when both live in `run_once` called from an outer benchmark loop `run_iters` -> retained!
    {
        let mut f = build_node_fixture();
        let s_from_arr = f.interns.intern_str("mires_vec_from_array");
        let s_wcap = f.interns.intern_str("mires_vec_with_capacity");
        let s_run_once = f.interns.intern_str("run_once");
        let mut bo = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 108,
                },
                instantiation: 0,
            },
            Signature {
                arguments: vec![f.t_u32],
                result: f.t_unit,
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
            },
        );
        let n_in = bo.param(f.t_u32, OriginId(0));
        let _seed = emit_from_arr2(&mut bo, FuncBuilder::ENTRY, &f, s_from_arr);
        let _bulk = emit_with_cap(&mut bo, FuncBuilder::ENTRY, &f, s_wcap, n_in);
        bo.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
        let run_once_fn = bo.finish();

        // Standalone (depth 0): retained.
        assert!(
            run_plan(run_once_fn.clone(), f.interns.clone(), &opts, &heap, true)
                .layouts
                .contains_key(&f.t_node),
            "cold vec![a, b] alongside bulk Vec::with_capacity(n) must retain SoA"
        );

        // Called from an outer benchmark loop (both at effective depth 1): still retained.
        let run_iters_fn = build_loop_fn(109, &f, &|b, body, n_arg| {
            b.op(
                body,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 1,
                                local_hash: 108,
                            },
                            instantiation: 0,
                        },
                        link_name: s_run_once,
                    },
                    args: vec![n_arg],
                    track_caller: crate::jir::origin::CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                f.t_unit,
                OriginId(0),
            );
        });
        let soa = run_multi(
            vec![
                ("run_iters", run_iters_fn, f.interns.clone(), true),
                ("run_once", run_once_fn, f.interns, false),
            ],
            &opts,
        );
        assert!(
            soa.layouts.contains_key(&f.t_node),
            "outer driver loop over run_once(cold vec![a,b] + bulk with_capacity) must retain SoA"
        );
    }

    // 8. Seeded arena (`vec![a, b]` at depth 0 + `push` inside a loop) -> retained!
    {
        let mut f = build_node_fixture();
        let s_from_arr = f.interns.intern_str("mires_vec_from_array");
        let s_push = f.interns.intern_str("mires_vec_push");
        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 110,
                },
                instantiation: 0,
            },
            Signature {
                arguments: vec![f.t_u32],
                result: f.t_unit,
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
            },
        );
        let n_in = b.param(f.t_u32, OriginId(0));
        let v_cell = b.cell(f.t_vec, false, OriginId(0));
        b.effect(FuncBuilder::ENTRY, OpKind::CellAlloc(v_cell), OriginId(0));
        let seed = emit_from_arr2(&mut b, FuncBuilder::ENTRY, &f, s_from_arr);
        b.effect(
            FuncBuilder::ENTRY,
            OpKind::CellStore {
                cell: v_cell,
                v: seed,
            },
            OriginId(0),
        );
        let header = b.block();
        let body = b.block();
        let exit = b.block();
        let c0 = b.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            f.t_u32,
            OriginId(0),
        );
        b.terminate(
            FuncBuilder::ENTRY,
            RTerm::Goto(BlockTarget::new(header, vec![c0])),
        );
        let i = b.block_param(header, f.t_u32, OriginId(0));
        let cond = b.op(
            header,
            OpKind::Binary {
                op: BinaryOp::Lt,
                l: i,
                r: n_in,
                ty: f.t_u32,
            },
            f.t_bool,
            OriginId(0),
        );
        b.terminate(
            header,
            RTerm::Switch {
                scrut: cond,
                scrut_ty: f.t_bool,
                cases: vec![SwitchCase {
                    value: 1,
                    target: BlockTarget::bare(body),
                }],
                default: BlockTarget::bare(exit),
            },
        );
        let elem = make_node_val(&mut b, body, &f, 3.0f64.to_bits() as u128);
        let v_mut = b.op(
            body,
            OpKind::BorrowView {
                root: Root::Cell(v_cell),
                path: Vec::new(),
                mutable: true,
            },
            f.t_mut_vec,
            OriginId(0),
        );
        b.op(
            body,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 2,
                            local_hash: 22,
                        },
                        instantiation: 0,
                    },
                    link_name: s_push,
                },
                args: vec![v_mut, elem],
                track_caller: crate::jir::origin::CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::NativeVecPush),
            },
            f.t_unit,
            OriginId(0),
        );
        let c1 = b.op(
            body,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            f.t_u32,
            OriginId(0),
        );
        let next_i = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: i,
                r: c1,
                ty: f.t_u32,
            },
            f.t_u32,
            OriginId(0),
        );
        b.terminate(body, RTerm::Goto(BlockTarget::new(header, vec![next_i])));
        b.terminate(exit, RTerm::Return(None));
        assert!(
            run_plan(b.finish(), f.interns, &opts, &heap, true)
                .layouts
                .contains_key(&f.t_node),
            "seeded arena (depth-0 vec![a, b] + loop push) must retain SoA"
        );
    }

    // 9. Bulk `Vec::with_capacity(n)` at depth 1 + inner-loop helper returning `vec![a, b]`
    //    at depth 2 (exact `d3::Circle` shape: small-const strictly deeper than bulk) -> disqualified!
    {
        let mut f = build_node_fixture();
        let s_from_arr = f.interns.intern_str("mires_vec_from_array");
        let s_wcap = f.interns.intern_str("mires_vec_with_capacity");
        let s_extend = f.interns.intern_str("extend_basis");
        let s_enclose = f.interns.intern_str("enclose_loop");

        let mut be = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 111,
                },
                instantiation: 0,
            },
            Signature {
                arguments: Vec::new(),
                result: f.t_vec,
                abi: AbiSignature::default(),
            },
        );
        let v = emit_from_arr2(&mut be, FuncBuilder::ENTRY, &f, s_from_arr);
        be.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(v)));
        let extend_fn = be.finish();

        let enclose_fn = build_loop_fn(112, &f, &|b, body, _| {
            b.op(
                body,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 1,
                                local_hash: 111,
                            },
                            instantiation: 0,
                        },
                        link_name: s_extend,
                    },
                    args: Vec::new(),
                    track_caller: crate::jir::origin::CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                f.t_vec,
                OriginId(0),
            );
        });

        let pack_fn = build_loop_fn(113, &f, &|b, body, n_in| {
            let _ = emit_with_cap(b, body, &f, s_wcap, n_in);
            b.op(
                body,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 1,
                                local_hash: 112,
                            },
                            instantiation: 0,
                        },
                        link_name: s_enclose,
                    },
                    args: vec![n_in],
                    track_caller: crate::jir::origin::CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                f.t_unit,
                OriginId(0),
            );
        });

        let soa = run_multi(
            vec![
                ("pack_loop", pack_fn, f.interns.clone(), true),
                ("enclose_loop", enclose_fn, f.interns.clone(), false),
                ("extend_basis", extend_fn, f.interns, false),
            ],
            &opts,
        );
        assert!(
            soa.is_empty(),
            "small-literal helper strictly deeper than bulk constructor must be disqualified"
        );
    }
}

#[test]
fn lower_soa_vec_from_array_writes_directly_without_temp_arrays_or_set_and_preserves_order() {
    use crate::lower::js::soa::needed_helper_items;
    use crate::lower::js::JsCx;

    let mut f = build_node_fixture();
    let s_from_arr = f.interns.intern_str("mires_vec_from_array");
    let s_push = f.interns.intern_str("mires_vec_push");
    let s_cap = f.interns.intern_str("mires_vec_capacity");
    let s_slice = f.interns.intern_str("mires_vec_as_slice");
    let s_with_cap = f.interns.intern_str("mires_vec_with_capacity");
    let s_arr1 = f.interns.intern_str("[Node; 1]");
    let s_tick = f.interns.intern_str("tick");

    // Add `[Node; 1]` so we also exercise `vec![single]` -> push -> `soa_grow` clamping `1 -> 4`.
    let t_arr1_node = TypeId(40);
    let mut arr1_d = TypeDescriptor {
        id: t_arr1_node,
        name: Some(s_arr1),
        kind: TypeKind::Array {
            element: f.t_node,
            length: 1,
        },
        layout: LayoutFacts::sized(24, std::num::NonZeroU64::new(8).unwrap()),
        js: base_facts(t_arr1_node),
    };
    arr1_d.js.is_indirect = true;
    arr1_d.js.needs_clone = true;
    f.interns.types.insert(arr1_d);

    let lower_fn = |func: &Func, fn_name: &str, f: &Fixture, soa: &SoaPlan, heap: &HeapPlan| {
        let opts = speed_opts();
        let plan_fn = crate::lower::fuse::plan_raw(func, None, &f.interns.types, &f.interns, &opts);
        let structured = crate::lower::structure::structure_raw(func, &plan_fn, &f.interns.types)
            .expect("structure");
        let summary = ItemSummary::synthetic_available(JsName::from(fn_name), None);
        let plans = crate::lower::WholeProgramPlans {
            heap,
            soa: Some(soa),
            ..crate::lower::WholeProgramPlans::default()
        };
        let mut cx = JsCx::for_test(
            func,
            &plan_fn,
            &f.interns.types,
            &f.interns,
            &opts,
            &summary,
            crate::lower::js::TestLowerConfig {
                plans: &plans,
                ..crate::lower::js::TestLowerConfig::default()
            },
        );
        let (body, _tmps) = crate::lower::js::emit::emit(&mut cx, structured.region).expect("emit");
        let mut prelude = Vec::new();
        for v in &plan_fn.declared_order {
            if let Some(n) = plan_fn.names.get(v) {
                prelude.push(mires_jsast::jsast::Stmt::Let(n.clone(), None));
            }
        }
        for n in plan_fn.cell_names.values() {
            prelude.push(mires_jsast::jsast::Stmt::Let(n.clone(), None));
        }
        for n in cx.temps() {
            prelude.push(mires_jsast::jsast::Stmt::Let(n, None));
        }
        prelude.extend(body);
        let params = func
            .params()
            .iter()
            .map(|v| plan_fn.names.get(v).cloned().unwrap_or_default())
            .collect();
        let decl = mires_jsast::jsast::function(fn_name.to_owned(), params, prelude);
        mires_jsast::jsast::stmt_to_string(&decl)
    };

    // Build an SoA plan via a clean bulk constructor function so lowering exercises committed SoA.
    let opts = speed_opts();
    let heap = enabled_heap(Some(f.t_node));
    let mut b_plan = FuncBuilder::new(
        ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 200,
            },
            instantiation: 0,
        },
        Signature {
            arguments: vec![f.t_u32],
            result: f.t_unit,
            abi: AbiSignature {
                parameters: 1,
                ..AbiSignature::default()
            },
        },
    );
    let cap_in = b_plan.param(f.t_u32, OriginId(0));
    b_plan.op(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id: 2,
                        local_hash: 200,
                    },
                    instantiation: 0,
                },
                link_name: s_with_cap,
            },
            args: vec![cap_in],
            track_caller: crate::jir::origin::CallerLocation::None,
            semantic: CallSemantic::Standard(StandardOperation::NativeVecWithCapacity),
        },
        f.t_vec,
        OriginId(0),
    );
    b_plan.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
    let soa = run_plan(b_plan.finish(), f.interns.clone(), &opts, &heap, true);
    assert!(soa.layouts.contains_key(&f.t_node));

    // Function 1: Fused inline `Aggregate([Node; 2])` with side-effect calls, `+0.0`, `-0.0`,
    // `bool` true/false, and `SmiU32`, plus `vec![n0]` followed by `push` -> `capacity` (4!).
    let mut b = FuncBuilder::new(
        ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 201,
            },
            instantiation: 0,
        },
        Signature {
            arguments: vec![f.t_arr2_node],
            result: f.t_vec,
            abi: AbiSignature {
                parameters: 1,
                ..AbiSignature::default()
            },
        },
    );
    let opaque_arr = b.param(f.t_arr2_node, OriginId(0));

    // Side-effectful calls returning f64 for element 0 then element 1.
    let c1_tag = b.op(
        FuncBuilder::ENTRY,
        OpKind::Const(ConstTree::Scalar {
            bits: 1,
            width: IntWidth::W32,
        }),
        f.t_u32,
        OriginId(0),
    );
    let x0 = b.op(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id: 9,
                        local_hash: 1,
                    },
                    instantiation: 0,
                },
                link_name: s_tick,
            },
            args: vec![c1_tag],
            track_caller: crate::jir::origin::CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        },
        f.t_f64,
        OriginId(0),
    );
    let c0_u32 = b.op(
        FuncBuilder::ENTRY,
        OpKind::Const(ConstTree::Scalar {
            bits: 0,
            width: IntWidth::W32,
        }),
        f.t_u32,
        OriginId(0),
    );
    let c_neg0 = b.op(
        FuncBuilder::ENTRY,
        OpKind::Const(ConstTree::Scalar {
            bits: (-0.0f64).to_bits() as u128,
            width: IntWidth::W64,
        }),
        f.t_f64,
        OriginId(0),
    );
    let c_max_u32 = b.op(
        FuncBuilder::ENTRY,
        OpKind::Const(ConstTree::Scalar {
            bits: u128::from(u32::MAX),
            width: IntWidth::W32,
        }),
        f.t_u32,
        OriginId(0),
    );
    let c_z0 = b.op(
        FuncBuilder::ENTRY,
        OpKind::Const(ConstTree::Scalar {
            bits: 0,
            width: IntWidth::W32,
        }),
        f.t_i32,
        OriginId(0),
    );
    let c_z1 = b.op(
        FuncBuilder::ENTRY,
        OpKind::Const(ConstTree::Scalar {
            bits: 9,
            width: IntWidth::W32,
        }),
        f.t_i32,
        OriginId(0),
    );
    let c_false = b.op(
        FuncBuilder::ENTRY,
        OpKind::Const(ConstTree::Scalar {
            bits: 0,
            width: IntWidth::W8,
        }),
        f.t_bool,
        OriginId(0),
    );
    let c_true = b.op(
        FuncBuilder::ENTRY,
        OpKind::Const(ConstTree::Scalar {
            bits: 1,
            width: IntWidth::W8,
        }),
        f.t_bool,
        OriginId(0),
    );
    let n0 = b.op(
        FuncBuilder::ENTRY,
        OpKind::Aggregate {
            ty: f.t_node,
            variant: 0,
            active_field: None,
            fields: vec![x0, c0_u32, c_z0, c_false],
        },
        f.t_node,
        OriginId(0),
    );
    let c2_tag = b.op(
        FuncBuilder::ENTRY,
        OpKind::Const(ConstTree::Scalar {
            bits: 2,
            width: IntWidth::W32,
        }),
        f.t_u32,
        OriginId(0),
    );
    let _tick2 = b.op(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id: 9,
                        local_hash: 1,
                    },
                    instantiation: 0,
                },
                link_name: s_tick,
            },
            args: vec![c2_tag],
            track_caller: crate::jir::origin::CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        },
        f.t_f64,
        OriginId(0),
    );
    let n1 = b.op(
        FuncBuilder::ENTRY,
        OpKind::Aggregate {
            ty: f.t_node,
            variant: 0,
            active_field: None,
            fields: vec![c_neg0, c_max_u32, c_z1, c_true],
        },
        f.t_node,
        OriginId(0),
    );
    let agg2 = b.op(
        FuncBuilder::ENTRY,
        OpKind::Aggregate {
            ty: f.t_arr2_node,
            variant: 0,
            active_field: None,
            fields: vec![n0, n1],
        },
        f.t_arr2_node,
        OriginId(0),
    );
    let vec_fused = b.op(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id: 2,
                        local_hash: 201,
                    },
                    instantiation: 0,
                },
                link_name: s_from_arr,
            },
            args: vec![agg2],
            track_caller: crate::jir::origin::CallerLocation::None,
            semantic: CallSemantic::Standard(StandardOperation::NativeVecFromArray),
        },
        f.t_vec,
        OriginId(0),
    );
    // Also exercise opaque unfused `[Node; 2]` parameter -> `NativeVecFromArray`.
    let _vec_opaque = b.op(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id: 2,
                        local_hash: 202,
                    },
                    instantiation: 0,
                },
                link_name: s_from_arr,
            },
            args: vec![opaque_arr],
            track_caller: crate::jir::origin::CallerLocation::None,
            semantic: CallSemantic::Standard(StandardOperation::NativeVecFromArray),
        },
        f.t_vec,
        OriginId(0),
    );
    b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(vec_fused)));
    let fn_fused = b.finish();
    let js_fused = lower_fn(&fn_fused, "test_from_array", &f, &soa, &heap);
    assert!(
        !js_fused.contains(".set("),
        "small fused & opaque NativeVecFromArray must not call .set():\n{js_fused}"
    );

    // Function 2: Fused inline `Repeat([Node; 2])` and `Const([Node; 2])`, plus `vec![one]` + `push`
    // verifying `soa_grow` jumps directly from `cap = 1` to `min_cap = 4`.
    let mut b2 = FuncBuilder::new(
        ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 203,
            },
            instantiation: 0,
        },
        Signature {
            arguments: Vec::new(),
            result: f.t_u32,
            abi: AbiSignature::default(),
        },
    );
    let rx = b2.op(
        FuncBuilder::ENTRY,
        OpKind::Const(ConstTree::Scalar {
            bits: 7.5f64.to_bits() as u128,
            width: IntWidth::W64,
        }),
        f.t_f64,
        OriginId(0),
    );
    let rprev = b2.op(
        FuncBuilder::ENTRY,
        OpKind::Const(ConstTree::Scalar {
            bits: 3,
            width: IntWidth::W32,
        }),
        f.t_u32,
        OriginId(0),
    );
    let rz = b2.op(
        FuncBuilder::ENTRY,
        OpKind::Const(ConstTree::Scalar {
            bits: 0,
            width: IntWidth::W32,
        }),
        f.t_i32,
        OriginId(0),
    );
    let rst = b2.op(
        FuncBuilder::ENTRY,
        OpKind::Const(ConstTree::Scalar {
            bits: 1,
            width: IntWidth::W8,
        }),
        f.t_bool,
        OriginId(0),
    );
    let rnode = b2.op(
        FuncBuilder::ENTRY,
        OpKind::Aggregate {
            ty: f.t_node,
            variant: 0,
            active_field: None,
            fields: vec![rx, rprev, rz, rst],
        },
        f.t_node,
        OriginId(0),
    );
    let rep2 = b2.op(
        FuncBuilder::ENTRY,
        OpKind::Repeat { v: rnode, count: 2 },
        f.t_arr2_node,
        OriginId(0),
    );
    let _vec_rep = b2.op(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id: 2,
                        local_hash: 204,
                    },
                    instantiation: 0,
                },
                link_name: s_from_arr,
            },
            args: vec![rep2],
            track_caller: crate::jir::origin::CallerLocation::None,
            semantic: CallSemantic::Standard(StandardOperation::NativeVecFromArray),
        },
        f.t_vec,
        OriginId(0),
    );
    let const_arr = b2.op(
        FuncBuilder::ENTRY,
        OpKind::Const(ConstTree::Aggregate(vec![
            ConstTree::Aggregate(vec![
                ConstTree::Scalar {
                    bits: 1.25f64.to_bits() as u128,
                    width: IntWidth::W64,
                },
                ConstTree::Scalar {
                    bits: 5,
                    width: IntWidth::W32,
                },
                ConstTree::Scalar {
                    bits: 0,
                    width: IntWidth::W32,
                },
                ConstTree::Scalar {
                    bits: 0,
                    width: IntWidth::W8,
                },
            ]),
            ConstTree::Aggregate(vec![
                ConstTree::Scalar {
                    bits: 2.5f64.to_bits() as u128,
                    width: IntWidth::W64,
                },
                ConstTree::Scalar {
                    bits: 6,
                    width: IntWidth::W32,
                },
                ConstTree::Scalar {
                    bits: 11,
                    width: IntWidth::W32,
                },
                ConstTree::Scalar {
                    bits: 1,
                    width: IntWidth::W8,
                },
            ]),
        ])),
        f.t_arr2_node,
        OriginId(0),
    );
    let _vec_const = b2.op(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id: 2,
                        local_hash: 205,
                    },
                    instantiation: 0,
                },
                link_name: s_from_arr,
            },
            args: vec![const_arr],
            track_caller: crate::jir::origin::CallerLocation::None,
            semantic: CallSemantic::Standard(StandardOperation::NativeVecFromArray),
        },
        f.t_vec,
        OriginId(0),
    );
    // `let mut v = vec![n]; v.push(n); v.capacity()` -> must jump directly from 1 to 4!
    let single_x = b2.op(
        FuncBuilder::ENTRY,
        OpKind::Const(ConstTree::Scalar {
            bits: 9.0f64.to_bits() as u128,
            width: IntWidth::W64,
        }),
        f.t_f64,
        OriginId(0),
    );
    let single_node = b2.op(
        FuncBuilder::ENTRY,
        OpKind::Aggregate {
            ty: f.t_node,
            variant: 0,
            active_field: None,
            fields: vec![single_x, rprev, rz, rst],
        },
        f.t_node,
        OriginId(0),
    );
    let arr1 = b2.op(
        FuncBuilder::ENTRY,
        OpKind::Aggregate {
            ty: t_arr1_node,
            variant: 0,
            active_field: None,
            fields: vec![single_node],
        },
        t_arr1_node,
        OriginId(0),
    );
    let v_cell = b2.cell(f.t_vec, false, OriginId(0));
    b2.effect(FuncBuilder::ENTRY, OpKind::CellAlloc(v_cell), OriginId(0));
    let v1 = b2.op(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id: 2,
                        local_hash: 206,
                    },
                    instantiation: 0,
                },
                link_name: s_from_arr,
            },
            args: vec![arr1],
            track_caller: crate::jir::origin::CallerLocation::None,
            semantic: CallSemantic::Standard(StandardOperation::NativeVecFromArray),
        },
        f.t_vec,
        OriginId(0),
    );
    b2.effect(
        FuncBuilder::ENTRY,
        OpKind::CellStore {
            cell: v_cell,
            v: v1,
        },
        OriginId(0),
    );
    let v_mut = b2.op(
        FuncBuilder::ENTRY,
        OpKind::BorrowView {
            root: Root::Cell(v_cell),
            path: Vec::new(),
            mutable: true,
        },
        f.t_mut_vec,
        OriginId(0),
    );
    let second_node = b2.op(
        FuncBuilder::ENTRY,
        OpKind::Aggregate {
            ty: f.t_node,
            variant: 0,
            active_field: None,
            fields: vec![rx, rprev, rz, rst],
        },
        f.t_node,
        OriginId(0),
    );
    b2.op(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id: 2,
                        local_hash: 207,
                    },
                    instantiation: 0,
                },
                link_name: s_push,
            },
            args: vec![v_mut, second_node],
            track_caller: crate::jir::origin::CallerLocation::None,
            semantic: CallSemantic::Standard(StandardOperation::NativeVecPush),
        },
        f.t_unit,
        OriginId(0),
    );
    let v_ref = b2.op(
        FuncBuilder::ENTRY,
        OpKind::BorrowView {
            root: Root::Cell(v_cell),
            path: Vec::new(),
            mutable: false,
        },
        f.t_ref_vec,
        OriginId(0),
    );
    let _sl = b2.op(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id: 2,
                        local_hash: 208,
                    },
                    instantiation: 0,
                },
                link_name: s_slice,
            },
            args: vec![v_ref],
            track_caller: crate::jir::origin::CallerLocation::None,
            semantic: CallSemantic::Standard(StandardOperation::NativeVecAsSlice),
        },
        f.t_ref_slice,
        OriginId(0),
    );
    let cap_after = b2.op(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id: 2,
                        local_hash: 209,
                    },
                    instantiation: 0,
                },
                link_name: s_cap,
            },
            args: vec![v_ref],
            track_caller: crate::jir::origin::CallerLocation::None,
            semantic: CallSemantic::Standard(StandardOperation::NativeVecCapacity),
        },
        f.t_u32,
        OriginId(0),
    );
    b2.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(cap_after)));
    let fn_rep = b2.finish();
    let js_rep = lower_fn(&fn_rep, "test_rep_const_grow", &f, &soa, &heap);
    assert!(
        !js_rep.contains(".set("),
        "small repeat & const NativeVecFromArray must not call .set():\n{js_rep}"
    );

    let refs: BTreeSet<JsName> = soa.all_helper_names().into_iter().collect();
    let helpers = needed_helper_items(&soa, &refs, &BTreeSet::new());
    let mut program = String::from(
        "const __rt = { js_abort(m) { throw new Error(m); } };\n\
         const log = [];\n\
         function tick(n) { log.push(n); return n * 10.5; }\n",
    );
    for h in &helpers {
        program.push_str(&h.js);
    }
    program.push_str(&js_fused);
    program.push('\n');
    program.push_str(&js_rep);
    program.push_str(
        "\nconst opaque = { f0: [1, 2], f1: [3, 4], f2: [5, 6], f3: [0, 1] };\n\
         const v = test_from_array(opaque);\n\
         if (log.join(',') !== '1,2') throw new Error('bad eval order: ' + log.join(','));\n\
         if (v.len !== 2) throw new Error('bad len: ' + v.len);\n\
         if (v.buf.f0[0] !== 10.5 || !Object.is(v.buf.f0[1], -0)) {\n\
           throw new Error('bad f0: ' + v.buf.f0[0] + ', ' + v.buf.f0[1]);\n\
         }\n\
         if (v.buf.f1[0] !== 0 || v.buf.f1[1] !== -1) {\n\
           throw new Error('bad f1: ' + v.buf.f1[0] + ', ' + v.buf.f1[1]);\n\
         }\n\
         if (v.buf.f2[0] !== 0 || v.buf.f2[1] !== 9) {\n\
           throw new Error('bad f2: ' + v.buf.f2[0] + ', ' + v.buf.f2[1]);\n\
         }\n\
         if (v.buf.f3[0] !== 0 || v.buf.f3[1] !== 1) {\n\
           throw new Error('bad f3: ' + v.buf.f3[0] + ', ' + v.buf.f3[1]);\n\
         }\n\
         const cap = test_rep_const_grow();\n\
         if (cap !== 4) throw new Error('expected grow cap 1 -> 4, got ' + cap);\n\
         console.log('FROM_ARRAY_OK');\n",
    );
    let output = std::process::Command::new("node")
        .arg("-e")
        .arg(&program)
        .output()
        .expect("run node");
    assert!(
        output.status.success()
            && String::from_utf8_lossy(&output.stdout).contains("FROM_ARRAY_OK"),
        "node execution failed:\nstdout: {}\nstderr: {}\nprogram:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
        program
    );
}

#[test]
fn inert_repr_body_stub_does_not_poison_soa_while_live_repr_body_does() {
    use crate::plan::native_types::NativeBody;
    use mires_jsast::jsast::{self, Expr, Stmt};

    let build_with_repr_body = |repr_body: NativeBody| -> SoaPlan {
        let mut f = build_node_fixture();
        let s_stub = f.interns.intern_str("noop_drop_stub");
        let mut main_fn = build_clean_func(&mut f);
        // Make `main` call `noop_drop_stub` so `noop_drop_stub` is live in the post-SSA call graph.
        let stub_item_id = ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 901,
            },
            instantiation: 0,
        };
        let stub_call = Op {
            result: None,
            kind: OpKind::Call {
                callee: RCallee::Direct {
                    item: stub_item_id,
                    link_name: s_stub,
                },
                args: Vec::new(),
                track_caller: crate::jir::origin::CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            origin: OriginId(0),
        };
        main_fn.blocks[FuncBuilder::ENTRY]
            .plain_ops
            .insert(0, stub_call);

        // Stub's original pre-rewrite JIR mentions `f.t_vec` / `f.t_node` in its signature.
        let mut sb = FuncBuilder::new(
            stub_item_id,
            Signature {
                arguments: vec![f.t_ref_node],
                result: f.t_unit,
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
            },
        );
        let _p = sb.param(f.t_ref_node, OriginId(0));
        let u = sb.op(
            FuncBuilder::ENTRY,
            OpKind::Aggregate {
                ty: f.t_unit,
                variant: 0,
                active_field: None,
                fields: Vec::new(),
            },
            f.t_unit,
            OriginId(0),
        );
        sb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(u)));
        let stub_fn = sb.finish();

        let main_name = JsName::new("main".to_owned());
        let stub_name = JsName::new("noop_drop_stub".to_owned());
        let mut main_item = make_link_item("main", f.interns.clone(), true);
        main_item.refs.insert(stub_name.clone());
        let stub_item = make_link_item("noop_drop_stub", f.interns.clone(), false);

        let mut table = BTreeMap::new();
        table.insert(main_name.clone(), main_item);
        table.insert(stub_name.clone(), stub_item);

        let mut funcs = BTreeMap::new();
        funcs.insert(main_name.clone(), Ok(main_fn));
        funcs.insert(stub_name.clone(), Ok(stub_fn));

        let mut repr_bodies = BTreeMap::new();
        repr_bodies.insert(stub_name.clone(), repr_body);

        let live = BTreeSet::from([main_name, stub_name]);
        let heap = enabled_heap(Some(f.t_node));
        plan(&table, &funcs, &repr_bodies, &live, &speed_opts(), &heap)
    };

    // Positive 1: empty no-op NativeBody stub (e.g. Utf16Str `noop_u16_drops`) must NOT disqualify.
    let empty_stub = NativeBody {
        parameters: vec!["a".to_owned()],
        statements: Vec::new(),
    };
    let soa_empty = build_with_repr_body(empty_stub);
    assert!(
        soa_empty.layouts.contains_key(&TypeId(6)),
        "empty inert NativeBody stub must NOT taint Node with UNLOWERED_REF"
    );

    // Positive 2: unreachable trap `throw new Error("...")` stub must NOT disqualify.
    let trap_stub = NativeBody {
        parameters: vec!["a".to_owned()],
        statements: vec![Stmt::Throw(jsast::new(
            jsast::id("Error"),
            vec![Expr::Str("mires: unreachable Utf16Str fallback".to_owned())],
        ))],
    };
    let soa_trap = build_with_repr_body(trap_stub);
    assert!(
        soa_trap.layouts.contains_key(&TypeId(6)),
        "unreachable throw-new-Error NativeBody stub must NOT taint Node with UNLOWERED_REF"
    );

    // Negative (soundness): a real non-inert NativeBody reading/returning its param MUST disqualify!
    let live_body = NativeBody {
        parameters: vec!["a".to_owned()],
        statements: vec![Stmt::Return(Some(jsast::id("a")))],
    };
    let soa_live = build_with_repr_body(live_body);
    assert!(
        !soa_live.layouts.contains_key(&TypeId(6)),
        "non-inert NativeBody reading Node MUST taint Node with UNLOWERED_REF and disqualify SoA"
    );
}

#[test]
fn stale_item_refs_dealloc_does_not_disqualify_soa_while_live_dealloc_call_does() {
    let run_case = |call_dealloc_in_ir: bool| -> SoaPlan {
        let mut f = build_node_fixture();
        let s_dealloc = f.interns.intern_str("raw_vec_deallocate");
        let s_typed_dealloc = f.interns.intern_str("__mires_typed_dealloc");
        let mut main_fn = build_clean_func(&mut f);

        let dealloc_id = ItemId {
            definition: DefinitionId {
                crate_id: 2,
                local_hash: 950,
            },
            instantiation: 0,
        };
        let mut db = FuncBuilder::new(
            dealloc_id,
            Signature {
                arguments: vec![f.t_mut_ptr_node],
                result: f.t_unit,
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
            },
        );
        let p = db.param(f.t_mut_ptr_node, OriginId(0));
        let _ = db.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 2,
                            local_hash: 951,
                        },
                        instantiation: 0,
                    },
                    link_name: s_typed_dealloc,
                },
                args: vec![p],
                track_caller: crate::jir::origin::CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::TypedDealloc),
            },
            f.t_unit,
            OriginId(0),
        );
        let u = db.op(
            FuncBuilder::ENTRY,
            OpKind::Aggregate {
                ty: f.t_unit,
                variant: 0,
                active_field: None,
                fields: Vec::new(),
            },
            f.t_unit,
            OriginId(0),
        );
        db.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(u)));
        let dealloc_fn = db.finish();

        if call_dealloc_in_ir {
            let null_ptr = main_fn.values.push(crate::jir::repr::ValueDef {
                ty: f.t_mut_ptr_node,
                carrier: Carrier::Baseline,
                origin: OriginId(0),
            });
            main_fn.blocks[FuncBuilder::ENTRY].plain_ops.insert(
                0,
                Op {
                    result: Some(null_ptr),
                    kind: OpKind::Const(ConstTree::Scalar {
                        bits: 0,
                        width: IntWidth::W32,
                    }),
                    origin: OriginId(0),
                },
            );
            main_fn.blocks[FuncBuilder::ENTRY].plain_ops.insert(
                1,
                Op {
                    result: None,
                    kind: OpKind::Call {
                        callee: RCallee::Direct {
                            item: dealloc_id,
                            link_name: s_dealloc,
                        },
                        args: vec![null_ptr],
                        track_caller: crate::jir::origin::CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                    origin: OriginId(0),
                },
            );
        }

        let main_name = JsName::new("main".to_owned());
        let dealloc_name = JsName::new("raw_vec_deallocate".to_owned());
        let mut main_item = make_link_item("main", f.interns.clone(), true);
        // Simulate stale pre-inlining `item.refs` pointing to `RawVec::deallocate`.
        main_item.refs.insert(dealloc_name.clone());
        let dealloc_item = make_link_item("raw_vec_deallocate", f.interns.clone(), false);

        let mut table = BTreeMap::new();
        table.insert(main_name.clone(), main_item);
        table.insert(dealloc_name.clone(), dealloc_item);

        let mut funcs = BTreeMap::new();
        funcs.insert(main_name.clone(), Ok(main_fn));
        funcs.insert(dealloc_name.clone(), Ok(dealloc_fn));

        let repr_bodies: BTreeMap<JsName, ()> = BTreeMap::new();
        let live = BTreeSet::from([main_name, dealloc_name]);
        let heap = enabled_heap(Some(f.t_node));
        plan(&table, &funcs, &repr_bodies, &live, &speed_opts(), &heap)
    };

    // Positive: stale `item.refs` to `RawVec::deallocate` (not called in post-SSA IR) must NOT
    // disqualify `Node` from SoA.
    assert!(
        run_case(false).layouts.contains_key(&TypeId(6)),
        "stale pre-inlining ref to RawVec::deallocate must NOT disqualify Node from SoA"
    );

    // Negative (soundness): a genuine live post-SSA call to `RawVec::deallocate` calling
    // `TypedDealloc` on `*mut Node` MUST disqualify `Node`.
    assert!(
        !run_case(true).layouts.contains_key(&TypeId(6)),
        "live post-SSA call to RawVec::deallocate MUST disqualify Node from SoA"
    );
}
