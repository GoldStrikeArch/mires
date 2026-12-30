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
        d.layout.drop = mires_object::jir::types::DropKind::Own;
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
            preserve_identity: false,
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
            preserve_identity: false,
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

    // 3. Total flattened columns > MAX_SOA_FIELDS (13 * Span = 26 cols > 24) must be rejected.
    let t_wide = TypeId(74);
    let wide_fields: Vec<FieldDescriptor> = (0..13)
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
        .insert(mk_struct(t_wide, 704, s_l, wide_fields, 104));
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
            preserve_identity: false,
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
fn repr_body_by_value_hashmap_insert_preserves_soa_while_into_mut_ref_disqualifies() {
    use crate::plan::native_types::NativeBody;
    use mires_jsast::jsast::{Expr, Stmt};
    use mires_object::jir::types::{
        AdtKind, FieldDescriptor, FieldKey, JsFacts, LayoutFacts, NominalAbi, PinnedBoundary,
        StructBoundaryKind, StructMeta, TypeDescriptor, TypeKind,
    };

    let run_case = |returns_mut_ref: bool| -> SoaPlan {
        let mut f = build_node_fixture();
        let s_hm = f.interns.intern_str("HashMap");
        let s_hm_field = f.interns.intern_str("inner");
        let t_hashmap = TypeId(40);
        let t_mut_hashmap = TypeId(41);
        let t_mut_node = TypeId(42);
        f.interns.intern_type(TypeDescriptor {
            id: t_hashmap,
            name: Some(s_hm),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 400,
                },
                args: vec![f.t_u32, f.t_node],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_hm,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_hm_field),
                        ty: f.t_u32,
                        offset: 0,
                    }]),
                    meta: StructMeta {
                        boundary_kind: StructBoundaryKind::StdHashMap,
                        ..StructMeta::default()
                    },
                },
            },
            layout: LayoutFacts::sized(8, NonZeroU64::new(4).unwrap()),
            js: JsFacts::plain(t_hashmap),
        });
        f.interns.intern_type(TypeDescriptor {
            id: t_mut_hashmap,
            name: None,
            kind: TypeKind::Reference {
                mutable: true,
                pointee: t_hashmap,
            },
            layout: LayoutFacts::sized(8, NonZeroU64::new(8).unwrap()),
            js: JsFacts::plain(t_mut_hashmap),
        });
        f.interns.intern_type(TypeDescriptor {
            id: t_mut_node,
            name: None,
            kind: TypeKind::Reference {
                mutable: true,
                pointee: f.t_node,
            },
            layout: LayoutFacts::sized(8, NonZeroU64::new(8).unwrap()),
            js: JsFacts::plain(t_mut_node),
        });

        let fn_str = if returns_mut_ref {
            "hash_map_into_mut"
        } else {
            "hash_map_insert"
        };
        let s_helper = f.interns.intern_str(fn_str);
        let mut main_fn = build_clean_func(&mut f);
        let helper_item_id = ItemId {
            definition: DefinitionId {
                crate_id: 2,
                local_hash: 902,
            },
            instantiation: 0,
        };
        main_fn.blocks[FuncBuilder::ENTRY].plain_ops.insert(
            0,
            Op {
                result: None,
                kind: OpKind::Call {
                    callee: RCallee::Direct {
                        item: helper_item_id,
                        link_name: s_helper,
                    },
                    args: Vec::new(),
                    track_caller: crate::jir::origin::CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                origin: OriginId(0),
            },
        );

        let (args_sig, res_sig) = if returns_mut_ref {
            (vec![t_mut_hashmap], t_mut_node)
        } else {
            (vec![t_mut_hashmap, f.t_u32, f.t_node], f.t_unit)
        };
        let mut hb = FuncBuilder::new(
            helper_item_id,
            Signature {
                arguments: args_sig.clone(),
                result: res_sig,
                abi: AbiSignature {
                    parameters: args_sig.len() as u16,
                    ..AbiSignature::default()
                },
            },
        );
        let mut params = Vec::new();
        for &arg_ty in &args_sig {
            params.push(hb.param(arg_ty, OriginId(0)));
        }
        // Dead local of `Vec<Node>` inside the replaced MIR body should not poison by-value insert.
        let _dead_vec = hb.op(
            FuncBuilder::ENTRY,
            OpKind::Aggregate {
                ty: f.t_vec,
                variant: 0,
                active_field: None,
                fields: Vec::new(),
            },
            f.t_vec,
            OriginId(0),
        );
        let ret_val = hb.op(
            FuncBuilder::ENTRY,
            OpKind::Aggregate {
                ty: res_sig,
                variant: 0,
                active_field: None,
                fields: Vec::new(),
            },
            res_sig,
            OriginId(0),
        );
        hb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(ret_val)));
        let helper_fn = hb.finish();

        let main_name = JsName::new("main".to_owned());
        let helper_name = JsName::new(fn_str.to_owned());
        let mut main_item = make_link_item("main", f.interns.clone(), true);
        main_item.refs.insert(helper_name.clone());
        let helper_item = make_link_item(fn_str, f.interns.clone(), false);

        let mut table = BTreeMap::new();
        table.insert(main_name.clone(), main_item);
        table.insert(helper_name.clone(), helper_item);

        let mut funcs = BTreeMap::new();
        funcs.insert(main_name.clone(), Ok(main_fn));
        funcs.insert(helper_name.clone(), Ok(helper_fn));

        let mut repr_bodies = BTreeMap::new();
        repr_bodies.insert(
            helper_name.clone(),
            NativeBody {
                parameters: vec!["m".to_owned(), "k".to_owned(), "v".to_owned()],
                statements: vec![Stmt::Return(Some(Expr::Undefined))],
            },
        );

        let live = BTreeSet::from([main_name, helper_name]);
        let heap = enabled_heap(Some(f.t_node));
        plan(&table, &funcs, &repr_bodies, &live, &speed_opts(), &heap)
    };

    let soa_by_val = run_case(false);
    assert!(
        soa_by_val.layouts.contains_key(&TypeId(6)),
        "by-value HashMap<u32, Node>::insert repr_body must preserve SoA for Vec<Node>"
    );

    let soa_mut_ref = run_case(true);
    assert!(
        !soa_mut_ref.layouts.contains_key(&TypeId(6)),
        "OccupiedEntry::into_mut -> &mut Node repr_body MUST disqualify SoA (fail-closed soundness)"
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

fn lower_soa_test_fn(
    name: &str,
    func: &Func,
    interns: &Interns,
    opts: &Opts,
    heap: &HeapPlan,
    soa: &SoaPlan,
) -> String {
    let plan_fn = crate::lower::fuse::plan_raw(func, None, &interns.types, interns, opts);
    let structured =
        crate::lower::structure::structure_raw(func, &plan_fn, &interns.types).expect("structure");
    let summary = ItemSummary::synthetic_available(JsName::from(name), None);
    let plans = crate::lower::WholeProgramPlans {
        heap,
        soa: Some(soa),
        track_panic_unwind: true,
        ..crate::lower::WholeProgramPlans::default()
    };
    let mut cx = crate::lower::js::JsCx::for_test(
        func,
        &plan_fn,
        &interns.types,
        interns,
        opts,
        &summary,
        crate::lower::js::TestLowerConfig {
            plans: &plans,
            ..crate::lower::js::TestLowerConfig::default()
        },
    );
    let (body, _tmps) = crate::lower::js::emit::emit(&mut cx, structured.region).expect("emit");
    let params: Vec<String> = func
        .params()
        .iter()
        .enumerate()
        .map(|(i, v)| {
            plan_fn
                .names
                .get(v)
                .cloned()
                .unwrap_or_else(|| format!("_unused{i}"))
        })
        .collect();
    let param_set: BTreeSet<&str> = params.iter().map(String::as_str).collect();
    let mut prelude = Vec::new();
    for v in &plan_fn.declared_order {
        if let Some(n) = plan_fn.names.get(v) {
            if !param_set.contains(n.as_str()) {
                prelude.push(mires_jsast::jsast::Stmt::Let(n.clone(), None));
            }
        }
    }
    for n in plan_fn.cell_names.values() {
        prelude.push(mires_jsast::jsast::Stmt::Let(n.clone(), None));
    }
    for n in cx.temps() {
        prelude.push(mires_jsast::jsast::Stmt::Let(n, None));
    }
    prelude.extend(body);
    let decl = mires_jsast::jsast::function(name.to_owned(), params, prelude);
    mires_jsast::jsast::stmt_to_string(&decl)
}

#[test]
fn mixed_column_soa_jsref_and_promoted_smi_u32_packed_elements_in_node() {
    use mires_object::jir::types::SpecializedEnumRepr;

    let mut interns = Interns::new();
    let s_quad = interns.intern_str("Quad");
    let s_qv = interns.intern_str("qv");
    let s_entry = interns.intern_str("StackEntry");
    let s_f_quad = interns.intern_str("quad");
    let s_f_id = interns.intern_str("id");
    let s_f_x0 = interns.intern_str("x0");
    let s_f_y0 = interns.intern_str("y0");
    let s_f_next = interns.intern_str("next");
    let s_opt_quad = interns.intern_str("OptionQuad");
    let s_opt_nz = interns.intern_str("OptionNonZeroU32");
    let s_opt_entry = interns.intern_str("OptionStackEntry");
    let s_none = interns.intern_str("None");
    let s_some = interns.intern_str("Some");
    let s_f0 = interns.intern_str("_0");
    let s_vec = interns.intern_str("Vec");
    let s_buf = interns.intern_str("buf");
    let s_len = interns.intern_str("len");
    let s_new = interns.intern_str("vec_new");
    let s_push = interns.intern_str("vec_push");
    let s_pop = interns.intern_str("vec_pop");
    let s_zeroed = interns.intern_str("vec_zeroed");
    let s_as_slice = interns.intern_str("vec_as_slice");

    let t_unit = TypeId(1);
    let t_u32 = TypeId(2);
    let t_f64 = TypeId(3);
    let t_quad = TypeId(4);
    let t_ref_quad = TypeId(5);
    let t_opt_quad = TypeId(6);
    let t_opt_nz = TypeId(7);
    let t_entry = TypeId(8);
    let t_vec = TypeId(9);
    let t_mut_vec = TypeId(10);
    let t_ref_vec = TypeId(11);
    let t_opt_entry = TypeId(12);
    let t_slice = TypeId(13);
    let t_ref_slice = TypeId(14);
    let t_ref_u32 = TypeId(15);
    let t_raw_opt_quad = TypeId(16);

    interns.types.insert(TypeDescriptor {
        id: t_unit,
        name: None,
        kind: TypeKind::Tuple(Vec::new()),
        layout: LayoutFacts::zst(),
        js: base_facts(t_unit),
    });
    let mut u32_d = TypeDescriptor {
        id: t_u32,
        name: None,
        kind: TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: base_facts(t_u32),
    };
    u32_d.js.shape = JsShape::Int(IntFacts {
        signed: false,
        width: IntWidth::W32,
    });
    interns.types.insert(u32_d);
    interns.types.insert(TypeDescriptor {
        id: t_f64,
        name: None,
        kind: TypeKind::Float(mires_object::jir::types::FloatWidth::F64),
        layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(8).unwrap()),
        js: base_facts(t_f64),
    });
    let mut quad_d = TypeDescriptor {
        id: t_quad,
        name: Some(s_quad),
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 9,
                local_hash: 1,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_quad,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Name(s_qv),
                    ty: t_u32,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: base_facts(t_quad),
    };
    quad_d.js.is_indirect = true;
    quad_d.js.needs_clone = true;
    interns.types.insert(quad_d);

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
        .insert(mk_ref(t_ref_quad, t_quad, false, PointerForm::Thin, 4));
    let mut raw_opt_q = TypeDescriptor {
        id: t_raw_opt_quad,
        name: None,
        kind: TypeKind::RawPointer {
            pointee: t_opt_quad,
            mutable: false,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: base_facts(t_raw_opt_quad),
    };
    raw_opt_q.js.shape = JsShape::Pointer(PointerForm::Slot);
    interns.types.insert(raw_opt_q);

    let add_null_niche_opt =
        |interns: &mut Interns, id: TypeId, name: StrId, hash: u64, payload: TypeId| {
            let mut d = TypeDescriptor {
                id,
                name: Some(name),
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 9,
                        local_hash: hash,
                    },
                    args: vec![payload],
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
                                    ty: payload,
                                    offset: 0,
                                }]),
                            },
                        ]),
                        tag_layout: mires_object::jir::types::EnumTagLayout::Direct(IntWidth::W8),
                        result_ok_variant: None,
                        tag_key: None,
                        meta: EnumMeta::default(),
                    },
                },
                layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
                js: base_facts(id),
            };
            d.js.is_indirect = false;
            d.js.needs_clone = false;
            d.js.shape =
                JsShape::Enum(mires_object::jir::types::WireEnumRepr::Tag { fieldless: false });
            interns.types.insert(d);
            interns.types.set_specialized_enum_repr(
                id,
                SpecializedEnumRepr::NullNiche {
                    none_variant: VariantIdx(0),
                    some_variant: VariantIdx(1),
                },
            );
        };
    add_null_niche_opt(&mut interns, t_opt_quad, s_opt_quad, 2, t_ref_quad);
    add_null_niche_opt(&mut interns, t_opt_nz, s_opt_nz, 3, t_u32);

    // `StackEntry { quad: Option<&Quad>, id: u32, x0: f64, y0: f64, next: Option<NonZeroU32> }`:
    // Deliberately puts `JsRef` at field 0 (`f0`) so `cap_col_name()` MUST pick `f1`!
    let mut entry_d = TypeDescriptor {
        id: t_entry,
        name: Some(s_entry),
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 9,
                local_hash: 4,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_entry,
                fields: IndexVec::from(vec![
                    FieldDescriptor {
                        key: FieldKey::Name(s_f_quad),
                        ty: t_opt_quad,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: FieldKey::Name(s_f_id),
                        ty: t_u32,
                        offset: 4,
                    },
                    FieldDescriptor {
                        key: FieldKey::Name(s_f_x0),
                        ty: t_f64,
                        offset: 8,
                    },
                    FieldDescriptor {
                        key: FieldKey::Name(s_f_y0),
                        ty: t_f64,
                        offset: 16,
                    },
                    FieldDescriptor {
                        key: FieldKey::Name(s_f_next),
                        ty: t_opt_nz,
                        offset: 24,
                    },
                ]),
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(32, std::num::NonZeroU64::new(8).unwrap()),
        js: base_facts(t_entry),
    };
    entry_d.js.is_indirect = true;
    entry_d.js.needs_clone = true;
    interns.types.insert(entry_d);

    let mut vec_d = TypeDescriptor {
        id: t_vec,
        name: Some(s_vec),
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 9,
                local_hash: 5,
            },
            args: vec![t_entry],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_vec,
                fields: IndexVec::from(vec![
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
                ]),
                meta: StructMeta {
                    candidate: StructCandidate::Vec(HeapAllocator::Global),
                    ..StructMeta::default()
                },
            },
        },
        layout: LayoutFacts::sized(12, std::num::NonZeroU64::new(4).unwrap()),
        js: base_facts(t_vec),
    };
    vec_d.js.is_indirect = true;
    vec_d.js.needs_clone = true;
    interns.types.insert(vec_d);
    interns
        .types
        .insert(mk_ref(t_mut_vec, t_vec, true, PointerForm::Thin, 4));
    interns
        .types
        .insert(mk_ref(t_ref_vec, t_vec, false, PointerForm::Thin, 4));
    interns.types.insert(TypeDescriptor {
        id: t_slice,
        name: None,
        kind: TypeKind::Slice(t_entry),
        layout: LayoutFacts::unsized_layout(0, std::num::NonZeroU64::new(8).unwrap()),
        js: base_facts(t_slice),
    });
    interns.types.insert(mk_ref(
        t_ref_slice,
        t_slice,
        false,
        PointerForm::FatSlice,
        8,
    ));
    interns
        .types
        .insert(mk_ref(t_ref_u32, t_u32, false, PointerForm::Slot, 4));

    let mut opt_entry_d = TypeDescriptor {
        id: t_opt_entry,
        name: Some(s_opt_entry),
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 9,
                local_hash: 6,
            },
            args: vec![t_entry],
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
                            ty: t_entry,
                            offset: 0,
                        }]),
                    },
                ]),
                tag_layout: mires_object::jir::types::EnumTagLayout::Direct(IntWidth::W8),
                result_ok_variant: None,
                tag_key: None,
                meta: EnumMeta::default(),
            },
        },
        layout: LayoutFacts::sized(32, std::num::NonZeroU64::new(8).unwrap()),
        js: base_facts(t_opt_entry),
    };
    opt_entry_d.js.is_indirect = false;
    opt_entry_d.js.needs_clone = true;
    opt_entry_d.js.shape =
        JsShape::Enum(mires_object::jir::types::WireEnumRepr::Tag { fieldless: false });
    interns.types.insert(opt_entry_d);
    interns.types.set_specialized_enum_repr(
        t_opt_entry,
        SpecializedEnumRepr::NullNiche {
            none_variant: VariantIdx(0),
            some_variant: VariantIdx(1),
        },
    );

    let build_fn = |add_raw_jsref_view: bool| -> Func {
        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 9,
                    local_hash: 100,
                },
                instantiation: 0,
            },
            Signature {
                arguments: vec![t_opt_quad, t_opt_quad],
                result: t_vec,
                abi: AbiSignature {
                    parameters: 2,
                    ..AbiSignature::default()
                },
            },
        );
        let e = FuncBuilder::ENTRY;
        let q0 = b.param(t_opt_quad, OriginId(0));
        let q1 = b.param(t_opt_quad, OriginId(0));
        let v_init = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 9,
                            local_hash: 10,
                        },
                        instantiation: 0,
                    },
                    link_name: s_new,
                },
                args: Vec::new(),
                track_caller: crate::jir::origin::CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::NativeVecNew),
            },
            t_vec,
            OriginId(0),
        );
        let cell = b.cell(t_vec, false, OriginId(0));
        b.effect(e, OpKind::CellAlloc(cell), OriginId(0));
        b.effect(e, OpKind::CellStore { cell, v: v_init }, OriginId(0));

        // Push 5 elements (forcing grow 0 -> 4 -> 8), including high-bit u32 `0xFFFF_FFFF`!
        type MixedElemSpec = (Option<ValueId>, u32, f64, f64, Option<u32>);
        let specs: [MixedElemSpec; 5] = [
            (Some(q0), 10, 1.5, 2.5, Some(7)),
            (None, 20, 3.5, 4.5, None),
            (Some(q1), 30, 5.5, 6.5, Some(9)),
            (Some(q0), 40, 7.5, 8.5, Some(11)),
            (Some(q1), u32::MAX, 9.5, 10.5, Some(13)),
        ];
        for (q_opt, id_val, x0_val, y0_val, next_opt) in specs {
            let qv = match q_opt {
                Some(q) => q,
                None => b.op(
                    e,
                    OpKind::Aggregate {
                        ty: t_opt_quad,
                        variant: 0,
                        active_field: None,
                        fields: Vec::new(),
                    },
                    t_opt_quad,
                    OriginId(0),
                ),
            };
            let id_v = b.op(
                e,
                OpKind::Const(ConstTree::Scalar {
                    bits: u128::from(id_val),
                    width: IntWidth::W32,
                }),
                t_u32,
                OriginId(0),
            );
            let x0_v = b.op(
                e,
                OpKind::Const(ConstTree::Scalar {
                    bits: u128::from(x0_val.to_bits()),
                    width: IntWidth::W64,
                }),
                t_f64,
                OriginId(0),
            );
            let y0_v = b.op(
                e,
                OpKind::Const(ConstTree::Scalar {
                    bits: u128::from(y0_val.to_bits()),
                    width: IntWidth::W64,
                }),
                t_f64,
                OriginId(0),
            );
            let next_v = match next_opt {
                Some(n) => {
                    let nv = b.op(
                        e,
                        OpKind::Const(ConstTree::Scalar {
                            bits: u128::from(n),
                            width: IntWidth::W32,
                        }),
                        t_u32,
                        OriginId(0),
                    );
                    b.op(
                        e,
                        OpKind::Aggregate {
                            ty: t_opt_nz,
                            variant: 1,
                            active_field: None,
                            fields: vec![nv],
                        },
                        t_opt_nz,
                        OriginId(0),
                    )
                }
                None => b.op(
                    e,
                    OpKind::Aggregate {
                        ty: t_opt_nz,
                        variant: 0,
                        active_field: None,
                        fields: Vec::new(),
                    },
                    t_opt_nz,
                    OriginId(0),
                ),
            };
            let elem = b.op(
                e,
                OpKind::Aggregate {
                    ty: t_entry,
                    variant: 0,
                    active_field: None,
                    fields: vec![qv, id_v, x0_v, y0_v, next_v],
                },
                t_entry,
                OriginId(0),
            );
            let vr = b.op(
                e,
                OpKind::BorrowView {
                    root: Root::Cell(cell),
                    path: Vec::new(),
                    mutable: true,
                },
                t_mut_vec,
                OriginId(0),
            );
            b.effect(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 9,
                                local_hash: 11,
                            },
                            instantiation: 0,
                        },
                        link_name: s_push,
                    },
                    args: vec![vr, elem],
                    track_caller: crate::jir::origin::CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::NativeVecPush),
                },
                OriginId(0),
            );
        }

        // Adjacent inlined BorrowView + Deref on `v[4].id` (safe for U32 -> SmiU32 promotion!).
        let vr_ro = b.op(
            e,
            OpKind::BorrowView {
                root: Root::Cell(cell),
                path: Vec::new(),
                mutable: false,
            },
            t_ref_vec,
            OriginId(0),
        );
        let sl = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 9,
                            local_hash: 12,
                        },
                        instantiation: 0,
                    },
                    link_name: s_as_slice,
                },
                args: vec![vr_ro],
                track_caller: crate::jir::origin::CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::NativeVecAsSlice),
            },
            t_ref_slice,
            OriginId(0),
        );
        let idx4 = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 4,
                width: IntWidth::W32,
            }),
            t_u32,
            OriginId(0),
        );
        let id_ref = b.op(
            e,
            OpKind::BorrowView {
                root: Root::Value(sl),
                path: vec![
                    Proj::Deref,
                    Proj::Index(idx4),
                    Proj::Field {
                        field: 1,
                        ty: t_u32,
                    },
                ],
                mutable: false,
            },
            t_ref_u32,
            OriginId(0),
        );
        let _id_val = b.op(e, OpKind::Deref(id_ref), t_u32, OriginId(0));

        if add_raw_jsref_view {
            let _raw_q = b.op(
                e,
                OpKind::RawView {
                    root: Root::Value(sl),
                    path: vec![
                        Proj::Deref,
                        Proj::Index(idx4),
                        Proj::Field {
                            field: 0,
                            ty: t_opt_quad,
                        },
                    ],
                    mutable: false,
                },
                t_raw_opt_quad,
                OriginId(0),
            );
        }

        // Also build a zeroed vec of len 3 to exercise `NativeVecFromElemZeroed` on `null_zeroed`.
        let c3 = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 3,
                width: IntWidth::W32,
            }),
            t_u32,
            OriginId(0),
        );
        let _z = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 9,
                            local_hash: 13,
                        },
                        instantiation: 0,
                    },
                    link_name: s_zeroed,
                },
                args: vec![c3],
                track_caller: crate::jir::origin::CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::NativeVecFromElemZeroed),
            },
            t_vec,
            OriginId(0),
        );

        let v_out = b.op(e, OpKind::CellLoad(cell), t_vec, OriginId(0));
        b.terminate(e, RTerm::Return(Some(v_out)));
        b.finish()
    };

    // Second helper function: `pop_one(&mut Vec<StackEntry>) -> Option<StackEntry>`
    let pop_fn = {
        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 9,
                    local_hash: 101,
                },
                instantiation: 0,
            },
            Signature {
                arguments: vec![t_mut_vec],
                result: t_opt_entry,
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
            },
        );
        let e = FuncBuilder::ENTRY;
        let vp = b.param(t_mut_vec, OriginId(0));
        let popped = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 9,
                            local_hash: 14,
                        },
                        instantiation: 0,
                    },
                    link_name: s_pop,
                },
                args: vec![vp],
                track_caller: crate::jir::origin::CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::NativeVecPop),
            },
            t_opt_entry,
            OriginId(0),
        );
        b.terminate(e, RTerm::Return(Some(popped)));
        b.finish()
    };

    let opts = speed_opts();
    let heap = enabled_heap(None);

    // Negative: `RawView` on a `JsRef` column MUST fail closed and disqualify `StackEntry`.
    {
        let bad_fn = build_fn(true);
        let mut table = BTreeMap::new();
        let mut funcs = BTreeMap::new();
        let mut live = BTreeSet::new();
        let nm = JsName::new("bad_raw_jsref".to_owned());
        table.insert(
            nm.clone(),
            make_link_item("bad_raw_jsref", interns.clone(), false),
        );
        funcs.insert(nm.clone(), Ok(bad_fn));
        live.insert(nm);
        let bad_plan = plan(
            &table,
            &funcs,
            &BTreeMap::<JsName, ()>::new(),
            &live,
            &opts,
            &heap,
        );
        assert!(
            !bad_plan.layouts.contains_key(&t_entry),
            "RawView landing on a JsRef column must disqualify StackEntry fail-closed"
        );
    }

    // Positive: clean mixed-column layout with `JsRef` at f0 & f4, native `U32` (`Uint32Array`) at f1, `F64` at f2/f3.
    let main_fn = build_fn(false);
    let mut table = BTreeMap::new();
    let mut funcs = BTreeMap::new();
    let mut live = BTreeSet::new();
    for (nm, f) in [
        ("build_mixed", main_fn.clone()),
        ("pop_one", pop_fn.clone()),
    ] {
        let jn = JsName::new(nm.to_owned());
        table.insert(jn.clone(), make_link_item(nm, interns.clone(), false));
        funcs.insert(jn.clone(), Ok(f));
        live.insert(jn);
    }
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
        .get(&t_entry)
        .expect("mixed JsRef + U32 + F64 StackEntry must commit to SoA");
    let scalars: Vec<SoaScalar> = layout.fields.iter().map(|f| f.scalar).collect();
    assert_eq!(
        scalars,
        vec![
            SoaScalar::JsRef,
            SoaScalar::U32,
            SoaScalar::F64,
            SoaScalar::F64,
            SoaScalar::JsRef,
        ]
    );
    assert_eq!(layout.cap_col_name(), "f1");
    assert!(!layout.fields[SoaColIdx(1)].is_heap_smi_u32);
    assert!(layout.fields[SoaColIdx(0)].null_zeroed);
    assert!(layout.fields[SoaColIdx(4)].null_zeroed);

    let js_build = lower_soa_test_fn("build_mixed", &main_fn, &interns, &opts, &heap, &soa);
    let js_pop = lower_soa_test_fn("pop_one", &pop_fn, &interns, &opts, &heap, &soa);
    assert!(
        !js_pop.contains("] >>> 0"),
        "native Uint32Array SoA pop must not emit redundant `>>> 0` on column reads:\n{js_pop}"
    );
    let refs: BTreeSet<JsName> = soa.all_helper_names().into_iter().collect();
    let helpers = crate::lower::js::soa::needed_helper_items(&soa, &refs, &BTreeSet::new());

    let mut program = String::from("const __rt = { js_abort(m) { throw new Error(m); } };\n");
    for h in &helpers {
        assert!(
            !h.js.contains("new Array("),
            "SoA helper must NEVER use new Array(n) (HOLEY_ELEMENTS):\n{}",
            h.js
        );
        program.push_str(&h.js);
    }
    assert!(
        !js_build.contains("new Array(") && !js_pop.contains("new Array("),
        "lowered mixed SoA functions must NEVER use new Array(n):\n{js_build}\n{js_pop}"
    );
    program.push_str(&js_build);
    program.push('\n');
    program.push_str(&js_pop);
    let buf_key = mires_jsast::ptr::BUF;
    let off_key = mires_jsast::ptr::OFF;
    program.push_str(&format!(
        "\nconst qA = {{ qv: 101 }}, qB = {{ qv: 202 }};\n\
         const v = build_mixed(qA, qB);\n\
         if (v.len !== 5) throw new Error('len=' + v.len);\n\
         if (!(v.buf.f1 instanceof Uint32Array)) throw new Error('f1 not Uint32Array');\n\
         if (!(v.buf.f2 instanceof Float64Array)) throw new Error('f2 not Float64Array');\n\
         if (v.buf.f1.length !== 8) throw new Error('cap=' + v.buf.f1.length);\n\
         if (v.buf.f0.length !== 5 || v.buf.f4.length !== 5) throw new Error('jsref len mismatch');\n\
         if (!%HasFastPackedElements(v.buf.f0) || !%HasFastPackedElements(v.buf.f4)) throw new Error('HOLEY after grow');\n\
         const popped = pop_one(v);\n\
         if (popped.quad !== qB || popped.id !== 4294967295 || popped.x0 !== 9.5 || popped.y0 !== 10.5 || popped.next !== 13) {{\n\
           throw new Error('bad pop: ' + JSON.stringify(popped));\n\
         }}\n\
         if (v.len !== 4 || v.buf.f0.length !== 4 || v.buf.f4.length !== 4) throw new Error('GC slot not cleared on pop');\n\
         if (!%HasFastPackedElements(v.buf.f0) || !%HasFastPackedElements(v.buf.f4)) throw new Error('HOLEY after pop');\n\
         const z = {zeroed}(6);\n\
         if (z.len !== 6 || z.buf.f0.length !== 6 || z.buf.f4.length !== 6) throw new Error('bad zeroed len');\n\
         if (z.buf.f0[5] !== null || z.buf.f4[5] !== null) throw new Error('zeroed not null');\n\
         if (!%HasFastPackedElements(z.buf.f0) || !%HasFastPackedElements(z.buf.f4)) throw new Error('HOLEY after zeroed');\n\
         {copy}({{ {buf_key}: v.buf, {off_key}: 1 }}, {{ {buf_key}: v.buf, {off_key}: 0 }}, 3);\n\
         if (v.buf.f0[1] !== qA || v.buf.f0[2] !== null || v.buf.f0[3] !== qB) throw new Error('bad right-shift copy');\n\
         if (!%HasFastPackedElements(v.buf.f0) || !%HasFastPackedElements(v.buf.f4)) throw new Error('HOLEY after copy');\n\
         console.log('MIXED_SOA_OK');\n",
        zeroed = layout.zeroed_name,
        copy = layout.copy_name,
    ));

    let output = std::process::Command::new("node")
        .arg("--allow-natives-syntax")
        .arg("-e")
        .arg(&program)
        .output()
        .expect("run node");
    assert!(
        output.status.success() && String::from_utf8_lossy(&output.stdout).contains("MIXED_SOA_OK"),
        "mixed-column SoA Node test failed:\nstdout: {}\nstderr: {}\nprogram:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
        program
    );
}

#[test]
fn soa_vec_clear_truncate_swap_remove_execute_and_gc_clear_in_node() {
    use mires_object::jir::types::SpecializedEnumRepr;

    let mut interns = Interns::new();
    let s_item = interns.intern_str("Item");
    let s_payload = interns.intern_str("payload");
    let s_val = interns.intern_str("val");
    let s_opt = interns.intern_str("OptionNz");
    let s_none = interns.intern_str("None");
    let s_some = interns.intern_str("Some");
    let s_f0 = interns.intern_str("_0");
    let s_vec = interns.intern_str("Vec");
    let s_buf = interns.intern_str("buf");
    let s_len = interns.intern_str("len");
    let s_new = interns.intern_str("vec_new");
    let s_push = interns.intern_str("vec_push");
    let s_clear = interns.intern_str("vec_clear_std");
    let s_trunc = interns.intern_str("vec_trunc_std");
    let s_swap = interns.intern_str("vec_swap_remove_std");

    let t_unit = TypeId(1);
    let t_u32 = TypeId(2);
    let t_f64 = TypeId(3);
    let t_opt_nz = TypeId(4);
    let t_item = TypeId(5);
    let t_vec = TypeId(6);
    let t_mut_vec = TypeId(7);

    interns.types.insert(TypeDescriptor {
        id: t_unit,
        name: None,
        kind: TypeKind::Tuple(Vec::new()),
        layout: LayoutFacts::zst(),
        js: base_facts(t_unit),
    });
    let mut u32_d = TypeDescriptor {
        id: t_u32,
        name: None,
        kind: TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: base_facts(t_u32),
    };
    u32_d.js.shape = JsShape::Int(IntFacts {
        signed: false,
        width: IntWidth::W32,
    });
    interns.types.insert(u32_d);
    interns.types.insert(TypeDescriptor {
        id: t_f64,
        name: None,
        kind: TypeKind::Float(mires_object::jir::types::FloatWidth::F64),
        layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(8).unwrap()),
        js: base_facts(t_f64),
    });
    let mut opt_d = TypeDescriptor {
        id: t_opt_nz,
        name: Some(s_opt),
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 10,
                local_hash: 1,
            },
            args: vec![t_u32],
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
                            ty: t_u32,
                            offset: 0,
                        }]),
                    },
                ]),
                tag_layout: mires_object::jir::types::EnumTagLayout::Direct(IntWidth::W8),
                result_ok_variant: None,
                tag_key: None,
                meta: EnumMeta::default(),
            },
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: base_facts(t_opt_nz),
    };
    opt_d.js.is_indirect = false;
    opt_d.js.needs_clone = false;
    opt_d.js.shape =
        JsShape::Enum(mires_object::jir::types::WireEnumRepr::Tag { fieldless: false });
    interns.types.insert(opt_d);
    interns.types.set_specialized_enum_repr(
        t_opt_nz,
        SpecializedEnumRepr::NullNiche {
            none_variant: VariantIdx(0),
            some_variant: VariantIdx(1),
        },
    );

    let mut item_d = TypeDescriptor {
        id: t_item,
        name: Some(s_item),
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 10,
                local_hash: 2,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_item,
                fields: IndexVec::from(vec![
                    FieldDescriptor {
                        key: FieldKey::Name(s_payload),
                        ty: t_opt_nz,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: FieldKey::Name(s_val),
                        ty: t_f64,
                        offset: 8,
                    },
                ]),
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(16, std::num::NonZeroU64::new(8).unwrap()),
        js: base_facts(t_item),
    };
    item_d.js.is_indirect = true;
    item_d.js.needs_clone = true;
    interns.types.insert(item_d);

    let mut vec_d = TypeDescriptor {
        id: t_vec,
        name: Some(s_vec),
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 10,
                local_hash: 3,
            },
            args: vec![t_item],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_vec,
                fields: IndexVec::from(vec![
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
                ]),
                meta: StructMeta {
                    candidate: StructCandidate::Vec(HeapAllocator::Global),
                    ..StructMeta::default()
                },
            },
        },
        layout: LayoutFacts::sized(12, std::num::NonZeroU64::new(4).unwrap()),
        js: base_facts(t_vec),
    };
    vec_d.js.is_indirect = true;
    vec_d.js.needs_clone = true;
    interns.types.insert(vec_d);
    let mut mut_vec_d = TypeDescriptor {
        id: t_mut_vec,
        name: None,
        kind: TypeKind::Reference {
            pointee: t_vec,
            mutable: true,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: base_facts(t_mut_vec),
    };
    mut_vec_d.js.shape = JsShape::Pointer(PointerForm::Thin);
    interns.types.insert(mut_vec_d);

    // Dead intercepted stdlib `Vec::clear` body that touches `vec.buf` (field 0): must be pruned!
    let clear_id = ItemId {
        definition: DefinitionId {
            crate_id: 10,
            local_hash: 50,
        },
        instantiation: 0,
    };
    let std_clear_fn = {
        let mut b = FuncBuilder::new(
            clear_id,
            Signature {
                arguments: vec![t_mut_vec],
                result: t_unit,
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
            },
        );
        let e = FuncBuilder::ENTRY;
        let vp = b.param(t_mut_vec, OriginId(0));
        let vd = b.op(e, OpKind::Deref(vp), t_vec, OriginId(0));
        let _raw_buf = b.op(
            e,
            OpKind::Field {
                base: vd,
                variant: None,
                field: 0,
            },
            t_u32,
            OriginId(0),
        );
        b.terminate(e, RTerm::Return(None));
        b.finish()
    };

    let mk_vec_fn = {
        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 10,
                    local_hash: 60,
                },
                instantiation: 0,
            },
            Signature {
                arguments: Vec::new(),
                result: t_vec,
                abi: AbiSignature::default(),
            },
        );
        let e = FuncBuilder::ENTRY;
        let v = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 10,
                            local_hash: 51,
                        },
                        instantiation: 0,
                    },
                    link_name: s_new,
                },
                args: Vec::new(),
                track_caller: crate::jir::origin::CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::NativeVecNew),
            },
            t_vec,
            OriginId(0),
        );
        b.terminate(e, RTerm::Return(Some(v)));
        b.finish()
    };

    let push_fn = {
        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 10,
                    local_hash: 61,
                },
                instantiation: 0,
            },
            Signature {
                arguments: vec![t_mut_vec, t_opt_nz, t_f64],
                result: t_unit,
                abi: AbiSignature {
                    parameters: 3,
                    ..AbiSignature::default()
                },
            },
        );
        let e = FuncBuilder::ENTRY;
        let vp = b.param(t_mut_vec, OriginId(0));
        let p = b.param(t_opt_nz, OriginId(0));
        let val = b.param(t_f64, OriginId(0));
        let elem = b.op(
            e,
            OpKind::Aggregate {
                ty: t_item,
                variant: 0,
                active_field: None,
                fields: vec![p, val],
            },
            t_item,
            OriginId(0),
        );
        b.effect(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 10,
                            local_hash: 52,
                        },
                        instantiation: 0,
                    },
                    link_name: s_push,
                },
                args: vec![vp, elem],
                track_caller: crate::jir::origin::CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::NativeVecPush),
            },
            OriginId(0),
        );
        b.terminate(e, RTerm::Return(None));
        b.finish()
    };

    let swap_fn = {
        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 10,
                    local_hash: 62,
                },
                instantiation: 0,
            },
            Signature {
                arguments: vec![t_mut_vec, t_u32],
                result: t_item,
                abi: AbiSignature {
                    parameters: 2,
                    ..AbiSignature::default()
                },
            },
        );
        let e = FuncBuilder::ENTRY;
        let vp = b.param(t_mut_vec, OriginId(0));
        let idx = b.param(t_u32, OriginId(0));
        let removed = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 10,
                            local_hash: 53,
                        },
                        instantiation: 0,
                    },
                    link_name: s_swap,
                },
                args: vec![vp, idx],
                track_caller: crate::jir::origin::CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::VecSwapRemove),
            },
            t_item,
            OriginId(0),
        );
        b.terminate(e, RTerm::Return(Some(removed)));
        b.finish()
    };

    let trunc_fn = {
        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 10,
                    local_hash: 63,
                },
                instantiation: 0,
            },
            Signature {
                arguments: vec![t_mut_vec, t_u32],
                result: t_unit,
                abi: AbiSignature {
                    parameters: 2,
                    ..AbiSignature::default()
                },
            },
        );
        let e = FuncBuilder::ENTRY;
        let vp = b.param(t_mut_vec, OriginId(0));
        let n = b.param(t_u32, OriginId(0));
        b.effect(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 10,
                            local_hash: 54,
                        },
                        instantiation: 0,
                    },
                    link_name: s_trunc,
                },
                args: vec![vp, n],
                track_caller: crate::jir::origin::CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::VecTruncate),
            },
            OriginId(0),
        );
        b.terminate(e, RTerm::Return(None));
        b.finish()
    };

    let clear_fn = {
        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 10,
                    local_hash: 64,
                },
                instantiation: 0,
            },
            Signature {
                arguments: vec![t_mut_vec],
                result: t_unit,
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
            },
        );
        let e = FuncBuilder::ENTRY;
        let vp = b.param(t_mut_vec, OriginId(0));
        b.effect(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: clear_id,
                    link_name: s_clear,
                },
                args: vec![vp],
                track_caller: crate::jir::origin::CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::VecClear),
            },
            OriginId(0),
        );
        b.terminate(e, RTerm::Return(None));
        b.finish()
    };

    let mut table = BTreeMap::new();
    let mut funcs = BTreeMap::new();
    let mut live = BTreeSet::new();
    for (nm, f, sem) in [
        ("mk_vec", mk_vec_fn.clone(), None),
        ("push_item", push_fn.clone(), None),
        ("do_swap_remove", swap_fn.clone(), None),
        ("do_truncate", trunc_fn.clone(), None),
        ("do_clear", clear_fn.clone(), None),
        (
            "vec_clear_std",
            std_clear_fn,
            Some(BodySemantic::Standard(StandardOperation::VecClear)),
        ),
    ] {
        let jn = JsName::new(nm.to_owned());
        let mut item = make_link_item(nm, interns.clone(), false);
        if let Some(s) = sem {
            let body = Body::Function(mires_object::jir::semantic::FnBody {
                item: f.item,
                semantic: s,
                signature: f.sig.clone(),
                locals: IndexVec::new(),
                blocks: IndexVec::new(),
            });
            let summary = ItemSummary::synthetic_available(JsName::from(nm), Some(f.item));
            item.jir = crate::item::LinkJir::from_decoded(
                summary,
                body,
                crate::jir::origin::OriginTable::empty(StrId(0)),
                std::sync::Arc::new(interns.clone()),
            );
        }
        table.insert(jn.clone(), item);
        funcs.insert(jn.clone(), Ok(f));
        live.insert(jn);
    }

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
    let layout = soa.layouts.get(&t_item).expect(
        "Item with VecClear/VecTruncate/VecSwapRemove and dead stdlib clear must select SoA",
    );
    assert_eq!(layout.cap_col_name(), "f1");

    // Fail-closed negative: taking a fn pointer to `vec_clear_std` MUST disqualify `Item`.
    {
        let mut fn_ptr_b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 10,
                    local_hash: 65,
                },
                instantiation: 0,
            },
            Signature {
                arguments: Vec::new(),
                result: t_unit,
                abi: AbiSignature::default(),
            },
        );
        let e = FuncBuilder::ENTRY;
        let _fp = fn_ptr_b.op(
            e,
            OpKind::Const(ConstTree::Global {
                target: crate::jir::semantic::GlobalReference::Function(
                    mires_object::jir::semantic::DirectItemRef {
                        item: clear_id,
                        link_name: s_clear,
                    },
                ),
                offset: 0,
            }),
            t_u32,
            OriginId(0),
        );
        fn_ptr_b.terminate(e, RTerm::Return(None));
        let mut t2 = table.clone();
        let mut f2 = funcs.clone();
        let mut l2 = live.clone();
        let fp_name = JsName::new("take_clear_ptr".to_owned());
        t2.insert(
            fp_name.clone(),
            make_link_item("take_clear_ptr", interns.clone(), false),
        );
        f2.insert(fp_name.clone(), Ok(fn_ptr_b.finish()));
        l2.insert(fp_name);
        let p2 = plan(&t2, &f2, &BTreeMap::<JsName, ()>::new(), &l2, &opts, &heap);
        assert!(
            !p2.layouts.contains_key(&t_item),
            "fn-ptr escape to intercepted Vec::clear must disqualify Item fail-closed"
        );
    }

    let refs: BTreeSet<JsName> = soa.all_helper_names().into_iter().collect();
    let helpers = crate::lower::js::soa::needed_helper_items(&soa, &refs, &BTreeSet::new());
    let mut program = String::from(
        "const __rt = { js_abort(m) { throw new Error('ABORT:' + m); }, js_panic_error(m) { throw new Error('PANIC:' + m); } };\n",
    );
    for h in &helpers {
        program.push_str(&h.js);
    }
    program.push_str(&lower_soa_test_fn(
        "mk_vec", &mk_vec_fn, &interns, &opts, &heap, &soa,
    ));
    program.push('\n');
    program.push_str(&lower_soa_test_fn(
        "push_item",
        &push_fn,
        &interns,
        &opts,
        &heap,
        &soa,
    ));
    program.push('\n');
    program.push_str(&lower_soa_test_fn(
        "do_swap_remove",
        &swap_fn,
        &interns,
        &opts,
        &heap,
        &soa,
    ));
    program.push('\n');
    program.push_str(&lower_soa_test_fn(
        "do_truncate",
        &trunc_fn,
        &interns,
        &opts,
        &heap,
        &soa,
    ));
    program.push('\n');
    program.push_str(&lower_soa_test_fn(
        "do_clear", &clear_fn, &interns, &opts, &heap, &soa,
    ));
    program.push_str(
        "\nconst v = mk_vec();\n\
         for (let i = 0; i < 5; i++) push_item(v, i === 2 ? null : (i + 10), i * 10.5);\n\
         if (v.len !== 5 || v.buf.f0.length !== 5) throw new Error('init len');\n\
         const r1 = do_swap_remove(v, 1);\n\
         if (r1.payload !== 11 || r1.val !== 10.5) throw new Error('bad r1: ' + JSON.stringify(r1));\n\
         if (v.len !== 4 || v.buf.f0.length !== 4 || v.buf.f0[1] !== 14 || v.buf.f1[1] !== 42) throw new Error('bad swap1');\n\
         if (!%HasFastPackedElements(v.buf.f0)) throw new Error('HOLEY after swap1');\n\
         const rLast = do_swap_remove(v, 3);\n\
         if (rLast.payload !== 13 || rLast.val !== 31.5 || v.len !== 3 || v.buf.f0.length !== 3) throw new Error('bad swapLast');\n\
         let oobMsg = '';\n\
         try { do_swap_remove(v, 3); } catch (e) { oobMsg = e.message; }\n\
         if (oobMsg !== 'PANIC:swap_remove index (is 3) should be < len (is 3)') throw new Error('bad oob: ' + oobMsg);\n\
         do_truncate(v, 99);\n\
         if (v.len !== 3 || v.buf.f0.length !== 3) throw new Error('truncate no-op failed');\n\
         do_truncate(v, 1);\n\
         if (v.len !== 1 || v.buf.f0.length !== 1 || v.buf.f0[0] !== 10) throw new Error('truncate(1) failed');\n\
         if (!%HasFastPackedElements(v.buf.f0)) throw new Error('HOLEY after truncate');\n\
         do_clear(v);\n\
         if (v.len !== 0 || v.buf.f0.length !== 0) throw new Error('clear failed');\n\
         if (!%HasFastPackedElements(v.buf.f0)) throw new Error('HOLEY after clear');\n\
         push_item(v, 77, 3.25);\n\
         if (v.len !== 1 || v.buf.f0.length !== 1 || v.buf.f0[0] !== 77 || v.buf.f1[0] !== 3.25) throw new Error('re-push failed');\n\
         if (!%HasFastPackedElements(v.buf.f0)) throw new Error('HOLEY after re-push');\n\
         console.log('METHODS_SOA_OK');\n",
    );

    let output = std::process::Command::new("node")
        .arg("--allow-natives-syntax")
        .arg("-e")
        .arg(&program)
        .output()
        .expect("run node");
    assert!(
        output.status.success()
            && String::from_utf8_lossy(&output.stdout).contains("METHODS_SOA_OK"),
        "SoA methods Node test failed:\nstdout: {}\nstderr: {}\nprogram:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
        program
    );
}

#[test]
fn soa_20_field_coinductive_rcfree_and_opaque_repr_bodies_with_fail_closed_negatives() {
    use crate::plan::native_types::NativeBody;
    use mires_jsast::jsast;

    enum Variant {
        Clean20,
        TooMany25,
        OwnDrop,
        RcCounted,
        ReprBareElem,
        ReprTouchesBuf,
    }

    let run_variant = |variant: Variant| -> Option<usize> {
        let mut interns = Interns::new();
        let s_big = interns.intern_str("BigRecord");
        let s_rc = interns.intern_str("RcStr");
        let s_str = interns.intern_str("String");
        let s_vec = interns.intern_str("Vec");
        let s_map = interns.intern_str("BTreeMap");
        let s_buf = interns.intern_str("buf");
        let s_len = interns.intern_str("len");
        let s_new = interns.intern_str("vec_new");
        let s_map_get = interns.intern_str("map_get_vec");

        let t_unit = TypeId(1);
        let t_u32 = TypeId(2);
        let t_bool = TypeId(3);
        let t_f64 = TypeId(4);
        let t_str = TypeId(5);
        let t_rc_str = TypeId(6);
        let t_mut_rc = TypeId(7);
        let t_big = TypeId(8);
        let t_vec = TypeId(9);
        let t_map = TypeId(10);
        let t_ref_map = TypeId(11);
        let t_ref_vec = TypeId(12);
        let t_mut_big = TypeId(13);

        interns.types.insert(TypeDescriptor {
            id: t_unit,
            name: None,
            kind: TypeKind::Tuple(Vec::new()),
            layout: LayoutFacts::zst(),
            js: base_facts(t_unit),
        });
        let mut u32_d = TypeDescriptor {
            id: t_u32,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: base_facts(t_u32),
        };
        u32_d.js.shape = JsShape::Int(IntFacts {
            signed: false,
            width: IntWidth::W32,
        });
        interns.types.insert(u32_d);
        interns.types.insert(TypeDescriptor {
            id: t_bool,
            name: None,
            kind: TypeKind::Bool,
            layout: LayoutFacts::sized(1, std::num::NonZeroU64::MIN),
            js: base_facts(t_bool),
        });
        interns.types.insert(TypeDescriptor {
            id: t_f64,
            name: None,
            kind: TypeKind::Float(mires_object::jir::types::FloatWidth::F64),
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(8).unwrap()),
            js: base_facts(t_f64),
        });

        let str_layout = LayoutFacts::sized(12, std::num::NonZeroU64::new(4).unwrap())
            .with_drop(mires_object::jir::types::DropKind::Structural);
        let mut str_d = TypeDescriptor {
            id: t_str,
            name: Some(s_str),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 11,
                    local_hash: 1,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_str,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_buf),
                        ty: t_u32,
                        offset: 0,
                    }]),
                    meta: StructMeta {
                        candidate: StructCandidate::String,
                        ..StructMeta::default()
                    },
                },
            },
            layout: str_layout,
            js: base_facts(t_str),
        };
        str_d.js.is_indirect = true;
        str_d.js.needs_clone = true;
        interns.types.insert(str_d);

        let rc_layout = LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap())
            .with_drop(mires_object::jir::types::DropKind::Own);
        let mut rc_d = TypeDescriptor {
            id: t_rc_str,
            name: Some(s_rc),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 11,
                    local_hash: 2,
                },
                args: vec![t_str],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_rc,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_buf),
                        ty: t_u32,
                        offset: 0,
                    }]),
                    meta: StructMeta {
                        candidate: StructCandidate::Rc(HeapAllocator::Global),
                        ..StructMeta::default()
                    },
                },
            },
            layout: rc_layout,
            js: base_facts(t_rc_str),
        };
        rc_d.js.is_indirect = false;
        rc_d.js.needs_clone = false;
        interns.types.insert(rc_d);

        let mk_ref = |id: TypeId, pointee: TypeId, mutable: bool| {
            let mut d = TypeDescriptor {
                id,
                name: None,
                kind: TypeKind::Reference { pointee, mutable },
                layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
                js: base_facts(id),
            };
            d.js.shape = JsShape::Pointer(PointerForm::Thin);
            d
        };
        interns.types.insert(mk_ref(t_mut_rc, t_rc_str, true));
        interns.types.insert(mk_ref(t_mut_big, t_big, true));

        let n_fields = if matches!(variant, Variant::TooMany25) {
            25
        } else {
            20
        };
        let mut fields = Vec::with_capacity(n_fields);
        for i in 0..n_fields {
            let fname = interns.intern_str(&format!("field_{i}"));
            let fty = match i {
                0 => t_rc_str,
                1 => t_str,
                2..=5 => t_f64,
                6..=9 => t_bool,
                _ => t_u32,
            };
            fields.push(FieldDescriptor {
                key: FieldKey::Name(fname),
                ty: fty,
                offset: (i as u64) * 8,
            });
        }
        let big_drop = if matches!(variant, Variant::OwnDrop) {
            mires_object::jir::types::DropKind::Own
        } else {
            mires_object::jir::types::DropKind::Structural
        };
        let big_layout =
            LayoutFacts::sized((n_fields as u64) * 8, std::num::NonZeroU64::new(8).unwrap())
                .with_drop(big_drop);
        let mut big_d = TypeDescriptor {
            id: t_big,
            name: Some(s_big),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 11,
                    local_hash: 3,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_big,
                    fields: IndexVec::from(fields),
                    meta: StructMeta::default(),
                },
            },
            layout: big_layout,
            js: base_facts(t_big),
        };
        big_d.js.is_indirect = true;
        big_d.js.needs_clone = true;
        interns.types.insert(big_d);

        let vec_layout = LayoutFacts::sized(12, std::num::NonZeroU64::new(4).unwrap())
            .with_drop(mires_object::jir::types::DropKind::Structural);
        let mut vec_d = TypeDescriptor {
            id: t_vec,
            name: Some(s_vec),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 11,
                    local_hash: 4,
                },
                args: vec![t_big],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_vec,
                    fields: IndexVec::from(vec![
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
                    ]),
                    meta: StructMeta {
                        candidate: StructCandidate::Vec(HeapAllocator::Global),
                        ..StructMeta::default()
                    },
                },
            },
            layout: vec_layout,
            js: base_facts(t_vec),
        };
        vec_d.js.is_indirect = true;
        vec_d.js.needs_clone = true;
        interns.types.insert(vec_d);

        let map_val_ty = if matches!(variant, Variant::ReprBareElem) {
            t_big
        } else {
            t_vec
        };
        let mut map_d = TypeDescriptor {
            id: t_map,
            name: Some(s_map),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 11,
                    local_hash: 5,
                },
                args: vec![t_u32, map_val_ty],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_map,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_buf),
                        ty: t_u32,
                        offset: 0,
                    }]),
                    meta: StructMeta {
                        candidate: StructCandidate::BTreeMap(HeapAllocator::Global),
                        ..StructMeta::default()
                    },
                },
            },
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
            js: base_facts(t_map),
        };
        map_d.js.is_indirect = true;
        map_d.js.needs_clone = true;
        interns.types.insert(map_d);
        interns.types.insert(mk_ref(t_ref_map, t_map, false));
        interns.types.insert(mk_ref(t_ref_vec, map_val_ty, false));

        // Main fn creates `Vec<BigRecord>` and calls `map_get_vec(&BTreeMap<u32, Vec<BigRecord>>)`.
        let main_fn = {
            let mut b = FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: 11,
                        local_hash: 10,
                    },
                    instantiation: 0,
                },
                Signature {
                    arguments: vec![t_ref_map],
                    result: t_vec,
                    abi: AbiSignature {
                        parameters: 1,
                        ..AbiSignature::default()
                    },
                },
            );
            let e = FuncBuilder::ENTRY;
            let m = b.param(t_ref_map, OriginId(0));
            let _got = b.op(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 11,
                                local_hash: 11,
                            },
                            instantiation: 0,
                        },
                        link_name: s_map_get,
                    },
                    args: vec![m],
                    track_caller: crate::jir::origin::CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::BTreeMapGet),
                },
                t_ref_vec,
                OriginId(0),
            );
            let v = b.op(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 11,
                                local_hash: 12,
                            },
                            instantiation: 0,
                        },
                        link_name: s_new,
                    },
                    args: Vec::new(),
                    track_caller: crate::jir::origin::CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::NativeVecNew),
                },
                t_vec,
                OriginId(0),
            );
            b.terminate(e, RTerm::Return(Some(v)));
            b.finish()
        };

        let mut table = BTreeMap::new();
        let mut funcs = BTreeMap::new();
        let mut repr_bodies: BTreeMap<JsName, NativeBody> = BTreeMap::new();
        let mut live = BTreeSet::new();

        let main_name = JsName::new("use_big".to_owned());
        table.insert(
            main_name.clone(),
            make_link_item("use_big", interns.clone(), false),
        );
        funcs.insert(main_name.clone(), Ok(main_fn));
        live.insert(main_name);

        let attach_fn_body = |item: &mut LinkItem,
                              name: &str,
                              f_item: ItemId,
                              semantic: BodySemantic,
                              sig: Signature| {
            let body = Body::Function(mires_object::jir::semantic::FnBody {
                item: f_item,
                semantic,
                signature: sig,
                locals: IndexVec::new(),
                blocks: IndexVec::new(),
            });
            let summary = ItemSummary::synthetic_available(JsName::from(name), Some(f_item));
            item.jir = crate::item::LinkJir::from_decoded(
                summary,
                body,
                crate::jir::origin::OriginTable::empty(StrId(0)),
                std::sync::Arc::new(interns.clone()),
            );
        };

        // `RcStr::drop` in `repr_bodies`: `[return;]` for rcfree, vs `$rc`-decrementing for rc_counted!
        let rc_drop_name = JsName::new("rc_str_drop".to_owned());
        let mut rc_drop_item = make_link_item("rc_str_drop", interns.clone(), false);
        attach_fn_body(
            &mut rc_drop_item,
            "rc_str_drop",
            ItemId {
                definition: DefinitionId {
                    crate_id: 11,
                    local_hash: 20,
                },
                instantiation: 0,
            },
            BodySemantic::Standard(StandardOperation::RcDrop),
            Signature {
                arguments: vec![t_mut_rc],
                result: t_unit,
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
            },
        );
        table.insert(rc_drop_name.clone(), rc_drop_item);
        let rc_drop_stmts = if matches!(variant, Variant::RcCounted) {
            vec![jsast::expr_stmt(jsast::compound_assign(
                jsast::CompoundOp::Sub,
                jsast::AssignTarget::member(jsast::id("p0"), "$rc"),
                jsast::num(1),
            ))]
        } else {
            vec![jsast::ret_void()]
        };
        repr_bodies.insert(
            rc_drop_name.clone(),
            NativeBody {
                parameters: vec!["p0".to_owned()],
                statements: rc_drop_stmts,
            },
        );
        live.insert(rc_drop_name);

        // Inert `[return;]` DropGlue stub on `BigRecord` in `repr_bodies` (must NOT taint `BigRecord`!).
        let dg_name = JsName::new("drop_glue_big".to_owned());
        let mut dg_item = make_link_item("drop_glue_big", interns.clone(), false);
        attach_fn_body(
            &mut dg_item,
            "drop_glue_big",
            ItemId {
                definition: DefinitionId {
                    crate_id: 11,
                    local_hash: 21,
                },
                instantiation: 0,
            },
            BodySemantic::DropGlue {
                ty: t_big,
                loop_bound: mires_object::jir::semantic::DropGlueLoop::General,
            },
            Signature {
                arguments: vec![t_mut_big],
                result: t_unit,
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
            },
        );
        table.insert(dg_name.clone(), dg_item);
        repr_bodies.insert(
            dg_name.clone(),
            NativeBody {
                parameters: vec!["p0".to_owned()],
                statements: vec![jsast::ret_void()],
            },
        );
        live.insert(dg_name);

        // Active `BTreeMap<u32, Vec<BigRecord>>::get` `NativeBody` in `repr_bodies`.
        let map_get_name = JsName::new("map_get_vec".to_owned());
        let mut map_get_item = make_link_item("map_get_vec", interns.clone(), false);
        attach_fn_body(
            &mut map_get_item,
            "map_get_vec",
            ItemId {
                definition: DefinitionId {
                    crate_id: 11,
                    local_hash: 11,
                },
                instantiation: 0,
            },
            BodySemantic::Standard(StandardOperation::BTreeMapGet),
            Signature {
                arguments: vec![t_ref_map],
                result: t_ref_vec,
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
            },
        );
        table.insert(map_get_name.clone(), map_get_item);
        let map_get_stmts = if matches!(variant, Variant::ReprTouchesBuf) {
            vec![jsast::ret(jsast::member(jsast::id("p0"), "buf"))]
        } else {
            vec![jsast::ret(jsast::method_call(
                jsast::id("p0"),
                "get",
                vec![jsast::num(0)],
            ))]
        };
        repr_bodies.insert(
            map_get_name.clone(),
            NativeBody {
                parameters: vec!["p0".to_owned()],
                statements: map_get_stmts,
            },
        );
        live.insert(map_get_name);

        let opts = speed_opts();
        let heap = enabled_heap(None).with_native_string(true);
        let p = plan(&table, &funcs, &repr_bodies, &live, &opts, &heap);
        p.layouts.get(&t_big).map(|l| l.fields.len())
    };

    assert_eq!(
        run_variant(Variant::Clean20),
        Some(20),
        "20-field coinductively drop-free struct (rcfree Rc + native String + opaque BTreeMap<u32, Vec<T>> + [return;] drop stub) must commit to SoA"
    );
    assert_eq!(
        run_variant(Variant::TooMany25),
        None,
        "25-field struct (> MAX_SOA_FIELDS = 24) must be rejected"
    );
    assert_eq!(
        run_variant(Variant::OwnDrop),
        None,
        "struct with custom impl Drop (has_own_drop) must fail closed"
    );
    assert_eq!(
        run_variant(Variant::RcCounted),
        None,
        "struct with refcounted (non-rcfree) Rc field must fail closed"
    );
    assert_eq!(
        run_variant(Variant::ReprBareElem),
        None,
        "active repr_body holding bare T (BTreeMap<u32, T>) must fail closed"
    );
    assert_eq!(
        run_variant(Variant::ReprTouchesBuf),
        None,
        "active repr_body accessing `.buf` must fail closed"
    );
}

#[test]
fn profitability_rejects_empty_new_loop_stack_churn_and_retains_persistent_buffers() {
    use crate::jir::repr::{BlockTarget, SwitchCase};
    use crate::jir::semantic::BinaryOp;

    let opts = speed_opts();
    let heap = enabled_heap(None);

    let run_multi = |entries: Vec<(&str, Func, Interns, bool)>| -> SoaPlan {
        let mut table = BTreeMap::new();
        let mut funcs = BTreeMap::new();
        let mut live = BTreeSet::new();
        for (name, func, interns, exported) in entries {
            let js = JsName::new(name.to_owned());
            table.insert(js.clone(), make_link_item(name, interns, exported));
            funcs.insert(js.clone(), Ok(func));
            live.insert(js);
        }
        plan(
            &table,
            &funcs,
            &BTreeMap::<JsName, ()>::new(),
            &live,
            &opts,
            &heap,
        )
    };

    let build_loop_driver = |local_hash: u64,
                             f: &Fixture,
                             body_fn: &dyn Fn(&mut FuncBuilder, RBlockId, ValueId)|
     -> Func {
        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 21,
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

    let emit_push_pop = |b: &mut FuncBuilder,
                         blk: RBlockId,
                         f: &Fixture,
                         s_push: StrId,
                         s_pop: StrId,
                         v_init: ValueId,
                         do_pop: bool| {
        let cell = b.cell(f.t_vec, false, OriginId(0));
        b.effect(blk, OpKind::CellAlloc(cell), OriginId(0));
        b.effect(blk, OpKind::CellStore { cell, v: v_init }, OriginId(0));
        let x = b.op(
            blk,
            OpKind::Const(ConstTree::Scalar {
                bits: 1.0f64.to_bits() as u128,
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
        let elem = b.op(
            blk,
            OpKind::Aggregate {
                ty: f.t_node,
                variant: 0,
                active_field: None,
                fields: vec![x, prev, z, st],
            },
            f.t_node,
            OriginId(0),
        );
        let vr = b.op(
            blk,
            OpKind::BorrowView {
                root: Root::Cell(cell),
                path: Vec::new(),
                mutable: true,
            },
            f.t_mut_vec,
            OriginId(0),
        );
        b.effect(
            blk,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 21,
                            local_hash: 201,
                        },
                        instantiation: 0,
                    },
                    link_name: s_push,
                },
                args: vec![vr, elem],
                track_caller: crate::jir::origin::CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::NativeVecPush),
            },
            OriginId(0),
        );
        if do_pop {
            let vr2 = b.op(
                blk,
                OpKind::BorrowView {
                    root: Root::Cell(cell),
                    path: Vec::new(),
                    mutable: true,
                },
                f.t_mut_vec,
                OriginId(0),
            );
            b.op(
                blk,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 21,
                                local_hash: 202,
                            },
                            instantiation: 0,
                        },
                        link_name: s_pop,
                    },
                    args: vec![vr2],
                    track_caller: crate::jir::origin::CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::NativeVecPop),
                },
                f.t_unit,
                OriginId(0),
            );
        }
    };

    // 1. Short-lived loop-local `Vec::new()` + `push` + `pop` DFS stack (`bulk_total == 0`) -> REJECTED!
    {
        let mut f = build_node_fixture();
        let s_new = f.interns.intern_str("mires_vec_new");
        let s_push = f.interns.intern_str("mires_vec_push");
        let s_pop = f.interns.intern_str("mires_vec_pop");
        let func = build_loop_driver(1, &f, &|b, body, _| {
            let v = b.op(
                body,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 21,
                                local_hash: 200,
                            },
                            instantiation: 0,
                        },
                        link_name: s_new,
                    },
                    args: Vec::new(),
                    track_caller: crate::jir::origin::CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::NativeVecNew),
                },
                f.t_vec,
                OriginId(0),
            );
            emit_push_pop(b, body, &f, s_push, s_pop, v, true);
        });
        assert!(
            run_plan(func, f.interns, &opts, &heap, true).is_empty(),
            "loop-local Vec::new() + push + pop DFS stack must be rejected by profitability"
        );
    }

    // 2. Inter-procedural loop-callee `visit()` creating `Vec::new()` (via `OpKind::Const` or
    //    `NativeVecNew`) + `push` + `pop` called from outer loop (`Frame<'_>` shape) -> REJECTED!
    for use_const_empty in [false, true] {
        let mut f = build_node_fixture();
        let s_new = f.interns.intern_str("mires_vec_new");
        let s_push = f.interns.intern_str("mires_vec_push");
        let s_pop = f.interns.intern_str("mires_vec_pop");
        let s_visit = f.interns.intern_str("visit_tree");

        let mut bv = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 21,
                    local_hash: 2,
                },
                instantiation: 0,
            },
            Signature {
                arguments: Vec::new(),
                result: f.t_unit,
                abi: AbiSignature::default(),
            },
        );
        let v = if use_const_empty {
            bv.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Aggregate(Vec::new())),
                f.t_vec,
                OriginId(0),
            )
        } else {
            bv.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 21,
                                local_hash: 200,
                            },
                            instantiation: 0,
                        },
                        link_name: s_new,
                    },
                    args: Vec::new(),
                    track_caller: crate::jir::origin::CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::NativeVecNew),
                },
                f.t_vec,
                OriginId(0),
            )
        };
        emit_push_pop(&mut bv, FuncBuilder::ENTRY, &f, s_push, s_pop, v, true);
        bv.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
        let visit_fn = bv.finish();

        let driver_fn = build_loop_driver(3, &f, &|b, body, _| {
            b.effect(
                body,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 21,
                                local_hash: 2,
                            },
                            instantiation: 0,
                        },
                        link_name: s_visit,
                    },
                    args: Vec::new(),
                    track_caller: crate::jir::origin::CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                OriginId(0),
            );
        });
        let soa = run_multi(vec![
            ("driver", driver_fn, f.interns.clone(), true),
            ("visit_tree", visit_fn, f.interns, false),
        ]);
        assert!(
            soa.is_empty(),
            "loop-callee DFS stack (const_empty={use_const_empty}) must be rejected"
        );
    }

    // 3. Persistent `Vec::new()` + `push` + `pop` constructed OUTSIDE loops (eff_depth == 0) -> RETAINED!
    {
        let mut f = build_node_fixture();
        let s_new = f.interns.intern_str("mires_vec_new");
        let s_push = f.interns.intern_str("mires_vec_push");
        let s_pop = f.interns.intern_str("mires_vec_pop");
        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 21,
                    local_hash: 4,
                },
                instantiation: 0,
            },
            Signature {
                arguments: Vec::new(),
                result: f.t_unit,
                abi: AbiSignature::default(),
            },
        );
        let v = b.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 21,
                            local_hash: 200,
                        },
                        instantiation: 0,
                    },
                    link_name: s_new,
                },
                args: Vec::new(),
                track_caller: crate::jir::origin::CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::NativeVecNew),
            },
            f.t_vec,
            OriginId(0),
        );
        emit_push_pop(&mut b, FuncBuilder::ENTRY, &f, s_push, s_pop, v, true);
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
        assert!(
            run_plan(b.finish(), f.interns, &opts, &heap, true)
                .layouts
                .contains_key(&f.t_node),
            "non-loop persistent Vec::new() + push + pop must retain SoA"
        );
    }

    // 4. Bulk `Vec::with_capacity(dynamic_n)` + `pop` inside a loop -> RETAINED!
    {
        let mut f = build_node_fixture();
        let s_wcap = f.interns.intern_str("mires_vec_with_capacity");
        let s_push = f.interns.intern_str("mires_vec_push");
        let s_pop = f.interns.intern_str("mires_vec_pop");
        let func = build_loop_driver(5, &f, &|b, body, n_in| {
            let v = b.op(
                body,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 21,
                                local_hash: 203,
                            },
                            instantiation: 0,
                        },
                        link_name: s_wcap,
                    },
                    args: vec![n_in],
                    track_caller: crate::jir::origin::CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::NativeVecWithCapacity),
                },
                f.t_vec,
                OriginId(0),
            );
            emit_push_pop(b, body, &f, s_push, s_pop, v, true);
        });
        assert!(
            run_plan(func, f.interns, &opts, &heap, true)
                .layouts
                .contains_key(&f.t_node),
            "bulk Vec::with_capacity(dynamic) + pop must retain SoA"
        );
    }

    // 5. Pure-TypedArray `Vec::new()` + `push` without `pop` (e.g. `Node` / `Particle` inside an
    //    outer driver loop) -> RETAINED!
    {
        let mut f = build_node_fixture();
        let s_new = f.interns.intern_str("mires_vec_new");
        let s_push = f.interns.intern_str("mires_vec_push");
        let s_pop = f.interns.intern_str("mires_vec_pop");
        let func = build_loop_driver(6, &f, &|b, body, _| {
            let v = b.op(
                body,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 21,
                                local_hash: 200,
                            },
                            instantiation: 0,
                        },
                        link_name: s_new,
                    },
                    args: Vec::new(),
                    track_caller: crate::jir::origin::CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::NativeVecNew),
                },
                f.t_vec,
                OriginId(0),
            );
            emit_push_pop(b, body, &f, s_push, s_pop, v, false);
        });
        assert!(
            run_plan(func, f.interns, &opts, &heap, true)
                .layouts
                .contains_key(&f.t_node),
            "pure-TypedArray Vec::new() without pop must retain SoA"
        );
    }

    // 6. `JsRef`-bearing struct with `Vec::new()` directly inside a local loop (`bulk_total == 0`,
    //    no non-loop `EmptyNew`, even with `pop_count == 0`) -> REJECTED!
    //    Same `JsRef`-bearing struct constructed via `Vec::new()` at function entry and populated
    //    in an inner loop (even under an outer benchmark driver loop) -> RETAINED!
    {
        let build_jsref_interns =
            || -> (Interns, TypeId, TypeId, TypeId, TypeId, TypeId, TypeId) {
                let mut interns = Interns::new();
                let s_str = interns.intern_str("String");
                let s_rec = interns.intern_str("JsRefRec");
                let s_vec = interns.intern_str("Vec");
                let s_buf = interns.intern_str("buf");
                let s_len = interns.intern_str("len");
                let s_label = interns.intern_str("label");
                let s_val = interns.intern_str("val");
                let t_unit = TypeId(1);
                let t_u32 = TypeId(2);
                let t_bool = TypeId(3);
                let t_f64 = TypeId(4);
                let t_str = TypeId(5);
                let t_rec = TypeId(6);
                let t_vec = TypeId(7);
                let t_mut_vec = TypeId(8);
                interns.types.insert(TypeDescriptor {
                    id: t_unit,
                    name: None,
                    kind: TypeKind::Tuple(Vec::new()),
                    layout: LayoutFacts::zst(),
                    js: base_facts(t_unit),
                });
                let mut u32_d = TypeDescriptor {
                    id: t_u32,
                    name: None,
                    kind: TypeKind::Integer {
                        signed: false,
                        width: IntWidth::W32,
                    },
                    layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
                    js: base_facts(t_u32),
                };
                u32_d.js.shape = JsShape::Int(IntFacts {
                    signed: false,
                    width: IntWidth::W32,
                });
                interns.types.insert(u32_d);
                interns.types.insert(TypeDescriptor {
                    id: t_bool,
                    name: None,
                    kind: TypeKind::Bool,
                    layout: LayoutFacts::sized(1, std::num::NonZeroU64::MIN),
                    js: base_facts(t_bool),
                });
                interns.types.insert(TypeDescriptor {
                    id: t_f64,
                    name: None,
                    kind: TypeKind::Float(mires_object::jir::types::FloatWidth::F64),
                    layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(8).unwrap()),
                    js: base_facts(t_f64),
                });
                let mut str_d = TypeDescriptor {
                    id: t_str,
                    name: Some(s_str),
                    kind: TypeKind::Adt {
                        def: DefinitionId {
                            crate_id: 22,
                            local_hash: 1,
                        },
                        args: Vec::new(),
                        abi: NominalAbi::Rust,
                        boundary: PinnedBoundary::None,
                        kind: AdtKind::Struct {
                            name: s_str,
                            fields: IndexVec::from(vec![FieldDescriptor {
                                key: FieldKey::Name(s_buf),
                                ty: t_u32,
                                offset: 0,
                            }]),
                            meta: StructMeta {
                                candidate: StructCandidate::String,
                                boundary_kind: mires_object::jir::types::StructBoundaryKind::String,
                                ..StructMeta::default()
                            },
                        },
                    },
                    layout: LayoutFacts::sized(12, std::num::NonZeroU64::new(4).unwrap())
                        .with_drop(mires_object::jir::types::DropKind::Structural),
                    js: base_facts(t_str),
                };
                str_d.js.is_indirect = true;
                str_d.js.needs_clone = true;
                interns.types.insert(str_d);
                let mut rec_d = TypeDescriptor {
                    id: t_rec,
                    name: Some(s_rec),
                    kind: TypeKind::Adt {
                        def: DefinitionId {
                            crate_id: 22,
                            local_hash: 2,
                        },
                        args: Vec::new(),
                        abi: NominalAbi::Rust,
                        boundary: PinnedBoundary::None,
                        kind: AdtKind::Struct {
                            name: s_rec,
                            fields: IndexVec::from(vec![
                                FieldDescriptor {
                                    key: FieldKey::Name(s_label),
                                    ty: t_str,
                                    offset: 0,
                                },
                                FieldDescriptor {
                                    key: FieldKey::Name(s_val),
                                    ty: t_f64,
                                    offset: 12,
                                },
                            ]),
                            meta: StructMeta::default(),
                        },
                    },
                    layout: LayoutFacts::sized(24, std::num::NonZeroU64::new(8).unwrap())
                        .with_drop(mires_object::jir::types::DropKind::Structural),
                    js: base_facts(t_rec),
                };
                rec_d.js.is_indirect = true;
                rec_d.js.needs_clone = true;
                interns.types.insert(rec_d);
                let mut vec_d = TypeDescriptor {
                    id: t_vec,
                    name: Some(s_vec),
                    kind: TypeKind::Adt {
                        def: DefinitionId {
                            crate_id: 22,
                            local_hash: 3,
                        },
                        args: vec![t_rec],
                        abi: NominalAbi::Rust,
                        boundary: PinnedBoundary::None,
                        kind: AdtKind::Struct {
                            name: s_vec,
                            fields: IndexVec::from(vec![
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
                            ]),
                            meta: StructMeta {
                                candidate: StructCandidate::Vec(HeapAllocator::Global),
                                boundary_kind: mires_object::jir::types::StructBoundaryKind::Vec(
                                    HeapAllocator::Global,
                                ),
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
                let mut mv_d = TypeDescriptor {
                    id: t_mut_vec,
                    name: None,
                    kind: TypeKind::Reference {
                        pointee: t_vec,
                        mutable: true,
                    },
                    layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
                    js: base_facts(t_mut_vec),
                };
                mv_d.js.shape = JsShape::Pointer(PointerForm::Thin);
                interns.types.insert(mv_d);
                (interns, t_unit, t_u32, t_bool, t_rec, t_vec, t_mut_vec)
            };

        let heap_str = enabled_heap(None).with_native_string(true);

        // 6a: `Vec::new()` directly inside a local loop for `JsRef` struct -> REJECTED!
        let (mut interns, t_unit, t_u32, t_bool, _t_rec, t_vec, _t_mut_vec) = build_jsref_interns();
        let s_new = interns.intern_str("mires_vec_new");
        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 22,
                    local_hash: 10,
                },
                instantiation: 0,
            },
            Signature {
                arguments: vec![t_u32],
                result: t_unit,
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
            },
        );
        let n_in = b.param(t_u32, OriginId(0));
        let header = b.block();
        let body = b.block();
        let exit = b.block();
        let c0 = b.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            t_u32,
            OriginId(0),
        );
        b.terminate(
            FuncBuilder::ENTRY,
            RTerm::Goto(BlockTarget::new(header, vec![c0])),
        );
        let i = b.block_param(header, t_u32, OriginId(0));
        let cond = b.op(
            header,
            OpKind::Binary {
                op: BinaryOp::Lt,
                l: i,
                r: n_in,
                ty: t_u32,
            },
            t_bool,
            OriginId(0),
        );
        b.terminate(
            header,
            RTerm::Switch {
                scrut: cond,
                scrut_ty: t_bool,
                cases: vec![SwitchCase {
                    value: 1,
                    target: BlockTarget::bare(body),
                }],
                default: BlockTarget::bare(exit),
            },
        );
        let _v = b.op(
            body,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 22,
                            local_hash: 11,
                        },
                        instantiation: 0,
                    },
                    link_name: s_new,
                },
                args: Vec::new(),
                track_caller: crate::jir::origin::CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::NativeVecNew),
            },
            t_vec,
            OriginId(0),
        );
        let c1 = b.op(
            body,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            t_u32,
            OriginId(0),
        );
        let next_i = b.op(
            body,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: i,
                r: c1,
                ty: t_u32,
            },
            t_u32,
            OriginId(0),
        );
        b.terminate(body, RTerm::Goto(BlockTarget::new(header, vec![next_i])));
        b.terminate(exit, RTerm::Return(None));
        assert!(
            run_plan(b.finish(), interns, &opts, &heap_str, true).is_empty(),
            "loop-local Vec::new() for JsRef-bearing struct must be rejected by profitability"
        );

        // 6b: `run_once()` creates `Vec::new()` at entry (`local_d == 0`) and pushes in an inner
        //     loop (`growth_max_eff_depth == 2 > empty_new_max_eff_depth == 1`), called from outer
        //     driver loop -> RETAINED!
        let (mut interns, t_unit, t_u32, t_bool, t_rec, t_vec, t_mut_vec) = build_jsref_interns();
        let s_new = interns.intern_str("mires_vec_new");
        let s_push = interns.intern_str("mires_vec_push");
        let s_run = interns.intern_str("run_once");
        let mut br = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 22,
                    local_hash: 20,
                },
                instantiation: 0,
            },
            Signature {
                arguments: vec![t_u32, t_rec],
                result: t_unit,
                abi: AbiSignature {
                    parameters: 2,
                    ..AbiSignature::default()
                },
            },
        );
        let n_in = br.param(t_u32, OriginId(0));
        let rec_in = br.param(t_rec, OriginId(0));
        let v0 = br.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 22,
                            local_hash: 21,
                        },
                        instantiation: 0,
                    },
                    link_name: s_new,
                },
                args: Vec::new(),
                track_caller: crate::jir::origin::CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::NativeVecNew),
            },
            t_vec,
            OriginId(0),
        );
        let cell = br.cell(t_vec, false, OriginId(0));
        br.effect(FuncBuilder::ENTRY, OpKind::CellAlloc(cell), OriginId(0));
        br.effect(
            FuncBuilder::ENTRY,
            OpKind::CellStore { cell, v: v0 },
            OriginId(0),
        );
        let header = br.block();
        let body = br.block();
        let exit = br.block();
        let c0 = br.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            t_u32,
            OriginId(0),
        );
        br.terminate(
            FuncBuilder::ENTRY,
            RTerm::Goto(BlockTarget::new(header, vec![c0])),
        );
        let i = br.block_param(header, t_u32, OriginId(0));
        let cond = br.op(
            header,
            OpKind::Binary {
                op: BinaryOp::Lt,
                l: i,
                r: n_in,
                ty: t_u32,
            },
            t_bool,
            OriginId(0),
        );
        br.terminate(
            header,
            RTerm::Switch {
                scrut: cond,
                scrut_ty: t_bool,
                cases: vec![SwitchCase {
                    value: 1,
                    target: BlockTarget::bare(body),
                }],
                default: BlockTarget::bare(exit),
            },
        );
        let vr = br.op(
            body,
            OpKind::BorrowView {
                root: Root::Cell(cell),
                path: Vec::new(),
                mutable: true,
            },
            t_mut_vec,
            OriginId(0),
        );
        br.effect(
            body,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 22,
                            local_hash: 22,
                        },
                        instantiation: 0,
                    },
                    link_name: s_push,
                },
                args: vec![vr, rec_in],
                track_caller: crate::jir::origin::CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::NativeVecPush),
            },
            OriginId(0),
        );
        let c1 = br.op(
            body,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            t_u32,
            OriginId(0),
        );
        let next_i = br.op(
            body,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: i,
                r: c1,
                ty: t_u32,
            },
            t_u32,
            OriginId(0),
        );
        br.terminate(body, RTerm::Goto(BlockTarget::new(header, vec![next_i])));
        br.terminate(exit, RTerm::Return(None));
        let run_once_fn = br.finish();

        let mut bd = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 22,
                    local_hash: 23,
                },
                instantiation: 0,
            },
            Signature {
                arguments: vec![t_u32, t_rec],
                result: t_unit,
                abi: AbiSignature {
                    parameters: 2,
                    ..AbiSignature::default()
                },
            },
        );
        let dn = bd.param(t_u32, OriginId(0));
        let drec = bd.param(t_rec, OriginId(0));
        let dh = bd.block();
        let db = bd.block();
        let de = bd.block();
        let dc0 = bd.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            t_u32,
            OriginId(0),
        );
        bd.terminate(
            FuncBuilder::ENTRY,
            RTerm::Goto(BlockTarget::new(dh, vec![dc0])),
        );
        let di = bd.block_param(dh, t_u32, OriginId(0));
        let dcond = bd.op(
            dh,
            OpKind::Binary {
                op: BinaryOp::Lt,
                l: di,
                r: dn,
                ty: t_u32,
            },
            t_bool,
            OriginId(0),
        );
        bd.terminate(
            dh,
            RTerm::Switch {
                scrut: dcond,
                scrut_ty: t_bool,
                cases: vec![SwitchCase {
                    value: 1,
                    target: BlockTarget::bare(db),
                }],
                default: BlockTarget::bare(de),
            },
        );
        bd.effect(
            db,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 22,
                            local_hash: 20,
                        },
                        instantiation: 0,
                    },
                    link_name: s_run,
                },
                args: vec![dn, drec],
                track_caller: crate::jir::origin::CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            OriginId(0),
        );
        let dc1 = bd.op(
            db,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            t_u32,
            OriginId(0),
        );
        let dnext = bd.op(
            db,
            OpKind::Binary {
                op: BinaryOp::Add,
                l: di,
                r: dc1,
                ty: t_u32,
            },
            t_u32,
            OriginId(0),
        );
        bd.terminate(db, RTerm::Goto(BlockTarget::new(dh, vec![dnext])));
        bd.terminate(de, RTerm::Return(None));
        let driver_fn = bd.finish();

        let mut table = BTreeMap::new();
        let mut funcs = BTreeMap::new();
        let mut live = BTreeSet::new();
        for (nm, f_ir, exp) in [
            ("driver", driver_fn, false),
            ("run_once", run_once_fn, false),
        ] {
            let jn = JsName::new(nm.to_owned());
            table.insert(jn.clone(), make_link_item(nm, interns.clone(), exp));
            funcs.insert(jn.clone(), Ok(f_ir));
            live.insert(jn);
        }
        let soa = plan(
            &table,
            &funcs,
            &BTreeMap::<JsName, ()>::new(),
            &live,
            &opts,
            &heap_str,
        );
        assert!(
            soa.layouts.contains_key(&t_rec),
            "persistent JsRef buffer built at function entry and grown in inner loop must retain SoA"
        );
    }
}

#[test]
fn boundary_kind_accepts_pure_rust_stdlib_fields_and_rejects_js_host_and_pinned_boundary() {
    use crate::plan::native_types::NativeBody;
    use mires_jsast::jsast;
    use mires_object::jir::types::{EnumBoundaryKind, StructBoundaryKind};

    enum Case {
        AllPureStdlib,
        JsObjectField,
        HostAnyField,
        OpaqueEnumField,
        PinnedHostField,
        RcCountedOptionField,
    }

    let run_case = |case: Case| -> Option<Vec<SoaScalar>> {
        let mut interns = Interns::new();
        let s_none = interns.intern_str("None");
        let s_some = interns.intern_str("Some");
        let s_ok = interns.intern_str("Ok");
        let s_err = interns.intern_str("Err");
        let s_f0 = interns.intern_str("_0");
        let s_buf = interns.intern_str("buf");
        let s_len = interns.intern_str("len");
        let s_str = interns.intern_str("String");
        let s_vec = interns.intern_str("Vec");
        let s_box = interns.intern_str("Box");
        let s_rc = interns.intern_str("Rc");
        let s_opt_f64 = interns.intern_str("OptionF64");
        let s_opt_rc = interns.intern_str("OptionRc");
        let s_res = interns.intern_str("ResultU32");
        let s_bad = interns.intern_str("BadHost");
        let s_elem = interns.intern_str("Elem");
        let s_new = interns.intern_str("vec_new");

        let t_unit = TypeId(1);
        let t_u32 = TypeId(2);
        let t_f64 = TypeId(3);
        let t_str = TypeId(4);
        let t_vec_u32 = TypeId(5);
        let t_box_u32 = TypeId(6);
        let t_rc_str = TypeId(7);
        let t_mut_rc = TypeId(8);
        let t_opt_f64 = TypeId(9);
        let t_opt_rc = TypeId(10);
        let t_res_u32 = TypeId(11);
        let t_extra = TypeId(12);
        let t_elem = TypeId(13);
        let t_vec_elem = TypeId(14);

        interns.types.insert(TypeDescriptor {
            id: t_unit,
            name: None,
            kind: TypeKind::Tuple(Vec::new()),
            layout: LayoutFacts::zst(),
            js: base_facts(t_unit),
        });
        let mut u32_d = TypeDescriptor {
            id: t_u32,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: base_facts(t_u32),
        };
        u32_d.js.shape = JsShape::Int(IntFacts {
            signed: false,
            width: IntWidth::W32,
        });
        interns.types.insert(u32_d);
        interns.types.insert(TypeDescriptor {
            id: t_f64,
            name: None,
            kind: TypeKind::Float(mires_object::jir::types::FloatWidth::F64),
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(8).unwrap()),
            js: base_facts(t_f64),
        });

        let mut str_d = TypeDescriptor {
            id: t_str,
            name: Some(s_str),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 23,
                    local_hash: 1,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_str,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_buf),
                        ty: t_u32,
                        offset: 0,
                    }]),
                    meta: StructMeta {
                        candidate: StructCandidate::String,
                        boundary_kind: StructBoundaryKind::String,
                        ..StructMeta::default()
                    },
                },
            },
            layout: LayoutFacts::sized(12, std::num::NonZeroU64::new(4).unwrap())
                .with_drop(mires_object::jir::types::DropKind::Structural),
            js: base_facts(t_str),
        };
        str_d.js.is_indirect = true;
        str_d.js.needs_clone = true;
        interns.types.insert(str_d);

        let mut vu32_d = TypeDescriptor {
            id: t_vec_u32,
            name: Some(s_vec),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 23,
                    local_hash: 2,
                },
                args: vec![t_u32],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_vec,
                    fields: IndexVec::from(vec![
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
                    ]),
                    meta: StructMeta {
                        candidate: StructCandidate::Vec(HeapAllocator::Global),
                        boundary_kind: StructBoundaryKind::Vec(HeapAllocator::Global),
                        ..StructMeta::default()
                    },
                },
            },
            layout: LayoutFacts::sized(12, std::num::NonZeroU64::new(4).unwrap())
                .with_drop(mires_object::jir::types::DropKind::Own),
            js: base_facts(t_vec_u32),
        };
        vu32_d.js.is_indirect = true;
        vu32_d.js.needs_clone = true;
        interns.types.insert(vu32_d);

        let mut bu32_d = TypeDescriptor {
            id: t_box_u32,
            name: Some(s_box),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 23,
                    local_hash: 3,
                },
                args: vec![t_u32],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_box,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_buf),
                        ty: t_u32,
                        offset: 0,
                    }]),
                    meta: StructMeta {
                        candidate: StructCandidate::Box(HeapAllocator::Global),
                        boundary_kind: StructBoundaryKind::Box(HeapAllocator::Global),
                        ..StructMeta::default()
                    },
                },
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap())
                .with_drop(mires_object::jir::types::DropKind::Own),
            js: base_facts(t_box_u32),
        };
        bu32_d.js.is_indirect = true;
        bu32_d.js.needs_clone = true;
        interns.types.insert(bu32_d);

        let mut rc_d = TypeDescriptor {
            id: t_rc_str,
            name: Some(s_rc),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 23,
                    local_hash: 4,
                },
                args: vec![t_str],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_rc,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_buf),
                        ty: t_u32,
                        offset: 0,
                    }]),
                    meta: StructMeta {
                        candidate: StructCandidate::Rc(HeapAllocator::Global),
                        ..StructMeta::default()
                    },
                },
            },
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap())
                .with_drop(mires_object::jir::types::DropKind::Own),
            js: base_facts(t_rc_str),
        };
        rc_d.js.is_indirect = false;
        rc_d.js.needs_clone = false;
        interns.types.insert(rc_d);

        let mut mut_rc_d = TypeDescriptor {
            id: t_mut_rc,
            name: None,
            kind: TypeKind::Reference {
                pointee: t_rc_str,
                mutable: true,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: base_facts(t_mut_rc),
        };
        mut_rc_d.js.shape = JsShape::Pointer(PointerForm::Thin);
        interns.types.insert(mut_rc_d);

        let mut opt_f64_d = TypeDescriptor {
            id: t_opt_f64,
            name: Some(s_opt_f64),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 23,
                    local_hash: 5,
                },
                args: vec![t_f64],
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
                                ty: t_f64,
                                offset: 0,
                            }]),
                        },
                    ]),
                    tag_layout: mires_object::jir::types::EnumTagLayout::Direct(IntWidth::W8),
                    result_ok_variant: None,
                    tag_key: None,
                    meta: EnumMeta {
                        structural_eq: false,
                        boundary_kind: EnumBoundaryKind::Option,
                    },
                },
            },
            layout: LayoutFacts::sized(16, std::num::NonZeroU64::new(8).unwrap()),
            js: base_facts(t_opt_f64),
        };
        opt_f64_d.js.is_indirect = true;
        opt_f64_d.js.needs_clone = true;
        opt_f64_d.js.shape =
            JsShape::Enum(mires_object::jir::types::WireEnumRepr::Tag { fieldless: false });
        interns.types.insert(opt_f64_d);

        let mut opt_rc_d = TypeDescriptor {
            id: t_opt_rc,
            name: Some(s_opt_rc),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 23,
                    local_hash: 6,
                },
                args: vec![t_rc_str],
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
                                ty: t_rc_str,
                                offset: 0,
                            }]),
                        },
                    ]),
                    tag_layout: mires_object::jir::types::EnumTagLayout::Direct(IntWidth::W8),
                    result_ok_variant: None,
                    tag_key: None,
                    meta: EnumMeta {
                        structural_eq: false,
                        boundary_kind: EnumBoundaryKind::Option,
                    },
                },
            },
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap())
                .with_drop(mires_object::jir::types::DropKind::Structural),
            js: base_facts(t_opt_rc),
        };
        opt_rc_d.js.is_indirect = true;
        opt_rc_d.js.needs_clone = true;
        opt_rc_d.js.shape =
            JsShape::Enum(mires_object::jir::types::WireEnumRepr::Tag { fieldless: false });
        interns.types.insert(opt_rc_d);

        let mut res_d = TypeDescriptor {
            id: t_res_u32,
            name: Some(s_res),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 23,
                    local_hash: 7,
                },
                args: vec![t_u32, t_u32],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Enum {
                    variants: IndexVec::from(vec![
                        VariantDescriptor {
                            name: s_ok,
                            logical_discr: 0,
                            fields: IndexVec::from(vec![FieldDescriptor {
                                key: FieldKey::Name(s_f0),
                                ty: t_u32,
                                offset: 0,
                            }]),
                        },
                        VariantDescriptor {
                            name: s_err,
                            logical_discr: 1,
                            fields: IndexVec::from(vec![FieldDescriptor {
                                key: FieldKey::Name(s_f0),
                                ty: t_u32,
                                offset: 0,
                            }]),
                        },
                    ]),
                    tag_layout: mires_object::jir::types::EnumTagLayout::Direct(IntWidth::W8),
                    result_ok_variant: Some(VariantIdx(0)),
                    tag_key: None,
                    meta: EnumMeta {
                        structural_eq: false,
                        boundary_kind: EnumBoundaryKind::Result,
                    },
                },
            },
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
            js: base_facts(t_res_u32),
        };
        res_d.js.is_indirect = true;
        res_d.js.needs_clone = true;
        res_d.js.shape =
            JsShape::Enum(mires_object::jir::types::WireEnumRepr::Tag { fieldless: false });
        interns.types.insert(res_d);

        let extra_desc = match case {
            Case::AllPureStdlib | Case::RcCountedOptionField => None,
            Case::JsObjectField => Some(TypeDescriptor {
                id: t_extra,
                name: Some(s_bad),
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 23,
                        local_hash: 8,
                    },
                    args: Vec::new(),
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name: s_bad,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Name(s_f0),
                            ty: t_u32,
                            offset: 0,
                        }]),
                        meta: StructMeta {
                            boundary_kind: StructBoundaryKind::JsObject,
                            ..StructMeta::default()
                        },
                    },
                },
                layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
                js: base_facts(t_extra),
            }),
            Case::HostAnyField => Some(TypeDescriptor {
                id: t_extra,
                name: Some(s_bad),
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 23,
                        local_hash: 8,
                    },
                    args: Vec::new(),
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name: s_bad,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Name(s_f0),
                            ty: t_u32,
                            offset: 0,
                        }]),
                        meta: StructMeta {
                            boundary_kind: StructBoundaryKind::HostAny,
                            ..StructMeta::default()
                        },
                    },
                },
                layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
                js: base_facts(t_extra),
            }),
            Case::OpaqueEnumField => Some(TypeDescriptor {
                id: t_extra,
                name: Some(s_bad),
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 23,
                        local_hash: 8,
                    },
                    args: Vec::new(),
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Enum {
                        variants: IndexVec::from(vec![VariantDescriptor {
                            name: s_none,
                            logical_discr: 0,
                            fields: IndexVec::new(),
                        }]),
                        tag_layout: mires_object::jir::types::EnumTagLayout::None,
                        result_ok_variant: None,
                        tag_key: None,
                        meta: EnumMeta {
                            structural_eq: false,
                            boundary_kind: EnumBoundaryKind::Opaque,
                        },
                    },
                },
                layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
                js: base_facts(t_extra),
            }),
            Case::PinnedHostField => Some(TypeDescriptor {
                id: t_extra,
                name: Some(s_bad),
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 23,
                        local_hash: 8,
                    },
                    args: Vec::new(),
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::Host,
                    kind: AdtKind::Struct {
                        name: s_bad,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Name(s_f0),
                            ty: t_u32,
                            offset: 0,
                        }]),
                        meta: StructMeta::default(),
                    },
                },
                layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
                js: base_facts(t_extra),
            }),
        };
        let mut elem_fields = vec![
            FieldDescriptor {
                key: FieldKey::Name(interns.intern_str("x")),
                ty: t_f64,
                offset: 0,
            },
            FieldDescriptor {
                key: FieldKey::Name(interns.intern_str("opt_f64")),
                ty: t_opt_f64,
                offset: 8,
            },
            FieldDescriptor {
                key: FieldKey::Name(interns.intern_str("opt_rc")),
                ty: t_opt_rc,
                offset: 24,
            },
            FieldDescriptor {
                key: FieldKey::Name(interns.intern_str("name")),
                ty: t_str,
                offset: 32,
            },
            FieldDescriptor {
                key: FieldKey::Name(interns.intern_str("nums")),
                ty: t_vec_u32,
                offset: 44,
            },
            FieldDescriptor {
                key: FieldKey::Name(interns.intern_str("boxed")),
                ty: t_box_u32,
                offset: 56,
            },
            FieldDescriptor {
                key: FieldKey::Name(interns.intern_str("res")),
                ty: t_res_u32,
                offset: 64,
            },
        ];
        if let Some(ed) = extra_desc {
            interns.types.insert(ed);
            elem_fields.push(FieldDescriptor {
                key: FieldKey::Name(interns.intern_str("bad")),
                ty: t_extra,
                offset: 72,
            });
        }
        let mut elem_d = TypeDescriptor {
            id: t_elem,
            name: Some(s_elem),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 23,
                    local_hash: 9,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_elem,
                    fields: IndexVec::from(elem_fields),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(80, std::num::NonZeroU64::new(8).unwrap())
                .with_drop(mires_object::jir::types::DropKind::Structural),
            js: base_facts(t_elem),
        };
        elem_d.js.is_indirect = true;
        elem_d.js.needs_clone = true;
        interns.types.insert(elem_d);

        let mut vec_elem_d = TypeDescriptor {
            id: t_vec_elem,
            name: Some(s_vec),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 23,
                    local_hash: 10,
                },
                args: vec![t_elem],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_vec,
                    fields: IndexVec::from(vec![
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
                    ]),
                    meta: StructMeta {
                        candidate: StructCandidate::Vec(HeapAllocator::Global),
                        boundary_kind: StructBoundaryKind::Vec(HeapAllocator::Global),
                        ..StructMeta::default()
                    },
                },
            },
            layout: LayoutFacts::sized(12, std::num::NonZeroU64::new(4).unwrap())
                .with_drop(mires_object::jir::types::DropKind::Structural),
            js: base_facts(t_vec_elem),
        };
        vec_elem_d.js.is_indirect = true;
        vec_elem_d.js.needs_clone = true;
        interns.types.insert(vec_elem_d);

        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 23,
                    local_hash: 100,
                },
                instantiation: 0,
            },
            Signature {
                arguments: Vec::new(),
                result: t_vec_elem,
                abi: AbiSignature::default(),
            },
        );
        let v = b.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 23,
                            local_hash: 101,
                        },
                        instantiation: 0,
                    },
                    link_name: s_new,
                },
                args: Vec::new(),
                track_caller: crate::jir::origin::CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::NativeVecNew),
            },
            t_vec_elem,
            OriginId(0),
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(v)));
        let main_fn = b.finish();

        let mut table = BTreeMap::new();
        let mut funcs = BTreeMap::new();
        let mut repr_bodies = BTreeMap::new();
        let mut live = BTreeSet::new();

        let main_name = JsName::new("make_elem_vec".to_owned());
        table.insert(
            main_name.clone(),
            make_link_item("make_elem_vec", interns.clone(), false),
        );
        funcs.insert(main_name.clone(), Ok(main_fn));
        live.insert(main_name);

        let rc_drop_name = JsName::new("rc_drop_str".to_owned());
        let rc_drop_sig = Signature {
            arguments: vec![t_mut_rc],
            result: t_unit,
            abi: AbiSignature {
                parameters: 1,
                ..AbiSignature::default()
            },
        };
        let mut rc_drop_item = make_link_item("rc_drop_str", interns.clone(), false);
        let rc_drop_id = ItemId {
            definition: DefinitionId {
                crate_id: 23,
                local_hash: 102,
            },
            instantiation: 0,
        };
        rc_drop_item.jir = crate::item::LinkJir::from_decoded(
            ItemSummary::synthetic_available(rc_drop_name.clone(), Some(rc_drop_id)),
            Body::Function(mires_object::jir::semantic::FnBody {
                item: rc_drop_id,
                semantic: BodySemantic::Standard(StandardOperation::RcDrop),
                signature: rc_drop_sig,
                locals: IndexVec::new(),
                blocks: IndexVec::new(),
            }),
            crate::jir::origin::OriginTable::empty(StrId(0)),
            std::sync::Arc::new(interns),
        );
        table.insert(rc_drop_name.clone(), rc_drop_item);
        let drop_stmts = if matches!(case, Case::RcCountedOptionField) {
            vec![jsast::assign_stmt(
                jsast::AssignTarget::member(jsast::id("p0"), "$rc"),
                jsast::num(0),
            )]
        } else {
            vec![jsast::ret_void()]
        };
        repr_bodies.insert(
            rc_drop_name.clone(),
            NativeBody {
                parameters: vec!["p0".to_owned()],
                statements: drop_stmts,
            },
        );
        live.insert(rc_drop_name);

        let opts = speed_opts();
        let heap = enabled_heap(None)
            .with_native_string(true)
            .with_raw_alloc_reach(crate::analysis::heap::RawAllocReach::None);
        let soa = plan(&table, &funcs, &repr_bodies, &live, &opts, &heap);
        soa.layouts
            .get(&t_elem)
            .map(|l| l.fields.iter().map(|f| f.scalar).collect())
    };

    assert_eq!(
        run_case(Case::AllPureStdlib),
        Some(vec![
            SoaScalar::F64,
            SoaScalar::JsRef,
            SoaScalar::JsRef,
            SoaScalar::JsRef,
            SoaScalar::JsRef,
            SoaScalar::JsRef,
            SoaScalar::JsRef,
        ]),
        "pure-Rust stdlib BoundaryKind fields (Option, Option<rcfree Rc>, String, Vec, Box, Result) must commit to SoA"
    );
    assert_eq!(
        run_case(Case::JsObjectField),
        None,
        "BoundaryKind::JsObject field must fail closed"
    );
    assert_eq!(
        run_case(Case::HostAnyField),
        None,
        "BoundaryKind::HostAny field must fail closed"
    );
    assert_eq!(
        run_case(Case::OpaqueEnumField),
        None,
        "EnumBoundaryKind::Opaque field must fail closed"
    );
    assert_eq!(
        run_case(Case::PinnedHostField),
        None,
        "PinnedBoundary::Host field must fail closed"
    );
    assert_eq!(
        run_case(Case::RcCountedOptionField),
        None,
        "Option<Rc<T>> wrapping refcounted (non-rcfree) Rc must fail closed"
    );
}

#[test]
fn phantom_data_and_non_soa_array_ref_unsize_do_not_falsely_disqualify() {
    use mires_object::jir::interns::BytesId;
    use mires_object::jir::semantic::{CastKind, HostPayload};

    enum Mode {
        PhantomHandleHost,
        PhantomHandleVecHost,
        RawPointerPhantomHost,
        UnsizeOptRefArray,
        UnsizeRefArray,
        UnsizeRawOptRefArray,
        UnsizeRawSoaElemArray,
    }

    let run_mode = |mode: Mode| -> bool {
        let mut f = build_node_fixture();
        let s_pd = f.interns.intern_str("PhantomData");
        let s_handle = f.interns.intern_str("Handle");
        let s_type = f.interns.intern_str("Type");
        let s_raw_holder = f.interns.intern_str("RawHolder");
        let s_vec = f.interns.intern_str("Vec");
        let s_opt_ref = f.interns.intern_str("OptionRefNode");
        let s_none = f.interns.intern_str("None");
        let s_some = f.interns.intern_str("Some");
        let s_f0 = f.interns.intern_str("_0");
        let s_f1 = f.interns.intern_str("_1");
        let s_buf = f.interns.intern_str("buf");
        let s_len = f.interns.intern_str("len");

        let t_type = TypeId(200);
        let t_pd_type = TypeId(201);
        let t_handle = TypeId(202);
        let t_vec_handle = TypeId(203);
        let t_raw_u8 = TypeId(204);
        let t_raw_holder = TypeId(205);
        let t_opt_ref = TypeId(206);
        let t_arr4_opt_ref = TypeId(207);
        let t_sl_opt_ref = TypeId(208);
        let t_ref_arr4_opt_ref = TypeId(209);
        let t_ref_sl_opt_ref = TypeId(210);
        let t_arr4_ref = TypeId(211);
        let t_sl_ref = TypeId(212);
        let t_ref_arr4_ref = TypeId(213);
        let t_ref_sl_ref = TypeId(214);
        let t_raw_arr4_opt_ref = TypeId(215);
        let t_raw_sl_opt_ref = TypeId(216);
        let t_raw_arr2_node = TypeId(217);
        let t_raw_sl_node = TypeId(218);
        let t_u8 = TypeId(219);

        f.interns.types.insert(TypeDescriptor {
            id: t_u8,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W8,
            },
            layout: LayoutFacts::sized(1, std::num::NonZeroU64::MIN),
            js: base_facts(t_u8),
        });
        let mut raw_u8_d = TypeDescriptor {
            id: t_raw_u8,
            name: None,
            kind: TypeKind::RawPointer {
                pointee: t_u8,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: base_facts(t_raw_u8),
        };
        raw_u8_d.js.shape = JsShape::Pointer(PointerForm::Slot);
        f.interns.types.insert(raw_u8_d);

        // `struct Type { markers: Vec<Node> }`
        let mut type_d = TypeDescriptor {
            id: t_type,
            name: Some(s_type),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 24,
                    local_hash: 1,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_type,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_f0),
                        ty: f.t_vec,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(12, std::num::NonZeroU64::new(4).unwrap()),
            js: base_facts(t_type),
        };
        type_d.js.is_indirect = true;
        f.interns.types.insert(type_d);

        // `PhantomData<Type>` (ZST with `args: [Type]`)
        f.interns.types.insert(TypeDescriptor {
            id: t_pd_type,
            name: Some(s_pd),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 24,
                    local_hash: 2,
                },
                args: vec![t_type],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_pd,
                    fields: IndexVec::new(),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::zst(),
            js: base_facts(t_pd_type),
        });

        // `Handle<Type>(u32, PhantomData<Type>)`
        let mut handle_d = TypeDescriptor {
            id: t_handle,
            name: Some(s_handle),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 24,
                    local_hash: 3,
                },
                args: vec![t_type],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_handle,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(s_f0),
                            ty: f.t_u32,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_f1),
                            ty: t_pd_type,
                            offset: 4,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: base_facts(t_handle),
        };
        handle_d.js.is_indirect = true;
        f.interns.types.insert(handle_d);

        // `Vec<Handle<Type>, Global>`
        let mut vh_d = TypeDescriptor {
            id: t_vec_handle,
            name: Some(s_vec),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 24,
                    local_hash: 4,
                },
                args: vec![t_handle],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_vec,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(s_buf),
                            ty: f.t_u32,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_len),
                            ty: f.t_u32,
                            offset: 4,
                        },
                    ]),
                    meta: StructMeta {
                        candidate: StructCandidate::Vec(HeapAllocator::Global),
                        ..StructMeta::default()
                    },
                },
            },
            layout: LayoutFacts::sized(12, std::num::NonZeroU64::new(4).unwrap()),
            js: base_facts(t_vec_handle),
        };
        vh_d.js.is_indirect = true;
        f.interns.types.insert(vh_d);

        // `RawHolder<Type>(*const u8, PhantomData<Type>)` — type-erased raw pointer container!
        let mut rh_d = TypeDescriptor {
            id: t_raw_holder,
            name: Some(s_raw_holder),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 24,
                    local_hash: 5,
                },
                args: vec![t_type],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_raw_holder,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(s_f0),
                            ty: t_raw_u8,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_f1),
                            ty: t_pd_type,
                            offset: 4,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: base_facts(t_raw_holder),
        };
        rh_d.js.is_indirect = true;
        f.interns.types.insert(rh_d);

        // `Option<&Node>` + `[Option<&Node>; 4]` + `[Option<&Node>]` + `[&Node; 4]` + `[&Node]`
        let mut opt_ref_d = TypeDescriptor {
            id: t_opt_ref,
            name: Some(s_opt_ref),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 24,
                    local_hash: 6,
                },
                args: vec![f.t_ref_node],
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
                                ty: f.t_ref_node,
                                offset: 0,
                            }]),
                        },
                    ]),
                    tag_layout: mires_object::jir::types::EnumTagLayout::Direct(IntWidth::W8),
                    result_ok_variant: None,
                    tag_key: None,
                    meta: EnumMeta {
                        structural_eq: false,
                        boundary_kind: mires_object::jir::types::EnumBoundaryKind::Option,
                    },
                },
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: base_facts(t_opt_ref),
        };
        opt_ref_d.js.is_indirect = false;
        f.interns.types.insert(opt_ref_d);

        let add_arr = |interns: &mut Interns, id: TypeId, element: TypeId, length: u64| {
            let mut d = TypeDescriptor {
                id,
                name: None,
                kind: TypeKind::Array { element, length },
                layout: LayoutFacts::sized(length * 4, std::num::NonZeroU64::new(4).unwrap()),
                js: base_facts(id),
            };
            d.js.is_indirect = true;
            interns.types.insert(d);
        };
        let add_slice = |interns: &mut Interns, id: TypeId, element: TypeId| {
            interns.types.insert(TypeDescriptor {
                id,
                name: None,
                kind: TypeKind::Slice(element),
                layout: LayoutFacts::unsized_layout(0, std::num::NonZeroU64::new(4).unwrap()),
                js: base_facts(id),
            });
        };
        let add_ptr =
            |interns: &mut Interns, id: TypeId, pointee: TypeId, raw: bool, form: PointerForm| {
                let mut d = TypeDescriptor {
                    id,
                    name: None,
                    kind: if raw {
                        TypeKind::RawPointer {
                            pointee,
                            mutable: false,
                        }
                    } else {
                        TypeKind::Reference {
                            pointee,
                            mutable: false,
                        }
                    },
                    layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
                    js: base_facts(id),
                };
                d.js.shape = JsShape::Pointer(form);
                interns.types.insert(d);
            };

        add_arr(&mut f.interns, t_arr4_opt_ref, t_opt_ref, 4);
        add_slice(&mut f.interns, t_sl_opt_ref, t_opt_ref);
        add_ptr(
            &mut f.interns,
            t_ref_arr4_opt_ref,
            t_arr4_opt_ref,
            false,
            PointerForm::Thin,
        );
        add_ptr(
            &mut f.interns,
            t_ref_sl_opt_ref,
            t_sl_opt_ref,
            false,
            PointerForm::FatSlice,
        );
        add_arr(&mut f.interns, t_arr4_ref, f.t_ref_node, 4);
        add_slice(&mut f.interns, t_sl_ref, f.t_ref_node);
        add_ptr(
            &mut f.interns,
            t_ref_arr4_ref,
            t_arr4_ref,
            false,
            PointerForm::Thin,
        );
        add_ptr(
            &mut f.interns,
            t_ref_sl_ref,
            t_sl_ref,
            false,
            PointerForm::FatSlice,
        );
        add_ptr(
            &mut f.interns,
            t_raw_arr4_opt_ref,
            t_arr4_opt_ref,
            true,
            PointerForm::Slot,
        );
        add_ptr(
            &mut f.interns,
            t_raw_sl_opt_ref,
            t_sl_opt_ref,
            true,
            PointerForm::FatSlice,
        );
        add_ptr(
            &mut f.interns,
            t_raw_arr2_node,
            f.t_arr2_node,
            true,
            PointerForm::Slot,
        );
        add_ptr(
            &mut f.interns,
            t_raw_sl_node,
            f.t_slice,
            true,
            PointerForm::FatSlice,
        );

        let mut func = build_clean_func(&mut f);
        let push_val = |func: &mut Func, ty: TypeId| -> ValueId {
            let v = ValueId(func.values.len() as u32);
            func.values.push(crate::jir::repr::ValueDef {
                ty,
                carrier: Carrier::Baseline,
                origin: OriginId(0),
            });
            v
        };
        match mode {
            Mode::PhantomHandleHost => {
                let h = push_val(&mut func, t_handle);
                func.blocks[RBlockId(0)].plain_ops.push(Op {
                    result: None,
                    kind: OpKind::Host {
                        payload: HostPayload::Extern(BytesId(0)),
                        args: vec![h],
                    },
                    origin: OriginId(0),
                });
            }
            Mode::PhantomHandleVecHost => {
                let vh = push_val(&mut func, t_vec_handle);
                func.blocks[RBlockId(0)].plain_ops.push(Op {
                    result: None,
                    kind: OpKind::Host {
                        payload: HostPayload::Extern(BytesId(0)),
                        args: vec![vh],
                    },
                    origin: OriginId(0),
                });
            }
            Mode::RawPointerPhantomHost => {
                let rh = push_val(&mut func, t_raw_holder);
                func.blocks[RBlockId(0)].plain_ops.push(Op {
                    result: None,
                    kind: OpKind::Host {
                        payload: HostPayload::Extern(BytesId(0)),
                        args: vec![rh],
                    },
                    origin: OriginId(0),
                });
            }
            Mode::UnsizeOptRefArray => {
                let src = push_val(&mut func, t_ref_arr4_opt_ref);
                let dst = push_val(&mut func, t_ref_sl_opt_ref);
                func.blocks[RBlockId(0)].plain_ops.push(Op {
                    result: Some(dst),
                    kind: OpKind::Cast {
                        kind: CastKind::PointerCoercion,
                        v: src,
                        from: t_ref_arr4_opt_ref,
                        to: t_ref_sl_opt_ref,
                    },
                    origin: OriginId(0),
                });
            }
            Mode::UnsizeRefArray => {
                let src = push_val(&mut func, t_ref_arr4_ref);
                let dst = push_val(&mut func, t_ref_sl_ref);
                func.blocks[RBlockId(0)].plain_ops.push(Op {
                    result: Some(dst),
                    kind: OpKind::Cast {
                        kind: CastKind::PointerCoercion,
                        v: src,
                        from: t_ref_arr4_ref,
                        to: t_ref_sl_ref,
                    },
                    origin: OriginId(0),
                });
            }
            Mode::UnsizeRawOptRefArray => {
                let src = push_val(&mut func, t_raw_arr4_opt_ref);
                let dst = push_val(&mut func, t_raw_sl_opt_ref);
                func.blocks[RBlockId(0)].plain_ops.push(Op {
                    result: Some(dst),
                    kind: OpKind::Cast {
                        kind: CastKind::PointerCoercion,
                        v: src,
                        from: t_raw_arr4_opt_ref,
                        to: t_raw_sl_opt_ref,
                    },
                    origin: OriginId(0),
                });
            }
            Mode::UnsizeRawSoaElemArray => {
                let src = push_val(&mut func, t_raw_arr2_node);
                let dst = push_val(&mut func, t_raw_sl_node);
                func.blocks[RBlockId(0)].plain_ops.push(Op {
                    result: Some(dst),
                    kind: OpKind::Cast {
                        kind: CastKind::PointerCoercion,
                        v: src,
                        from: t_raw_arr2_node,
                        to: t_raw_sl_node,
                    },
                    origin: OriginId(0),
                });
            }
        }

        let heap = enabled_heap(None);
        run_plan(func, f.interns, &speed_opts(), &heap, true)
            .layouts
            .contains_key(&f.t_node)
    };

    assert!(
        run_mode(Mode::PhantomHandleHost),
        "OpKind::Host on Handle<Type>(u32, PhantomData<Type>) must NOT taint SoA candidate"
    );
    assert!(
        run_mode(Mode::PhantomHandleVecHost),
        "OpKind::Host on Vec<Handle<Type>> must NOT taint SoA candidate through PhantomData"
    );
    assert!(
        !run_mode(Mode::RawPointerPhantomHost),
        "type-erased RawHolder<Type>(*const u8, PhantomData<Type>) must still fail closed"
    );
    assert!(
        run_mode(Mode::UnsizeOptRefArray),
        "&[Option<&T>; 4] -> &[Option<&T>] array-to-slice coercion must NOT disqualify T"
    );
    assert!(
        run_mode(Mode::UnsizeRefArray),
        "&[&T; 4] -> &[&T] array-to-slice coercion must NOT disqualify T"
    );
    assert!(
        run_mode(Mode::UnsizeRawOptRefArray),
        "*const [Option<&T>; 4] -> *const [Option<&T>] coercion must NOT disqualify T"
    );
    assert!(
        !run_mode(Mode::UnsizeRawSoaElemArray),
        "*const [T; 2] -> *const [T] raw-pointer coercion on SoA element array must fail closed"
    );
}

#[test]
fn zero_niche_u32_packs_link_into_single_array_buffer_and_executes_in_node() {
    use mires_object::jir::types::{
        EnumBoundaryKind, EnumTagLayout, Niche, SpecializedEnumRepr, StructBoundaryKind,
        TransparentField,
    };

    let mut interns = Interns::new();
    let s_nz = interns.intern_str("NonZeroU32");
    let s_id = interns.intern_str("LinkId");
    let s_opt_id = interns.intern_str("OptionLinkId");
    let s_opt_u32 = interns.intern_str("OptionU32");
    let s_opt_link = interns.intern_str("OptionLink");
    let s_link = interns.intern_str("Link");
    let s_pair = interns.intern_str("OptPair");
    let s_vec = interns.intern_str("Vec");
    let s_none = interns.intern_str("None");
    let s_some = interns.intern_str("Some");
    let s_f0 = interns.intern_str("_0");
    let s_buf = interns.intern_str("buf");
    let s_len = interns.intern_str("len");
    let s_version = interns.intern_str("version");
    let s_dep = interns.intern_str("dep");
    let s_sub = interns.intern_str("sub");
    let s_prev_sub = interns.intern_str("prev_sub");
    let s_next_sub = interns.intern_str("next_sub");
    let s_prev_dep = interns.intern_str("prev_dep");
    let s_next_dep = interns.intern_str("next_dep");
    let s_new = interns.intern_str("vec_new");
    let s_push = interns.intern_str("vec_push");
    let s_pop = interns.intern_str("vec_pop");
    let s_as_slice = interns.intern_str("vec_as_slice");
    let s_as_mut_slice = interns.intern_str("vec_as_mut_slice");
    let s_zeroed = interns.intern_str("vec_zeroed");
    let s_escape_opt = interns.intern_str("escape_opt");

    let t_unit = TypeId(1);
    let t_u32 = TypeId(2);
    let t_pat_nz = TypeId(3);
    let t_nz = TypeId(4);
    let t_link_id = TypeId(5);
    let t_opt_id = TypeId(6);
    let t_link = TypeId(7);
    let t_vec = TypeId(8);
    let t_ref_vec = TypeId(9);
    let t_mut_vec = TypeId(10);
    let t_slice = TypeId(11);
    let t_ref_slice = TypeId(12);
    let t_mut_slice = TypeId(13);
    let t_ref_opt_id = TypeId(14);
    let t_mut_opt_id = TypeId(15);
    let t_raw_opt_id = TypeId(16);
    let t_ref_link_id = TypeId(17);
    let t_opt_link = TypeId(18);
    let t_ref_link = TypeId(19);
    let t_opt_u32 = TypeId(20);
    let t_pair = TypeId(21);
    let t_vec_pair = TypeId(22);
    let t_ref_pair_slice = TypeId(23);
    let t_pair_slice = TypeId(24);
    let t_ref_vec_pair = TypeId(25);

    interns.types.insert(TypeDescriptor {
        id: t_unit,
        name: None,
        kind: TypeKind::Tuple(Vec::new()),
        layout: LayoutFacts::zst(),
        js: base_facts(t_unit),
    });
    let mut u32_d = TypeDescriptor {
        id: t_u32,
        name: None,
        kind: TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: base_facts(t_u32),
    };
    u32_d.js.shape = JsShape::Int(IntFacts {
        signed: false,
        width: IntWidth::W32,
    });
    interns.types.insert(u32_d);

    let mut pat_d = TypeDescriptor {
        id: t_pat_nz,
        name: None,
        kind: TypeKind::Pattern(t_u32),
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: base_facts(t_u32),
    };
    pat_d.js.shape = JsShape::Int(IntFacts {
        signed: false,
        width: IntWidth::W32,
    });
    interns.types.insert(pat_d);

    let mut nz_d = TypeDescriptor {
        id: t_nz,
        name: Some(s_nz),
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 25,
                local_hash: 1,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_nz,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Transparent,
                    ty: t_pat_nz,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: base_facts(t_u32),
    };
    nz_d.js.transparent = Some(TransparentField {
        field: FieldIdx(0),
        ty: t_pat_nz,
    });
    nz_d.js.shape = JsShape::Int(IntFacts {
        signed: false,
        width: IntWidth::W32,
    });
    interns.types.insert(nz_d);

    let mut id_d = TypeDescriptor {
        id: t_link_id,
        name: Some(s_id),
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 25,
                local_hash: 2,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_id,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Transparent,
                    ty: t_nz,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: base_facts(t_u32),
    };
    id_d.js.transparent = Some(TransparentField {
        field: FieldIdx(0),
        ty: t_nz,
    });
    id_d.js.shape = JsShape::Int(IntFacts {
        signed: false,
        width: IntWidth::W32,
    });
    interns.types.insert(id_d);

    // Real rustc shape for `Option<LinkId>`: `BoundaryKind::Option`, `EnumTagLayout::Niche` with
    // `niche_start == 0` and `valid_range == (1, u32::MAX)`, plus `SpecializedEnumRepr::NullNiche`.
    let mut opt_id_d = TypeDescriptor {
        id: t_opt_id,
        name: Some(s_opt_id),
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 25,
                local_hash: 3,
            },
            args: vec![t_link_id],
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
                            ty: t_link_id,
                            offset: 0,
                        }]),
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
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: base_facts(t_opt_id),
    };
    opt_id_d.js.is_indirect = false;
    opt_id_d.js.needs_clone = false;
    opt_id_d.js.shape =
        JsShape::Enum(mires_object::jir::types::WireEnumRepr::Tag { fieldless: false });
    interns.types.insert(opt_id_d);
    interns.types.set_specialized_enum_repr(
        t_opt_id,
        SpecializedEnumRepr::NullNiche {
            none_variant: VariantIdx(0),
            some_variant: VariantIdx(1),
        },
    );

    // Negative control: `Option<u32>` with `Direct` tag layout (0 IS a valid `Some(0)` value!).
    let mut opt_u32_d = TypeDescriptor {
        id: t_opt_u32,
        name: Some(s_opt_u32),
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 25,
                local_hash: 4,
            },
            args: vec![t_u32],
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
                            ty: t_u32,
                            offset: 0,
                        }]),
                    },
                ]),
                tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                result_ok_variant: None,
                tag_key: None,
                meta: EnumMeta {
                    structural_eq: false,
                    boundary_kind: EnumBoundaryKind::Option,
                },
            },
        },
        layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
        js: base_facts(t_opt_u32),
    };
    opt_u32_d.js.is_indirect = false;
    opt_u32_d.js.needs_clone = false;
    opt_u32_d.js.shape =
        JsShape::Enum(mires_object::jir::types::WireEnumRepr::Tag { fieldless: false });
    interns.types.insert(opt_u32_d);
    interns.types.set_specialized_enum_repr(
        t_opt_u32,
        SpecializedEnumRepr::NullNiche {
            none_variant: VariantIdx(0),
            some_variant: VariantIdx(1),
        },
    );

    // `Link { version: u32, dep: LinkId, sub: LinkId, prev_sub, next_sub, prev_dep, next_dep }`
    let mut link_d = TypeDescriptor {
        id: t_link,
        name: Some(s_link),
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 25,
                local_hash: 5,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_link,
                fields: IndexVec::from(vec![
                    FieldDescriptor {
                        key: FieldKey::Name(s_version),
                        ty: t_u32,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: FieldKey::Name(s_dep),
                        ty: t_link_id,
                        offset: 4,
                    },
                    FieldDescriptor {
                        key: FieldKey::Name(s_sub),
                        ty: t_link_id,
                        offset: 8,
                    },
                    FieldDescriptor {
                        key: FieldKey::Name(s_prev_sub),
                        ty: t_opt_id,
                        offset: 12,
                    },
                    FieldDescriptor {
                        key: FieldKey::Name(s_next_sub),
                        ty: t_opt_id,
                        offset: 16,
                    },
                    FieldDescriptor {
                        key: FieldKey::Name(s_prev_dep),
                        ty: t_opt_id,
                        offset: 20,
                    },
                    FieldDescriptor {
                        key: FieldKey::Name(s_next_dep),
                        ty: t_opt_id,
                        offset: 24,
                    },
                ]),
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(28, std::num::NonZeroU64::new(4).unwrap()),
        js: base_facts(t_link),
    };
    link_d.js.is_indirect = true;
    link_d.js.needs_clone = true;
    interns.types.insert(link_d);

    let mut vec_d = TypeDescriptor {
        id: t_vec,
        name: Some(s_vec),
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 25,
                local_hash: 6,
            },
            args: vec![t_link],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_vec,
                fields: IndexVec::from(vec![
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
                ]),
                meta: StructMeta {
                    candidate: StructCandidate::Vec(HeapAllocator::Global),
                    boundary_kind: StructBoundaryKind::Vec(HeapAllocator::Global),
                    ..StructMeta::default()
                },
            },
        },
        layout: LayoutFacts::sized(12, std::num::NonZeroU64::new(4).unwrap()),
        js: base_facts(t_vec),
    };
    vec_d.js.is_indirect = true;
    vec_d.js.needs_clone = true;
    interns.types.insert(vec_d);

    let mut opt_link_d = TypeDescriptor {
        id: t_opt_link,
        name: Some(s_opt_link),
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 25,
                local_hash: 7,
            },
            args: vec![t_link],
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
                            ty: t_link,
                            offset: 0,
                        }]),
                    },
                ]),
                tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                result_ok_variant: None,
                tag_key: None,
                meta: EnumMeta {
                    structural_eq: false,
                    boundary_kind: EnumBoundaryKind::Option,
                },
            },
        },
        layout: LayoutFacts::sized(32, std::num::NonZeroU64::new(4).unwrap()),
        js: base_facts(t_opt_link),
    };
    opt_link_d.js.is_indirect = false;
    opt_link_d.js.needs_clone = true;
    opt_link_d.js.shape =
        JsShape::Enum(mires_object::jir::types::WireEnumRepr::Tag { fieldless: false });
    interns.types.insert(opt_link_d);
    interns.types.set_specialized_enum_repr(
        t_opt_link,
        SpecializedEnumRepr::NullNiche {
            none_variant: VariantIdx(0),
            some_variant: VariantIdx(1),
        },
    );

    interns.types.insert(TypeDescriptor {
        id: t_slice,
        name: None,
        kind: TypeKind::Slice(t_link),
        layout: LayoutFacts::unsized_layout(0, std::num::NonZeroU64::new(4).unwrap()),
        js: base_facts(t_slice),
    });
    let add_ptr = |interns: &mut Interns,
                   id: TypeId,
                   pointee: TypeId,
                   mutable: bool,
                   raw: bool,
                   form: PointerForm| {
        let mut d = TypeDescriptor {
            id,
            name: None,
            kind: if raw {
                TypeKind::RawPointer { pointee, mutable }
            } else {
                TypeKind::Reference { pointee, mutable }
            },
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
            js: base_facts(id),
        };
        d.js.shape = JsShape::Pointer(form);
        interns.types.insert(d);
    };
    add_ptr(
        &mut interns,
        t_ref_vec,
        t_vec,
        false,
        false,
        PointerForm::Thin,
    );
    add_ptr(
        &mut interns,
        t_mut_vec,
        t_vec,
        true,
        false,
        PointerForm::Thin,
    );
    add_ptr(
        &mut interns,
        t_ref_slice,
        t_slice,
        false,
        false,
        PointerForm::FatSlice,
    );
    add_ptr(
        &mut interns,
        t_mut_slice,
        t_slice,
        true,
        false,
        PointerForm::FatSlice,
    );
    add_ptr(
        &mut interns,
        t_ref_opt_id,
        t_opt_id,
        false,
        false,
        PointerForm::Slot,
    );
    add_ptr(
        &mut interns,
        t_mut_opt_id,
        t_opt_id,
        true,
        false,
        PointerForm::Slot,
    );
    add_ptr(
        &mut interns,
        t_raw_opt_id,
        t_opt_id,
        false,
        true,
        PointerForm::Slot,
    );
    add_ptr(
        &mut interns,
        t_ref_link_id,
        t_link_id,
        false,
        false,
        PointerForm::Slot,
    );
    add_ptr(
        &mut interns,
        t_ref_link,
        t_link,
        false,
        false,
        PointerForm::Thin,
    );

    // 2-field `OptPair { a: Option<LinkId>, b: Option<LinkId> }` for testing all-escaped fail-closed.
    let mut pair_d = TypeDescriptor {
        id: t_pair,
        name: Some(s_pair),
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 25,
                local_hash: 8,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_pair,
                fields: IndexVec::from(vec![
                    FieldDescriptor {
                        key: FieldKey::Name(s_prev_sub),
                        ty: t_opt_id,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: FieldKey::Name(s_next_sub),
                        ty: t_opt_id,
                        offset: 4,
                    },
                ]),
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
        js: base_facts(t_pair),
    };
    pair_d.js.is_indirect = true;
    pair_d.js.needs_clone = true;
    interns.types.insert(pair_d);
    let mut vec_pair_d = TypeDescriptor {
        id: t_vec_pair,
        name: Some(s_vec),
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 25,
                local_hash: 9,
            },
            args: vec![t_pair],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_vec,
                fields: IndexVec::from(vec![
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
                ]),
                meta: StructMeta {
                    candidate: StructCandidate::Vec(HeapAllocator::Global),
                    boundary_kind: StructBoundaryKind::Vec(HeapAllocator::Global),
                    ..StructMeta::default()
                },
            },
        },
        layout: LayoutFacts::sized(12, std::num::NonZeroU64::new(4).unwrap()),
        js: base_facts(t_vec_pair),
    };
    vec_pair_d.js.is_indirect = true;
    vec_pair_d.js.needs_clone = true;
    interns.types.insert(vec_pair_d);
    interns.types.insert(TypeDescriptor {
        id: t_pair_slice,
        name: None,
        kind: TypeKind::Slice(t_pair),
        layout: LayoutFacts::unsized_layout(0, std::num::NonZeroU64::new(4).unwrap()),
        js: base_facts(t_pair_slice),
    });
    add_ptr(
        &mut interns,
        t_ref_vec_pair,
        t_vec_pair,
        false,
        false,
        PointerForm::Thin,
    );
    add_ptr(
        &mut interns,
        t_ref_pair_slice,
        t_pair_slice,
        false,
        false,
        PointerForm::FatSlice,
    );

    // Verify `Option<u32>` (without `Niche` `valid_range >= 1`) is NOT classified as `ZeroNicheU32`.
    let heap = enabled_heap(None);
    assert_eq!(
        discover::classify_raw_scalar(&interns.types, &interns, t_opt_u32, t_link, 3, &heap),
        None,
        "Option<u32> where 0 is a valid Some(0) payload must NEVER classify as ZeroNicheU32"
    );
    assert_eq!(
        discover::classify_raw_scalar(&interns.types, &interns, t_opt_id, t_link, 3, &heap),
        Some(SoaScalar::ZeroNicheU32),
        "Option<LinkId> with Niche(niche_start=0, valid_range=1..=u32::MAX) + NullNiche must classify as ZeroNicheU32"
    );

    let mk_opt_val = |b: &mut FuncBuilder, blk: RBlockId, val: Option<u32>| -> ValueId {
        match val {
            Some(n) => {
                let c = b.op(
                    blk,
                    OpKind::Const(ConstTree::Scalar {
                        bits: u128::from(n),
                        width: IntWidth::W32,
                    }),
                    t_link_id,
                    OriginId(0),
                );
                b.op(
                    blk,
                    OpKind::Aggregate {
                        ty: t_opt_id,
                        variant: 1,
                        active_field: None,
                        fields: vec![c],
                    },
                    t_opt_id,
                    OriginId(0),
                )
            }
            None => b.op(
                blk,
                OpKind::Aggregate {
                    ty: t_opt_id,
                    variant: 0,
                    active_field: None,
                    fields: Vec::new(),
                },
                t_opt_id,
                OriginId(0),
            ),
        }
    };

    // Main builder function: pushes 5 `Link`s (covering None, 1, 0x7FFF_FFFF, 0x8000_0000, u32::MAX),
    // exercises zeroed(6), and returns the Vec.
    let build_links_fn = {
        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 25,
                    local_hash: 50,
                },
                instantiation: 0,
            },
            Signature {
                arguments: Vec::new(),
                result: t_vec,
                abi: AbiSignature::default(),
            },
        );
        let e = FuncBuilder::ENTRY;
        let v0 = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 25,
                            local_hash: 10,
                        },
                        instantiation: 0,
                    },
                    link_name: s_new,
                },
                args: Vec::new(),
                track_caller: crate::jir::origin::CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::NativeVecNew),
            },
            t_vec,
            OriginId(0),
        );
        let cell = b.cell(t_vec, false, OriginId(0));
        b.effect(e, OpKind::CellAlloc(cell), OriginId(0));
        b.effect(e, OpKind::CellStore { cell, v: v0 }, OriginId(0));

        type LinkRow = (
            u32,
            u32,
            u32,
            Option<u32>,
            Option<u32>,
            Option<u32>,
            Option<u32>,
        );
        let rows: [LinkRow; 5] = [
            (1, 10, 20, None, Some(2), None, Some(1)),
            (
                2,
                11,
                21,
                Some(1),
                Some(0x7FFF_FFFF),
                Some(0x8000_0000),
                None,
            ),
            (3, 12, 22, Some(0x8000_0000), None, Some(u32::MAX), Some(3)),
            (4, 13, 23, Some(u32::MAX), Some(5), None, None),
            (
                u32::MAX,
                0x8000_0000,
                u32::MAX,
                Some(4),
                None,
                Some(0x8000_0000),
                Some(u32::MAX),
            ),
        ];
        for (ver, dep, sub, ps, ns, pd, nd) in rows {
            let v_ver = b.op(
                e,
                OpKind::Const(ConstTree::Scalar {
                    bits: u128::from(ver),
                    width: IntWidth::W32,
                }),
                t_u32,
                OriginId(0),
            );
            let v_dep = b.op(
                e,
                OpKind::Const(ConstTree::Scalar {
                    bits: u128::from(dep),
                    width: IntWidth::W32,
                }),
                t_link_id,
                OriginId(0),
            );
            let v_sub = b.op(
                e,
                OpKind::Const(ConstTree::Scalar {
                    bits: u128::from(sub),
                    width: IntWidth::W32,
                }),
                t_link_id,
                OriginId(0),
            );
            let v_ps = mk_opt_val(&mut b, e, ps);
            let v_ns = mk_opt_val(&mut b, e, ns);
            let v_pd = mk_opt_val(&mut b, e, pd);
            let v_nd = mk_opt_val(&mut b, e, nd);
            let elem = b.op(
                e,
                OpKind::Aggregate {
                    ty: t_link,
                    variant: 0,
                    active_field: None,
                    fields: vec![v_ver, v_dep, v_sub, v_ps, v_ns, v_pd, v_nd],
                },
                t_link,
                OriginId(0),
            );
            let vr = b.op(
                e,
                OpKind::BorrowView {
                    root: Root::Cell(cell),
                    path: Vec::new(),
                    mutable: true,
                },
                t_mut_vec,
                OriginId(0),
            );
            b.effect(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 25,
                                local_hash: 11,
                            },
                            instantiation: 0,
                        },
                        link_name: s_push,
                    },
                    args: vec![vr, elem],
                    track_caller: crate::jir::origin::CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::NativeVecPush),
                },
                OriginId(0),
            );
        }
        let c6 = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 6,
                width: IntWidth::W32,
            }),
            t_u32,
            OriginId(0),
        );
        let _z = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 25,
                            local_hash: 12,
                        },
                        instantiation: 0,
                    },
                    link_name: s_zeroed,
                },
                args: vec![c6],
                track_caller: crate::jir::origin::CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::NativeVecFromElemZeroed),
            },
            t_vec,
            OriginId(0),
        );
        let v_out = b.op(e, OpKind::CellLoad(cell), t_vec, OriginId(0));
        b.terminate(e, RTerm::Return(Some(v_out)));
        b.finish()
    };

    // Helper 1: `swap_prev_sub(&mut Vec<Link>, idx: u32, new_val: Option<LinkId>) -> Option<LinkId>`
    // Exercises non-inline multi-use `BorrowView(&mut v[idx].prev_sub)` -> `Deref` + `StoreThrough`!
    let swap_prev_sub_fn = {
        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 25,
                    local_hash: 51,
                },
                instantiation: 0,
            },
            Signature {
                arguments: vec![t_mut_vec, t_u32, t_opt_id],
                result: t_opt_id,
                abi: AbiSignature {
                    parameters: 3,
                    ..AbiSignature::default()
                },
            },
        );
        let e = FuncBuilder::ENTRY;
        let vp = b.param(t_mut_vec, OriginId(0));
        let idx = b.param(t_u32, OriginId(0));
        let new_val = b.param(t_opt_id, OriginId(0));
        let sl = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 25,
                            local_hash: 13,
                        },
                        instantiation: 0,
                    },
                    link_name: s_as_mut_slice,
                },
                args: vec![vp],
                track_caller: crate::jir::origin::CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::NativeVecAsMutSlice),
            },
            t_mut_slice,
            OriginId(0),
        );
        let r = b.op(
            e,
            OpKind::BorrowView {
                root: Root::Value(sl),
                path: vec![
                    Proj::Deref,
                    Proj::Index(idx),
                    Proj::Field {
                        field: 3,
                        ty: t_opt_id,
                    },
                ],
                mutable: true,
            },
            t_mut_opt_id,
            OriginId(0),
        );
        let old = b.op(e, OpKind::Deref(r), t_opt_id, OriginId(0));
        b.effect(e, OpKind::StoreThrough { ptr: r, v: new_val }, OriginId(0));
        b.terminate(e, RTerm::Return(Some(old)));
        b.finish()
    };

    // Helper 2: `read_unwrapped_prev_dep(&Vec<Link>, idx: u32) -> LinkId`
    // Exercises `BorrowView([Deref, Index(idx), Field(prev_dep), Downcast(1), Field(0)])` + `Deref`!
    let read_unwrapped_fn = {
        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 25,
                    local_hash: 52,
                },
                instantiation: 0,
            },
            Signature {
                arguments: vec![t_ref_vec, t_u32],
                result: t_link_id,
                abi: AbiSignature {
                    parameters: 2,
                    ..AbiSignature::default()
                },
            },
        );
        let e = FuncBuilder::ENTRY;
        let vp = b.param(t_ref_vec, OriginId(0));
        let idx = b.param(t_u32, OriginId(0));
        let sl = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 25,
                            local_hash: 14,
                        },
                        instantiation: 0,
                    },
                    link_name: s_as_slice,
                },
                args: vec![vp],
                track_caller: crate::jir::origin::CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::NativeVecAsSlice),
            },
            t_ref_slice,
            OriginId(0),
        );
        let p = b.op(
            e,
            OpKind::BorrowView {
                root: Root::Value(sl),
                path: vec![
                    Proj::Deref,
                    Proj::Index(idx),
                    Proj::Field {
                        field: 5,
                        ty: t_opt_id,
                    },
                    Proj::Downcast { variant: 1 },
                    Proj::Field {
                        field: 0,
                        ty: t_link_id,
                    },
                ],
                mutable: false,
            },
            t_ref_link_id,
            OriginId(0),
        );
        let id_val = b.op(e, OpKind::Deref(p), t_link_id, OriginId(0));
        b.terminate(e, RTerm::Return(Some(id_val)));
        b.finish()
    };

    // Helper 3: `read_next_sub_proj(&Vec<Link>, idx: u32) -> Option<LinkId>`
    // Exercises inlined `Deref(&v[idx])` + `Field(next_sub)` (`try_emit_soa_field_proj`)!
    let read_proj_fn = {
        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 25,
                    local_hash: 53,
                },
                instantiation: 0,
            },
            Signature {
                arguments: vec![t_ref_vec, t_u32],
                result: t_opt_id,
                abi: AbiSignature {
                    parameters: 2,
                    ..AbiSignature::default()
                },
            },
        );
        let e = FuncBuilder::ENTRY;
        let vp = b.param(t_ref_vec, OriginId(0));
        let idx = b.param(t_u32, OriginId(0));
        let sl = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 25,
                            local_hash: 14,
                        },
                        instantiation: 0,
                    },
                    link_name: s_as_slice,
                },
                args: vec![vp],
                track_caller: crate::jir::origin::CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::NativeVecAsSlice),
            },
            t_ref_slice,
            OriginId(0),
        );
        let elem_ref = b.op(
            e,
            OpKind::BorrowView {
                root: Root::Value(sl),
                path: vec![Proj::Deref, Proj::Index(idx)],
                mutable: false,
            },
            t_ref_link,
            OriginId(0),
        );
        let elem_val = b.op(e, OpKind::Deref(elem_ref), t_link, OriginId(0));
        let ns = b.op(
            e,
            OpKind::Field {
                base: elem_val,
                variant: None,
                field: 4,
            },
            t_opt_id,
            OriginId(0),
        );
        b.terminate(e, RTerm::Return(Some(ns)));
        b.finish()
    };

    // Helper 4: `pop_link(&mut Vec<Link>) -> Option<Link>`
    let pop_link_fn = {
        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 25,
                    local_hash: 54,
                },
                instantiation: 0,
            },
            Signature {
                arguments: vec![t_mut_vec],
                result: t_opt_link,
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
            },
        );
        let e = FuncBuilder::ENTRY;
        let vp = b.param(t_mut_vec, OriginId(0));
        let popped = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 25,
                            local_hash: 15,
                        },
                        instantiation: 0,
                    },
                    link_name: s_pop,
                },
                args: vec![vp],
                track_caller: crate::jir::origin::CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::NativeVecPop),
            },
            t_opt_link,
            OriginId(0),
        );
        b.terminate(e, RTerm::Return(Some(popped)));
        b.finish()
    };

    let opts = speed_opts();
    let mut table = BTreeMap::new();
    let mut funcs = BTreeMap::new();
    let mut live = BTreeSet::new();
    for (nm, f_ir) in [
        ("build_links", build_links_fn.clone()),
        ("swap_prev_sub", swap_prev_sub_fn.clone()),
        ("read_unwrapped_prev_dep", read_unwrapped_fn.clone()),
        ("read_next_sub_proj", read_proj_fn.clone()),
        ("pop_link", pop_link_fn.clone()),
    ] {
        let jn = JsName::new(nm.to_owned());
        table.insert(jn.clone(), make_link_item(nm, interns.clone(), false));
        funcs.insert(jn.clone(), Ok(f_ir));
        live.insert(jn);
    }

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
        .get(&t_link)
        .expect("7-field Link with 3 u32/NonZeroU32 + 4 Option<LinkId> must commit to SoA");
    let scalars: Vec<SoaScalar> = layout.fields.iter().map(|f| f.scalar).collect();
    assert_eq!(
        scalars,
        vec![
            SoaScalar::U32,
            SoaScalar::U32,
            SoaScalar::U32,
            SoaScalar::ZeroNicheU32,
            SoaScalar::ZeroNicheU32,
            SoaScalar::ZeroNicheU32,
            SoaScalar::ZeroNicheU32,
        ],
        "ALL 7 fields of Link must pack into Uint32Array columns (3 U32 + 4 ZeroNicheU32, ZERO JsRef and ZERO >>> 0!)"
    );
    assert!(
        !layout.has_js_ref_cols(),
        "Link must have ZERO JsRef columns"
    );

    // Execute lowered JS in Node.js to verify exact semantics + single ArrayBuffer packing!
    let refs: BTreeSet<JsName> = soa.all_helper_names().into_iter().collect();
    let helpers = crate::lower::js::soa::needed_helper_items(&soa, &refs, &BTreeSet::new());
    let mut program = String::from("const __rt = { js_abort(m) { throw new Error(m); } };\n");
    for h in &helpers {
        program.push_str(&h.js);
    }
    let read_proj_js = lower_soa_test_fn(
        "read_next_sub_proj",
        &read_proj_fn,
        &interns,
        &opts,
        &heap,
        &soa,
    );
    assert!(
        !read_proj_js.contains(">>> 0"),
        "ZeroNicheU32 Uint32Array projection read must emit `col[off] || null` without `>>> 0`:\n{read_proj_js}"
    );
    for (nm, f_ir) in [
        ("build_links", &build_links_fn),
        ("swap_prev_sub", &swap_prev_sub_fn),
        ("read_unwrapped_prev_dep", &read_unwrapped_fn),
        ("pop_link", &pop_link_fn),
    ] {
        let js = lower_soa_test_fn(nm, f_ir, &interns, &opts, &heap, &soa);
        if nm == "pop_link" {
            assert!(
                !js.contains("] >>> 0"),
                "pop_link on Uint32Array U32/NonZeroU32 columns must emit ZERO `] >>> 0`:\n{js}"
            );
        }
        program.push_str(&js);
        program.push('\n');
    }
    program.push_str(&read_proj_js);
    program.push('\n');
    program.push_str(&format!(
        "\nconst v = build_links();\n\
         if (v.len !== 5) throw new Error('len=' + v.len);\n\
         for (let k = 0; k < 7; k++) {{\n\
           const col = v.buf['f' + k];\n\
           if (!(col instanceof Uint32Array)) throw new Error('f' + k + ' not Uint32Array');\n\
           if (col.buffer !== v.buf.f0.buffer) throw new Error('f' + k + ' not sharing single ArrayBuffer');\n\
         }}\n\
         if (v.buf.f0.buffer.byteLength !== 8 * 28) throw new Error('byteLength=' + v.buf.f0.buffer.byteLength);\n\
         if (read_next_sub_proj(v, 0) !== 2) throw new Error('proj0');\n\
         if (read_next_sub_proj(v, 1) !== 2147483647) throw new Error('proj1');\n\
         if (read_next_sub_proj(v, 2) !== null) throw new Error('proj2');\n\
         if (read_unwrapped_prev_dep(v, 1) !== 2147483648) throw new Error('unwrap1=' + read_unwrapped_prev_dep(v, 1));\n\
         if (read_unwrapped_prev_dep(v, 2) !== 4294967295) throw new Error('unwrap2=' + read_unwrapped_prev_dep(v, 2));\n\
         const old0 = swap_prev_sub(v, 0, 4294967295);\n\
         if (old0 !== null) throw new Error('old0=' + old0);\n\
         const old0b = swap_prev_sub(v, 0, null);\n\
         if (old0b !== 4294967295) throw new Error('old0b=' + old0b);\n\
         const old2 = swap_prev_sub(v, 2, 77);\n\
         if (old2 !== 2147483648) throw new Error('old2=' + old2);\n\
         if (v.buf.f3[0] !== 0 || v.buf.f3[2] !== 77) throw new Error('raw uint32 mismatch');\n\
         const popped = pop_link(v);\n\
         if (popped.version !== 4294967295 || popped.dep !== 2147483648 || popped.sub !== 4294967295\n\
             || popped.prev_sub !== 4 || popped.next_sub !== null\n\
             || popped.prev_dep !== 2147483648 || popped.next_dep !== 4294967295) {{\n\
           throw new Error('bad pop: ' + JSON.stringify(popped));\n\
         }}\n\
         const z = {zeroed}(6);\n\
         if (z.len !== 6 || !(z.buf.f3 instanceof Uint32Array) || z.buf.f3[5] !== 0) throw new Error('bad zeroed');\n\
         if (read_next_sub_proj(z, 5) !== null) throw new Error('zeroed proj not null');\n\
         console.log('ZERO_NICHE_U32_OK');\n",
        zeroed = layout.zeroed_name,
    ));
    let output = std::process::Command::new("node")
        .arg("-e")
        .arg(&program)
        .output()
        .expect("run node");
    assert!(
        output.status.success()
            && String::from_utf8_lossy(&output.stdout).contains("ZERO_NICHE_U32_OK"),
        "ZeroNicheU32 Node test failed:\nstdout: {}\nstderr: {}\nprogram:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
        program
    );

    // Escaping `&Option<LinkId>` borrow (passed to a callee) cleanly demotes ONLY that column
    // (`prev_sub` = f3) to `JsRef` while keeping the other 6 columns as `Int32Array`!
    {
        let mut be = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 25,
                    local_hash: 60,
                },
                instantiation: 0,
            },
            Signature {
                arguments: vec![t_ref_opt_id],
                result: t_unit,
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
            },
        );
        let _p = be.param(t_ref_opt_id, OriginId(0));
        be.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
        let escape_callee = be.finish();

        let mut bc = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 25,
                    local_hash: 61,
                },
                instantiation: 0,
            },
            Signature {
                arguments: vec![t_ref_vec, t_u32],
                result: t_unit,
                abi: AbiSignature {
                    parameters: 2,
                    ..AbiSignature::default()
                },
            },
        );
        let e = FuncBuilder::ENTRY;
        let vp = bc.param(t_ref_vec, OriginId(0));
        let idx = bc.param(t_u32, OriginId(0));
        let sl = bc.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 25,
                            local_hash: 14,
                        },
                        instantiation: 0,
                    },
                    link_name: s_as_slice,
                },
                args: vec![vp],
                track_caller: crate::jir::origin::CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::NativeVecAsSlice),
            },
            t_ref_slice,
            OriginId(0),
        );
        let r = bc.op(
            e,
            OpKind::BorrowView {
                root: Root::Value(sl),
                path: vec![
                    Proj::Deref,
                    Proj::Index(idx),
                    Proj::Field {
                        field: 3,
                        ty: t_opt_id,
                    },
                ],
                mutable: false,
            },
            t_ref_opt_id,
            OriginId(0),
        );
        bc.effect(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 25,
                            local_hash: 60,
                        },
                        instantiation: 0,
                    },
                    link_name: s_escape_opt,
                },
                args: vec![r],
                track_caller: crate::jir::origin::CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            OriginId(0),
        );
        bc.terminate(e, RTerm::Return(None));

        let mut t2 = table.clone();
        let mut f2 = funcs.clone();
        let mut l2 = live.clone();
        for (nm, fn_ir) in [
            ("escape_opt", escape_callee),
            ("pass_prev_sub_ref", bc.finish()),
        ] {
            let jn = JsName::new(nm.to_owned());
            t2.insert(jn.clone(), make_link_item(nm, interns.clone(), false));
            f2.insert(jn.clone(), Ok(fn_ir));
            l2.insert(jn);
        }
        let p2 = plan(&t2, &f2, &BTreeMap::<JsName, ()>::new(), &l2, &opts, &heap);
        let l_demoted = p2
            .layouts
            .get(&t_link)
            .expect("Link with escaping prev_sub ref should demote only prev_sub to JsRef");
        assert_eq!(l_demoted.fields[SoaColIdx(3)].scalar, SoaScalar::JsRef);
        assert!(l_demoted.fields[SoaColIdx(3)].null_zeroed);
        assert_eq!(
            l_demoted.fields[SoaColIdx(4)].scalar,
            SoaScalar::ZeroNicheU32
        );
    }

    // Fail-closed negative 1: `RawView` on a `ZeroNicheU32` column MUST disqualify `Link`.
    {
        let mut br = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 25,
                    local_hash: 62,
                },
                instantiation: 0,
            },
            Signature {
                arguments: vec![t_ref_vec, t_u32],
                result: t_unit,
                abi: AbiSignature {
                    parameters: 2,
                    ..AbiSignature::default()
                },
            },
        );
        let e = FuncBuilder::ENTRY;
        let vp = br.param(t_ref_vec, OriginId(0));
        let idx = br.param(t_u32, OriginId(0));
        let sl = br.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 25,
                            local_hash: 14,
                        },
                        instantiation: 0,
                    },
                    link_name: s_as_slice,
                },
                args: vec![vp],
                track_caller: crate::jir::origin::CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::NativeVecAsSlice),
            },
            t_ref_slice,
            OriginId(0),
        );
        let _raw = br.op(
            e,
            OpKind::RawView {
                root: Root::Value(sl),
                path: vec![
                    Proj::Deref,
                    Proj::Index(idx),
                    Proj::Field {
                        field: 3,
                        ty: t_opt_id,
                    },
                ],
                mutable: false,
            },
            t_raw_opt_id,
            OriginId(0),
        );
        br.terminate(e, RTerm::Return(None));

        let mut t2 = table.clone();
        let mut f2 = funcs.clone();
        let mut l2 = live.clone();
        let jn = JsName::new("raw_prev_sub".to_owned());
        t2.insert(
            jn.clone(),
            make_link_item("raw_prev_sub", interns.clone(), false),
        );
        f2.insert(jn.clone(), Ok(br.finish()));
        l2.insert(jn);
        let p2 = plan(&t2, &f2, &BTreeMap::<JsName, ()>::new(), &l2, &opts, &heap);
        assert!(
            !p2.layouts.contains_key(&t_link),
            "RawView on ZeroNicheU32 column must disqualify Link fail-closed"
        );
    }

    // Fail-closed negative 2: 2-field `OptPair` (only 2 `ZeroNicheU32` columns) where BOTH escape
    // has zero remaining TypedArray columns and MUST disqualify fail-closed.
    {
        let mut be = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 25,
                    local_hash: 70,
                },
                instantiation: 0,
            },
            Signature {
                arguments: vec![t_ref_opt_id],
                result: t_unit,
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
            },
        );
        let _p = be.param(t_ref_opt_id, OriginId(0));
        be.terminate(FuncBuilder::ENTRY, RTerm::Return(None));

        let mut bp = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 25,
                    local_hash: 71,
                },
                instantiation: 0,
            },
            Signature {
                arguments: vec![t_ref_vec_pair, t_u32],
                result: t_unit,
                abi: AbiSignature {
                    parameters: 2,
                    ..AbiSignature::default()
                },
            },
        );
        let e = FuncBuilder::ENTRY;
        let vp = bp.param(t_ref_vec_pair, OriginId(0));
        let idx = bp.param(t_u32, OriginId(0));
        let sl = bp.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 25,
                            local_hash: 14,
                        },
                        instantiation: 0,
                    },
                    link_name: s_as_slice,
                },
                args: vec![vp],
                track_caller: crate::jir::origin::CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::NativeVecAsSlice),
            },
            t_ref_pair_slice,
            OriginId(0),
        );
        for fi in [0u32, 1u32] {
            let r = bp.op(
                e,
                OpKind::BorrowView {
                    root: Root::Value(sl),
                    path: vec![
                        Proj::Deref,
                        Proj::Index(idx),
                        Proj::Field {
                            field: fi,
                            ty: t_opt_id,
                        },
                    ],
                    mutable: false,
                },
                t_ref_opt_id,
                OriginId(0),
            );
            bp.effect(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 25,
                                local_hash: 70,
                            },
                            instantiation: 0,
                        },
                        link_name: s_escape_opt,
                    },
                    args: vec![r],
                    track_caller: crate::jir::origin::CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                OriginId(0),
            );
        }
        bp.terminate(e, RTerm::Return(None));

        let mut t3 = BTreeMap::new();
        let mut f3 = BTreeMap::new();
        let mut l3 = BTreeSet::new();
        for (nm, fn_ir) in [("escape_opt", be.finish()), ("escape_both", bp.finish())] {
            let jn = JsName::new(nm.to_owned());
            t3.insert(jn.clone(), make_link_item(nm, interns.clone(), false));
            f3.insert(jn.clone(), Ok(fn_ir));
            l3.insert(jn);
        }
        let p3 = plan(&t3, &f3, &BTreeMap::<JsName, ()>::new(), &l3, &opts, &heap);
        assert!(
            !p3.layouts.contains_key(&t_pair),
            "OptPair with all ZeroNicheU32 columns escaping must disqualify fail-closed"
        );
    }
}

#[test]
fn zero_niche_u32_accepts_real_rustc_valid_range_zero_and_rejects_non_zero_niche() {
    use crate::jir::types::{EnumBoundaryKind, EnumTagLayout, Niche, SpecializedEnumRepr};
    let mut interns = Interns::new();
    let s_none = interns.intern_str("None");
    let s_some = interns.intern_str("Some");
    let s_nz = interns.intern_str("NonZeroU32");
    let s_id = interns.intern_str("LinkId");
    let s_opt_id = interns.intern_str("Option<LinkId>");
    let s_opt_nonmax = interns.intern_str("Option<NonMaxU32>");
    let s_opt_char = interns.intern_str("Option<char>");
    let s_dummy = interns.intern_str("Dummy");
    let s_a = interns.intern_str("a");

    let t_u32 = TypeId(1);
    let t_pat = TypeId(2);
    let t_nz = TypeId(3);
    let t_link_id = TypeId(4);
    let t_opt_id = TypeId(5);
    let t_opt_nonmax = TypeId(6);
    let t_char = TypeId(7);
    let t_opt_char = TypeId(8);
    let t_dummy = TypeId(9);

    let mut u32_d = TypeDescriptor {
        id: t_u32,
        name: None,
        kind: TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: base_facts(t_u32),
    };
    u32_d.js.shape = JsShape::Int(IntFacts {
        signed: false,
        width: IntWidth::W32,
    });
    interns.types.insert(u32_d);

    // `Pattern(u32)` -> `NonZeroU32` -> `LinkId` transparent newtype stack.
    let mut pat_d = TypeDescriptor {
        id: t_pat,
        name: None,
        kind: TypeKind::Pattern(t_u32),
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: base_facts(t_u32),
    };
    pat_d.js.shape = JsShape::Int(IntFacts {
        signed: false,
        width: IntWidth::W32,
    });
    interns.types.insert(pat_d);

    let mut nz_d = TypeDescriptor {
        id: t_nz,
        name: Some(s_nz),
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 26,
                local_hash: 1,
            },
            args: vec![t_u32],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_nz,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Transparent,
                    ty: t_pat,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: base_facts(t_u32),
    };
    nz_d.js.transparent = Some(TransparentField {
        field: FieldIdx(0),
        ty: t_pat,
    });
    nz_d.js.shape = JsShape::Int(IntFacts {
        signed: false,
        width: IntWidth::W32,
    });
    interns.types.insert(nz_d);

    let mut id_d = TypeDescriptor {
        id: t_link_id,
        name: Some(s_id),
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 26,
                local_hash: 2,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_id,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Transparent,
                    ty: t_nz,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: base_facts(t_u32),
    };
    id_d.js.transparent = Some(TransparentField {
        field: FieldIdx(0),
        ty: t_nz,
    });
    id_d.js.shape = JsShape::Int(IntFacts {
        signed: false,
        width: IntWidth::W32,
    });
    interns.types.insert(id_d);

    interns.types.insert(TypeDescriptor {
        id: t_char,
        name: None,
        kind: TypeKind::Char,
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: base_facts(t_char),
    });

    // Real rustc `Option<LinkId>`: `niche_start == 0`, `valid_range == (0, u32::MAX)` (includes 0!),
    // multi-hop `niche_field == [0, 0, 0]`, `NullNiche`.
    let mk_niche_opt = |id: TypeId,
                        name: StrId,
                        hash: u64,
                        payload_ty: TypeId,
                        niche_start: u128,
                        valid_range: (u128, u128),
                        niche_field: Vec<FieldIdx>| {
        let mut d = TypeDescriptor {
            id,
            name: Some(name),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 26,
                    local_hash: hash,
                },
                args: vec![payload_ty],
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
                                ty: payload_ty,
                                offset: 0,
                            }]),
                        },
                    ]),
                    tag_layout: EnumTagLayout::Niche(Niche {
                        untagged_variant: VariantIdx(1),
                        niche_field,
                        niche_start,
                        valid_range,
                    }),
                    result_ok_variant: None,
                    tag_key: None,
                    meta: EnumMeta {
                        structural_eq: false,
                        boundary_kind: EnumBoundaryKind::Option,
                    },
                },
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: base_facts(id),
        };
        d.js.shape =
            JsShape::Enum(mires_object::jir::types::WireEnumRepr::Tag { fieldless: false });
        d
    };

    interns.types.insert(mk_niche_opt(
        t_opt_id,
        s_opt_id,
        3,
        t_link_id,
        0,
        (0, u128::from(u32::MAX)),
        vec![FieldIdx(0), FieldIdx(0), FieldIdx(0)],
    ));
    interns.types.set_specialized_enum_repr(
        t_opt_id,
        SpecializedEnumRepr::NullNiche {
            none_variant: VariantIdx(0),
            some_variant: VariantIdx(1),
        },
    );

    // Negative 1: `Option<NonMaxU32>` (`niche_start == u32::MAX`, so `0` is `Some(0)`, NOT `None`).
    interns.types.insert(mk_niche_opt(
        t_opt_nonmax,
        s_opt_nonmax,
        4,
        t_link_id,
        u128::from(u32::MAX),
        (0, u128::from(u32::MAX)),
        vec![FieldIdx(0)],
    ));
    interns.types.set_specialized_enum_repr(
        t_opt_nonmax,
        SpecializedEnumRepr::NullNiche {
            none_variant: VariantIdx(0),
            some_variant: VariantIdx(1),
        },
    );

    // Negative 2: `Option<char>` (even if niche_start were 0, payload is `char`, not plain `u32`).
    interns.types.insert(mk_niche_opt(
        t_opt_char,
        s_opt_char,
        5,
        t_char,
        0,
        (0, 0x11_0000),
        vec![FieldIdx(0)],
    ));
    interns.types.set_specialized_enum_repr(
        t_opt_char,
        SpecializedEnumRepr::NullNiche {
            none_variant: VariantIdx(0),
            some_variant: VariantIdx(1),
        },
    );

    interns.types.insert(TypeDescriptor {
        id: t_dummy,
        name: Some(s_dummy),
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 26,
                local_hash: 6,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_dummy,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Name(s_a),
                    ty: t_u32,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            is_indirect: true,
            ..base_facts(t_dummy)
        },
    });
    let heap = enabled_heap(None);

    assert_eq!(
        discover::classify_raw_scalar(&interns.types, &interns, t_opt_id, t_dummy, 0, &heap),
        Some(SoaScalar::ZeroNicheU32),
        "Option<LinkId(NonZeroU32)> with real rustc valid_range (0, u32::MAX) must classify as ZeroNicheU32"
    );
    assert_eq!(
        discover::classify_raw_scalar(&interns.types, &interns, t_opt_nonmax, t_dummy, 0, &heap),
        None,
        "Option<NonMaxU32> with niche_start != 0 must NOT classify as ZeroNicheU32"
    );
    assert_eq!(
        discover::classify_raw_scalar(&interns.types, &interns, t_opt_char, t_dummy, 0, &heap),
        None,
        "Option<char> must NOT classify as ZeroNicheU32"
    );
}

#[test]
fn soa_unlocks_struct_with_closed_world_noop_dyn_box_and_fails_closed_on_active_vtable_drop() {
    use crate::jir::types::{DropKind, EnumTagLayout, StructBoundaryKind};
    let mut interns = Interns::new();
    let s_node = interns.intern_str("Node");
    let s_kind = interns.intern_str("Kind");
    let s_vec = interns.intern_str("Vec");
    let s_box = interns.intern_str("Box");
    let s_empty = interns.intern_str("Empty");
    let s_cb = interns.intern_str("Callback");
    let s_closure = interns.intern_str("Closure");
    let s_vec_new = interns.intern_str("vec_new");
    let s_vec_push = interns.intern_str("vec_push");
    let s_drop_closure = interns.intern_str("drop_closure");
    let s_a = interns.intern_str("a");
    let s_buf = interns.intern_str("buf");
    let s_len = interns.intern_str("len");

    let t_unit = TypeId(1);
    let t_u8 = TypeId(2);
    let t_u32 = TypeId(3);
    let t_dyn_fn = TypeId(4);
    let t_box_dyn = TypeId(5);
    let t_kind = TypeId(6);
    let t_node = TypeId(7);
    let t_vec_node = TypeId(8);
    let t_ref_mut_vec_node = TypeId(9);
    let t_closure = TypeId(10);

    let fn_mut_def = DefinitionId {
        crate_id: 27,
        local_hash: 500,
    };

    interns.types.insert(TypeDescriptor {
        id: t_unit,
        name: None,
        kind: TypeKind::Tuple(Vec::new()),
        layout: LayoutFacts::zst(),
        js: base_facts(t_unit),
    });
    let mut u8_d = TypeDescriptor {
        id: t_u8,
        name: None,
        kind: TypeKind::Integer {
            signed: false,
            width: IntWidth::W8,
        },
        layout: LayoutFacts::sized(1, std::num::NonZeroU64::MIN),
        js: base_facts(t_u8),
    };
    u8_d.js.shape = JsShape::Int(IntFacts {
        signed: false,
        width: IntWidth::W8,
    });
    interns.types.insert(u8_d);
    let mut u32_d = TypeDescriptor {
        id: t_u32,
        name: None,
        kind: TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: base_facts(t_u32),
    };
    u32_d.js.shape = JsShape::Int(IntFacts {
        signed: false,
        width: IntWidth::W32,
    });
    interns.types.insert(u32_d);
    interns.types.insert(TypeDescriptor {
        id: t_closure,
        name: Some(s_closure),
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 27,
                local_hash: 9,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_closure,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Name(s_a),
                    ty: t_u32,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            is_indirect: true,
            ..base_facts(t_closure)
        },
    });

    interns.types.insert(TypeDescriptor {
        id: t_dyn_fn,
        name: None,
        kind: TypeKind::Dynamic {
            principal: Some(mires_object::jir::semantic::TraitRefKey::non_generic(
                fn_mut_def,
            )),
            auto: Vec::new(),
        },
        layout: LayoutFacts::unsized_layout(0, std::num::NonZeroU64::MIN),
        js: JsFacts {
            is_indirect: true,
            ..base_facts(t_dyn_fn)
        },
    });
    let mut box_layout = LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap());
    box_layout.drop = DropKind::Own;
    interns.types.insert(TypeDescriptor {
        id: t_box_dyn,
        name: Some(s_box),
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 77,
            },
            args: vec![t_dyn_fn],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_box,
                fields: IndexVec::new(),
                meta: StructMeta {
                    candidate: StructCandidate::Box(HeapAllocator::Global),
                    boundary_kind: StructBoundaryKind::Box(HeapAllocator::Global),
                    ..StructMeta::default()
                },
            },
        },
        layout: box_layout,
        js: JsFacts {
            is_indirect: true,
            ..base_facts(t_box_dyn)
        },
    });
    let mut kind_layout = LayoutFacts::sized(12, std::num::NonZeroU64::new(4).unwrap());
    kind_layout.drop = DropKind::Structural;
    let mut kind_d = TypeDescriptor {
        id: t_kind,
        name: Some(s_kind),
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 27,
                local_hash: 1,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Enum {
                variants: IndexVec::from(vec![
                    VariantDescriptor {
                        name: s_empty,
                        logical_discr: 0,
                        fields: IndexVec::new(),
                    },
                    VariantDescriptor {
                        name: s_cb,
                        logical_discr: 1,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Index(0),
                            ty: t_box_dyn,
                            offset: 4,
                        }]),
                    },
                ]),
                tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                result_ok_variant: None,
                tag_key: None,
                meta: EnumMeta::default(),
            },
        },
        layout: kind_layout,
        js: JsFacts {
            is_indirect: true,
            ..base_facts(t_kind)
        },
    };
    kind_d.js.shape =
        JsShape::Enum(mires_object::jir::types::WireEnumRepr::Tag { fieldless: false });
    interns.types.insert(kind_d);

    let mut node_layout = LayoutFacts::sized(20, std::num::NonZeroU64::new(4).unwrap());
    node_layout.drop = DropKind::Structural;
    let s_flags = interns.intern_str("flags");
    let s_kind_f = interns.intern_str("kind");
    let s_gen = interns.intern_str("generation");
    interns.types.insert(TypeDescriptor {
        id: t_node,
        name: Some(s_node),
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 27,
                local_hash: 2,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_node,
                fields: IndexVec::from(vec![
                    FieldDescriptor {
                        key: FieldKey::Name(s_flags),
                        ty: t_u8,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: FieldKey::Name(s_kind_f),
                        ty: t_kind,
                        offset: 4,
                    },
                    FieldDescriptor {
                        key: FieldKey::Name(s_gen),
                        ty: t_u32,
                        offset: 16,
                    },
                ]),
                meta: StructMeta::default(),
            },
        },
        layout: node_layout,
        js: JsFacts {
            is_indirect: true,
            ..base_facts(t_node)
        },
    });
    let mut vec_layout = LayoutFacts::sized(12, std::num::NonZeroU64::new(4).unwrap());
    vec_layout.drop = DropKind::Own;
    interns.types.insert(TypeDescriptor {
        id: t_vec_node,
        name: Some(s_vec),
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 20,
            },
            args: vec![t_node],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_vec,
                fields: IndexVec::from(vec![
                    FieldDescriptor {
                        key: FieldKey::Name(s_buf),
                        ty: t_u32,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: FieldKey::Name(s_len),
                        ty: t_u32,
                        offset: 8,
                    },
                ]),
                meta: StructMeta {
                    candidate: StructCandidate::Vec(HeapAllocator::Global),
                    boundary_kind: StructBoundaryKind::Vec(HeapAllocator::Global),
                    ..StructMeta::default()
                },
            },
        },
        layout: vec_layout,
        js: JsFacts {
            is_indirect: true,
            ..base_facts(t_vec_node)
        },
    });
    let mut ref_mut_vec_d = TypeDescriptor {
        id: t_ref_mut_vec_node,
        name: None,
        kind: TypeKind::Reference {
            pointee: t_vec_node,
            mutable: true,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: base_facts(t_ref_mut_vec_node),
    };
    ref_mut_vec_d.js.shape = JsShape::Pointer(PointerForm::Thin);
    interns.types.insert(ref_mut_vec_d);

    let mut b = FuncBuilder::new(
        ItemId {
            definition: DefinitionId {
                crate_id: 27,
                local_hash: 10,
            },
            instantiation: 0,
        },
        Signature {
            arguments: vec![t_node],
            result: t_unit,
            abi: AbiSignature {
                parameters: 1,
                ..AbiSignature::default()
            },
        },
    );
    let e = FuncBuilder::ENTRY;
    let node_arg = b.param(t_node, OriginId(0));
    let vcell = b.cell(t_vec_node, false, OriginId(0));
    b.effect(e, OpKind::CellAlloc(vcell), OriginId(0));
    let v0 = b.op(
        e,
        OpKind::Call {
            callee: RCallee::Direct {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id: 27,
                        local_hash: 11,
                    },
                    instantiation: 0,
                },
                link_name: s_vec_new,
            },
            args: vec![],
            track_caller: crate::jir::origin::CallerLocation::None,
            semantic: CallSemantic::Standard(StandardOperation::NativeVecNew),
        },
        t_vec_node,
        OriginId(0),
    );
    b.effect(e, OpKind::CellStore { cell: vcell, v: v0 }, OriginId(0));
    let vref = b.op(
        e,
        OpKind::BorrowView {
            root: Root::Cell(vcell),
            path: vec![],
            mutable: true,
        },
        t_ref_mut_vec_node,
        OriginId(0),
    );
    b.effect(
        e,
        OpKind::Call {
            callee: RCallee::Direct {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id: 27,
                        local_hash: 12,
                    },
                    instantiation: 0,
                },
                link_name: s_vec_push,
            },
            args: vec![vref, node_arg],
            track_caller: crate::jir::origin::CallerLocation::None,
            semantic: CallSemantic::Standard(StandardOperation::NativeVecPush),
        },
        OriginId(0),
    );
    b.terminate(e, RTerm::Return(None));
    let f_use = b.finish();

    let heap = enabled_heap(None).with_raw_alloc_reach(crate::analysis::heap::RawAllocReach::None);
    let opts = speed_opts();

    let run_with_vtable_drop =
        |drop_in_place: Option<mires_object::jir::semantic::DirectItemRef>| {
            let mut table = BTreeMap::new();
            let mut funcs = BTreeMap::new();
            let mut live = BTreeSet::new();

            let fn_name = JsName::new("use_nodes".to_owned());
            let mut fn_item = make_link_item("use_nodes", interns.clone(), false);
            let vt_name = JsName::new("vt_closure".to_owned());
            fn_item.refs.insert(vt_name.clone());
            table.insert(fn_name.clone(), fn_item);
            funcs.insert(fn_name.clone(), Ok(f_use.clone()));
            live.insert(fn_name);

            let vt_body = Body::Vtable(mires_object::jir::semantic::VtableBody {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id: 27,
                        local_hash: 20,
                    },
                    instantiation: 0,
                },
                concrete: t_closure,
                trait_ref: Some(mires_object::jir::semantic::TraitRefKey::non_generic(
                    fn_mut_def,
                )),
                drop_in_place,
                size: 4,
                align: std::num::NonZeroU64::new(4).unwrap(),
                methods: Vec::new(),
            });
            let vt_item = LinkItem {
                js: String::new(),
                name: vt_name.clone(),
                kind: ItemKind::Vtable,
                refs: BTreeSet::new(),
                zombies: Vec::new(),
                linkage: Linkage::internal(),
                debug_path: "vt_closure".to_owned(),
                crate_name: "test".to_owned(),
                synthesized: None,
                map: ItemMap::default(),
                dts: None,
                optimization: Default::default(),
                allocator_provider: Default::default(),
                jir: crate::item::LinkJir::from_decoded(
                    ItemSummary::synthetic_available(vt_name.clone(), None),
                    vt_body,
                    crate::jir::origin::OriginTable::empty(s_closure),
                    std::sync::Arc::new(interns.clone()),
                ),
            };
            table.insert(vt_name.clone(), vt_item);
            live.insert(vt_name);

            plan(
                &table,
                &funcs,
                &BTreeMap::<JsName, ()>::new(),
                &live,
                &opts,
                &heap,
            )
        };

    // Positive: all live vtables for `FnMut` have `drop_in_place: None` -> `Node` commits to SoA!
    let p_ok = run_with_vtable_drop(None);
    let layout = p_ok
        .layouts
        .get(&t_node)
        .expect("Node with closed-world no-op Box<dyn FnMut> must commit to SoA");
    assert_eq!(layout.fields.len(), 3);
    assert_eq!(layout.fields[SoaColIdx(0)].scalar, SoaScalar::U8);
    assert_eq!(layout.fields[SoaColIdx(1)].scalar, SoaScalar::JsRef);
    assert_eq!(layout.fields[SoaColIdx(2)].scalar, SoaScalar::U32);

    // Fail-closed negative: one live vtable for `FnMut` has an active `drop_in_place` -> rejected!
    let p_active_drop = run_with_vtable_drop(Some(mires_object::jir::semantic::DirectItemRef {
        item: ItemId {
            definition: DefinitionId {
                crate_id: 27,
                local_hash: 99,
            },
            instantiation: 0,
        },
        link_name: s_drop_closure,
    }));
    assert!(
        !p_active_drop.layouts.contains_key(&t_node),
        "Node must NOT commit to SoA when any live vtable for its dyn trait has an active drop_in_place"
    );
}

#[test]
fn zero_niche_u32_stack_array_and_repeat_use_uint32_array() {
    use mires_object::jir::types::{
        DropKind, EnumBoundaryKind, EnumTagLayout, Niche, SpecializedEnumRepr, StructBoundaryKind,
    };

    let mut interns = Interns::new();
    let s_u32 = interns.intern_str("u32");
    let s_nz = interns.intern_str("NonZeroU32");
    let s_opt = interns.intern_str("Option");
    let s_none = interns.intern_str("None");
    let s_some = interns.intern_str("Some");
    let s_f0 = interns.intern_str("_0");
    let s_pair = interns.intern_str("OptLink");
    let s_a = interns.intern_str("next");
    let s_b = interns.intern_str("prev");
    let s_push = interns.intern_str("vec_push");
    let s_new = interns.intern_str("vec_new");
    let align4 = std::num::NonZeroU64::new(4).unwrap();

    let t_u32 = TypeId(1);
    let t_nz = TypeId(2);
    let t_opt = TypeId(3);
    let t_pair = TypeId(4);
    let t_arr2 = TypeId(5);
    let t_vec = TypeId(6);
    let t_mut_vec = TypeId(7);
    let t_mut_nz = TypeId(8);
    let t_ref_opt = TypeId(9);
    let t_unit = TypeId(10);

    interns.intern_type(TypeDescriptor {
        id: t_u32,
        name: Some(s_u32),
        kind: TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        layout: LayoutFacts::sized(4, align4),
        js: JsFacts {
            shape: JsShape::Int(IntFacts {
                signed: false,
                width: IntWidth::W32,
            }),
            ..JsFacts::plain(t_u32)
        },
    });
    interns.intern_type(TypeDescriptor {
        id: t_nz,
        name: Some(s_nz),
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 28,
                local_hash: 1,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_nz,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Transparent,
                    ty: t_u32,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(4, align4),
        js: JsFacts {
            peeled: t_u32,
            transparent: Some(mires_object::jir::types::TransparentField {
                field: FieldIdx(0),
                ty: t_u32,
            }),
            shape: JsShape::Int(IntFacts {
                signed: false,
                width: IntWidth::W32,
            }),
            ..JsFacts::plain(t_nz)
        },
    });
    let mut opt_js = JsFacts::plain(t_opt);
    opt_js.shape = JsShape::Enum(mires_object::jir::types::WireEnumRepr::Tag { fieldless: false });
    interns.intern_type(TypeDescriptor {
        id: t_opt,
        name: Some(s_opt),
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 28,
                local_hash: 2,
            },
            args: vec![t_nz],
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
                            ty: t_nz,
                            offset: 0,
                        }]),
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
                    boundary_kind: EnumBoundaryKind::Option,
                    ..EnumMeta::default()
                },
            },
        },
        layout: LayoutFacts::sized(4, align4),
        js: opt_js,
    });
    interns.types.set_specialized_enum_repr(
        t_opt,
        SpecializedEnumRepr::NullNiche {
            none_variant: VariantIdx(0),
            some_variant: VariantIdx(1),
        },
    );
    interns.intern_type(TypeDescriptor {
        id: t_pair,
        name: Some(s_pair),
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 28,
                local_hash: 3,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_pair,
                fields: IndexVec::from(vec![
                    FieldDescriptor {
                        key: FieldKey::Name(s_a),
                        ty: t_opt,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: FieldKey::Name(s_b),
                        ty: t_opt,
                        offset: 4,
                    },
                ]),
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(8, align4),
        js: JsFacts {
            is_indirect: true,
            ..JsFacts::plain(t_pair)
        },
    });
    interns.intern_type(TypeDescriptor {
        id: t_arr2,
        name: None,
        kind: TypeKind::Array {
            element: t_pair,
            length: 2,
        },
        layout: LayoutFacts::sized(16, align4),
        js: JsFacts {
            is_indirect: true,
            ..JsFacts::plain(t_arr2)
        },
    });
    interns.intern_type(TypeDescriptor {
        id: t_vec,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 28,
                local_hash: 4,
            },
            args: vec![t_pair],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: StrId(0),
                fields: IndexVec::new(),
                meta: StructMeta {
                    candidate: StructCandidate::Vec(HeapAllocator::Global),
                    boundary_kind: StructBoundaryKind::Vec(HeapAllocator::Global),
                    ..StructMeta::default()
                },
            },
        },
        layout: LayoutFacts::sized(12, align4).with_drop(DropKind::Own),
        js: JsFacts {
            is_indirect: true,
            ..JsFacts::plain(t_vec)
        },
    });
    for (id, pointee, mutable, form) in [
        (t_mut_vec, t_vec, true, PointerForm::Thin),
        (t_mut_nz, t_nz, true, PointerForm::Slot),
        (t_ref_opt, t_opt, false, PointerForm::Slot),
    ] {
        let mut js = JsFacts::plain(id);
        js.shape = JsShape::Pointer(form);
        interns.intern_type(TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Reference { pointee, mutable },
            layout: LayoutFacts::sized(4, align4),
            js,
        });
    }
    interns.intern_type(TypeDescriptor {
        id: t_unit,
        name: None,
        kind: TypeKind::Tuple(Vec::new()),
        layout: LayoutFacts::zst(),
        js: JsFacts::plain(t_unit),
    });

    // Function 1: `seed_vec` pushes into `Vec<OptLink>` so `OptLink` commits to SoA.
    let seed_fn = {
        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 28,
                    local_hash: 10,
                },
                instantiation: 0,
            },
            Signature {
                arguments: vec![t_opt, t_opt],
                result: t_vec,
                abi: AbiSignature {
                    parameters: 2,
                    ..AbiSignature::default()
                },
            },
        );
        let e = FuncBuilder::ENTRY;
        let a = b.param(t_opt, OriginId(0));
        let b_p = b.param(t_opt, OriginId(0));
        let v = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 28,
                            local_hash: 11,
                        },
                        instantiation: 0,
                    },
                    link_name: s_new,
                },
                args: Vec::new(),
                track_caller: crate::jir::origin::CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::NativeVecNew),
            },
            t_vec,
            OriginId(0),
        );
        let vc = b.cell(t_vec, false, OriginId(0));
        b.effect(e, OpKind::CellStore { cell: vc, v }, OriginId(0));
        let vr = b.op(
            e,
            OpKind::BorrowView {
                root: Root::Cell(vc),
                path: Vec::new(),
                mutable: true,
            },
            t_mut_vec,
            OriginId(0),
        );
        let elem = b.op(
            e,
            OpKind::Aggregate {
                ty: t_pair,
                variant: 0,
                active_field: None,
                fields: vec![a, b_p],
            },
            t_pair,
            OriginId(0),
        );
        b.effect(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 28,
                            local_hash: 12,
                        },
                        instantiation: 0,
                    },
                    link_name: s_push,
                },
                args: vec![vr, elem],
                track_caller: crate::jir::origin::CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::NativeVecPush),
            },
            OriginId(0),
        );
        let out = b.op(e, OpKind::CellLoad(vc), t_vec, OriginId(0));
        b.terminate(e, RTerm::Return(Some(out)));
        b.finish()
    };

    // Function 2: constructs stack `[OptLink; 2]` via `Aggregate` AND `Repeat`, writes a high-bit
    // `u32::MAX` through `UnwrappedPayload` (`word32_of` = signed `-1`), and reads back `Option<NonZeroU32>`!
    let stack_agg_fn = {
        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 28,
                    local_hash: 20,
                },
                instantiation: 0,
            },
            Signature {
                arguments: vec![t_nz],
                result: t_opt,
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
            },
        );
        let e = FuncBuilder::ENTRY;
        let new_val = b.param(t_nz, OriginId(0));
        let none_v = b.op(
            e,
            OpKind::Aggregate {
                ty: t_opt,
                variant: 0,
                active_field: None,
                fields: Vec::new(),
            },
            t_opt,
            OriginId(0),
        );
        let one_nz = b.op(
            e,
            OpKind::Const(mires_object::jir::semantic::ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            t_nz,
            OriginId(0),
        );
        let some1 = b.op(
            e,
            OpKind::Aggregate {
                ty: t_opt,
                variant: 1,
                active_field: None,
                fields: vec![one_nz],
            },
            t_opt,
            OriginId(0),
        );
        let e0 = b.op(
            e,
            OpKind::Aggregate {
                ty: t_pair,
                variant: 0,
                active_field: None,
                fields: vec![some1, none_v],
            },
            t_pair,
            OriginId(0),
        );
        let e1 = b.op(
            e,
            OpKind::Aggregate {
                ty: t_pair,
                variant: 0,
                active_field: None,
                fields: vec![none_v, some1],
            },
            t_pair,
            OriginId(0),
        );
        let arr = b.op(
            e,
            OpKind::Aggregate {
                ty: t_arr2,
                variant: 0,
                active_field: None,
                fields: vec![e0, e1],
            },
            t_arr2,
            OriginId(0),
        );
        let cell = b.cell(t_arr2, false, OriginId(0));
        b.effect(e, OpKind::CellStore { cell, v: arr }, OriginId(0));
        let p_unwrap = b.op(
            e,
            OpKind::BorrowView {
                root: Root::Cell(cell),
                path: vec![
                    Proj::ConstantIndex {
                        offset: 0,
                        min_length: 2,
                        from_end: false,
                    },
                    Proj::Field {
                        field: 0,
                        ty: t_opt,
                    },
                    Proj::Downcast { variant: 1 },
                    Proj::Field { field: 0, ty: t_nz },
                ],
                mutable: true,
            },
            t_mut_nz,
            OriginId(0),
        );
        b.effect(
            e,
            OpKind::StoreThrough {
                ptr: p_unwrap,
                v: new_val,
            },
            OriginId(0),
        );
        let p_opt = b.op(
            e,
            OpKind::BorrowView {
                root: Root::Cell(cell),
                path: vec![
                    Proj::ConstantIndex {
                        offset: 0,
                        min_length: 2,
                        from_end: false,
                    },
                    Proj::Field {
                        field: 0,
                        ty: t_opt,
                    },
                ],
                mutable: false,
            },
            t_ref_opt,
            OriginId(0),
        );
        let out = b.op(e, OpKind::Deref(p_opt), t_opt, OriginId(0));
        b.terminate(e, RTerm::Return(Some(out)));
        b.finish()
    };

    let stack_repeat_fn = {
        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 28,
                    local_hash: 21,
                },
                instantiation: 0,
            },
            Signature {
                arguments: vec![t_nz],
                result: t_opt,
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
            },
        );
        let e = FuncBuilder::ENTRY;
        let new_val = b.param(t_nz, OriginId(0));
        let some_v = b.op(
            e,
            OpKind::Aggregate {
                ty: t_opt,
                variant: 1,
                active_field: None,
                fields: vec![new_val],
            },
            t_opt,
            OriginId(0),
        );
        let none_v = b.op(
            e,
            OpKind::Aggregate {
                ty: t_opt,
                variant: 0,
                active_field: None,
                fields: Vec::new(),
            },
            t_opt,
            OriginId(0),
        );
        let elem = b.op(
            e,
            OpKind::Aggregate {
                ty: t_pair,
                variant: 0,
                active_field: None,
                fields: vec![some_v, none_v],
            },
            t_pair,
            OriginId(0),
        );
        let arr = b.op(e, OpKind::Repeat { v: elem, count: 2 }, t_arr2, OriginId(0));
        let cell = b.cell(t_arr2, false, OriginId(0));
        b.effect(e, OpKind::CellStore { cell, v: arr }, OriginId(0));
        let p_opt = b.op(
            e,
            OpKind::BorrowView {
                root: Root::Cell(cell),
                path: vec![
                    Proj::ConstantIndex {
                        offset: 1,
                        min_length: 2,
                        from_end: false,
                    },
                    Proj::Field {
                        field: 0,
                        ty: t_opt,
                    },
                ],
                mutable: false,
            },
            t_ref_opt,
            OriginId(0),
        );
        let out = b.op(e, OpKind::Deref(p_opt), t_opt, OriginId(0));
        b.terminate(e, RTerm::Return(Some(out)));
        b.finish()
    };

    let mut table = BTreeMap::new();
    let mut funcs = BTreeMap::new();
    let mut live = BTreeSet::new();
    for (nm, f) in [
        ("seed_vec", seed_fn),
        ("stack_agg", stack_agg_fn.clone()),
        ("stack_repeat", stack_repeat_fn.clone()),
    ] {
        let jn = JsName::new(nm.to_owned());
        table.insert(jn.clone(), make_link_item(nm, interns.clone(), false));
        funcs.insert(jn.clone(), Ok(f));
        live.insert(jn);
    }
    let heap = enabled_heap(None);
    let opts = speed_opts();
    let soa = plan(
        &table,
        &funcs,
        &BTreeMap::<JsName, ()>::new(),
        &live,
        &opts,
        &heap,
    );
    assert!(
        soa.layouts.contains_key(&t_pair),
        "OptLink must commit to SoA"
    );

    let agg_js = lower_soa_test_fn("stack_agg", &stack_agg_fn, &interns, &opts, &heap, &soa);
    let rep_js = lower_soa_test_fn(
        "stack_repeat",
        &stack_repeat_fn,
        &interns,
        &opts,
        &heap,
        &soa,
    );
    assert!(
        agg_js.contains("Uint32Array") && rep_js.contains("Uint32Array"),
        "stack [OptLink; 2] ZeroNicheU32 columns must allocate Uint32Array so signed word32_of writes wrap cleanly:\nagg:\n{agg_js}\nrep:\n{rep_js}"
    );

    let script = format!(
        "'use strict';\n\
         const assert = require('node:assert/strict');\n\
         {agg_js}\n{rep_js}\n\
         assert.strictEqual(stack_agg(0xFFFFFFFF), 4294967295);\n\
         assert.strictEqual(stack_agg(0x80000000), 2147483648);\n\
         assert.strictEqual(stack_agg(7), 7);\n\
         assert.strictEqual(stack_repeat(0xFFFFFFFF), 4294967295);\n\
         assert.strictEqual(stack_repeat(0x80000000), 2147483648);\n"
    );
    let out = std::process::Command::new("node")
        .arg("-e")
        .arg(&script)
        .output()
        .expect("node must execute");
    assert!(
        out.status.success(),
        "ZeroNicheU32 stack array Uint32Array Node test failed:\n{}\nagg:\n{agg_js}\nrep:\n{rep_js}",
        String::from_utf8_lossy(&out.stderr)
    );
}

#[test]
fn soa_vec_specialized_zero_niche_u32_direct_u32_column_zero_or_null() {
    use mires_object::jir::types::{
        EnumBoundaryKind, EnumTagLayout, IntFacts, SpecializedEnumRepr, StructBoundaryKind,
        TransparentField, WireEnumRepr,
    };
    let mut interns = Interns::new();
    let t_unit = TypeId(0);
    let t_u32 = TypeId(1);
    let t_nz = TypeId(2);
    let t_node_id = TypeId(3);
    let t_opt_id = TypeId(4);
    let t_link = TypeId(5);
    let t_vec = TypeId(6);
    let t_mut_vec = TypeId(7);
    let t_ref_vec = TypeId(8);
    let t_mut_link = TypeId(9);
    let t_ref_link = TypeId(10);
    let t_slice = TypeId(11);
    let t_ref_slice = TypeId(12);
    let t_mut_slice = TypeId(13);
    let t_opt_link = TypeId(14);
    let t_ref_opt = TypeId(15);
    let t_mut_opt = TypeId(16);

    let s_nz = interns.intern_str("NonZeroU32");
    let s_node_id = interns.intern_str("NodeId");
    let s_opt = interns.intern_str("Option");
    let s_none = interns.intern_str("None");
    let s_some = interns.intern_str("Some");
    let s_link = interns.intern_str("LinkNode");
    let s_prev = interns.intern_str("prev");
    let s_next = interns.intern_str("next");
    let s_vec = interns.intern_str("Vec");
    let s_buf = interns.intern_str("buf");
    let s_len = interns.intern_str("len");
    let s_new = interns.intern_str("vec_new");
    let s_push = interns.intern_str("vec_push");
    let s_pop = interns.intern_str("vec_pop");
    let s_as_slice = interns.intern_str("vec_as_slice");
    let s_as_mut_slice = interns.intern_str("vec_as_mut_slice");
    let s_f0 = interns.intern_str("_0");

    interns.types.insert(TypeDescriptor {
        id: t_unit,
        name: None,
        kind: TypeKind::Tuple(Vec::new()),
        layout: LayoutFacts::zst(),
        js: base_facts(t_unit),
    });
    let mut u32_js = base_facts(t_u32);
    u32_js.shape = JsShape::Int(IntFacts {
        signed: false,
        width: IntWidth::W32,
    });
    interns.types.insert(TypeDescriptor {
        id: t_u32,
        name: None,
        kind: TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: u32_js,
    });

    // Transparent NonZeroU32 -> u32 and NodeId -> NonZeroU32.
    let mut nz_js = base_facts(t_nz);
    nz_js.transparent = Some(TransparentField {
        field: FieldIdx(0),
        ty: t_u32,
    });
    nz_js.peeled = t_u32;
    interns.types.insert(TypeDescriptor {
        id: t_nz,
        name: Some(s_nz),
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 29,
                local_hash: 1,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_nz,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Index(0),
                    ty: t_u32,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: nz_js,
    });
    let mut node_js = base_facts(t_node_id);
    node_js.transparent = Some(TransparentField {
        field: FieldIdx(0),
        ty: t_nz,
    });
    node_js.peeled = t_u32;
    interns.types.insert(TypeDescriptor {
        id: t_node_id,
        name: Some(s_node_id),
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 29,
                local_hash: 2,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_node_id,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Index(0),
                    ty: t_nz,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: node_js,
    });

    // Option<NodeId> specialized with raw-0 `SpecializedEnumRepr::ZeroNicheU32`.
    let mut opt_js = base_facts(t_opt_id);
    opt_js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
    interns.types.insert(TypeDescriptor {
        id: t_opt_id,
        name: Some(s_opt),
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 29,
                local_hash: 3,
            },
            args: vec![t_node_id],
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
                            ty: t_node_id,
                            offset: 0,
                        }]),
                        logical_discr: 1,
                    },
                ]),
                tag_layout: EnumTagLayout::Niche(mires_object::jir::types::Niche {
                    untagged_variant: VariantIdx(1),
                    niche_field: vec![FieldIdx(0)],
                    niche_start: 0,
                    valid_range: (0, u128::from(u32::MAX)),
                }),
                result_ok_variant: None,
                tag_key: None,
                meta: EnumMeta {
                    structural_eq: false,
                    boundary_kind: EnumBoundaryKind::Option,
                },
            },
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: opt_js,
    });
    interns.types.set_specialized_enum_repr(
        t_opt_id,
        SpecializedEnumRepr::ZeroNicheU32 {
            none_variant: VariantIdx(0),
            some_variant: VariantIdx(1),
            some_field: FieldIdx(0),
        },
    );

    let mut link_js = base_facts(t_link);
    link_js.is_indirect = true;
    link_js.needs_clone = true;
    interns.types.insert(TypeDescriptor {
        id: t_link,
        name: Some(s_link),
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 29,
                local_hash: 4,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_link,
                fields: IndexVec::from(vec![
                    FieldDescriptor {
                        key: FieldKey::Name(s_prev),
                        ty: t_opt_id,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: FieldKey::Name(s_next),
                        ty: t_opt_id,
                        offset: 4,
                    },
                ]),
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
        js: link_js,
    });

    let mut vec_js = base_facts(t_vec);
    vec_js.is_indirect = true;
    vec_js.needs_clone = true;
    interns.types.insert(TypeDescriptor {
        id: t_vec,
        name: Some(s_vec),
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 29,
                local_hash: 5,
            },
            args: vec![t_link],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_vec,
                fields: IndexVec::from(vec![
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
                ]),
                meta: StructMeta {
                    candidate: StructCandidate::Vec(HeapAllocator::Global),
                    boundary_kind: StructBoundaryKind::Vec(HeapAllocator::Global),
                    ..StructMeta::default()
                },
            },
        },
        layout: LayoutFacts::sized(12, std::num::NonZeroU64::new(4).unwrap()),
        js: vec_js,
    });
    interns.types.insert(TypeDescriptor {
        id: t_slice,
        name: None,
        kind: TypeKind::Slice(t_link),
        layout: LayoutFacts::unsized_layout(0, std::num::NonZeroU64::new(4).unwrap()),
        js: base_facts(t_slice),
    });
    let mut opt_link_js = base_facts(t_opt_link);
    opt_link_js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
    interns.types.insert(TypeDescriptor {
        id: t_opt_link,
        name: Some(s_opt),
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 29,
                local_hash: 6,
            },
            args: vec![t_link],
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
                            ty: t_link,
                            offset: 0,
                        }]),
                        logical_discr: 1,
                    },
                ]),
                tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                result_ok_variant: None,
                tag_key: None,
                meta: EnumMeta {
                    structural_eq: false,
                    boundary_kind: EnumBoundaryKind::Option,
                },
            },
        },
        layout: LayoutFacts::sized(12, std::num::NonZeroU64::new(4).unwrap()),
        js: opt_link_js,
    });
    interns.types.set_specialized_enum_repr(
        t_opt_link,
        SpecializedEnumRepr::NullNiche {
            none_variant: VariantIdx(0),
            some_variant: VariantIdx(1),
        },
    );

    let add_ptr = |interns: &mut Interns,
                   id: TypeId,
                   pointee: TypeId,
                   mutable: bool,
                   raw: bool,
                   form: PointerForm| {
        let mut d = TypeDescriptor {
            id,
            name: None,
            kind: if raw {
                TypeKind::RawPointer { pointee, mutable }
            } else {
                TypeKind::Reference { pointee, mutable }
            },
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
            js: base_facts(id),
        };
        d.js.shape = JsShape::Pointer(form);
        interns.types.insert(d);
    };
    add_ptr(
        &mut interns,
        t_mut_vec,
        t_vec,
        true,
        false,
        PointerForm::Thin,
    );
    add_ptr(
        &mut interns,
        t_ref_vec,
        t_vec,
        false,
        false,
        PointerForm::Thin,
    );
    add_ptr(
        &mut interns,
        t_mut_link,
        t_link,
        true,
        false,
        PointerForm::Thin,
    );
    add_ptr(
        &mut interns,
        t_ref_link,
        t_link,
        false,
        false,
        PointerForm::Thin,
    );
    add_ptr(
        &mut interns,
        t_ref_slice,
        t_slice,
        false,
        false,
        PointerForm::FatSlice,
    );
    add_ptr(
        &mut interns,
        t_mut_slice,
        t_slice,
        true,
        false,
        PointerForm::FatSlice,
    );
    add_ptr(
        &mut interns,
        t_ref_opt,
        t_opt_id,
        false,
        false,
        PointerForm::Thin,
    );
    add_ptr(
        &mut interns,
        t_mut_opt,
        t_opt_id,
        true,
        false,
        PointerForm::Thin,
    );

    let heap = enabled_heap(None);
    assert_eq!(
        discover::classify_raw_scalar(&interns.types, &interns, t_opt_id, t_link, 0, &heap),
        Some(SoaScalar::U32),
        "SpecializedEnumRepr::ZeroNicheU32 must classify directly as raw SoaScalar::U32 (zero null conversion)"
    );

    let mk_opt = |b: &mut FuncBuilder, blk: RBlockId, val: Option<u32>| -> ValueId {
        match val {
            Some(n) => {
                let c = b.op(
                    blk,
                    OpKind::Const(ConstTree::Scalar {
                        bits: u128::from(n),
                        width: IntWidth::W32,
                    }),
                    t_node_id,
                    OriginId(0),
                );
                b.op(
                    blk,
                    OpKind::Aggregate {
                        ty: t_opt_id,
                        variant: 1,
                        active_field: None,
                        fields: vec![c],
                    },
                    t_opt_id,
                    OriginId(0),
                )
            }
            None => b.op(
                blk,
                OpKind::Aggregate {
                    ty: t_opt_id,
                    variant: 0,
                    active_field: None,
                    fields: Vec::new(),
                },
                t_opt_id,
                OriginId(0),
            ),
        }
    };

    let build_fn = {
        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 29,
                    local_hash: 20,
                },
                instantiation: 0,
            },
            Signature {
                arguments: Vec::new(),
                result: t_vec,
                abi: AbiSignature::default(),
            },
        );
        let e = FuncBuilder::ENTRY;
        let v0 = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 29,
                            local_hash: 10,
                        },
                        instantiation: 0,
                    },
                    link_name: s_new,
                },
                args: Vec::new(),
                track_caller: crate::jir::origin::CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::NativeVecNew),
            },
            t_vec,
            OriginId(0),
        );
        let cell = b.cell(t_vec, false, OriginId(0));
        b.effect(e, OpKind::CellStore { cell, v: v0 }, OriginId(0));
        for (p, n) in [
            (None, Some(1)),
            (Some(0x8000_0000), Some(u32::MAX)),
            (Some(u32::MAX), None),
        ] {
            let vp = mk_opt(&mut b, e, p);
            let vn = mk_opt(&mut b, e, n);
            let elem = b.op(
                e,
                OpKind::Aggregate {
                    ty: t_link,
                    variant: 0,
                    active_field: None,
                    fields: vec![vp, vn],
                },
                t_link,
                OriginId(0),
            );
            let vr = b.op(
                e,
                OpKind::BorrowView {
                    root: Root::Cell(cell),
                    path: Vec::new(),
                    mutable: true,
                },
                t_mut_vec,
                OriginId(0),
            );
            b.effect(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 29,
                                local_hash: 11,
                            },
                            instantiation: 0,
                        },
                        link_name: s_push,
                    },
                    args: vec![vr, elem],
                    track_caller: crate::jir::origin::CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::NativeVecPush),
                },
                OriginId(0),
            );
        }
        let out = b.op(e, OpKind::CellLoad(cell), t_vec, OriginId(0));
        b.terminate(e, RTerm::Return(Some(out)));
        b.finish()
    };

    let read_next_fn = {
        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 29,
                    local_hash: 21,
                },
                instantiation: 0,
            },
            Signature {
                arguments: vec![t_ref_vec, t_u32],
                result: t_opt_id,
                abi: AbiSignature {
                    parameters: 2,
                    ..AbiSignature::default()
                },
            },
        );
        let e = FuncBuilder::ENTRY;
        let vp = b.param(t_ref_vec, OriginId(0));
        let idx = b.param(t_u32, OriginId(0));
        let sl = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 29,
                            local_hash: 12,
                        },
                        instantiation: 0,
                    },
                    link_name: s_as_slice,
                },
                args: vec![vp],
                track_caller: crate::jir::origin::CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::NativeVecAsSlice),
            },
            t_ref_slice,
            OriginId(0),
        );
        let fp = b.op(
            e,
            OpKind::BorrowView {
                root: Root::Value(sl),
                path: vec![
                    Proj::Deref,
                    Proj::Index(idx),
                    Proj::Field {
                        field: 1,
                        ty: t_opt_id,
                    },
                ],
                mutable: false,
            },
            t_ref_opt,
            OriginId(0),
        );
        let out = b.op(e, OpKind::Deref(fp), t_opt_id, OriginId(0));
        b.terminate(e, RTerm::Return(Some(out)));
        b.finish()
    };

    let write_prev_fn = {
        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 29,
                    local_hash: 22,
                },
                instantiation: 0,
            },
            Signature {
                arguments: vec![t_mut_vec, t_u32, t_opt_id],
                result: t_opt_id,
                abi: AbiSignature {
                    parameters: 3,
                    ..AbiSignature::default()
                },
            },
        );
        let e = FuncBuilder::ENTRY;
        let vp = b.param(t_mut_vec, OriginId(0));
        let idx = b.param(t_u32, OriginId(0));
        let new_val = b.param(t_opt_id, OriginId(0));
        let sl = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 29,
                            local_hash: 13,
                        },
                        instantiation: 0,
                    },
                    link_name: s_as_mut_slice,
                },
                args: vec![vp],
                track_caller: crate::jir::origin::CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::NativeVecAsMutSlice),
            },
            t_mut_slice,
            OriginId(0),
        );
        let fp = b.op(
            e,
            OpKind::BorrowView {
                root: Root::Value(sl),
                path: vec![
                    Proj::Deref,
                    Proj::Index(idx),
                    Proj::Field {
                        field: 0,
                        ty: t_opt_id,
                    },
                ],
                mutable: true,
            },
            t_mut_opt,
            OriginId(0),
        );
        let old = b.op(e, OpKind::Deref(fp), t_opt_id, OriginId(0));
        b.effect(
            e,
            OpKind::StoreThrough {
                ptr: fp,
                v: new_val,
            },
            OriginId(0),
        );
        b.terminate(e, RTerm::Return(Some(old)));
        b.finish()
    };

    let pop_fn = {
        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 29,
                    local_hash: 23,
                },
                instantiation: 0,
            },
            Signature {
                arguments: vec![t_mut_vec],
                result: t_opt_link,
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
            },
        );
        let e = FuncBuilder::ENTRY;
        let vp = b.param(t_mut_vec, OriginId(0));
        let popped = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 29,
                            local_hash: 14,
                        },
                        instantiation: 0,
                    },
                    link_name: s_pop,
                },
                args: vec![vp],
                track_caller: crate::jir::origin::CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::NativeVecPop),
            },
            t_opt_link,
            OriginId(0),
        );
        b.terminate(e, RTerm::Return(Some(popped)));
        b.finish()
    };

    let mut table = BTreeMap::new();
    let mut funcs = BTreeMap::new();
    let mut live = BTreeSet::new();
    for (nm, f) in [
        ("build_nodes", build_fn.clone()),
        ("read_next", read_next_fn.clone()),
        ("write_prev", write_prev_fn.clone()),
        ("pop_node", pop_fn.clone()),
    ] {
        let jn = JsName::new(nm.to_owned());
        table.insert(jn.clone(), make_link_item(nm, interns.clone(), false));
        funcs.insert(jn.clone(), Ok(f));
        live.insert(jn);
    }
    let opts = speed_opts();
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
        .get(&t_link)
        .expect("LinkNode with ZeroNicheU32 fields must commit to SoA");
    assert_eq!(
        layout.fields.iter().map(|f| f.scalar).collect::<Vec<_>>(),
        vec![SoaScalar::U32, SoaScalar::U32],
        "SpecializedEnumRepr::ZeroNicheU32 columns must use direct SoaScalar::U32"
    );

    let refs: BTreeSet<JsName> = soa.all_helper_names().into_iter().collect();
    let helpers = crate::lower::js::soa::needed_helper_items(&soa, &refs, &BTreeSet::new());
    let mut program = String::from("const __rt = { js_abort(m) { throw new Error(m); } };\n");
    for h in &helpers {
        assert!(
            !h.js.contains("|| null"),
            "SoA helper for raw-0 ZeroNicheU32 must emit ZERO `|| null`:\n{}",
            h.js
        );
        program.push_str(&h.js);
    }
    let read_js = lower_soa_test_fn("read_next", &read_next_fn, &interns, &opts, &heap, &soa);
    let write_js = lower_soa_test_fn("write_prev", &write_prev_fn, &interns, &opts, &heap, &soa);
    let build_js = lower_soa_test_fn("build_nodes", &build_fn, &interns, &opts, &heap, &soa);
    let pop_js = lower_soa_test_fn("pop_node", &pop_fn, &interns, &opts, &heap, &soa);
    for (label, js) in [
        ("read_next", &read_js),
        ("write_prev", &write_js),
        ("build_nodes", &build_js),
        ("pop_node", &pop_js),
    ] {
        assert!(
            !js.contains("|| null"),
            "{label} must emit ZERO `|| null` for raw-0 ZeroNicheU32:\n{js}"
        );
        assert!(
            !js.contains("| 0"),
            "{label} must emit ZERO `| 0` on direct Uint32Array ZeroNicheU32 access:\n{js}"
        );
    }
    program.push_str(&build_js);
    program.push('\n');
    program.push_str(&read_js);
    program.push('\n');
    program.push_str(&write_js);
    program.push('\n');
    program.push_str(&pop_js);
    program.push('\n');
    program.push_str(&format!(
        "const assert = require('node:assert/strict');\n\
         const v = build_nodes();\n\
         assert.ok(v.buf.f0 instanceof Uint32Array);\n\
         assert.ok(v.buf.f1 instanceof Uint32Array);\n\
         assert.strictEqual(read_next(v, 0), 1);\n\
         assert.strictEqual(read_next(v, 1), 4294967295);\n\
         assert.strictEqual(read_next(v, 2), 0);\n\
         assert.strictEqual(write_prev(v, 0, 2147483648), 0);\n\
         assert.strictEqual(write_prev(v, 0, 0), 2147483648);\n\
         assert.strictEqual(write_prev(v, 1, 4294967295), 2147483648);\n\
         assert.strictEqual(v.buf.f0[0], 0);\n\
         assert.strictEqual(v.buf.f0[1], 4294967295);\n\
         const popped = pop_node(v);\n\
         assert.strictEqual(popped.prev, 4294967295);\n\
         assert.strictEqual(popped.next, 0);\n\
         const z = {zeroed}(4);\n\
         assert.strictEqual(read_next(z, 3), 0);\n",
        zeroed = layout.zeroed_name,
    ));
    let out = std::process::Command::new("node")
        .arg("-e")
        .arg(&program)
        .output()
        .expect("node must execute");
    assert!(
        out.status.success(),
        "raw-0 ZeroNicheU32 SoA Node test failed:\n{}\nprogram:\n{program}",
        String::from_utf8_lossy(&out.stderr)
    );
}

#[test]
fn soa_all_native_typed_array_columns_and_u32_newtypes_execute_without_ushr_in_node() {
    use crate::jir::types::{
        EnumBoundaryKind, EnumTagLayout, FloatWidth, SpecializedEnumRepr, StructBoundaryKind,
        WireEnumRepr,
    };

    let mut interns = Interns::new();
    let s_nz = interns.intern_str("core::num::nonzero::NonZero<u32>");
    let s_nid = interns.intern_str("demo::NodeId");
    let s_cwrap = interns.intern_str("demo::CWrap");
    let s_row = interns.intern_str("demo::AllScalars");
    let s_vec = interns.intern_str("alloc::vec::Vec<demo::AllScalars>");
    let s_opt = interns.intern_str("core::option::Option<demo::AllScalars>");
    let s_none = interns.intern_str("None");
    let s_some = interns.intern_str("Some");
    let s_f0 = interns.intern_str("0");
    let s_buf = interns.intern_str("buf");
    let s_len = interns.intern_str("len");
    let s_new = interns.intern_str("vec_new");
    let s_push = interns.intern_str("vec_push");
    let s_as_slice = interns.intern_str("vec_as_slice");
    let s_pop = interns.intern_str("vec_pop");

    let t_u8 = TypeId(1);
    let t_i8 = TypeId(2);
    let t_u16 = TypeId(3);
    let t_i16 = TypeId(4);
    let t_u32 = TypeId(5);
    let t_i32 = TypeId(6);
    let t_f32 = TypeId(7);
    let t_f64 = TypeId(8);
    let t_nz = TypeId(9);
    let t_nid = TypeId(10);
    let t_cwrap = TypeId(11);
    let t_row = TypeId(12);
    let t_vec = TypeId(13);
    let t_slice = TypeId(14);
    let t_opt_row = TypeId(15);
    let t_mut_vec = TypeId(16);
    let t_ref_vec = TypeId(17);
    let t_ref_slice = TypeId(18);
    let t_ref_row = TypeId(19);
    let t_ref_u32 = TypeId(20);
    let t_ref_nz = TypeId(21);
    let t_ref_nid = TypeId(22);
    let t_ref_cwrap = TypeId(23);

    for (id, signed, width, size) in [
        (t_u8, false, IntWidth::W8, 1u64),
        (t_i8, true, IntWidth::W8, 1),
        (t_u16, false, IntWidth::W16, 2),
        (t_i16, true, IntWidth::W16, 2),
        (t_u32, false, IntWidth::W32, 4),
        (t_i32, true, IntWidth::W32, 4),
    ] {
        let mut js = base_facts(id);
        js.shape = JsShape::Int(IntFacts { signed, width });
        interns.types.insert(TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Integer { signed, width },
            layout: LayoutFacts::sized(size, std::num::NonZeroU64::new(size).unwrap()),
            js,
        });
    }
    for (id, fw, size) in [
        (t_f32, FloatWidth::F32, 4u64),
        (t_f64, FloatWidth::F64, 8u64),
    ] {
        interns.types.insert(TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Float(fw),
            layout: LayoutFacts::sized(size, std::num::NonZeroU64::new(size).unwrap()),
            js: base_facts(id),
        });
    }

    // Transparent `NonZero<u32>` wrapper over `u32`.
    let mut nz_js = base_facts(t_nz);
    nz_js.peeled = t_u32;
    nz_js.transparent = Some(TransparentField {
        field: FieldIdx(0),
        ty: t_u32,
    });
    nz_js.shape = JsShape::Int(IntFacts {
        signed: false,
        width: IntWidth::W32,
    });
    interns.types.insert(TypeDescriptor {
        id: t_nz,
        name: Some(s_nz),
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 30,
                local_hash: 1,
            },
            args: vec![t_u32],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_nz,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Name(s_f0),
                    ty: t_u32,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: nz_js,
    });

    // Transparent newtype `NodeId(NonZero<u32>)`.
    let mut nid_js = base_facts(t_nid);
    nid_js.peeled = t_u32;
    nid_js.transparent = Some(TransparentField {
        field: FieldIdx(0),
        ty: t_nz,
    });
    nid_js.shape = JsShape::Int(IntFacts {
        signed: false,
        width: IntWidth::W32,
    });
    interns.types.insert(TypeDescriptor {
        id: t_nid,
        name: Some(s_nid),
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 30,
                local_hash: 2,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_nid,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Name(s_f0),
                    ty: t_nz,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: nid_js,
    });

    // Non-transparent `#[repr(C)]` single-field struct `CWrap(u32)` (flattened via nested SoA).
    let mut cwrap_js = base_facts(t_cwrap);
    cwrap_js.is_indirect = true;
    cwrap_js.needs_clone = true;
    interns.types.insert(TypeDescriptor {
        id: t_cwrap,
        name: Some(s_cwrap),
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 30,
                local_hash: 3,
            },
            args: Vec::new(),
            abi: NominalAbi::C,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_cwrap,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Name(s_f0),
                    ty: t_u32,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: cwrap_js,
    });

    let field_names: Vec<(StrId, TypeId, u64)> = [
        ("a_u8", t_u8, 0),
        ("a_i8", t_i8, 1),
        ("a_u16", t_u16, 2),
        ("a_i16", t_i16, 4),
        ("a_u32", t_u32, 8),
        ("a_i32", t_i32, 12),
        ("a_f32", t_f32, 16),
        ("a_f64", t_f64, 24),
        ("nz", t_nz, 32),
        ("nid", t_nid, 36),
        ("cwrap", t_cwrap, 40),
    ]
    .into_iter()
    .map(|(nm, ty, off)| (interns.intern_str(nm), ty, off))
    .collect();

    let mut row_js = base_facts(t_row);
    row_js.is_indirect = true;
    row_js.needs_clone = true;
    interns.types.insert(TypeDescriptor {
        id: t_row,
        name: Some(s_row),
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 30,
                local_hash: 4,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_row,
                fields: IndexVec::from(
                    field_names
                        .iter()
                        .map(|&(name, ty, offset)| FieldDescriptor {
                            key: FieldKey::Name(name),
                            ty,
                            offset,
                        })
                        .collect::<Vec<_>>(),
                ),
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(48, std::num::NonZeroU64::new(8).unwrap()),
        js: row_js,
    });

    let mut vec_js = base_facts(t_vec);
    vec_js.is_indirect = true;
    vec_js.needs_clone = true;
    interns.types.insert(TypeDescriptor {
        id: t_vec,
        name: Some(s_vec),
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 30,
                local_hash: 5,
            },
            args: vec![t_row],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_vec,
                fields: IndexVec::from(vec![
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
                ]),
                meta: StructMeta {
                    candidate: StructCandidate::Vec(HeapAllocator::Global),
                    boundary_kind: StructBoundaryKind::Vec(HeapAllocator::Global),
                    ..StructMeta::default()
                },
            },
        },
        layout: LayoutFacts::sized(12, std::num::NonZeroU64::new(4).unwrap()),
        js: vec_js,
    });
    interns.types.insert(TypeDescriptor {
        id: t_slice,
        name: None,
        kind: TypeKind::Slice(t_row),
        layout: LayoutFacts::unsized_layout(0, std::num::NonZeroU64::new(8).unwrap()),
        js: base_facts(t_slice),
    });
    let mut opt_js = base_facts(t_opt_row);
    opt_js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
    interns.types.insert(TypeDescriptor {
        id: t_opt_row,
        name: Some(s_opt),
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 30,
                local_hash: 6,
            },
            args: vec![t_row],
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
                            ty: t_row,
                            offset: 0,
                        }]),
                        logical_discr: 1,
                    },
                ]),
                tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                result_ok_variant: None,
                tag_key: None,
                meta: EnumMeta {
                    structural_eq: false,
                    boundary_kind: EnumBoundaryKind::Option,
                },
            },
        },
        layout: LayoutFacts::sized(56, std::num::NonZeroU64::new(8).unwrap()),
        js: opt_js,
    });
    interns.types.set_specialized_enum_repr(
        t_opt_row,
        SpecializedEnumRepr::NullNiche {
            none_variant: VariantIdx(0),
            some_variant: VariantIdx(1),
        },
    );

    let add_ref =
        |interns: &mut Interns, id: TypeId, pointee: TypeId, mutable: bool, form: PointerForm| {
            let mut d = TypeDescriptor {
                id,
                name: None,
                kind: TypeKind::Reference { pointee, mutable },
                layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
                js: base_facts(id),
            };
            d.js.shape = JsShape::Pointer(form);
            interns.types.insert(d);
        };
    add_ref(&mut interns, t_mut_vec, t_vec, true, PointerForm::Thin);
    add_ref(&mut interns, t_ref_vec, t_vec, false, PointerForm::Thin);
    add_ref(
        &mut interns,
        t_ref_slice,
        t_slice,
        false,
        PointerForm::FatSlice,
    );
    add_ref(&mut interns, t_ref_row, t_row, false, PointerForm::Thin);
    add_ref(&mut interns, t_ref_u32, t_u32, false, PointerForm::Thin);
    add_ref(&mut interns, t_ref_nz, t_nz, false, PointerForm::Thin);
    add_ref(&mut interns, t_ref_nid, t_nid, false, PointerForm::Thin);
    add_ref(&mut interns, t_ref_cwrap, t_cwrap, false, PointerForm::Thin);

    let build_fn = {
        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 30,
                    local_hash: 20,
                },
                instantiation: 0,
            },
            Signature {
                arguments: Vec::new(),
                result: t_vec,
                abi: AbiSignature::default(),
            },
        );
        let e = FuncBuilder::ENTRY;
        let v0 = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 30,
                            local_hash: 10,
                        },
                        instantiation: 0,
                    },
                    link_name: s_new,
                },
                args: Vec::new(),
                track_caller: crate::jir::origin::CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::NativeVecNew),
            },
            t_vec,
            OriginId(0),
        );
        let cell = b.cell(t_vec, false, OriginId(0));
        b.effect(e, OpKind::CellStore { cell, v: v0 }, OriginId(0));

        let c_u8 = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 255,
                width: IntWidth::W8,
            }),
            t_u8,
            OriginId(0),
        );
        let c_i8 = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: u128::from((-128i8) as u8),
                width: IntWidth::W8,
            }),
            t_i8,
            OriginId(0),
        );
        let c_u16 = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: 65535,
                width: IntWidth::W16,
            }),
            t_u16,
            OriginId(0),
        );
        let c_i16 = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: u128::from((-32768i16) as u16),
                width: IntWidth::W16,
            }),
            t_i16,
            OriginId(0),
        );
        let c_u32 = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: u128::from(u32::MAX),
                width: IntWidth::W32,
            }),
            t_u32,
            OriginId(0),
        );
        let c_i32 = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: u128::from(i32::MIN as u32),
                width: IntWidth::W32,
            }),
            t_i32,
            OriginId(0),
        );
        let c_f32 = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: u128::from(1.5f32.to_bits()),
                width: IntWidth::W32,
            }),
            t_f32,
            OriginId(0),
        );
        let c_f64 = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: u128::from((-3.25f64).to_bits()),
                width: IntWidth::W64,
            }),
            t_f64,
            OriginId(0),
        );
        let c_nz_raw = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: u128::from(0x8000_0001u32),
                width: IntWidth::W32,
            }),
            t_nz,
            OriginId(0),
        );
        let c_nid_raw = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: u128::from(u32::MAX),
                width: IntWidth::W32,
            }),
            t_nid,
            OriginId(0),
        );
        let c_cwrap_inner = b.op(
            e,
            OpKind::Const(ConstTree::Scalar {
                bits: u128::from(0xFFFF_FFFEu32),
                width: IntWidth::W32,
            }),
            t_u32,
            OriginId(0),
        );
        let c_cwrap = b.op(
            e,
            OpKind::Aggregate {
                ty: t_cwrap,
                variant: 0,
                active_field: None,
                fields: vec![c_cwrap_inner],
            },
            t_cwrap,
            OriginId(0),
        );
        let elem = b.op(
            e,
            OpKind::Aggregate {
                ty: t_row,
                variant: 0,
                active_field: None,
                fields: vec![
                    c_u8, c_i8, c_u16, c_i16, c_u32, c_i32, c_f32, c_f64, c_nz_raw, c_nid_raw,
                    c_cwrap,
                ],
            },
            t_row,
            OriginId(0),
        );
        let vr = b.op(
            e,
            OpKind::BorrowView {
                root: Root::Cell(cell),
                path: Vec::new(),
                mutable: true,
            },
            t_mut_vec,
            OriginId(0),
        );
        b.effect(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 30,
                            local_hash: 11,
                        },
                        instantiation: 0,
                    },
                    link_name: s_push,
                },
                args: vec![vr, elem],
                track_caller: crate::jir::origin::CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::NativeVecPush),
            },
            OriginId(0),
        );
        let out = b.op(e, OpKind::CellLoad(cell), t_vec, OriginId(0));
        b.terminate(e, RTerm::Return(Some(out)));
        b.finish()
    };

    let read_nid_fn = {
        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 30,
                    local_hash: 21,
                },
                instantiation: 0,
            },
            Signature {
                arguments: vec![t_ref_vec, t_u32],
                result: t_nid,
                abi: AbiSignature {
                    parameters: 2,
                    ..AbiSignature::default()
                },
            },
        );
        let e = FuncBuilder::ENTRY;
        let vp = b.param(t_ref_vec, OriginId(0));
        let idx = b.param(t_u32, OriginId(0));
        let sl = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 30,
                            local_hash: 12,
                        },
                        instantiation: 0,
                    },
                    link_name: s_as_slice,
                },
                args: vec![vp],
                track_caller: crate::jir::origin::CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::NativeVecAsSlice),
            },
            t_ref_slice,
            OriginId(0),
        );
        let nid_ref = b.op(
            e,
            OpKind::BorrowView {
                root: Root::Value(sl),
                path: vec![
                    Proj::Deref,
                    Proj::Index(idx),
                    Proj::Field {
                        field: 9,
                        ty: t_nid,
                    },
                ],
                mutable: false,
            },
            t_ref_nid,
            OriginId(0),
        );
        let val = b.op(e, OpKind::Deref(nid_ref), t_nid, OriginId(0));
        b.terminate(e, RTerm::Return(Some(val)));
        b.finish()
    };

    let read_cwrap_fn = {
        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 30,
                    local_hash: 22,
                },
                instantiation: 0,
            },
            Signature {
                arguments: vec![t_ref_vec, t_u32],
                result: t_u32,
                abi: AbiSignature {
                    parameters: 2,
                    ..AbiSignature::default()
                },
            },
        );
        let e = FuncBuilder::ENTRY;
        let vp = b.param(t_ref_vec, OriginId(0));
        let idx = b.param(t_u32, OriginId(0));
        let sl = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 30,
                            local_hash: 12,
                        },
                        instantiation: 0,
                    },
                    link_name: s_as_slice,
                },
                args: vec![vp],
                track_caller: crate::jir::origin::CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::NativeVecAsSlice),
            },
            t_ref_slice,
            OriginId(0),
        );
        let cw_ref = b.op(
            e,
            OpKind::BorrowView {
                root: Root::Value(sl),
                path: vec![
                    Proj::Deref,
                    Proj::Index(idx),
                    Proj::Field {
                        field: 10,
                        ty: t_cwrap,
                    },
                    Proj::Field {
                        field: 0,
                        ty: t_u32,
                    },
                ],
                mutable: false,
            },
            t_ref_u32,
            OriginId(0),
        );
        let val = b.op(e, OpKind::Deref(cw_ref), t_u32, OriginId(0));
        b.terminate(e, RTerm::Return(Some(val)));
        b.finish()
    };

    let pop_fn = {
        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 30,
                    local_hash: 23,
                },
                instantiation: 0,
            },
            Signature {
                arguments: vec![t_mut_vec],
                result: t_opt_row,
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
            },
        );
        let e = FuncBuilder::ENTRY;
        let vp = b.param(t_mut_vec, OriginId(0));
        let popped = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 30,
                            local_hash: 13,
                        },
                        instantiation: 0,
                    },
                    link_name: s_pop,
                },
                args: vec![vp],
                track_caller: crate::jir::origin::CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::NativeVecPop),
            },
            t_opt_row,
            OriginId(0),
        );
        b.terminate(e, RTerm::Return(Some(popped)));
        b.finish()
    };

    let mut table = BTreeMap::new();
    let mut funcs = BTreeMap::new();
    let mut live = BTreeSet::new();
    for (nm, f) in [
        ("build_all", build_fn.clone()),
        ("read_nid", read_nid_fn.clone()),
        ("read_cwrap", read_cwrap_fn.clone()),
        ("pop_all", pop_fn.clone()),
    ] {
        let jn = JsName::new(nm.to_owned());
        table.insert(jn.clone(), make_link_item(nm, interns.clone(), false));
        funcs.insert(jn.clone(), Ok(f));
        live.insert(jn);
    }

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
        .get(&t_row)
        .expect("AllScalars with all primitive + u32 newtype columns must commit to SoA");
    assert_eq!(
        layout.fields.iter().map(|f| f.scalar).collect::<Vec<_>>(),
        vec![
            SoaScalar::U8,
            SoaScalar::I8,
            SoaScalar::U16,
            SoaScalar::I16,
            SoaScalar::U32,
            SoaScalar::I32,
            SoaScalar::F32,
            SoaScalar::F64,
            SoaScalar::U32,
            SoaScalar::U32,
            SoaScalar::U32,
        ],
        "every primitive integer/float and plain u32/NonZeroU32/newtype column must map to its exact native TypedArray scalar"
    );

    let refs: BTreeSet<JsName> = soa.all_helper_names().into_iter().collect();
    let helpers = crate::lower::js::soa::needed_helper_items(&soa, &refs, &BTreeSet::new());
    let mut program = String::from("const __rt = { js_abort(m) { throw new Error(m); } };\n");
    for h in &helpers {
        assert!(
            !h.js.contains(">>> 0"),
            "SoA helpers for native TypedArray columns must emit ZERO `>>> 0`:\n{}",
            h.js
        );
        program.push_str(&h.js);
    }
    let build_js = lower_soa_test_fn("build_all", &build_fn, &interns, &opts, &heap, &soa);
    let read_nid_js = lower_soa_test_fn("read_nid", &read_nid_fn, &interns, &opts, &heap, &soa);
    let read_cwrap_js =
        lower_soa_test_fn("read_cwrap", &read_cwrap_fn, &interns, &opts, &heap, &soa);
    let pop_js = lower_soa_test_fn("pop_all", &pop_fn, &interns, &opts, &heap, &soa);
    for (label, js) in [
        ("read_nid", &read_nid_js),
        ("read_cwrap", &read_cwrap_js),
        ("pop_all", &pop_js),
    ] {
        assert!(
            !js.contains("] >>> 0"),
            "{label} must emit ZERO `] >>> 0` on native Uint32Array columns:\n{js}"
        );
    }
    program.push_str(&build_js);
    program.push('\n');
    program.push_str(&read_nid_js);
    program.push('\n');
    program.push_str(&read_cwrap_js);
    program.push('\n');
    program.push_str(&pop_js);
    program.push('\n');
    program.push_str(
        "const assert = require('node:assert/strict');\n\
         const v = build_all();\n\
         assert.ok(v.buf.f0 instanceof Uint8Array);\n\
         assert.ok(v.buf.f1 instanceof Int8Array);\n\
         assert.ok(v.buf.f2 instanceof Uint16Array);\n\
         assert.ok(v.buf.f3 instanceof Int16Array);\n\
         assert.ok(v.buf.f4 instanceof Uint32Array);\n\
         assert.ok(v.buf.f5 instanceof Int32Array);\n\
         assert.ok(v.buf.f6 instanceof Float32Array);\n\
         assert.ok(v.buf.f7 instanceof Float64Array);\n\
         assert.ok(v.buf.f8 instanceof Uint32Array);\n\
         assert.ok(v.buf.f9 instanceof Uint32Array);\n\
         assert.ok(v.buf.f10 instanceof Uint32Array);\n\
         assert.strictEqual(read_nid(v, 0), 4294967295);\n\
         assert.strictEqual(read_cwrap(v, 0), 4294967294);\n\
         const row = pop_all(v);\n\
         assert.strictEqual(row.a_u8, 255);\n\
         assert.strictEqual(row.a_i8, -128);\n\
         assert.strictEqual(row.a_u16, 65535);\n\
         assert.strictEqual(row.a_i16, -32768);\n\
         assert.strictEqual(row.a_u32, 4294967295);\n\
         assert.strictEqual(row.a_i32, -2147483648);\n\
         assert.strictEqual(row.a_f32, 1.5);\n\
         assert.strictEqual(row.a_f64, -3.25);\n\
         assert.strictEqual(row.nz, 2147483649);\n\
         assert.strictEqual(row.nid, 4294967295);\n\
         assert.strictEqual(row.cwrap.f0 ?? row.cwrap[0] ?? row.cwrap['0'], 4294967294);\n",
    );
    let out = std::process::Command::new("node")
        .arg("-e")
        .arg(&program)
        .output()
        .expect("node must execute");
    assert!(
        out.status.success(),
        "AllScalars native TypedArray SoA Node test failed:\n{}\nprogram:\n{program}",
        String::from_utf8_lossy(&out.stderr)
    );
}

#[test]
fn primitive_two_tuple_vec_selects_soa_and_slice_sort_fails_closed() {
    let run_case = |elem_width: IntWidth,
                    is_float: bool,
                    sort_references_tuple_slice: bool,
                    escape_tuple_ref: bool|
     -> SoaPlan {
        let mut interns = Interns::new();
        let t_unit = TypeId(0);
        let t_elem = TypeId(1);
        let t_tuple = TypeId(2);
        let t_vec = TypeId(3);
        let t_slice = TypeId(4);
        let t_ref_slice = TypeId(5);
        let t_mut_slice = TypeId(6);
        let t_ref_tuple = TypeId(7);
        let t_ref_elem = TypeId(8);
        let t_other = TypeId(9);
        let t_mut_other_slice = TypeId(10);
        let t_other_slice = TypeId(11);
        let t_ref_vec = TypeId(12);

        let s_vec = interns.intern_str("Vec");
        let s_new = interns.intern_str("vec_new_tuple");
        let s_as_slice = interns.intern_str("vec_as_slice_tuple");
        let s_use = interns.intern_str("use_tuple_vec");
        let s_sort = interns.intern_str("slice_sort_helper");
        let s_ext = interns.intern_str("ext_sink");

        let mk_prim = |id: TypeId, kind: TypeKind, size: u64| {
            let mut js = base_facts(id);
            if let TypeKind::Integer { signed, width } = kind {
                js.shape = JsShape::Int(IntFacts { signed, width });
            }
            TypeDescriptor {
                id,
                name: None,
                kind,
                layout: if size == 0 {
                    LayoutFacts::zst()
                } else {
                    LayoutFacts::sized(size, std::num::NonZeroU64::new(size).unwrap())
                },
                js,
            }
        };
        interns
            .types
            .insert(mk_prim(t_unit, TypeKind::Tuple(Vec::new()), 0));
        let (elem_kind, elem_bytes) = if is_float {
            (
                TypeKind::Float(mires_object::jir::types::FloatWidth::F64),
                8,
            )
        } else {
            (
                TypeKind::Integer {
                    signed: false,
                    width: elem_width,
                },
                u64::from(elem_width.bits() / 8),
            )
        };
        interns.types.insert(mk_prim(t_elem, elem_kind, elem_bytes));
        interns.types.insert(mk_prim(
            t_other,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            4,
        ));
        let mut tuple_js = base_facts(t_tuple);
        tuple_js.is_indirect = true;
        tuple_js.needs_clone = true;
        tuple_js.shape = JsShape::PositionalFields(IndexVec::from(vec![
            FieldDescriptor {
                key: FieldKey::Index(0),
                ty: t_elem,
                offset: 0,
            },
            FieldDescriptor {
                key: FieldKey::Index(1),
                ty: t_elem,
                offset: elem_bytes,
            },
        ]));
        interns.types.insert(TypeDescriptor {
            id: t_tuple,
            name: None,
            kind: TypeKind::Tuple(vec![t_elem, t_elem]),
            layout: LayoutFacts::sized(
                elem_bytes * 2,
                std::num::NonZeroU64::new(elem_bytes).unwrap(),
            ),
            js: tuple_js,
        });
        let mut vec_js = base_facts(t_vec);
        vec_js.is_indirect = true;
        vec_js.needs_clone = true;
        interns.types.insert(TypeDescriptor {
            id: t_vec,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 500,
                },
                args: vec![t_tuple],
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
            layout: LayoutFacts::sized(12, std::num::NonZeroU64::new(4).unwrap()),
            js: vec_js,
        });
        interns.types.insert(TypeDescriptor {
            id: t_slice,
            name: None,
            kind: TypeKind::Slice(t_tuple),
            layout: LayoutFacts::unsized_layout(0, std::num::NonZeroU64::new(elem_bytes).unwrap()),
            js: base_facts(t_slice),
        });
        interns.types.insert(TypeDescriptor {
            id: t_other_slice,
            name: None,
            kind: TypeKind::Slice(t_other),
            layout: LayoutFacts::unsized_layout(0, std::num::NonZeroU64::new(4).unwrap()),
            js: base_facts(t_other_slice),
        });
        let add_ref = |interns: &mut Interns,
                       id: TypeId,
                       pointee: TypeId,
                       mutable: bool,
                       form: PointerForm| {
            let mut d = TypeDescriptor {
                id,
                name: None,
                kind: TypeKind::Reference { pointee, mutable },
                layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
                js: base_facts(id),
            };
            d.js.shape = JsShape::Pointer(form);
            interns.types.insert(d);
        };
        add_ref(
            &mut interns,
            t_ref_slice,
            t_slice,
            false,
            PointerForm::FatSlice,
        );
        add_ref(
            &mut interns,
            t_mut_slice,
            t_slice,
            true,
            PointerForm::FatSlice,
        );
        add_ref(&mut interns, t_ref_tuple, t_tuple, false, PointerForm::Thin);
        add_ref(&mut interns, t_ref_elem, t_elem, false, PointerForm::Slot);
        add_ref(&mut interns, t_ref_vec, t_vec, false, PointerForm::Thin);
        add_ref(
            &mut interns,
            t_mut_other_slice,
            t_other_slice,
            true,
            PointerForm::FatSlice,
        );

        let use_id = ItemId {
            definition: DefinitionId {
                crate_id: 10,
                local_hash: 1,
            },
            instantiation: 0,
        };
        let sort_id = ItemId {
            definition: DefinitionId {
                crate_id: 10,
                local_hash: 2,
            },
            instantiation: 0,
        };
        let mut ub = FuncBuilder::new(
            use_id,
            Signature {
                arguments: Vec::new(),
                result: t_elem,
                abi: AbiSignature::default(),
            },
        );
        let e = FuncBuilder::ENTRY;
        let v = ub.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 10,
                            local_hash: 3,
                        },
                        instantiation: 0,
                    },
                    link_name: s_new,
                },
                args: Vec::new(),
                track_caller: crate::jir::origin::CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::NativeVecNew),
            },
            t_vec,
            OriginId(0),
        );
        let v_ref = ub.op(
            e,
            OpKind::BorrowView {
                root: Root::Value(v),
                path: Vec::new(),
                mutable: false,
            },
            t_ref_vec,
            OriginId(0),
        );
        let sl = ub.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 10,
                            local_hash: 4,
                        },
                        instantiation: 0,
                    },
                    link_name: s_as_slice,
                },
                args: vec![v_ref],
                track_caller: crate::jir::origin::CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::NativeVecAsSlice),
            },
            t_ref_slice,
            OriginId(0),
        );
        let f0_ref = ub.op(
            e,
            OpKind::BorrowView {
                root: Root::Value(sl),
                path: vec![
                    Proj::Deref,
                    Proj::ConstantIndex {
                        offset: 0,
                        min_length: 1,
                        from_end: false,
                    },
                    Proj::Field {
                        field: 0,
                        ty: t_elem,
                    },
                ],
                mutable: false,
            },
            t_ref_elem,
            OriginId(0),
        );
        let f1_ref = ub.op(
            e,
            OpKind::BorrowView {
                root: Root::Value(sl),
                path: vec![
                    Proj::Deref,
                    Proj::ConstantIndex {
                        offset: 0,
                        min_length: 1,
                        from_end: false,
                    },
                    Proj::Field {
                        field: 1,
                        ty: t_elem,
                    },
                ],
                mutable: false,
            },
            t_ref_elem,
            OriginId(0),
        );
        let _v0 = ub.op(e, OpKind::Deref(f0_ref), t_elem, OriginId(0));
        let v1 = ub.op(e, OpKind::Deref(f1_ref), t_elem, OriginId(0));
        if escape_tuple_ref {
            let elem_ref = ub.op(
                e,
                OpKind::BorrowView {
                    root: Root::Value(sl),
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
                t_ref_tuple,
                OriginId(0),
            );
            ub.effect(
                e,
                OpKind::Call {
                    callee: RCallee::Foreign {
                        definition: DefinitionId {
                            crate_id: 99,
                            local_hash: 1,
                        },
                        symbol: s_ext,
                    },
                    args: vec![elem_ref],
                    track_caller: crate::jir::origin::CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                OriginId(0),
            );
        }
        ub.terminate(e, RTerm::Return(Some(v1)));
        let use_func = ub.finish();

        // Unrelated SliceSort carrying by-value `(elem, elem)` vs SliceSort on `&mut [(elem, elem)]`.
        let sort_arg_ty = if sort_references_tuple_slice {
            t_mut_slice
        } else {
            t_mut_other_slice
        };
        let mut sb = FuncBuilder::new(
            sort_id,
            Signature {
                arguments: vec![sort_arg_ty],
                result: t_unit,
                abi: AbiSignature::default(),
            },
        );
        let _sp = sb.param(sort_arg_ty, OriginId(0));
        if !sort_references_tuple_slice {
            let c0 = sb.op(
                e,
                OpKind::Const(ConstTree::Scalar {
                    bits: 0,
                    width: if is_float { IntWidth::W64 } else { elem_width },
                }),
                t_elem,
                OriginId(0),
            );
            let _by_val = sb.op(
                e,
                OpKind::Aggregate {
                    ty: t_tuple,
                    variant: 0,
                    fields: vec![c0, c0],
                    active_field: None,
                },
                t_tuple,
                OriginId(0),
            );
        }
        sb.terminate(e, RTerm::Return(None));
        let sort_func = sb.finish();

        let interns_arc = std::sync::Arc::new(interns);
        let mk_item = |name: &str, id: ItemId, sem: BodySemantic, sig: Signature| LinkItem {
            name: JsName::new(name.to_owned()),
            kind: ItemKind::Fn,
            js: String::new(),
            refs: BTreeSet::new(),
            zombies: Vec::new(),
            linkage: Linkage::internal(),
            debug_path: name.to_owned(),
            crate_name: "test".to_owned(),
            synthesized: None,
            map: ItemMap::default(),
            dts: None,
            optimization: Default::default(),
            allocator_provider: Default::default(),
            jir: crate::item::LinkJir::from_decoded(
                ItemSummary::synthetic_available(JsName::new(name.to_owned()), Some(id)),
                Body::Function(crate::jir::semantic::FnBody {
                    item: id,
                    signature: sig,
                    locals: IndexVec::new(),
                    blocks: IndexVec::new(),
                    semantic: sem,
                }),
                crate::jir::origin::OriginTable::empty(StrId(0)),
                std::sync::Arc::clone(&interns_arc),
            ),
        };
        let use_name = JsName::new(interns_arc.str(s_use).unwrap().to_owned());
        let sort_name = JsName::new(interns_arc.str(s_sort).unwrap().to_owned());
        let mut table = BTreeMap::new();
        table.insert(
            use_name.clone(),
            mk_item(
                use_name.as_str(),
                use_id,
                BodySemantic::Ordinary,
                use_func.sig.clone(),
            ),
        );
        table.insert(
            sort_name.clone(),
            mk_item(
                sort_name.as_str(),
                sort_id,
                BodySemantic::Standard(StandardOperation::SliceSort),
                sort_func.sig.clone(),
            ),
        );
        let mut funcs = BTreeMap::new();
        funcs.insert(use_name.clone(), Ok(use_func));
        funcs.insert(sort_name.clone(), Ok(sort_func));
        let live = BTreeSet::from([use_name, sort_name]);
        let repr_bodies: BTreeMap<JsName, ()> = BTreeMap::new();
        let opts = Opts::for_profile(mires_object::opts::Profile::ReleaseSpeed);
        let heap = enabled_heap(None);
        plan(&table, &funcs, &repr_bodies, &live, &opts, &heap)
    };

    // 1. Positives: `Vec<(usize/u32, usize/u32)>` and `Vec<(f64, f64)>` select 2-column tuple SoA
    //    even when an unrelated `SliceSort` has a by-value tuple local.
    let plan_u32 = run_case(IntWidth::W32, false, false, false);
    let layout_u32 = plan_u32
        .layouts
        .get(&TypeId(2))
        .expect("Vec<(u32, u32)> must select SoA");
    assert_eq!(
        layout_u32.root.kind,
        SoaAggregateKind::Tuple { total_fields: 2 }
    );
    assert_eq!(layout_u32.fields.len(), 2);
    assert_eq!(layout_u32.fields[SoaColIdx(0)].col_name, "f0");
    assert_eq!(layout_u32.fields[SoaColIdx(0)].scalar, SoaScalar::U32);
    assert_eq!(layout_u32.fields[SoaColIdx(1)].col_name, "f1");
    assert_eq!(layout_u32.fields[SoaColIdx(1)].scalar, SoaScalar::U32);

    let plan_f64 = run_case(IntWidth::W64, true, false, false);
    let layout_f64 = plan_f64
        .layouts
        .get(&TypeId(2))
        .expect("Vec<(f64, f64)> must select SoA");
    assert_eq!(layout_f64.fields[SoaColIdx(0)].scalar, SoaScalar::F64);
    assert_eq!(layout_f64.fields[SoaColIdx(1)].scalar, SoaScalar::F64);

    // 2. Fail closed: `SliceSort` over `&mut [(u32, u32)]` disqualifies tuple SoA.
    assert!(
        run_case(IntWidth::W32, false, true, false).is_empty(),
        "SliceSort on &mut [(u32, u32)] must fail closed"
    );

    // 3. Fail closed: escaping `&(u32, u32)` to a foreign callee disqualifies tuple SoA.
    assert!(
        run_case(IntWidth::W32, false, false, true).is_empty(),
        "escaping &(u32, u32) must fail closed"
    );
}

#[test]
fn plan_with_pod_flat_cached_drains_disqualifications_identically_to_uncached() {
    use crate::link::thin_lto::stage2::post_o_cache::{PostOB1MemCache, StageFnDigests};

    let opts = speed_opts();
    let heap = enabled_heap(Some(TypeId(6)));
    let repr_bodies: BTreeMap<JsName, ()> = BTreeMap::new();
    let cache = PostOB1MemCache::new();

    // 1. Control: clean function alone commits `Node` on uncached, cold cached, and warm cached.
    {
        let mut f = build_node_fixture();
        let func = build_clean_func(&mut f);
        let name = JsName::new("main".to_owned());
        let table = BTreeMap::from([(name.clone(), make_link_item("main", f.interns, true))]);
        let funcs = BTreeMap::from([(name.clone(), Ok(func))]);
        let live = BTreeSet::from([name]);
        let digests = StageFnDigests::compute(&table, &funcs, None);

        let uncached = plan_with_pod_flat(&table, &funcs, &repr_bodies, &live, &opts, &heap, None);
        let cold = plan_with_pod_flat_cached(
            &table,
            &funcs,
            &repr_bodies,
            &live,
            &opts,
            &heap,
            None,
            Some(&cache),
            Some(&digests),
        );
        let warm = plan_with_pod_flat_cached(
            &table,
            &funcs,
            &repr_bodies,
            &live,
            &opts,
            &heap,
            None,
            Some(&cache),
            Some(&digests),
        );
        assert!(uncached.layouts.contains_key(&f.t_node));
        assert_eq!(cold.layouts.len(), uncached.layouts.len());
        assert_eq!(warm.layouts.len(), uncached.layouts.len());
    }

    // 2. Regression: a Phase-2 `SoaFuncAuditor` disqualification (`&outer.node` field-projected
    //    borrow) MUST be drained from `merged.disqualified` on both cold and warm cached runs so
    //    `plan_with_pod_flat_cached` matches uncached `plan_with_pod_flat`.
    {
        let mut f = build_node_fixture();
        let s_outer = f.interns.intern_str("Outer");
        let s_n = f.interns.intern_str("n");
        let t_outer = TypeId(100);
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
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_n),
                        ty: f.t_node,
                        offset: 0,
                    }]),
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
            preserve_identity: false,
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

        let name = JsName::new("main_disq".to_owned());
        let table = BTreeMap::from([(name.clone(), make_link_item("main_disq", f.interns, true))]);
        let funcs = BTreeMap::from([(name.clone(), Ok(func))]);
        let live = BTreeSet::from([name]);
        let digests = StageFnDigests::compute(&table, &funcs, None);

        let uncached = plan_with_pod_flat(&table, &funcs, &repr_bodies, &live, &opts, &heap, None);
        assert!(
            uncached.is_empty(),
            "uncached planner must disqualify Node on &outer.node"
        );
        let cold = plan_with_pod_flat_cached(
            &table,
            &funcs,
            &repr_bodies,
            &live,
            &opts,
            &heap,
            None,
            Some(&cache),
            Some(&digests),
        );
        assert!(
            cold.is_empty(),
            "cold cached planner must drain merged.disqualified identically to uncached"
        );
        let warm = plan_with_pod_flat_cached(
            &table,
            &funcs,
            &repr_bodies,
            &live,
            &opts,
            &heap,
            None,
            Some(&cache),
            Some(&digests),
        );
        assert!(
            warm.is_empty(),
            "warm cached planner hit must drain merged.disqualified identically to uncached"
        );
    }
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies 2-scalar newtype tuples, cold baseline FormatArgumentNewDisplay calls, CFG-unreachable borrows, and component-scoped raw-alloc isolation"
)]
fn soa_two_scalar_newtype_tuple_cold_format_unreachable_borrow_and_component_raw_alloc() {
    use crate::analysis::byte_views::ByteViewMode;
    use crate::analysis::heap::{RawAllocReach, World2Mode};
    use crate::analysis::ptr_world::{
        ComponentByteView, ComponentSummary, PtrComponentId, PtrWorldKind, PtrWorldPlan,
        PtrWorldSolveConfig,
    };

    let mut interns = Interns::default();
    let t_unit = TypeId(1);
    let t_u32 = TypeId(2);
    let t_usize = TypeId(3);
    let t_node_id = TypeId(4);
    let t_match_id = TypeId(5);
    let t_pair_newtype = TypeId(6);
    let t_vec_pair_newtype = TypeId(7);
    let t_ref_vec_pair = TypeId(8);
    let t_fmt_arg = TypeId(9);

    let node_id_def = DefinitionId {
        crate_id: 3,
        local_hash: 101,
    };
    let match_id_def = DefinitionId {
        crate_id: 3,
        local_hash: 102,
    };
    let unrelated_raw_def = DefinitionId {
        crate_id: 3,
        local_hash: 999,
    };

    let s_node_id = interns.intern_str("NodeTypeId");
    let s_match_id = interns.intern_str("MatchId");
    let s_vec = interns.intern_str("Vec");
    let s_fmt_arg = interns.intern_str("Argument");
    let s_vec_new = interns.intern_str("mires_vec_new");
    let s_fmt_disp = interns.intern_str("fmt_arg_new_display");

    interns.types.insert(TypeDescriptor {
        id: t_unit,
        name: None,
        kind: TypeKind::Tuple(Vec::new()),
        layout: LayoutFacts::sized(0, NonZeroU64::new(1).expect("non-zero")),
        js: base_facts(t_unit),
    });
    for ty in [t_u32, t_usize] {
        let mut js = base_facts(ty);
        js.shape = JsShape::Int(IntFacts {
            signed: false,
            width: IntWidth::W32,
        });
        interns.types.insert(TypeDescriptor {
            id: ty,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).expect("non-zero")),
            js,
        });
    }
    for (ty, def, name) in [
        (t_node_id, node_id_def, s_node_id),
        (t_match_id, match_id_def, s_match_id),
    ] {
        let mut js = base_facts(ty);
        js.is_indirect = true;
        js.needs_clone = true;
        interns.types.insert(TypeDescriptor {
            id: ty,
            name: Some(name),
            kind: TypeKind::Adt {
                def,
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Index(0),
                        ty: t_usize,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).expect("non-zero")),
            js,
        });
    }
    // 2-scalar newtype tuple `(NodeTypeId, MatchId)` (mirrors `State.next: Vec<(NodeTypeId, MatchId)>`).
    {
        let mut js = base_facts(t_pair_newtype);
        js.is_indirect = true;
        js.needs_clone = true;
        js.shape = JsShape::PositionalFields(IndexVec::from(vec![
            FieldDescriptor {
                key: FieldKey::Index(0),
                ty: t_node_id,
                offset: 0,
            },
            FieldDescriptor {
                key: FieldKey::Index(1),
                ty: t_match_id,
                offset: 4,
            },
        ]));
        interns.types.insert(TypeDescriptor {
            id: t_pair_newtype,
            name: None,
            kind: TypeKind::Tuple(vec![t_node_id, t_match_id]),
            layout: LayoutFacts::sized(8, NonZeroU64::new(4).expect("non-zero")),
            js,
        });
    }
    {
        let mut js = base_facts(t_vec_pair_newtype);
        js.is_indirect = true;
        js.needs_clone = true;
        interns.types.insert(TypeDescriptor {
            id: t_vec_pair_newtype,
            name: Some(s_vec),
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 1,
                },
                args: vec![t_pair_newtype],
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
            layout: LayoutFacts::sized(12, NonZeroU64::new(4).expect("non-zero")),
            js,
        });
    }
    {
        let mut js = base_facts(t_ref_vec_pair);
        js.shape = JsShape::Pointer(PointerForm::Thin);
        interns.types.insert(TypeDescriptor {
            id: t_ref_vec_pair,
            name: None,
            kind: TypeKind::Reference {
                pointee: t_vec_pair_newtype,
                mutable: false,
            },
            layout: LayoutFacts::sized(4, NonZeroU64::new(4).expect("non-zero")),
            js,
        });
    }
    interns.types.insert(TypeDescriptor {
        id: t_fmt_arg,
        name: Some(s_fmt_arg),
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 77,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_fmt_arg,
                fields: IndexVec::new(),
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(8, NonZeroU64::new(4).expect("non-zero")),
        js: base_facts(t_fmt_arg),
    });

    let fmt_callee_id = ItemId {
        definition: DefinitionId {
            crate_id: 2,
            local_hash: 78,
        },
        instantiation: 0,
    };
    let fmt_fn = {
        let mut b = FuncBuilder::new(
            fmt_callee_id,
            Signature {
                arguments: vec![t_ref_vec_pair],
                result: t_fmt_arg,
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
            },
        );
        let _ = b.param(t_ref_vec_pair, OriginId(0));
        let arg = b.op(
            FuncBuilder::ENTRY,
            OpKind::Aggregate {
                ty: t_fmt_arg,
                variant: 0,
                active_field: None,
                fields: Vec::new(),
            },
            t_fmt_arg,
            OriginId(0),
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(arg)));
        b.finish()
    };

    #[derive(Clone, Copy)]
    enum BadOpMode {
        None,
        UnreachableBlock,
        ReachableBlock,
    }

    let build_main = |fmt_carrier: Carrier, bad_mode: BadOpMode| -> Func {
        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 801,
                },
                instantiation: 0,
            },
            Signature {
                arguments: Vec::new(),
                result: t_unit,
                abi: AbiSignature::default(),
            },
        );
        let v = b.op(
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
                    link_name: s_vec_new,
                },
                args: Vec::new(),
                track_caller: crate::jir::origin::CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::NativeVecNew),
            },
            t_vec_pair_newtype,
            OriginId(0),
        );
        let v_ref = b.op(
            FuncBuilder::ENTRY,
            OpKind::BorrowView {
                root: Root::Value(v),
                path: Vec::new(),
                mutable: false,
            },
            t_ref_vec_pair,
            OriginId(0),
        );
        let fmt_res = b.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: fmt_callee_id,
                    link_name: s_fmt_disp,
                },
                args: vec![v_ref],
                track_caller: crate::jir::origin::CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::FormatArgumentNewDisplay),
            },
            t_fmt_arg,
            OriginId(0),
        );
        match bad_mode {
            BadOpMode::None => {}
            BadOpMode::UnreachableBlock => {
                // Disqualifying `Transmute(&Vec<T> -> usize)` in a dead CFG-unreachable block
                // must NOT taint `(NodeTypeId, MatchId)`.
                let dead = b.block();
                let _bad = b.op(
                    dead,
                    OpKind::Cast {
                        kind: CastKind::Transmute,
                        v: v_ref,
                        from: t_ref_vec_pair,
                        to: t_usize,
                    },
                    t_usize,
                    OriginId(0),
                );
                b.terminate(dead, RTerm::Return(None));
            }
            BadOpMode::ReachableBlock => {
                let _bad = b.op(
                    FuncBuilder::ENTRY,
                    OpKind::Cast {
                        kind: CastKind::Transmute,
                        v: v_ref,
                        from: t_ref_vec_pair,
                        to: t_usize,
                    },
                    t_usize,
                    OriginId(0),
                );
            }
        }
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
        let mut func = b.finish();
        func.values[fmt_res].carrier = fmt_carrier;
        func
    };

    let run_with = |main_fn: Func, escaped_defs: BTreeSet<DefinitionId>| -> SoaPlan {
        let mut heap = enabled_heap(None).with_raw_alloc_reach(RawAllocReach::General);
        heap.set_ptr_world(PtrWorldPlan {
            components: IndexVec::from(vec![ComponentSummary {
                world: PtrWorldKind::MixedStraddling {
                    needs_w2_guard: false,
                    needs_blk_check: true,
                },
                byte_view: ComponentByteView::ProxyFreeElideScalar,
                may_be_raw_alloc: true,
                has_int_to_ptr: false,
                touches_raw_bytes: true,
                scalar_only_raw_alloc: false,
            }]),
            node_to_component: BTreeMap::new(),
            item_summaries: BTreeMap::new(),
            escaped_raw_byte_structs: escaped_defs,
            u16_pure_world1: true,
            any_world2_linear: false,
            opaque_component: PtrComponentId(0),
            config: PtrWorldSolveConfig::from_modes(
                true,
                true,
                World2Mode::Off,
                ByteViewMode::ProxyFreeElideScalar,
                true,
                false,
            ),
        });
        let n_main = JsName::new("main".to_owned());
        let n_fmt = JsName::new("fmt_arg_new_display".to_owned());
        let table = BTreeMap::from([
            (
                n_main.clone(),
                make_link_item("main", interns.clone(), true),
            ),
            (
                n_fmt.clone(),
                make_link_item("fmt_arg_new_display", interns.clone(), false),
            ),
        ]);
        let funcs = BTreeMap::from([
            (n_main.clone(), Ok(main_fn)),
            (n_fmt.clone(), Ok(fmt_fn.clone())),
        ]);
        let live = BTreeSet::from([n_main, n_fmt]);
        let repr_bodies: BTreeMap<JsName, ()> = BTreeMap::new();
        plan(&table, &funcs, &repr_bodies, &live, &speed_opts(), &heap)
    };

    // 1. Positive: 2-scalar `(NodeTypeId, MatchId)` tuple with cold baseline
    //    `FormatArgumentNewDisplay`, CFG-unreachable dead transmute, and unrelated raw-alloc
    //    component MUST commit as a 2-column SoA layout!
    let ok = run_with(
        build_main(Carrier::Baseline, BadOpMode::UnreachableBlock),
        BTreeSet::from([unrelated_raw_def]),
    );
    let layout = ok.layouts.get(&t_pair_newtype).expect(
        "isolated 2-scalar newtype tuple with baseline fmt & dead block must commit to SoaPlan",
    );
    assert_eq!(layout.fields.len(), 2);
    assert!(layout.fields.iter().all(|f| f.scalar == SoaScalar::U32));

    // 2. Fail-closed: same `Transmute` in a CFG-reachable block MUST disqualify.
    let bad_reach = run_with(
        build_main(Carrier::Baseline, BadOpMode::ReachableBlock),
        BTreeSet::from([unrelated_raw_def]),
    );
    assert!(
        bad_reach.is_empty(),
        "reachable Transmute(&Vec<T> -> usize) must fail closed"
    );

    // 3. Fail-closed: `Carrier::FmtKernel`-intercepted `FormatArgumentNewDisplay` touching
    //    `&Vec<T>` MUST still disqualify.
    let bad_fmt = run_with(
        build_main(Carrier::FmtKernel, BadOpMode::None),
        BTreeSet::from([unrelated_raw_def]),
    );
    assert!(
        bad_fmt.is_empty(),
        "FmtKernel-intercepted FormatArgumentNewDisplay on &Vec<T> must still fail closed"
    );

    // 4. Fail-closed: connected raw alloc tainting `NodeTypeId` MUST disqualify `(NodeTypeId, MatchId)`.
    let bad_raw = run_with(
        build_main(Carrier::Baseline, BadOpMode::None),
        BTreeSet::from([node_id_def]),
    );
    assert!(
        bad_raw.is_empty(),
        "raw-alloc-connected NodeTypeId must fail closed on SoA candidate (NodeTypeId, MatchId)"
    );
}
