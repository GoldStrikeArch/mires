use std::collections::{BTreeMap, BTreeSet};
use std::num::NonZeroU64;
use std::sync::Arc;

use mires_jir_ssa::repr::{
    BlockTarget, Carrier, CellDef, Func, Op, OpKind, RBlock, RBlockId, RCallee, RTerm, Root,
    ValueDef, ValueId,
};
use mires_object::index_vec::{Idx, IndexVec};
use mires_object::item::{AllocatorProvider, LinkJir, OptimizationInfo};
use mires_object::jir::interns::Interns;
use mires_object::jir::origin::{CallerLocation, OriginId};
use mires_object::jir::semantic::{
    AbiSignature, Body, BodySemantic, CallSemantic, CastKind, ConstTree, DefinitionId, FnBody,
    ItemId, Signature,
};
use mires_object::jir::types::{
    AdtKind, AdtMeta, FieldDescriptor, FieldKey, IntFacts, IntWidth, JsFacts, LayoutFacts,
    PointerForm, TypeDescriptor, TypeId, TypeKind, TypeTable,
};
use mires_object::object::{ItemKind, ItemMap, Linkage};

use crate::analysis::byte_views::ByteViewMode;
use crate::analysis::heap::{HeapPlan, World2Mode};
use crate::item::{JsName, LinkItem};
use crate::jir::decline::Decline;

use super::{
    analyze_ptr_world, extract_partition_ptr_world, solve_ptr_world, verify_ptr_world_plan,
    ComponentByteView, PtrNode, PtrSkipContext, PtrWorldKind, PtrWorldPartitionSummary,
    PtrWorldSolveConfig,
};

fn make_desc(id: u128, kind: TypeKind, size: u64, is_indirect: bool) -> TypeDescriptor {
    let id = TypeId(id);
    let int = match kind {
        TypeKind::Integer { signed, width } => Some(IntFacts { signed, width }),
        _ => None,
    };
    TypeDescriptor {
        id,
        name: None,
        kind,
        layout: LayoutFacts::sized(size, NonZeroU64::new(size.max(1)).expect("non-zero")),
        js: JsFacts {
            int,
            is_indirect,
            needs_clone: is_indirect,
            peeled: id,
            transparent: None,
            crosses_transparent_union: false,
            enum_repr: None,
            unsized_tail: None,
            byte_element: false,
            pointer_form: None,
            fields: Vec::new(),
        },
    }
}

fn ptr_desc(id: u128, pointee: TypeId) -> TypeDescriptor {
    let mut d = make_desc(
        id,
        TypeKind::RawPointer {
            pointee,
            mutable: true,
        },
        4,
        false,
    );
    d.js.pointer_form = Some(PointerForm::Slot);
    d
}

fn ref_desc(id: u128, pointee: TypeId) -> TypeDescriptor {
    let mut d = make_desc(
        id,
        TypeKind::Reference {
            pointee,
            mutable: true,
        },
        4,
        false,
    );
    d.js.pointer_form = Some(PointerForm::Slot);
    d
}

fn make_struct_desc(
    id: u128,
    def: DefinitionId,
    interns: &mut Interns,
    name: &str,
    fields: Vec<(&str, TypeId)>,
    size: u64,
) -> TypeDescriptor {
    let sname = interns.intern_str(name);
    let mut fds = Vec::new();
    for (fname, fty) in fields {
        let key = FieldKey::Name(interns.intern_str(fname));
        fds.push(FieldDescriptor {
            key,
            ty: fty,
            offset: 0,
        });
    }
    make_desc(
        id,
        TypeKind::Adt {
            def,
            args: Vec::new(),
            kind: AdtKind::Struct {
                name: sname,
                fields: fds,
            },
            meta: AdtMeta::default(),
        },
        size,
        true,
    )
}

fn make_item(name: &str, func: &Func, interns: &Arc<Interns>) -> LinkItem {
    let fb = FnBody {
        item: func.item,
        signature: func.sig.clone(),
        semantic: BodySemantic::Ordinary,
        locals: IndexVec::new(),
        blocks: IndexVec::new(),
    };
    let summary = mires_object::jir::summary::ItemSummary::synthetic_available(
        JsName::from(name),
        Some(func.item),
    );
    LinkItem {
        name: JsName::from(name),
        kind: ItemKind::Fn,
        js: String::new(),
        refs: BTreeSet::new(),
        zombies: Vec::new(),
        linkage: Linkage::internal(),
        debug_path: name.to_owned(),
        crate_name: "test".to_owned(),
        map: ItemMap::default(),
        dts: None,
        optimization: OptimizationInfo::default(),
        allocator_provider: AllocatorProvider::Default,
        synthesized: None,
        jir: LinkJir::from_decoded(
            summary,
            Body::Function(fb),
            mires_object::jir::origin::OriginTable::empty(mires_object::jir::interns::StrId(0)),
            Arc::clone(interns),
        ),
    }
}

struct TestTypes {
    interns: Interns,
    u8_ty: TypeId,
    u16_ty: TypeId,
    u32_ty: TypeId,
    usize_ty: TypeId,
    ptr_u8: TypeId,
    ptr_u16: TypeId,
    ptr_u32: TypeId,
    ref_u32: TypeId,
    clean_struct_def: DefinitionId,
    dirty_struct_def: DefinitionId,
    dirty_struct_ty: TypeId,
    ptr_dirty_struct: TypeId,
}

fn build_test_types() -> TestTypes {
    let mut interns = Interns::default();
    let u8_ty = TypeId(1);
    let u16_ty = TypeId(2);
    let u32_ty = TypeId(3);
    let usize_ty = TypeId(4);
    let ptr_u8 = TypeId(5);
    let ptr_u16 = TypeId(6);
    let ptr_u32 = TypeId(7);
    let ref_u32 = TypeId(8);
    let unit_ty = TypeId(9);
    let clean_struct_ty = TypeId(10);
    let ptr_clean_struct = TypeId(11);
    let dirty_struct_ty = TypeId(12);
    let ptr_dirty_struct = TypeId(13);

    let clean_struct_def = DefinitionId {
        crate_id: 1,
        local_hash: 100,
    };
    let dirty_struct_def = DefinitionId {
        crate_id: 1,
        local_hash: 200,
    };

    let clean_desc = make_struct_desc(
        clean_struct_ty.0,
        clean_struct_def,
        &mut interns,
        "CleanStruct",
        vec![("x", u32_ty)],
        4,
    );
    let dirty_desc = make_struct_desc(
        dirty_struct_ty.0,
        dirty_struct_def,
        &mut interns,
        "DirtyStruct",
        vec![("y", u32_ty)],
        4,
    );

    let table: &mut TypeTable = &mut interns.types;
    table.insert(make_desc(
        u8_ty.0,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W8,
        },
        1,
        false,
    ));
    table.insert(make_desc(
        u16_ty.0,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W16,
        },
        2,
        false,
    ));
    table.insert(make_desc(
        u32_ty.0,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        4,
        false,
    ));
    table.insert(make_desc(
        usize_ty.0,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        4,
        false,
    ));
    table.insert(ptr_desc(ptr_u8.0, u8_ty));
    table.insert(ptr_desc(ptr_u16.0, u16_ty));
    table.insert(ptr_desc(ptr_u32.0, u32_ty));
    table.insert(ref_desc(ref_u32.0, u32_ty));
    table.insert(make_desc(unit_ty.0, TypeKind::Tuple(Vec::new()), 0, false));
    table.insert(clean_desc);
    table.insert(ptr_desc(ptr_clean_struct.0, clean_struct_ty));
    table.insert(dirty_desc);
    table.insert(ptr_desc(ptr_dirty_struct.0, dirty_struct_ty));

    TestTypes {
        interns,
        u8_ty,
        u16_ty,
        u32_ty,
        usize_ty,
        ptr_u8,
        ptr_u16,
        ptr_u32,
        ref_u32,
        clean_struct_def,
        dirty_struct_def,
        dirty_struct_ty,
        ptr_dirty_struct,
    }
}

fn mk_item_id(local_hash: u64) -> ItemId {
    ItemId {
        definition: DefinitionId {
            crate_id: 1,
            local_hash,
        },
        instantiation: 0,
    }
}

fn val_def(ty: TypeId) -> ValueDef {
    ValueDef {
        ty,
        carrier: Carrier::Baseline,
        origin: OriginId(0),
    }
}

fn mk_op(kind: OpKind, result: Option<ValueId>) -> Op {
    Op {
        kind,
        result,
        origin: OriginId(0),
    }
}

fn mk_func(
    item: ItemId,
    param_tys: Vec<TypeId>,
    result_ty: TypeId,
    values: Vec<ValueDef>,
    cells: Vec<CellDef>,
    blocks: Vec<RBlock>,
) -> Func {
    Func {
        item,
        sig: Signature {
            arguments: param_tys,
            result: result_ty,
            abi: AbiSignature::default(),
        },
        values: IndexVec::from(values),
        cells: IndexVec::from(cells),
        blocks: IndexVec::from(blocks),
    }
}

#[test]
fn component_isolation_keeps_world1_proxy_free_alongside_raw_alloc_and_int_to_ptr() {
    let mut tt = build_test_types();
    let alloc_sym = tt.interns.intern_str("__rust_alloc");
    let interns = Arc::new(tt.interns);

    // Function 1: pure World-1 reader `fn read_w1(p: &mut u32) -> u32 { *p }`.
    let f1_id = mk_item_id(1);
    let v0 = ValueId::new(0);
    let v1 = ValueId::new(1);
    let f1 = mk_func(
        f1_id,
        vec![tt.ref_u32],
        tt.u32_ty,
        vec![val_def(tt.ref_u32), val_def(tt.u32_ty)],
        Vec::new(),
        vec![RBlock {
            params: vec![v0],
            plain_ops: vec![mk_op(OpKind::Deref(v0), Some(v1))],
            term: RTerm::Return(Some(v1)),
        }],
    );

    // Function 2: unrelated raw-alloc + int-to-ptr function.
    let f2_id = mk_item_id(2);
    let a0 = ValueId::new(0);
    let a1 = ValueId::new(1);
    let a2 = ValueId::new(2);
    let a3 = ValueId::new(3);
    let f2 = mk_func(
        f2_id,
        vec![tt.usize_ty],
        tt.ptr_u8,
        vec![
            val_def(tt.usize_ty),
            val_def(tt.usize_ty),
            val_def(tt.ptr_u8),
            val_def(tt.ptr_u8),
        ],
        Vec::new(),
        vec![RBlock {
            params: vec![a0],
            plain_ops: vec![
                mk_op(
                    OpKind::Const(ConstTree::Scalar { bits: 8, bytes: 4 }),
                    Some(a1),
                ),
                mk_op(
                    OpKind::Call {
                        callee: RCallee::Foreign {
                            definition: DefinitionId {
                                crate_id: 0,
                                local_hash: 99,
                            },
                            symbol: alloc_sym,
                        },
                        args: vec![a0, a1],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                    Some(a2),
                ),
                mk_op(
                    OpKind::Cast {
                        kind: CastKind::PointerWithExposedProvenance,
                        v: a0,
                        from: tt.usize_ty,
                        to: tt.ptr_u8,
                    },
                    Some(a3),
                ),
            ],
            term: RTerm::Return(Some(a2)),
        }],
    );

    let mut items = BTreeMap::new();
    items.insert(JsName::from("read_w1"), make_item("read_w1", &f1, &interns));
    items.insert(JsName::from("raw_fn"), make_item("raw_fn", &f2, &interns));

    let mut funcs: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::new();
    funcs.insert(JsName::from("read_w1"), Ok(f1));
    funcs.insert(JsName::from("raw_fn"), Ok(f2));

    let reachable: BTreeSet<JsName> = items.keys().cloned().collect();
    let roots = BTreeSet::new();
    let config = PtrWorldSolveConfig::from_modes(
        true,
        true,
        World2Mode::Off,
        ByteViewMode::RawByteDerefs,
        true,
        true,
    );
    let plan = analyze_ptr_world(
        &items,
        &funcs,
        &reachable,
        &roots,
        &PtrSkipContext::baseline(),
        config,
    );

    let w1_param = plan
        .node_summary(&PtrNode::FnParam {
            item: f1_id,
            param_idx: 0,
        })
        .expect("f1 param node");
    assert_eq!(w1_param.world, PtrWorldKind::World1Managed);
    assert_eq!(w1_param.byte_view, ComponentByteView::ProxyFreeElideScalar);
    assert!(!w1_param.may_be_raw_alloc);
    assert!(!w1_param.has_int_to_ptr);

    let raw_ret = plan
        .node_summary(&PtrNode::FnRet { item: f2_id })
        .expect("f2 ret node");
    assert!(raw_ret.may_be_raw_alloc);
    assert_eq!(raw_ret.byte_view, ComponentByteView::RawByteDerefs);
    assert!(matches!(
        raw_ret.world,
        PtrWorldKind::MixedStraddling {
            needs_w2_guard: false,
            needs_blk_check: true,
        }
    ));

    // Witness verification succeeds on valid plan.
    let heap = HeapPlan::default();
    let _witness = verify_ptr_world_plan(&plan, &items, &funcs, &reachable, &heap)
        .expect("valid plan must pass static witness verifier");
}

#[test]
fn world2_linear_accepts_pure_scalar_raw_alloc_and_rejects_bare_js_object_pointees() {
    let mut tt = build_test_types();
    let alloc_sym = tt.interns.intern_str("__rust_alloc");
    let interns = Arc::new(tt.interns);

    // Function 1: pure over-aligned raw alloc storing `u32` via `StoreThrough` and reading `u8`
    // via `Deref` (no W1 source, no unsupported op).
    let w2_id = mk_item_id(10);
    let sz = ValueId::new(0);
    let align = ValueId::new(1);
    let raw = ValueId::new(2);
    let p32 = ValueId::new(3);
    let c32 = ValueId::new(4);
    let val_b = ValueId::new(5);
    let f_w2 = mk_func(
        w2_id,
        vec![tt.usize_ty],
        tt.u8_ty,
        vec![
            val_def(tt.usize_ty),
            val_def(tt.usize_ty),
            val_def(tt.ptr_u8),
            val_def(tt.ptr_u32),
            val_def(tt.u32_ty),
            val_def(tt.u8_ty),
        ],
        Vec::new(),
        vec![RBlock {
            params: vec![sz],
            plain_ops: vec![
                mk_op(
                    OpKind::Const(ConstTree::Scalar { bits: 64, bytes: 4 }),
                    Some(align),
                ),
                mk_op(
                    OpKind::Call {
                        callee: RCallee::Foreign {
                            definition: DefinitionId {
                                crate_id: 0,
                                local_hash: 99,
                            },
                            symbol: alloc_sym,
                        },
                        args: vec![sz, align],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                    Some(raw),
                ),
                mk_op(
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: raw,
                        from: tt.ptr_u8,
                        to: tt.ptr_u32,
                    },
                    Some(p32),
                ),
                mk_op(
                    OpKind::Const(ConstTree::Scalar {
                        bits: 0x1234_5678,
                        bytes: 4,
                    }),
                    Some(c32),
                ),
                mk_op(OpKind::StoreThrough { ptr: p32, v: c32 }, None),
                mk_op(OpKind::Deref(raw), Some(val_b)),
            ],
            term: RTerm::Return(Some(val_b)),
        }],
    );

    // Function 2: over-aligned raw alloc cast to an indirect JS struct (`*mut DirtyStruct`) —
    // MUST NOT qualify for World2Linear!
    let obj_id = mk_item_id(11);
    let o_sz = ValueId::new(0);
    let o_align = ValueId::new(1);
    let o_raw = ValueId::new(2);
    let o_ps = ValueId::new(3);
    let o_val = ValueId::new(4);
    let f_obj = mk_func(
        obj_id,
        vec![tt.usize_ty],
        tt.dirty_struct_ty,
        vec![
            val_def(tt.usize_ty),
            val_def(tt.usize_ty),
            val_def(tt.ptr_u8),
            val_def(tt.ptr_dirty_struct),
            val_def(tt.dirty_struct_ty),
        ],
        Vec::new(),
        vec![RBlock {
            params: vec![o_sz],
            plain_ops: vec![
                mk_op(
                    OpKind::Const(ConstTree::Scalar { bits: 64, bytes: 4 }),
                    Some(o_align),
                ),
                mk_op(
                    OpKind::Call {
                        callee: RCallee::Foreign {
                            definition: DefinitionId {
                                crate_id: 0,
                                local_hash: 99,
                            },
                            symbol: alloc_sym,
                        },
                        args: vec![o_sz, o_align],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                    Some(o_raw),
                ),
                mk_op(
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: o_raw,
                        from: tt.ptr_u8,
                        to: tt.ptr_dirty_struct,
                    },
                    Some(o_ps),
                ),
                mk_op(OpKind::Deref(o_ps), Some(o_val)),
            ],
            term: RTerm::Return(Some(o_val)),
        }],
    );

    let mut items = BTreeMap::new();
    items.insert(
        JsName::from("w2_scalar"),
        make_item("w2_scalar", &f_w2, &interns),
    );
    items.insert(
        JsName::from("obj_raw"),
        make_item("obj_raw", &f_obj, &interns),
    );
    let mut funcs: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::new();
    funcs.insert(JsName::from("w2_scalar"), Ok(f_w2));
    funcs.insert(JsName::from("obj_raw"), Ok(f_obj));
    let reachable: BTreeSet<JsName> = items.keys().cloned().collect();
    let config = PtrWorldSolveConfig::from_modes(
        true,
        true,
        World2Mode::Off,
        ByteViewMode::RawByteDerefs,
        true,
        false,
    );

    let plan = analyze_ptr_world(
        &items,
        &funcs,
        &reachable,
        &BTreeSet::new(),
        &PtrSkipContext::baseline(),
        config,
    );

    assert!(plan.any_world2_linear());
    let w2_site = plan
        .node_summary(&PtrNode::AllocSite {
            item: w2_id,
            block: 0,
            op_idx: 1,
        })
        .expect("w2 alloc site");
    assert_eq!(w2_site.world, PtrWorldKind::World2Linear);

    let obj_site = plan
        .node_summary(&PtrNode::AllocSite {
            item: obj_id,
            block: 0,
            op_idx: 1,
        })
        .expect("obj alloc site");
    assert_ne!(
        obj_site.world,
        PtrWorldKind::World2Linear,
        "bare JS object pointee must NEVER be classified World2Linear"
    );
    assert!(plan.struct_escapes_to_raw_byte_derefs(tt.dirty_struct_def));
    assert!(!plan.struct_escapes_to_raw_byte_derefs(tt.clean_struct_def));

    let heap = HeapPlan::default();
    verify_ptr_world_plan(&plan, &items, &funcs, &reachable, &heap)
        .expect("mixed W2/W1 plan must pass static witness verifier");
}

#[test]
fn mixed_straddling_and_corrupted_plan_rejection() {
    let mut tt = build_test_types();
    let alloc_sym = tt.interns.intern_str("__rust_alloc");
    let interns = Arc::new(tt.interns);

    // Branch phi merging a stack cell borrow (World 1) and a raw alloc (World 2 under AllRaw).
    let mix_id = mk_item_id(20);
    let cond = ValueId::new(0);
    let sz = ValueId::new(1);
    let align = ValueId::new(2);
    let p_raw = ValueId::new(3);
    let p_stk = ValueId::new(4);
    let p_phi = ValueId::new(5);
    let loaded = ValueId::new(6);
    let cell = mires_jir_ssa::repr::CellId::new(0);

    let f_mix = mk_func(
        mix_id,
        vec![tt.usize_ty],
        tt.u8_ty,
        vec![
            val_def(tt.usize_ty),
            val_def(tt.usize_ty),
            val_def(tt.usize_ty),
            val_def(tt.ptr_u8),
            val_def(tt.ptr_u8),
            val_def(tt.ptr_u8),
            val_def(tt.u8_ty),
        ],
        vec![CellDef {
            ty: tt.u8_ty,
            boxed: true,
            origin: OriginId(0),
        }],
        vec![
            RBlock {
                params: vec![cond],
                plain_ops: vec![
                    mk_op(OpKind::CellAlloc(cell), None),
                    mk_op(
                        OpKind::Const(ConstTree::Scalar { bits: 16, bytes: 4 }),
                        Some(sz),
                    ),
                    mk_op(
                        OpKind::Const(ConstTree::Scalar { bits: 8, bytes: 4 }),
                        Some(align),
                    ),
                ],
                term: RTerm::Switch {
                    scrut: cond,
                    scrut_ty: tt.usize_ty,
                    cases: vec![mires_jir_ssa::repr::SwitchCase {
                        value: 0,
                        target: BlockTarget {
                            block: RBlockId::new(1),
                            args: Vec::new(),
                        },
                    }],
                    default: BlockTarget {
                        block: RBlockId::new(2),
                        args: Vec::new(),
                    },
                },
            },
            RBlock {
                params: Vec::new(),
                plain_ops: vec![mk_op(
                    OpKind::Call {
                        callee: RCallee::Foreign {
                            definition: DefinitionId {
                                crate_id: 0,
                                local_hash: 99,
                            },
                            symbol: alloc_sym,
                        },
                        args: vec![sz, align],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                    Some(p_raw),
                )],
                term: RTerm::Goto(BlockTarget {
                    block: RBlockId::new(3),
                    args: vec![p_raw],
                }),
            },
            RBlock {
                params: Vec::new(),
                plain_ops: vec![mk_op(
                    OpKind::RawView {
                        root: Root::Cell(cell),
                        path: Vec::new(),
                        mutable: true,
                    },
                    Some(p_stk),
                )],
                term: RTerm::Goto(BlockTarget {
                    block: RBlockId::new(3),
                    args: vec![p_stk],
                }),
            },
            RBlock {
                params: vec![p_phi],
                plain_ops: vec![mk_op(OpKind::Deref(p_phi), Some(loaded))],
                term: RTerm::Return(Some(loaded)),
            },
        ],
    );

    let mut items = BTreeMap::new();
    items.insert(JsName::from("mix"), make_item("mix", &f_mix, &interns));
    let mut funcs: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::new();
    funcs.insert(JsName::from("mix"), Ok(f_mix));
    let reachable: BTreeSet<JsName> = items.keys().cloned().collect();
    let config = PtrWorldSolveConfig::from_modes(
        true,
        true,
        World2Mode::Active { all_raw: true },
        ByteViewMode::RawByteDerefs,
        true,
        false,
    );
    let plan = analyze_ptr_world(
        &items,
        &funcs,
        &reachable,
        &BTreeSet::new(),
        &PtrSkipContext::baseline(),
        config,
    );

    let alloc_s = plan
        .node_summary(&PtrNode::AllocSite {
            item: mix_id,
            block: 1,
            op_idx: 0,
        })
        .expect("mix alloc site");
    assert_eq!(
        alloc_s.world,
        PtrWorldKind::MixedStraddling {
            needs_w2_guard: true,
            needs_blk_check: true,
        }
    );

    let heap = HeapPlan::default();
    verify_ptr_world_plan(&plan, &items, &funcs, &reachable, &heap)
        .expect("valid mixed plan passes verifier");

    // Corrupt 1: falsely mark the raw-alloc component as `World1Managed`.
    let mut bad_w1 = plan.clone();
    let cid = bad_w1
        .component_of(&PtrNode::AllocSite {
            item: mix_id,
            block: 1,
            op_idx: 0,
        })
        .unwrap();
    bad_w1.components[cid].world = PtrWorldKind::World1Managed;
    assert!(
        verify_ptr_world_plan(&bad_w1, &items, &funcs, &reachable, &heap).is_err(),
        "corrupted World1Managed on raw alloc must be rejected"
    );

    // Corrupt 2: falsely mark the straddling component (which contains a stack cell!) as `World2Linear`.
    let mut bad_w2 = plan;
    bad_w2.components[cid].world = PtrWorldKind::World2Linear;
    bad_w2.any_world2_linear = true;
    assert!(
        verify_ptr_world_plan(&bad_w2, &items, &funcs, &reachable, &heap).is_err(),
        "corrupted World2Linear on stack-straddling component must be rejected"
    );
}

#[test]
fn thin_lto_partition_merge_matches_monolithic_solve_bit_for_bit() {
    let mut tt = build_test_types();
    let alloc_sym = tt.interns.intern_str("__rust_alloc");
    let helper_name = tt.interns.intern_str("helper_read");
    let interns = Arc::new(tt.interns);

    // Partition A: `caller` calls `__rust_alloc` and passes ptr to `helper_read` in Partition B.
    let caller_id = mk_item_id(30);
    let helper_id = mk_item_id(31);
    let c_sz = ValueId::new(0);
    let c_al = ValueId::new(1);
    let c_p = ValueId::new(2);
    let c_r = ValueId::new(3);
    let f_caller = mk_func(
        caller_id,
        vec![tt.usize_ty],
        tt.u8_ty,
        vec![
            val_def(tt.usize_ty),
            val_def(tt.usize_ty),
            val_def(tt.ptr_u8),
            val_def(tt.u8_ty),
        ],
        Vec::new(),
        vec![RBlock {
            params: vec![c_sz],
            plain_ops: vec![
                mk_op(
                    OpKind::Const(ConstTree::Scalar { bits: 8, bytes: 4 }),
                    Some(c_al),
                ),
                mk_op(
                    OpKind::Call {
                        callee: RCallee::Foreign {
                            definition: DefinitionId {
                                crate_id: 0,
                                local_hash: 99,
                            },
                            symbol: alloc_sym,
                        },
                        args: vec![c_sz, c_al],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                    Some(c_p),
                ),
                mk_op(
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: helper_id,
                            link_name: helper_name,
                        },
                        args: vec![c_p],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                    Some(c_r),
                ),
            ],
            term: RTerm::Return(Some(c_r)),
        }],
    );

    // Partition B: `helper_read(p: *mut u8) -> u8` plus an unrelated pure u16 function.
    let h_p = ValueId::new(0);
    let h_v = ValueId::new(1);
    let f_helper = mk_func(
        helper_id,
        vec![tt.ptr_u8],
        tt.u8_ty,
        vec![val_def(tt.ptr_u8), val_def(tt.u8_ty)],
        Vec::new(),
        vec![RBlock {
            params: vec![h_p],
            plain_ops: vec![mk_op(OpKind::Deref(h_p), Some(h_v))],
            term: RTerm::Return(Some(h_v)),
        }],
    );

    let u16_id = mk_item_id(32);
    let u_p = ValueId::new(0);
    let u_v = ValueId::new(1);
    let f_u16 = mk_func(
        u16_id,
        vec![tt.ptr_u16],
        tt.u16_ty,
        vec![val_def(tt.ptr_u16), val_def(tt.u16_ty)],
        Vec::new(),
        vec![RBlock {
            params: vec![u_p],
            plain_ops: vec![mk_op(OpKind::Deref(u_p), Some(u_v))],
            term: RTerm::Return(Some(u_v)),
        }],
    );

    let mut items = BTreeMap::new();
    items.insert(
        JsName::from("caller"),
        make_item("caller", &f_caller, &interns),
    );
    items.insert(
        JsName::from("helper_read"),
        make_item("helper_read", &f_helper, &interns),
    );
    items.insert(
        JsName::from("read_u16"),
        make_item("read_u16", &f_u16, &interns),
    );

    let mut funcs: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::new();
    funcs.insert(JsName::from("caller"), Ok(f_caller));
    funcs.insert(JsName::from("helper_read"), Ok(f_helper));
    funcs.insert(JsName::from("read_u16"), Ok(f_u16));

    let all_reach: BTreeSet<JsName> = items.keys().cloned().collect();
    let part_a: BTreeSet<JsName> = [JsName::from("caller")].into_iter().collect();
    let part_b: BTreeSet<JsName> = [JsName::from("helper_read"), JsName::from("read_u16")]
        .into_iter()
        .collect();

    let config = PtrWorldSolveConfig::from_modes(
        true,
        true,
        World2Mode::Off,
        ByteViewMode::RawByteDerefs,
        true,
        false,
    );
    let skip = PtrSkipContext::baseline();

    let mono_plan = analyze_ptr_world(&items, &funcs, &all_reach, &BTreeSet::new(), &skip, config);

    let sum_a = extract_partition_ptr_world(&items, &funcs, &part_a, &BTreeSet::new(), &skip);
    let sum_b = extract_partition_ptr_world(&items, &funcs, &part_b, &BTreeSet::new(), &skip);
    // Round-trip via postcard wire codec to verify ThinLTO serialization parity too!
    let bytes_a = sum_a.to_wire_bytes();
    let bytes_b = sum_b.to_wire_bytes();
    let dec_a = PtrWorldPartitionSummary::from_wire_bytes(&bytes_a).expect("decode sum_a");
    let dec_b = PtrWorldPartitionSummary::from_wire_bytes(&bytes_b).expect("decode sum_b");
    let merged = PtrWorldPartitionSummary::merge_all([&dec_a, &dec_b]);
    let thin_plan = solve_ptr_world(&merged, config);

    assert_eq!(
        mono_plan, thin_plan,
        "ThinLTO plan must match monolithic plan bit-for-bit"
    );
    assert!(
        thin_plan.u16_component_is_pure_world1(),
        "unrelated u16 component must stay pure World-1 despite raw alloc in caller->helper_read"
    );
    let helper_param = thin_plan
        .node_summary(&PtrNode::FnParam {
            item: helper_id,
            param_idx: 0,
        })
        .expect("helper param");
    assert!(
        helper_param.may_be_raw_alloc,
        "cross-partition call edge must propagate may_be_raw_alloc into Partition B's helper_read"
    );
}

#[test]
fn verify_host_call_skips_direct_stub_and_forces_world1() {
    let mut tt = build_test_types();
    let s_alloc = tt.interns.intern_str("_RNvCs1_7___rustc12___rust_alloc");
    let s_host_stub = tt.interns.intern_str("mires$host$probe");
    let interns = Arc::new(tt.interns);

    let caller_id = mk_item_id(40);
    let host_stub_id = mk_item_id(41);
    let alloc_id = mk_item_id(42);

    // `caller` allocates raw memory, passes it to a `CallSemantic::Host` call targeting a direct
    // marker stub `host_stub_id` whose own body is a separate `FnParam` with no caller edge.
    let v_sz = ValueId::new(0);
    let v_al = ValueId::new(1);
    let v_p = ValueId::new(2);
    let v_res = ValueId::new(3);
    let f_caller = mk_func(
        caller_id,
        vec![tt.usize_ty, tt.usize_ty],
        tt.ptr_u8,
        vec![
            val_def(tt.usize_ty),
            val_def(tt.usize_ty),
            val_def(tt.ptr_u8),
            val_def(tt.ptr_u8),
        ],
        Vec::new(),
        vec![RBlock {
            params: vec![v_sz, v_al],
            plain_ops: vec![
                mk_op(
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: alloc_id,
                            link_name: s_alloc,
                        },
                        args: vec![v_sz, v_al],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                    Some(v_p),
                ),
                mk_op(
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: host_stub_id,
                            link_name: s_host_stub,
                        },
                        args: vec![v_p],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Host(
                            mires_object::jir::semantic::HostPayload::Extern(
                                mires_object::jir::interns::BytesId(0),
                            ),
                        ),
                    },
                    Some(v_res),
                ),
            ],
            term: RTerm::Return(Some(v_res)),
        }],
    );

    let stub_p = ValueId::new(0);
    let f_stub = mk_func(
        host_stub_id,
        vec![tt.ptr_u8],
        tt.ptr_u8,
        vec![val_def(tt.ptr_u8)],
        Vec::new(),
        vec![RBlock {
            params: vec![stub_p],
            plain_ops: Vec::new(),
            term: RTerm::Return(Some(stub_p)),
        }],
    );

    let mut items = BTreeMap::new();
    items.insert(
        JsName::from("caller"),
        make_item("caller", &f_caller, &interns),
    );
    items.insert(
        JsName::from("mires$host$probe"),
        make_item("mires$host$probe", &f_stub, &interns),
    );
    let mut funcs: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::new();
    funcs.insert(JsName::from("caller"), Ok(f_caller));
    funcs.insert(JsName::from("mires$host$probe"), Ok(f_stub));

    let reach: BTreeSet<JsName> = items.keys().cloned().collect();
    let config = PtrWorldSolveConfig::from_modes(
        true,
        true,
        World2Mode::Active { all_raw: true },
        ByteViewMode::RawByteDerefs,
        true,
        false,
    );
    let skip = PtrSkipContext::baseline();
    let plan = analyze_ptr_world(&items, &funcs, &reach, &BTreeSet::new(), &skip, config);
    let heap = HeapPlan::default();
    verify_ptr_world_plan(&plan, &items, &funcs, &reach, &heap)
        .expect("CallSemantic::Host call must pass ptr_world witness verification");
    let alloc_s = plan
        .node_summary(&PtrNode::AllocSite {
            item: caller_id,
            block: 0,
            op_idx: 0,
        })
        .expect("caller alloc site");
    assert!(
        !alloc_s.world.is_world2_linear(),
        "host-escaped raw pointer must not be classified as World2Linear"
    );
}
