use std::collections::{BTreeMap, BTreeSet};
use std::num::NonZeroU64;
use std::sync::Arc;

use mires_jir_ssa::repr::{
    BlockTarget, Carrier, CellDef, Func, Op, OpKind, PreAbi, Proj, RBlock, RBlockId, RCallee,
    RTerm, Root, SwitchCase, ValueDef, ValueId,
};
use mires_jsast::jsast;
use mires_object::index_vec::{Idx, IndexVec};
use mires_object::item::{AllocatorProvider, LinkJir, OptimizationInfo};
use mires_object::jir::interns::Interns;
use mires_object::jir::origin::{CallerLocation, OriginId};
use mires_object::jir::semantic::{
    AbiSignature, BinaryOp, Body, BodySemantic, CallSemantic, CastKind, ConstTree, DefinitionId,
    FnBody, GlobalReference, ItemId, Signature, StaticRef,
};
use mires_object::jir::types::{
    AdtKind, EnumMeta, EnumTagLayout, FieldDescriptor, FieldKey, IntFacts, IntWidth, JsFacts,
    JsShape, LayoutFacts, NominalAbi, PinnedBoundary, PointerForm, StructMeta, TypeDescriptor,
    TypeId, TypeKind, TypeTable, VariantDescriptor, VariantIdx,
};
use mires_object::object::{ItemKind, ItemMap, Linkage};
use mires_object::opts::Opts;

use crate::analysis::byte_views::ByteViewMode;
use crate::analysis::heap::{HeapPlan, World2Mode};
use crate::item::{JsName, LinkItem};
use crate::jir::decline::Decline;
use crate::lower::js::host::{DropGlueIndex, ItemIndex};
use crate::lower::js::unsize::VtableIndex;
use crate::lower::{
    lower_func_probe, LowerInput, StrWireRepr, WholeProgramPlans, EMPTY_CALL_RETARGETS,
};

use super::{
    analyze_ptr_world, extract_partition_ptr_world, solve_ptr_world, verify_ptr_world_plan,
    ComponentByteView, PtrNode, PtrSkipContext, PtrWorldKind, PtrWorldPartitionSummary,
    PtrWorldSolveConfig,
};

fn make_desc(id: u128, kind: TypeKind, size: u64, is_indirect: bool) -> TypeDescriptor {
    let id = TypeId(id);
    let shape = match &kind {
        TypeKind::Integer { signed, width } => JsShape::Int(IntFacts {
            signed: *signed,
            width: *width,
        }),
        TypeKind::Bool
        | TypeKind::Char
        | TypeKind::Float(_)
        | TypeKind::Str
        | TypeKind::Never
        | TypeKind::Tuple(_)
        | TypeKind::Array { .. }
        | TypeKind::Slice(_)
        | TypeKind::Reference { .. }
        | TypeKind::RawPointer { .. }
        | TypeKind::Adt { .. }
        | TypeKind::Pattern(_)
        | TypeKind::Opaque
        | TypeKind::FnDef { .. }
        | TypeKind::FnPtr { .. }
        | TypeKind::Dynamic { .. }
        | TypeKind::Closure { .. }
        | TypeKind::Coroutine(_)
        | TypeKind::CoroutineClosure { .. }
        | TypeKind::Foreign(_) => JsShape::Plain,
    };
    TypeDescriptor {
        id,
        name: None,
        kind,
        layout: LayoutFacts::sized(size, NonZeroU64::new(size.max(1)).expect("non-zero")),
        js: JsFacts {
            is_indirect,
            needs_clone: is_indirect,
            shape,
            ..JsFacts::plain(id)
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
    d.js.shape = JsShape::Pointer(PointerForm::Slot);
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
    d.js.shape = JsShape::Pointer(PointerForm::Slot);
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
    let mut fds = IndexVec::new();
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
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: sname,
                fields: fds,
                meta: StructMeta::default(),
            },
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
    let parameters = u16::try_from(param_tys.len()).expect("test param count fits u16");
    Func {
        item,
        sig: Signature {
            arguments: param_tys,
            result: result_ty,
            abi: AbiSignature {
                parameters,
                ..AbiSignature::default()
            },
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
                    OpKind::Const(ConstTree::Scalar {
                        bits: 8,
                        width: IntWidth::W32,
                    }),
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
                    OpKind::Const(ConstTree::Scalar {
                        bits: 64,
                        width: IntWidth::W32,
                    }),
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
                        width: IntWidth::W32,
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
                    OpKind::Const(ConstTree::Scalar {
                        bits: 64,
                        width: IntWidth::W32,
                    }),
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
            preserve_identity: false,
            origin: OriginId(0),
        }],
        vec![
            RBlock {
                params: vec![cond],
                plain_ops: vec![
                    mk_op(OpKind::CellAlloc(cell), None),
                    mk_op(
                        OpKind::Const(ConstTree::Scalar {
                            bits: 16,
                            width: IntWidth::W32,
                        }),
                        Some(sz),
                    ),
                    mk_op(
                        OpKind::Const(ConstTree::Scalar {
                            bits: 8,
                            width: IntWidth::W32,
                        }),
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
                    OpKind::Const(ConstTree::Scalar {
                        bits: 8,
                        width: IntWidth::W32,
                    }),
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

#[test]
fn world2_linear_allows_binary_offset_and_core_intrinsics() {
    let mut tt = build_test_types();
    let isize_ty = TypeId(100);
    let unit_ty = TypeId(9);
    tt.interns.types.insert(make_desc(
        isize_ty.0,
        TypeKind::Integer {
            signed: true,
            width: IntWidth::W32,
        },
        4,
        false,
    ));

    let s_alloc = tt.interns.intern_str("_RNvCs1_7___rustc12___rust_alloc");
    let s_offset = tt.interns.intern_str("offset");
    let s_offset_from = tt.interns.intern_str("ptr_offset_from");
    let s_ptr_mask = tt.interns.intern_str("ptr_mask");
    let s_read = tt.interns.intern_str("read_via_copy");
    let s_write = tt.interns.intern_str("write_via_move");
    let interns = Arc::new(tt.interns);

    let fn_id = mk_item_id(50);
    let alloc_id = mk_item_id(51);
    let sz = ValueId::new(0);
    let align = ValueId::new(1);
    let raw = ValueId::new(2);
    let p32 = ValueId::new(3);
    let one = ValueId::new(4);
    let p_off1 = ValueId::new(5);
    let p_off2 = ValueId::new(6);
    let diff = ValueId::new(7);
    let mask = ValueId::new(8);
    let p_masked = ValueId::new(9);
    let val_c = ValueId::new(10);
    let loaded = ValueId::new(11);
    let exposed = ValueId::new(12);

    let func = mk_func(
        fn_id,
        vec![tt.usize_ty],
        tt.usize_ty,
        vec![
            val_def(tt.usize_ty),
            val_def(tt.usize_ty),
            val_def(tt.ptr_u8),
            val_def(tt.ptr_u32),
            val_def(isize_ty),
            val_def(tt.ptr_u32),
            val_def(tt.ptr_u32),
            val_def(isize_ty),
            val_def(tt.usize_ty),
            val_def(tt.ptr_u32),
            val_def(tt.u32_ty),
            val_def(tt.u32_ty),
            val_def(tt.usize_ty),
        ],
        Vec::new(),
        vec![RBlock {
            params: vec![sz],
            plain_ops: vec![
                mk_op(
                    OpKind::Const(ConstTree::Scalar {
                        bits: 64,
                        width: IntWidth::W32,
                    }),
                    Some(align),
                ),
                mk_op(
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: alloc_id,
                            link_name: s_alloc,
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
                        bits: 1,
                        width: IntWidth::W32,
                    }),
                    Some(one),
                ),
                mk_op(
                    OpKind::Binary {
                        op: BinaryOp::Offset,
                        l: p32,
                        r: one,
                        ty: tt.ptr_u32,
                    },
                    Some(p_off1),
                ),
                mk_op(
                    OpKind::Intrinsic {
                        name: s_offset,
                        types: vec![tt.ptr_u32, isize_ty],
                        fallback: None,
                        args: vec![p_off1, one],
                        track_caller: CallerLocation::None,
                    },
                    Some(p_off2),
                ),
                mk_op(
                    OpKind::Intrinsic {
                        name: s_offset_from,
                        types: vec![tt.u32_ty],
                        fallback: None,
                        args: vec![p_off2, p32],
                        track_caller: CallerLocation::None,
                    },
                    Some(diff),
                ),
                mk_op(
                    OpKind::Const(ConstTree::Scalar {
                        bits: 0xffff_fffc,
                        width: IntWidth::W32,
                    }),
                    Some(mask),
                ),
                mk_op(
                    OpKind::Intrinsic {
                        name: s_ptr_mask,
                        types: vec![tt.u32_ty],
                        fallback: None,
                        args: vec![p_off2, mask],
                        track_caller: CallerLocation::None,
                    },
                    Some(p_masked),
                ),
                mk_op(
                    OpKind::Const(ConstTree::Scalar {
                        bits: 77,
                        width: IntWidth::W32,
                    }),
                    Some(val_c),
                ),
                mk_op(
                    OpKind::Intrinsic {
                        name: s_write,
                        types: vec![tt.u32_ty],
                        fallback: None,
                        args: vec![p_masked, val_c],
                        track_caller: CallerLocation::None,
                    },
                    None,
                ),
                mk_op(
                    OpKind::Intrinsic {
                        name: s_read,
                        types: vec![tt.u32_ty],
                        fallback: None,
                        args: vec![p_masked],
                        track_caller: CallerLocation::None,
                    },
                    Some(loaded),
                ),
                mk_op(
                    OpKind::Cast {
                        kind: CastKind::PointerExposeProvenance,
                        v: p_masked,
                        from: tt.ptr_u32,
                        to: tt.usize_ty,
                    },
                    Some(exposed),
                ),
            ],
            term: RTerm::Return(Some(exposed)),
        }],
    );
    let _ = (unit_ty, diff, loaded);

    let mut items = BTreeMap::new();
    items.insert(JsName::from("w2_ops"), make_item("w2_ops", &func, &interns));
    let mut funcs: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::new();
    funcs.insert(JsName::from("w2_ops"), Ok(func));
    let reach: BTreeSet<JsName> = items.keys().cloned().collect();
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
        &reach,
        &BTreeSet::new(),
        &PtrSkipContext::baseline(),
        config,
    );

    assert!(plan.any_world2_linear());
    assert!(plan.should_auto_enable_world2());
    let alloc_s = plan
        .node_summary(&PtrNode::AllocSite {
            item: fn_id,
            block: 0,
            op_idx: 1,
        })
        .expect("w2 alloc site");
    assert_eq!(alloc_s.world, PtrWorldKind::World2Linear);

    let heap = HeapPlan::default();
    verify_ptr_world_plan(&plan, &items, &funcs, &reach, &heap)
        .expect("World2Linear offset + core intrinsics must pass witness verification");
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "exercises null/dangling scalar consts alongside real static pointer W1 sources"
)]
fn const_tree_scalar_null_and_dangling_do_not_force_w1_source() {
    let mut tt = build_test_types();
    let alloc_sym = tt.interns.intern_str("__rust_alloc");
    let static_sym = tt.interns.intern_str("EMPTY_BYTES");
    let interns = Arc::new(tt.interns);

    // Function 1: raw alloc merged across phi with null (`ConstTree::Scalar(0)`) and dangling
    // (`ConstTree::Address(4)`) MUST stay `World2Linear`.
    let pure_id = mk_item_id(60);
    let cond = ValueId::new(0);
    let sz = ValueId::new(1);
    let al = ValueId::new(2);
    let p_raw = ValueId::new(3);
    let p_null = ValueId::new(4);
    let p_dangling = ValueId::new(5);
    let p_phi = ValueId::new(6);
    let loaded = ValueId::new(7);
    let f_pure = mk_func(
        pure_id,
        vec![tt.usize_ty],
        tt.u8_ty,
        vec![
            val_def(tt.usize_ty),
            val_def(tt.usize_ty),
            val_def(tt.usize_ty),
            val_def(tt.ptr_u8),
            val_def(tt.ptr_u8),
            val_def(tt.ptr_u8),
            val_def(tt.ptr_u8),
            val_def(tt.u8_ty),
        ],
        Vec::new(),
        vec![
            RBlock {
                params: vec![cond],
                plain_ops: vec![
                    mk_op(
                        OpKind::Const(ConstTree::Scalar {
                            bits: 32,
                            width: IntWidth::W32,
                        }),
                        Some(sz),
                    ),
                    mk_op(
                        OpKind::Const(ConstTree::Scalar {
                            bits: 64,
                            width: IntWidth::W32,
                        }),
                        Some(al),
                    ),
                ],
                term: RTerm::Switch {
                    scrut: cond,
                    scrut_ty: tt.usize_ty,
                    cases: vec![
                        SwitchCase {
                            value: 0,
                            target: BlockTarget {
                                block: RBlockId::new(1),
                                args: Vec::new(),
                            },
                        },
                        SwitchCase {
                            value: 1,
                            target: BlockTarget {
                                block: RBlockId::new(2),
                                args: Vec::new(),
                            },
                        },
                    ],
                    default: BlockTarget {
                        block: RBlockId::new(3),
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
                        args: vec![sz, al],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                    Some(p_raw),
                )],
                term: RTerm::Goto(BlockTarget {
                    block: RBlockId::new(4),
                    args: vec![p_raw],
                }),
            },
            RBlock {
                params: Vec::new(),
                plain_ops: vec![mk_op(
                    OpKind::Const(ConstTree::Scalar {
                        bits: 0,
                        width: IntWidth::W32,
                    }),
                    Some(p_null),
                )],
                term: RTerm::Goto(BlockTarget {
                    block: RBlockId::new(4),
                    args: vec![p_null],
                }),
            },
            RBlock {
                params: Vec::new(),
                plain_ops: vec![mk_op(
                    OpKind::Const(ConstTree::Address(4)),
                    Some(p_dangling),
                )],
                term: RTerm::Goto(BlockTarget {
                    block: RBlockId::new(4),
                    args: vec![p_dangling],
                }),
            },
            RBlock {
                params: vec![p_phi],
                plain_ops: vec![mk_op(OpKind::Deref(p_phi), Some(loaded))],
                term: RTerm::Return(Some(loaded)),
            },
        ],
    );

    // Function 2: raw alloc merged with a real static `ConstTree::Global` MUST force `has_w1_source`
    // and downgrade out of `World2Linear`.
    let static_id = mk_item_id(61);
    let s_cond = ValueId::new(0);
    let s_sz = ValueId::new(1);
    let s_al = ValueId::new(2);
    let s_raw = ValueId::new(3);
    let s_glob = ValueId::new(4);
    let s_phi = ValueId::new(5);
    let s_val = ValueId::new(6);
    let f_static = mk_func(
        static_id,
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
        Vec::new(),
        vec![
            RBlock {
                params: vec![s_cond],
                plain_ops: vec![
                    mk_op(
                        OpKind::Const(ConstTree::Scalar {
                            bits: 32,
                            width: IntWidth::W32,
                        }),
                        Some(s_sz),
                    ),
                    mk_op(
                        OpKind::Const(ConstTree::Scalar {
                            bits: 64,
                            width: IntWidth::W32,
                        }),
                        Some(s_al),
                    ),
                ],
                term: RTerm::Switch {
                    scrut: s_cond,
                    scrut_ty: tt.usize_ty,
                    cases: vec![SwitchCase {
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
                        args: vec![s_sz, s_al],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                    Some(s_raw),
                )],
                term: RTerm::Goto(BlockTarget {
                    block: RBlockId::new(3),
                    args: vec![s_raw],
                }),
            },
            RBlock {
                params: Vec::new(),
                plain_ops: vec![mk_op(
                    OpKind::Const(ConstTree::Global {
                        target: GlobalReference::Static(StaticRef {
                            definition: DefinitionId {
                                crate_id: 1,
                                local_hash: 777,
                            },
                            link_name: static_sym,
                        }),
                        offset: 0,
                    }),
                    Some(s_glob),
                )],
                term: RTerm::Goto(BlockTarget {
                    block: RBlockId::new(3),
                    args: vec![s_glob],
                }),
            },
            RBlock {
                params: vec![s_phi],
                plain_ops: vec![mk_op(OpKind::Deref(s_phi), Some(s_val))],
                term: RTerm::Return(Some(s_val)),
            },
        ],
    );

    let mut items = BTreeMap::new();
    items.insert(
        JsName::from("pure_null"),
        make_item("pure_null", &f_pure, &interns),
    );
    items.insert(
        JsName::from("static_mix"),
        make_item("static_mix", &f_static, &interns),
    );
    let mut funcs: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::new();
    funcs.insert(JsName::from("pure_null"), Ok(f_pure));
    funcs.insert(JsName::from("static_mix"), Ok(f_static));
    let reach: BTreeSet<JsName> = items.keys().cloned().collect();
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
        &reach,
        &BTreeSet::new(),
        &PtrSkipContext::baseline(),
        config,
    );

    let pure_alloc = plan
        .node_summary(&PtrNode::AllocSite {
            item: pure_id,
            block: 1,
            op_idx: 0,
        })
        .expect("pure alloc");
    assert_eq!(pure_alloc.world, PtrWorldKind::World2Linear);

    let static_alloc = plan
        .node_summary(&PtrNode::AllocSite {
            item: static_id,
            block: 1,
            op_idx: 0,
        })
        .expect("static alloc");
    assert!(!static_alloc.world.is_world2_linear());

    let heap = HeapPlan::default();
    verify_ptr_world_plan(&plan, &items, &funcs, &reach, &heap)
        .expect("scalar null/dangling + static mix plan must pass witness verification");

    // Corrupting the static-mixed component to World2Linear must be rejected by verify.rs.
    let mut bad = plan;
    let cid = bad
        .component_of(&PtrNode::AllocSite {
            item: static_id,
            block: 1,
            op_idx: 0,
        })
        .unwrap();
    bad.components[cid].world = PtrWorldKind::World2Linear;
    assert!(
        verify_ptr_world_plan(&bad, &items, &funcs, &reach, &heap).is_err(),
        "non-scalar ConstTree::Global in World2Linear must fail witness verification"
    );
}

#[test]
fn resolve_func_ptr_world_retains_callee_world2_linear_param() {
    let mut tt = build_test_types();
    let alloc_sym = tt.interns.intern_str("__rust_alloc");
    let helper_sym = tt.interns.intern_str("w2_callee");
    let isize_ty = TypeId(101);
    tt.interns.types.insert(make_desc(
        isize_ty.0,
        TypeKind::Integer {
            signed: true,
            width: IntWidth::W32,
        },
        4,
        false,
    ));
    let interns = Arc::new(tt.interns);

    let caller_id = mk_item_id(70);
    let callee_id = mk_item_id(71);

    // Caller allocates raw memory with align 64, casts `*mut u8 -> *mut u32`, passes to `w2_callee`.
    let c_sz = ValueId::new(0);
    let c_al = ValueId::new(1);
    let c_raw = ValueId::new(2);
    let c_p32 = ValueId::new(3);
    let c_idx = ValueId::new(4);
    let c_ret = ValueId::new(5);
    let f_caller = mk_func(
        caller_id,
        vec![tt.usize_ty, isize_ty],
        tt.u32_ty,
        vec![
            val_def(tt.usize_ty),
            val_def(tt.usize_ty),
            val_def(tt.ptr_u8),
            val_def(tt.ptr_u32),
            val_def(isize_ty),
            val_def(tt.u32_ty),
        ],
        Vec::new(),
        vec![RBlock {
            params: vec![c_sz, c_idx],
            plain_ops: vec![
                mk_op(
                    OpKind::Const(ConstTree::Scalar {
                        bits: 64,
                        width: IntWidth::W32,
                    }),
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
                    Some(c_raw),
                ),
                mk_op(
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: c_raw,
                        from: tt.ptr_u8,
                        to: tt.ptr_u32,
                    },
                    Some(c_p32),
                ),
                mk_op(
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: callee_id,
                            link_name: helper_sym,
                        },
                        args: vec![c_p32, c_idx],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                    Some(c_ret),
                ),
            ],
            term: RTerm::Return(Some(c_ret)),
        }],
    );

    // Callee has NO local alloc site — receives `p: *mut u32`, offsets, stores, and reads back.
    let h_p = ValueId::new(0);
    let h_idx = ValueId::new(1);
    let h_off = ValueId::new(2);
    let h_c = ValueId::new(3);
    let h_v = ValueId::new(4);
    let f_callee = mk_func(
        callee_id,
        vec![tt.ptr_u32, isize_ty],
        tt.u32_ty,
        vec![
            val_def(tt.ptr_u32),
            val_def(isize_ty),
            val_def(tt.ptr_u32),
            val_def(tt.u32_ty),
            val_def(tt.u32_ty),
        ],
        Vec::new(),
        vec![RBlock {
            params: vec![h_p, h_idx],
            plain_ops: vec![
                mk_op(
                    OpKind::Binary {
                        op: BinaryOp::Offset,
                        l: h_p,
                        r: h_idx,
                        ty: tt.ptr_u32,
                    },
                    Some(h_off),
                ),
                mk_op(
                    OpKind::Const(ConstTree::Scalar {
                        bits: 99,
                        width: IntWidth::W32,
                    }),
                    Some(h_c),
                ),
                mk_op(OpKind::StoreThrough { ptr: h_off, v: h_c }, None),
                mk_op(OpKind::Deref(h_off), Some(h_v)),
            ],
            term: RTerm::Return(Some(h_v)),
        }],
    );

    let mut items = BTreeMap::new();
    items.insert(
        JsName::from("w2_caller"),
        make_item("w2_caller", &f_caller, &interns),
    );
    items.insert(
        JsName::from("w2_callee"),
        make_item("w2_callee", &f_callee, &interns),
    );
    let mut funcs: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::new();
    funcs.insert(JsName::from("w2_caller"), Ok(f_caller));
    funcs.insert(JsName::from("w2_callee"), Ok(f_callee.clone()));
    let reach: BTreeSet<JsName> = items.keys().cloned().collect();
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
        &reach,
        &BTreeSet::new(),
        &PtrSkipContext::baseline(),
        config,
    );

    let param_summary = plan
        .node_summary(&PtrNode::FnParam {
            item: callee_id,
            param_idx: 0,
        })
        .expect("callee param summary");
    assert_eq!(param_summary.world, PtrWorldKind::World2Linear);

    let heap = HeapPlan::default();
    // Crucial Bug 2 regression check: local resolution in `w2_callee` must NOT downgrade
    // `World2Linear` to `MixedStraddling` just because the callee lacks a local alloc site.
    let resolved = plan.resolve_func(callee_id, &f_callee, &interns, &items, &heap);
    assert_eq!(resolved.summary_of(h_p).world, PtrWorldKind::World2Linear);
    assert_eq!(resolved.summary_of(h_off).world, PtrWorldKind::World2Linear);

    verify_ptr_world_plan(&plan, &items, &funcs, &reach, &heap)
        .expect("cross-function World2Linear callee must pass witness verification");
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "synthetic fixture covering World-1 fail-closed and World-2 thin pointer store paths"
)]
fn world2_thin_ptr_store_fails_closed_for_world1_and_allows_world2() {
    let mut tt = build_test_types();
    let ptr_ptr_u32 = TypeId(110);
    let ptr_ptr_u16 = TypeId(111);
    tt.interns.types.insert(ptr_desc(ptr_ptr_u32.0, tt.ptr_u32));
    tt.interns.types.insert(ptr_desc(ptr_ptr_u16.0, tt.ptr_u16));
    let alloc_sym = tt.interns.intern_str("__rust_alloc");
    let interns = Arc::new(tt.interns);

    // Function 1: raw-alloc outer `*mut *mut u32` storing a World-1 stack cell `*mut u32` pointer
    // MUST fail closed (outer downgraded out of `World2Linear`).
    let bad_id = mk_item_id(80);
    let b_sz = ValueId::new(0);
    let b_al = ValueId::new(1);
    let b_raw = ValueId::new(2);
    let b_outer = ValueId::new(3);
    let b_w1_ptr = ValueId::new(4);
    let b_read = ValueId::new(5);
    let b_cell = mires_jir_ssa::repr::CellId::new(0);
    let f_bad = mk_func(
        bad_id,
        vec![tt.usize_ty],
        tt.ptr_u32,
        vec![
            val_def(tt.usize_ty),
            val_def(tt.usize_ty),
            val_def(tt.ptr_u8),
            val_def(ptr_ptr_u32),
            val_def(tt.ptr_u32),
            val_def(tt.ptr_u32),
        ],
        vec![CellDef {
            ty: tt.u32_ty,
            boxed: true,
            preserve_identity: false,
            origin: OriginId(0),
        }],
        vec![RBlock {
            params: vec![b_sz],
            plain_ops: vec![
                mk_op(OpKind::CellAlloc(b_cell), None),
                mk_op(
                    OpKind::Const(ConstTree::Scalar {
                        bits: 64,
                        width: IntWidth::W32,
                    }),
                    Some(b_al),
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
                        args: vec![b_sz, b_al],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                    Some(b_raw),
                ),
                mk_op(
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: b_raw,
                        from: tt.ptr_u8,
                        to: ptr_ptr_u32,
                    },
                    Some(b_outer),
                ),
                mk_op(
                    OpKind::RawView {
                        root: Root::Cell(b_cell),
                        path: Vec::new(),
                        mutable: true,
                    },
                    Some(b_w1_ptr),
                ),
                mk_op(
                    OpKind::StoreThrough {
                        ptr: b_outer,
                        v: b_w1_ptr,
                    },
                    None,
                ),
                mk_op(OpKind::Deref(b_outer), Some(b_read)),
            ],
            term: RTerm::Return(Some(b_read)),
        }],
    );

    // Function 2: raw-alloc outer `*mut *mut u16` storing a `World2Linear` `*mut u16` MUST allow
    // BOTH outer and inner to stay `World2Linear` (isolated from `f_bad`'s `*mut u32` component).
    let good_id = mk_item_id(81);
    let g_sz = ValueId::new(0);
    let g_al = ValueId::new(1);
    let g_raw_outer = ValueId::new(2);
    let g_outer = ValueId::new(3);
    let g_raw_inner = ValueId::new(4);
    let g_inner = ValueId::new(5);
    let g_loaded = ValueId::new(6);
    let g_val = ValueId::new(7);
    let f_good = mk_func(
        good_id,
        vec![tt.usize_ty],
        tt.u16_ty,
        vec![
            val_def(tt.usize_ty),
            val_def(tt.usize_ty),
            val_def(tt.ptr_u8),
            val_def(ptr_ptr_u16),
            val_def(tt.ptr_u8),
            val_def(tt.ptr_u16),
            val_def(tt.ptr_u16),
            val_def(tt.u16_ty),
        ],
        Vec::new(),
        vec![RBlock {
            params: vec![g_sz],
            plain_ops: vec![
                mk_op(
                    OpKind::Const(ConstTree::Scalar {
                        bits: 64,
                        width: IntWidth::W32,
                    }),
                    Some(g_al),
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
                        args: vec![g_sz, g_al],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                    Some(g_raw_outer),
                ),
                mk_op(
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: g_raw_outer,
                        from: tt.ptr_u8,
                        to: ptr_ptr_u16,
                    },
                    Some(g_outer),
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
                        args: vec![g_sz, g_al],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                    Some(g_raw_inner),
                ),
                mk_op(
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: g_raw_inner,
                        from: tt.ptr_u8,
                        to: tt.ptr_u16,
                    },
                    Some(g_inner),
                ),
                mk_op(
                    OpKind::StoreThrough {
                        ptr: g_outer,
                        v: g_inner,
                    },
                    None,
                ),
                mk_op(OpKind::Deref(g_outer), Some(g_loaded)),
                mk_op(OpKind::Deref(g_loaded), Some(g_val)),
            ],
            term: RTerm::Return(Some(g_val)),
        }],
    );

    let mut items = BTreeMap::new();
    items.insert(
        JsName::from("w1_in_w2"),
        make_item("w1_in_w2", &f_bad, &interns),
    );
    items.insert(
        JsName::from("w2_in_w2"),
        make_item("w2_in_w2", &f_good, &interns),
    );
    let mut funcs: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::new();
    funcs.insert(JsName::from("w1_in_w2"), Ok(f_bad));
    funcs.insert(JsName::from("w2_in_w2"), Ok(f_good));
    let reach: BTreeSet<JsName> = items.keys().cloned().collect();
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
        &reach,
        &BTreeSet::new(),
        &PtrSkipContext::baseline(),
        config,
    );

    let bad_outer = plan
        .node_summary(&PtrNode::AllocSite {
            item: bad_id,
            block: 0,
            op_idx: 2,
        })
        .expect("bad outer alloc");
    assert!(
        !bad_outer.world.is_world2_linear(),
        "storing a World-1 pointer into a raw allocation must fail closed out of World2Linear"
    );

    let good_outer = plan
        .node_summary(&PtrNode::AllocSite {
            item: good_id,
            block: 0,
            op_idx: 1,
        })
        .expect("good outer alloc");
    let good_inner = plan
        .node_summary(&PtrNode::AllocSite {
            item: good_id,
            block: 0,
            op_idx: 3,
        })
        .expect("good inner alloc");
    assert_eq!(good_outer.world, PtrWorldKind::World2Linear);
    assert_eq!(good_inner.world, PtrWorldKind::World2Linear);

    let heap = HeapPlan::default();
    verify_ptr_world_plan(&plan, &items, &funcs, &reach, &heap)
        .expect("valid W1-fail-closed and W2-in-W2 plan must pass witness verification");

    // Corrupting `bad_outer` back to World2Linear MUST fail static witness verification.
    let mut bad_plan = plan;
    let cid = bad_plan
        .component_of(&PtrNode::AllocSite {
            item: bad_id,
            block: 0,
            op_idx: 2,
        })
        .unwrap();
    bad_plan.components[cid].world = PtrWorldKind::World2Linear;
    assert!(
        verify_ptr_world_plan(&bad_plan, &items, &funcs, &reach, &heap).is_err(),
        "corrupted World2Linear storing a World-1 pointer must fail witness verification"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies scalar_only_raw_alloc positive and 5 fail-closed cases in one fixture"
)]
fn scalar_only_raw_alloc_qualifies_numeric_slice_and_fails_closed_on_bool_ptr_struct_or_opaque() {
    let mut tt = build_test_types();
    let u64_ty = TypeId(120);
    let bool_ty = TypeId(121);
    let slice_u8_ty = TypeId(122);
    let arr_u8_16_ty = TypeId(123);
    let ptr_u64 = TypeId(124);
    let ptr_bool = TypeId(125);
    let ptr_ptr_u32 = TypeId(126);
    let ptr_slice_u8 = TypeId(127);
    let ref_arr_u8_16 = TypeId(128);
    let fn_ptr_ty = TypeId(129);
    let unit_ty = TypeId(9);

    tt.interns.types.insert(make_desc(
        u64_ty.0,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W64,
        },
        8,
        false,
    ));
    tt.interns
        .types
        .insert(make_desc(bool_ty.0, TypeKind::Bool, 1, false));
    tt.interns
        .types
        .insert(make_desc(slice_u8_ty.0, TypeKind::Slice(tt.u8_ty), 0, true));
    tt.interns.types.insert(make_desc(
        arr_u8_16_ty.0,
        TypeKind::Array {
            element: tt.u8_ty,
            length: 16,
        },
        16,
        true,
    ));
    tt.interns.types.insert(ptr_desc(ptr_u64.0, u64_ty));
    tt.interns.types.insert(ptr_desc(ptr_bool.0, bool_ty));
    tt.interns.types.insert(ptr_desc(ptr_ptr_u32.0, tt.ptr_u32));
    tt.interns
        .types
        .insert(ptr_desc(ptr_slice_u8.0, slice_u8_ty));
    tt.interns
        .types
        .insert(ref_desc(ref_arr_u8_16.0, arr_u8_16_ty));
    tt.interns.types.insert(make_desc(
        fn_ptr_ty.0,
        TypeKind::FnPtr {
            sig: mires_object::jir::interns::SigId(0),
        },
        4,
        false,
    ));

    let alloc_sym = tt.interns.intern_str("__rust_alloc");
    let empty_group_sym = tt.interns.intern_str("EMPTY_GROUP");
    let interns = Arc::new(tt.interns);

    // 1. Numeric-only raw alloc mixing with a static `&[u8; 16]` and `*mut [u8]`/`*mut u32`/`*const u64`:
    // stays MixedStraddling (because of static W1 source), MUST get `scalar_only_raw_alloc == true`.
    let ok_id = mk_item_id(90);
    let o_cond = ValueId::new(0);
    let o_sz = ValueId::new(1);
    let o_al = ValueId::new(2);
    let o_raw = ValueId::new(3);
    let o_static = ValueId::new(4);
    let o_static_u8 = ValueId::new(5);
    let o_phi = ValueId::new(6);
    let o_slice = ValueId::new(7);
    let o_p32 = ValueId::new(8);
    let o_p64 = ValueId::new(9);
    let o_v32 = ValueId::new(10);
    let o_v64 = ValueId::new(11);
    let f_ok = mk_func(
        ok_id,
        vec![tt.usize_ty],
        u64_ty,
        vec![
            val_def(tt.usize_ty),
            val_def(tt.usize_ty),
            val_def(tt.usize_ty),
            val_def(tt.ptr_u8),
            val_def(ref_arr_u8_16),
            val_def(tt.ptr_u8),
            val_def(tt.ptr_u8),
            val_def(ptr_slice_u8),
            val_def(tt.ptr_u32),
            val_def(ptr_u64),
            val_def(tt.u32_ty),
            val_def(u64_ty),
        ],
        Vec::new(),
        vec![
            RBlock {
                params: vec![o_cond],
                plain_ops: vec![
                    mk_op(
                        OpKind::Const(ConstTree::Scalar {
                            bits: 64,
                            width: IntWidth::W32,
                        }),
                        Some(o_sz),
                    ),
                    mk_op(
                        OpKind::Const(ConstTree::Scalar {
                            bits: 8,
                            width: IntWidth::W32,
                        }),
                        Some(o_al),
                    ),
                ],
                term: RTerm::Switch {
                    scrut: o_cond,
                    scrut_ty: tt.usize_ty,
                    cases: vec![SwitchCase {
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
                        args: vec![o_sz, o_al],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                    Some(o_raw),
                )],
                term: RTerm::Goto(BlockTarget {
                    block: RBlockId::new(3),
                    args: vec![o_raw],
                }),
            },
            RBlock {
                params: Vec::new(),
                plain_ops: vec![
                    mk_op(
                        OpKind::Const(ConstTree::Global {
                            target: GlobalReference::Static(StaticRef {
                                definition: DefinitionId {
                                    crate_id: 1,
                                    local_hash: 888,
                                },
                                link_name: empty_group_sym,
                            }),
                            offset: 0,
                        }),
                        Some(o_static),
                    ),
                    mk_op(
                        OpKind::Cast {
                            kind: CastKind::PtrToPtr,
                            v: o_static,
                            from: ref_arr_u8_16,
                            to: tt.ptr_u8,
                        },
                        Some(o_static_u8),
                    ),
                ],
                term: RTerm::Goto(BlockTarget {
                    block: RBlockId::new(3),
                    args: vec![o_static_u8],
                }),
            },
            RBlock {
                params: vec![o_phi],
                plain_ops: vec![
                    mk_op(
                        OpKind::Aggregate {
                            ty: ptr_slice_u8,
                            variant: 0,
                            active_field: None,
                            fields: vec![o_phi, o_sz],
                        },
                        Some(o_slice),
                    ),
                    mk_op(
                        OpKind::Cast {
                            kind: CastKind::PtrToPtr,
                            v: o_phi,
                            from: tt.ptr_u8,
                            to: tt.ptr_u32,
                        },
                        Some(o_p32),
                    ),
                    mk_op(
                        OpKind::Const(ConstTree::Scalar {
                            bits: 7,
                            width: IntWidth::W32,
                        }),
                        Some(o_v32),
                    ),
                    mk_op(
                        OpKind::StoreThrough {
                            ptr: o_p32,
                            v: o_v32,
                        },
                        None,
                    ),
                    mk_op(
                        OpKind::Cast {
                            kind: CastKind::PtrToPtr,
                            v: o_phi,
                            from: tt.ptr_u8,
                            to: ptr_u64,
                        },
                        Some(o_p64),
                    ),
                    mk_op(OpKind::Deref(o_p64), Some(o_v64)),
                ],
                term: RTerm::Return(Some(o_v64)),
            },
        ],
    );
    let _ = o_slice;

    // Helper for fail-closed raw alloc cast to a disqualifying pointee type.
    let mk_cast_fn = |id: ItemId, target_ptr: TypeId, ret_ty: TypeId| {
        let sz = ValueId::new(0);
        let al = ValueId::new(1);
        let raw = ValueId::new(2);
        let cast = ValueId::new(3);
        let val = ValueId::new(4);
        mk_func(
            id,
            vec![tt.usize_ty],
            ret_ty,
            vec![
                val_def(tt.usize_ty),
                val_def(tt.usize_ty),
                val_def(tt.ptr_u8),
                val_def(target_ptr),
                val_def(ret_ty),
            ],
            Vec::new(),
            vec![RBlock {
                params: vec![sz],
                plain_ops: vec![
                    mk_op(
                        OpKind::Const(ConstTree::Scalar {
                            bits: 8,
                            width: IntWidth::W32,
                        }),
                        Some(al),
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
                            args: vec![sz, al],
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
                            to: target_ptr,
                        },
                        Some(cast),
                    ),
                    mk_op(OpKind::Deref(cast), Some(val)),
                ],
                term: RTerm::Return(Some(val)),
            }],
        )
    };

    let bool_id = mk_item_id(91);
    let f_bool = mk_cast_fn(bool_id, ptr_bool, bool_ty);

    let ptr_id = mk_item_id(92);
    let f_ptr = mk_cast_fn(ptr_id, ptr_ptr_u32, tt.ptr_u32);

    let struct_id = mk_item_id(93);
    let f_struct = mk_cast_fn(struct_id, tt.ptr_dirty_struct, tt.dirty_struct_ty);

    // 5. Raw alloc escaping through an opaque indirect call MUST fail closed (`scalar_only_raw_alloc == false`).
    let opaque_id = mk_item_id(94);
    let q_sz = ValueId::new(0);
    let q_fn = ValueId::new(1);
    let q_al = ValueId::new(2);
    let q_raw = ValueId::new(3);
    let f_opaque = mk_func(
        opaque_id,
        vec![tt.usize_ty, fn_ptr_ty],
        unit_ty,
        vec![
            val_def(tt.usize_ty),
            val_def(fn_ptr_ty),
            val_def(tt.usize_ty),
            val_def(tt.ptr_u8),
        ],
        Vec::new(),
        vec![RBlock {
            params: vec![q_sz, q_fn],
            plain_ops: vec![
                mk_op(
                    OpKind::Const(ConstTree::Scalar {
                        bits: 8,
                        width: IntWidth::W32,
                    }),
                    Some(q_al),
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
                        args: vec![q_sz, q_al],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                    Some(q_raw),
                ),
                mk_op(
                    OpKind::Call {
                        callee: RCallee::Indirect {
                            function: q_fn,
                            signature: fn_ptr_ty,
                        },
                        args: vec![q_raw],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                    None,
                ),
            ],
            term: RTerm::Return(None),
        }],
    );

    let mut items = BTreeMap::new();
    let mut funcs: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::new();
    for (name, f) in [
        ("numeric_mixed", f_ok),
        ("bool_mixed", f_bool),
        ("ptr_mixed", f_ptr),
        ("struct_mixed", f_struct),
        ("opaque_mixed", f_opaque),
    ] {
        items.insert(JsName::from(name), make_item(name, &f, &interns));
        funcs.insert(JsName::from(name), Ok(f));
    }
    let reach: BTreeSet<JsName> = items.keys().cloned().collect();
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
        &reach,
        &BTreeSet::new(),
        &PtrSkipContext::baseline(),
        config,
    );

    let ok_site = plan
        .node_summary(&PtrNode::AllocSite {
            item: ok_id,
            block: 1,
            op_idx: 0,
        })
        .expect("numeric_mixed alloc");
    assert!(!ok_site.world.is_world2_linear());
    assert!(
        ok_site.scalar_only_raw_alloc,
        "numeric + static &[u8; 16] + *[u8] mixed raw alloc must qualify for alloc_raw_u8"
    );

    for (label, item_id) in [
        ("bool", bool_id),
        ("ptr", ptr_id),
        ("struct", struct_id),
        ("opaque", opaque_id),
    ] {
        let s = plan
            .node_summary(&PtrNode::AllocSite {
                item: item_id,
                block: 0,
                op_idx: 1,
            })
            .expect(label);
        assert!(
            !s.scalar_only_raw_alloc,
            "{label} raw alloc must fail closed (scalar_only_raw_alloc == false)"
        );
    }

    let heap = HeapPlan::default();
    verify_ptr_world_plan(&plan, &items, &funcs, &reach, &heap)
        .expect("scalar_only_raw_alloc plan must pass witness verification");

    // Corrupting `bool_mixed` to `scalar_only_raw_alloc = true` MUST fail witness verification!
    let mut bad = plan;
    let cid = bad
        .component_of(&PtrNode::AllocSite {
            item: bool_id,
            block: 0,
            op_idx: 1,
        })
        .unwrap();
    bad.components[cid].scalar_only_raw_alloc = true;
    assert!(
        verify_ptr_world_plan(&bad, &items, &funcs, &reach, &heap).is_err(),
        "corrupted scalar_only_raw_alloc on *mut bool must be rejected by witness verifier"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end SSA->JS lowering check covering W2 views, i64_pair, offset, UAF guard, and alloc_raw_u8"
)]
fn world2_lowering_emits_direct_views_zero_bigint_i64_offset_uaf_guard_and_raw_u8() {
    let mut tt = build_test_types();
    let i64_ty = TypeId(130);
    let isize_ty = TypeId(131);
    let ptr_i64 = TypeId(132);
    let unit_ty = TypeId(9);

    tt.interns.types.insert(make_desc(
        i64_ty.0,
        TypeKind::Integer {
            signed: true,
            width: IntWidth::W64,
        },
        8,
        false,
    ));
    tt.interns.types.insert(make_desc(
        isize_ty.0,
        TypeKind::Integer {
            signed: true,
            width: IntWidth::W32,
        },
        4,
        false,
    ));
    tt.interns.types.insert(ptr_desc(ptr_i64.0, i64_ty));

    let s_alloc = tt.interns.intern_str("_RNvCs1_7___rustc12___rust_alloc");
    let s_dealloc = tt.interns.intern_str("_RNvCs1_7___rustc14___rust_dealloc");
    let s_write_bytes = tt.interns.intern_str("write_bytes");
    let s_ptr_mask = tt.interns.intern_str("ptr_mask");
    let s_static = tt.interns.intern_str("STATIC_TABLE");
    let interns = Arc::new(tt.interns);

    // Function 1: pure World-2 function using mangled RCallee::Direct alloc/dealloc, byte->i64
    // retype cast, BinaryOp::Offset, i64 Deref + Add + StoreThrough, ptr_mask, write_bytes.
    let w2_id = mk_item_id(100);
    let alloc_id = mk_item_id(101);
    let dealloc_id = mk_item_id(102);
    let sz = ValueId::new(0);
    let idx = ValueId::new(1);
    let al = ValueId::new(2);
    let raw = ValueId::new(3);
    let p64 = ValueId::new(4);
    let p_off = ValueId::new(5);
    let loaded = ValueId::new(6);
    let one64 = ValueId::new(7);
    let sum64 = ValueId::new(8);
    let mask = ValueId::new(9);
    let masked = ValueId::new(10);
    let byte0 = ValueId::new(11);
    let cnt = ValueId::new(12);
    let f_w2 = mk_func(
        w2_id,
        vec![tt.usize_ty, isize_ty],
        unit_ty,
        vec![
            val_def(tt.usize_ty),
            val_def(isize_ty),
            val_def(tt.usize_ty),
            val_def(tt.ptr_u8),
            val_def(ptr_i64),
            val_def(ptr_i64),
            val_def(i64_ty),
            val_def(i64_ty),
            val_def(i64_ty),
            val_def(tt.usize_ty),
            val_def(ptr_i64),
            val_def(tt.u8_ty),
            val_def(tt.usize_ty),
        ],
        Vec::new(),
        vec![RBlock {
            params: vec![sz, idx],
            plain_ops: vec![
                mk_op(
                    OpKind::Const(ConstTree::Scalar {
                        bits: 64,
                        width: IntWidth::W32,
                    }),
                    Some(al),
                ),
                mk_op(
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: alloc_id,
                            link_name: s_alloc,
                        },
                        args: vec![sz, al],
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
                        to: ptr_i64,
                    },
                    Some(p64),
                ),
                mk_op(
                    OpKind::Binary {
                        op: BinaryOp::Offset,
                        l: p64,
                        r: idx,
                        ty: ptr_i64,
                    },
                    Some(p_off),
                ),
                mk_op(OpKind::Deref(p64), Some(loaded)),
                mk_op(
                    OpKind::Const(ConstTree::Scalar {
                        bits: 1,
                        width: IntWidth::W64,
                    }),
                    Some(one64),
                ),
                mk_op(
                    OpKind::Binary {
                        op: BinaryOp::Add,
                        l: loaded,
                        r: one64,
                        ty: i64_ty,
                    },
                    Some(sum64),
                ),
                mk_op(
                    OpKind::StoreThrough {
                        ptr: p_off,
                        v: sum64,
                    },
                    None,
                ),
                mk_op(
                    OpKind::Const(ConstTree::Scalar {
                        bits: 0xffff_fff8,
                        width: IntWidth::W32,
                    }),
                    Some(mask),
                ),
                mk_op(
                    OpKind::Intrinsic {
                        name: s_ptr_mask,
                        types: vec![i64_ty],
                        fallback: None,
                        args: vec![p_off, mask],
                        track_caller: CallerLocation::None,
                    },
                    Some(masked),
                ),
                mk_op(
                    OpKind::Const(ConstTree::Scalar {
                        bits: 0,
                        width: IntWidth::W8,
                    }),
                    Some(byte0),
                ),
                mk_op(
                    OpKind::Const(ConstTree::Scalar {
                        bits: 4,
                        width: IntWidth::W32,
                    }),
                    Some(cnt),
                ),
                mk_op(
                    OpKind::Intrinsic {
                        name: s_write_bytes,
                        types: vec![i64_ty],
                        fallback: None,
                        args: vec![masked, byte0, cnt],
                        track_caller: CallerLocation::None,
                    },
                    None,
                ),
                mk_op(
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: dealloc_id,
                            link_name: s_dealloc,
                        },
                        args: vec![raw, sz, al],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                    None,
                ),
            ],
            term: RTerm::Return(None),
        }],
    );

    // Function 2: MixedStraddling numeric-only raw alloc -> must emit `__rt.alloc_raw_u8`.
    let raw_u8_id = mk_item_id(103);
    let m_cond = ValueId::new(0);
    let m_sz = ValueId::new(1);
    let m_al = ValueId::new(2);
    let m_raw = ValueId::new(3);
    let m_stat = ValueId::new(4);
    let m_phi = ValueId::new(5);
    let m_b = ValueId::new(6);
    let f_raw_u8 = mk_func(
        raw_u8_id,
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
        Vec::new(),
        vec![
            RBlock {
                params: vec![m_cond],
                plain_ops: vec![
                    mk_op(
                        OpKind::Const(ConstTree::Scalar {
                            bits: 64,
                            width: IntWidth::W32,
                        }),
                        Some(m_sz),
                    ),
                    mk_op(
                        OpKind::Const(ConstTree::Scalar {
                            bits: 8,
                            width: IntWidth::W32,
                        }),
                        Some(m_al),
                    ),
                ],
                term: RTerm::Switch {
                    scrut: m_cond,
                    scrut_ty: tt.usize_ty,
                    cases: vec![SwitchCase {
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
                        callee: RCallee::Direct {
                            item: alloc_id,
                            link_name: s_alloc,
                        },
                        args: vec![m_sz, m_al],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                    Some(m_raw),
                )],
                term: RTerm::Goto(BlockTarget {
                    block: RBlockId::new(3),
                    args: vec![m_raw],
                }),
            },
            RBlock {
                params: Vec::new(),
                plain_ops: vec![mk_op(
                    OpKind::Const(ConstTree::Global {
                        target: GlobalReference::Static(StaticRef {
                            definition: DefinitionId {
                                crate_id: 1,
                                local_hash: 999,
                            },
                            link_name: s_static,
                        }),
                        offset: 0,
                    }),
                    Some(m_stat),
                )],
                term: RTerm::Goto(BlockTarget {
                    block: RBlockId::new(3),
                    args: vec![m_stat],
                }),
            },
            RBlock {
                params: vec![m_phi],
                plain_ops: vec![mk_op(OpKind::Deref(m_phi), Some(m_b))],
                term: RTerm::Return(Some(m_b)),
            },
        ],
    );

    let w2_name = JsName::from("w2_i64_fn");
    let raw_u8_name = JsName::from("raw_u8_fn");
    let w2_item = make_item("w2_i64_fn", &f_w2, &interns);
    let raw_u8_item = make_item("raw_u8_fn", &f_raw_u8, &interns);

    let mut items = BTreeMap::new();
    items.insert(w2_name.clone(), w2_item);
    items.insert(raw_u8_name.clone(), raw_u8_item);
    let mut funcs: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::new();
    funcs.insert(w2_name.clone(), Ok(f_w2.clone()));
    funcs.insert(raw_u8_name.clone(), Ok(f_raw_u8.clone()));
    let reach: BTreeSet<JsName> = items.keys().cloned().collect();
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
        &reach,
        &BTreeSet::new(),
        &PtrSkipContext::baseline(),
        config,
    );
    let mut heap = HeapPlan::default().with_world2_mode(World2Mode::Active { all_raw: false });
    heap.set_ptr_world(plan);

    let opts = Opts::default();
    let item_index = ItemIndex::default();
    let drop_glue = DropGlueIndex::default();
    let vtables = VtableIndex::default();

    let lower_one = |name: &JsName, f: Func| -> String {
        let item = &items[name];
        let body = item.jir.body_ref().expect("body");
        let verified = f
            .into_verified_with_interns::<PreAbi>(&interns)
            .expect("valid test SSA");
        let plans = WholeProgramPlans {
            items: &item_index,
            drop_glue: &drop_glue,
            vtables: &vtables,
            heap: &heap,
            ..WholeProgramPlans::default()
        };
        let input = LowerInput {
            name,
            summary: item.jir.summary().expect("summary"),
            body,
            origins: None,
            origin_object: None,
            interns: &interns,
            table: &interns.types,
            opts: &opts,
            plans: &plans,
            call_retargets: EMPTY_CALL_RETARGETS,
            str_repr: StrWireRepr::Bytes,
            ascii: None,
        };
        let lowered = lower_func_probe(&input, &verified).expect("lower ok");
        jsast::stmt_to_string(&lowered.decl)
    };

    let w2_js = lower_one(&w2_name, f_w2);
    assert!(
        w2_js.contains("__rt.w2_alloc("),
        "mangled Direct __rust_alloc must lower to __rt.w2_alloc:\n{w2_js}"
    );
    assert!(
        w2_js.contains("__rt.w2_dealloc("),
        "mangled Direct __rust_dealloc must lower to __rt.w2_dealloc:\n{w2_js}"
    );
    assert!(
        w2_js.contains("__rt._w2_i32["),
        "World2Linear i64 Deref/StoreThrough must use direct __rt._w2_i32 view:\n{w2_js}"
    );
    assert!(
        !w2_js.contains("__rt._w2.i32"),
        "World2Linear must not emit extra __rt._w2.i32 property lookup:\n{w2_js}"
    );
    assert!(
        !w2_js.contains("BigInt("),
        "World2Linear i64 load/add/store must allocate ZERO BigInt:\n{w2_js}"
    );
    assert!(
        w2_js.contains("Math.imul("),
        "World2Linear BinaryOp::Offset on *mut i64 must emit Math.imul stride:\n{w2_js}"
    );
    assert!(
        w2_js.contains("__rt.w2_check_live("),
        "World2Linear byte->wide retype Deref must emit w2_check_live UAF guard:\n{w2_js}"
    );
    assert!(
        w2_js.contains("__rt._w2_u8.fill("),
        "World2Linear write_bytes must emit inline __rt._w2_u8.fill:\n{w2_js}"
    );

    let raw_u8_js = lower_one(&raw_u8_name, f_raw_u8);
    assert!(
        raw_u8_js.contains("__rt.alloc_raw_u8("),
        "MixedStraddling scalar_only_raw_alloc must emit __rt.alloc_raw_u8:\n{raw_u8_js}"
    );
    assert!(
        !raw_u8_js.contains("__rt.w2_alloc("),
        "MixedStraddling must not emit __rt.w2_alloc:\n{raw_u8_js}"
    );
}

fn make_result_enum_desc(
    id: u128,
    def: DefinitionId,
    interns: &mut Interns,
    ok_ty: TypeId,
    err_ty: TypeId,
) -> TypeDescriptor {
    let ok_name = interns.intern_str("Ok");
    let err_name = interns.intern_str("Err");
    let f0_key = FieldKey::Name(interns.intern_str("_0"));
    make_desc(
        id,
        TypeKind::Adt {
            def,
            args: vec![ok_ty, err_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Enum {
                variants: IndexVec::from(vec![
                    VariantDescriptor {
                        name: ok_name,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: f0_key,
                            ty: ok_ty,
                            offset: 0,
                        }]),
                        logical_discr: 0,
                    },
                    VariantDescriptor {
                        name: err_name,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: f0_key,
                            ty: err_ty,
                            offset: 0,
                        }]),
                        logical_discr: 1,
                    },
                ]),
                tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                result_ok_variant: Some(VariantIdx(0)),
                tag_key: None,
                meta: EnumMeta::default(),
            },
        },
        8,
        true,
    )
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "covers all four v0-mangled RCallee::Foreign raw allocators, opaque exclusion, witness verification, and Phase-C lowering"
)]
fn foreign_v0_mangled_raw_alloc_and_dealloc_classify_as_scalar_only_raw_alloc() {
    let mut tt = build_test_types();
    let unit_ty = TypeId(9);
    let s_alloc = tt
        .interns
        .intern_str("_RNvCs4s8WHiLhFPb_7___rustc12___rust_alloc");
    let s_alloc_zeroed = tt
        .interns
        .intern_str("_RNvCs4s8WHiLhFPb_7___rustc19___rust_alloc_zeroed");
    let s_realloc = tt
        .interns
        .intern_str("_RNvCs4s8WHiLhFPb_7___rustc14___rust_realloc");
    let s_dealloc = tt
        .interns
        .intern_str("_RNvCs4s8WHiLhFPb_7___rustc14___rust_dealloc");
    let s_err_handler = tt
        .interns
        .intern_str("_RNvCs4s8WHiLhFPb_7___rustc24___rust_alloc_error_handler");
    let s_empty_group = tt.interns.intern_str("EMPTY_GROUP");
    let interns = Arc::new(tt.interns);

    let foreign_def = |local_hash: u64| DefinitionId {
        crate_id: 0,
        local_hash,
    };

    // 1. Nightly rustc `hashbrown`-style allocation/deallocation:
    //    `RCallee::Foreign` v0-mangled `___rust_alloc` with `CallSemantic::RawParts`,
    //    `___rust_realloc` and `___rust_dealloc` with `CallSemantic::Ordinary`, plus static byte
    //    table W1 source (`MixedStraddling` + `scalar_only_raw_alloc == true`, NOT `OpaqueExternal`).
    let alloc_fn_id = mk_item_id(110);
    let cond = ValueId::new(0);
    let sz = ValueId::new(1);
    let al = ValueId::new(2);
    let raw = ValueId::new(3);
    let new_sz = ValueId::new(4);
    let re = ValueId::new(5);
    let stat = ValueId::new(6);
    let phi = ValueId::new(7);
    let byte_val = ValueId::new(8);
    let f_alloc = mk_func(
        alloc_fn_id,
        vec![tt.usize_ty],
        tt.u8_ty,
        vec![
            val_def(tt.usize_ty),
            val_def(tt.usize_ty),
            val_def(tt.usize_ty),
            val_def(tt.ptr_u8),
            val_def(tt.usize_ty),
            val_def(tt.ptr_u8),
            val_def(tt.ptr_u8),
            val_def(tt.ptr_u8),
            val_def(tt.u8_ty),
        ],
        Vec::new(),
        vec![
            RBlock {
                params: vec![cond],
                plain_ops: vec![
                    mk_op(
                        OpKind::Const(ConstTree::Scalar {
                            bits: 32,
                            width: IntWidth::W32,
                        }),
                        Some(sz),
                    ),
                    mk_op(
                        OpKind::Const(ConstTree::Scalar {
                            bits: 8,
                            width: IntWidth::W32,
                        }),
                        Some(al),
                    ),
                    mk_op(
                        OpKind::Const(ConstTree::Scalar {
                            bits: 64,
                            width: IntWidth::W32,
                        }),
                        Some(new_sz),
                    ),
                ],
                term: RTerm::Switch {
                    scrut: cond,
                    scrut_ty: tt.usize_ty,
                    cases: vec![SwitchCase {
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
                plain_ops: vec![
                    mk_op(
                        OpKind::Call {
                            callee: RCallee::Foreign {
                                definition: foreign_def(1),
                                symbol: s_alloc,
                            },
                            args: vec![sz, al],
                            track_caller: CallerLocation::None,
                            semantic: CallSemantic::RawParts,
                        },
                        Some(raw),
                    ),
                    mk_op(
                        OpKind::Call {
                            callee: RCallee::Foreign {
                                definition: foreign_def(2),
                                symbol: s_realloc,
                            },
                            args: vec![raw, sz, al, new_sz],
                            track_caller: CallerLocation::None,
                            semantic: CallSemantic::Ordinary,
                        },
                        Some(re),
                    ),
                ],
                term: RTerm::Goto(BlockTarget {
                    block: RBlockId::new(3),
                    args: vec![re],
                }),
            },
            RBlock {
                params: Vec::new(),
                plain_ops: vec![mk_op(
                    OpKind::Const(ConstTree::Global {
                        target: GlobalReference::Static(StaticRef {
                            definition: DefinitionId {
                                crate_id: 1,
                                local_hash: 901,
                            },
                            link_name: s_empty_group,
                        }),
                        offset: 0,
                    }),
                    Some(stat),
                )],
                term: RTerm::Goto(BlockTarget {
                    block: RBlockId::new(3),
                    args: vec![stat],
                }),
            },
            RBlock {
                params: vec![phi],
                plain_ops: vec![
                    mk_op(OpKind::Deref(phi), Some(byte_val)),
                    mk_op(
                        OpKind::Call {
                            callee: RCallee::Foreign {
                                definition: foreign_def(3),
                                symbol: s_dealloc,
                            },
                            args: vec![phi, new_sz, al],
                            track_caller: CallerLocation::None,
                            semantic: CallSemantic::Ordinary,
                        },
                        None,
                    ),
                ],
                term: RTerm::Return(Some(byte_val)),
            },
        ],
    );

    // 2. Foreign v0-mangled `___rust_alloc_zeroed` with `CallSemantic::RawParts`.
    let zeroed_fn_id = mk_item_id(111);
    let z_sz = ValueId::new(0);
    let z_al = ValueId::new(1);
    let z_raw = ValueId::new(2);
    let z_val = ValueId::new(3);
    let f_zeroed = mk_func(
        zeroed_fn_id,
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
            params: vec![z_sz],
            plain_ops: vec![
                mk_op(
                    OpKind::Const(ConstTree::Scalar {
                        bits: 8,
                        width: IntWidth::W32,
                    }),
                    Some(z_al),
                ),
                mk_op(
                    OpKind::Call {
                        callee: RCallee::Foreign {
                            definition: foreign_def(4),
                            symbol: s_alloc_zeroed,
                        },
                        args: vec![z_sz, z_al],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::RawParts,
                    },
                    Some(z_raw),
                ),
                mk_op(OpKind::Deref(z_raw), Some(z_val)),
                mk_op(
                    OpKind::Call {
                        callee: RCallee::Foreign {
                            definition: foreign_def(3),
                            symbol: s_dealloc,
                        },
                        args: vec![z_raw, z_sz, z_al],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                    None,
                ),
            ],
            term: RTerm::Return(Some(z_val)),
        }],
    );

    // 3. Negative check: `___rust_alloc_error_handler` is NOT a raw allocator and must still
    //    taint pointer operands as `OpaqueExternal` (`scalar_only_raw_alloc == false`).
    let err_fn_id = mk_item_id(112);
    let e_sz = ValueId::new(0);
    let e_al = ValueId::new(1);
    let e_raw = ValueId::new(2);
    let f_err = mk_func(
        err_fn_id,
        vec![tt.usize_ty],
        unit_ty,
        vec![
            val_def(tt.usize_ty),
            val_def(tt.usize_ty),
            val_def(tt.ptr_u8),
        ],
        Vec::new(),
        vec![RBlock {
            params: vec![e_sz],
            plain_ops: vec![
                mk_op(
                    OpKind::Const(ConstTree::Scalar {
                        bits: 8,
                        width: IntWidth::W32,
                    }),
                    Some(e_al),
                ),
                mk_op(
                    OpKind::Call {
                        callee: RCallee::Foreign {
                            definition: foreign_def(1),
                            symbol: s_alloc,
                        },
                        args: vec![e_sz, e_al],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::RawParts,
                    },
                    Some(e_raw),
                ),
                mk_op(
                    OpKind::Call {
                        callee: RCallee::Foreign {
                            definition: foreign_def(5),
                            symbol: s_err_handler,
                        },
                        args: vec![e_raw],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                    None,
                ),
            ],
            term: RTerm::Return(None),
        }],
    );

    let alloc_name = JsName::from("foreign_v0_alloc");
    let zeroed_name = JsName::from("foreign_v0_zeroed");
    let err_name = JsName::from("foreign_v0_err_escape");
    let mut items = BTreeMap::new();
    items.insert(
        alloc_name.clone(),
        make_item("foreign_v0_alloc", &f_alloc, &interns),
    );
    items.insert(
        zeroed_name.clone(),
        make_item("foreign_v0_zeroed", &f_zeroed, &interns),
    );
    items.insert(
        err_name.clone(),
        make_item("foreign_v0_err_escape", &f_err, &interns),
    );
    let mut funcs: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::new();
    funcs.insert(alloc_name.clone(), Ok(f_alloc.clone()));
    funcs.insert(zeroed_name.clone(), Ok(f_zeroed.clone()));
    funcs.insert(err_name, Ok(f_err));

    let reach: BTreeSet<JsName> = items.keys().cloned().collect();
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
        &reach,
        &BTreeSet::new(),
        &PtrSkipContext::baseline(),
        config,
    );

    let alloc_site = PtrNode::AllocSite {
        item: alloc_fn_id,
        block: 1,
        op_idx: 0,
    };
    let alloc_cid = plan
        .component_of(&alloc_site)
        .expect("v0-mangled Foreign ___rust_alloc must register AllocSite");
    assert_ne!(
        alloc_cid, plan.opaque_component,
        "v0-mangled Foreign ___rust_alloc / ___rust_dealloc must NOT be tainted OpaqueExternal"
    );
    let alloc_s = plan.components[alloc_cid];
    assert!(alloc_s.may_be_raw_alloc);
    assert!(
        alloc_s.scalar_only_raw_alloc,
        "numeric v0-mangled Foreign ___rust_alloc + ___rust_dealloc must get scalar_only_raw_alloc"
    );

    let zeroed_site = PtrNode::AllocSite {
        item: zeroed_fn_id,
        block: 0,
        op_idx: 1,
    };
    let zeroed_cid = plan
        .component_of(&zeroed_site)
        .expect("v0-mangled Foreign ___rust_alloc_zeroed must register AllocSite");
    assert_ne!(zeroed_cid, plan.opaque_component);
    assert!(plan.components[zeroed_cid].may_be_raw_alloc);
    assert!(plan.components[zeroed_cid].scalar_only_raw_alloc);

    let err_site = PtrNode::AllocSite {
        item: err_fn_id,
        block: 0,
        op_idx: 1,
    };
    let err_cid = plan.component_of(&err_site).expect("err alloc site");
    assert_eq!(
        err_cid, plan.opaque_component,
        "___rust_alloc_error_handler must remain opaque and fail closed"
    );
    assert!(!plan.components[err_cid].scalar_only_raw_alloc);

    let mut heap = HeapPlan::default();
    verify_ptr_world_plan(&plan, &items, &funcs, &reach, &heap)
        .expect("v0-mangled Foreign raw alloc plan must pass static witness verification");

    // End-to-end Phase-C lowering: `RCallee::Foreign` v0-mangled `___rust_alloc` /
    // `___rust_alloc_zeroed` must emit `__rt.alloc_raw_u8` / `__rt.alloc_raw_u8_zeroed`.
    heap.set_ptr_world(plan);
    let opts = Opts::default();
    let item_index = ItemIndex::default();
    let drop_glue = DropGlueIndex::default();
    let vtables = VtableIndex::default();
    let lower_one = |name: &JsName, f: Func| -> String {
        let item = &items[name];
        let body = item.jir.body_ref().expect("body");
        let verified = f
            .into_verified_with_interns::<PreAbi>(&interns)
            .expect("valid test SSA");
        let plans = WholeProgramPlans {
            items: &item_index,
            drop_glue: &drop_glue,
            vtables: &vtables,
            heap: &heap,
            ..WholeProgramPlans::default()
        };
        let input = LowerInput {
            name,
            summary: item.jir.summary().expect("summary"),
            body,
            origins: None,
            origin_object: None,
            interns: &interns,
            table: &interns.types,
            opts: &opts,
            plans: &plans,
            call_retargets: EMPTY_CALL_RETARGETS,
            str_repr: StrWireRepr::Bytes,
            ascii: None,
        };
        let lowered = lower_func_probe(&input, &verified).expect("lower ok");
        jsast::stmt_to_string(&lowered.decl)
    };

    let alloc_js = lower_one(&alloc_name, f_alloc);
    assert!(
        alloc_js.contains("__rt.alloc_raw_u8("),
        "v0-mangled Foreign ___rust_alloc must lower to __rt.alloc_raw_u8:\n{alloc_js}"
    );
    let zeroed_js = lower_one(&zeroed_name, f_zeroed);
    assert!(
        zeroed_js.contains("__rt.alloc_raw_u8_zeroed("),
        "v0-mangled Foreign ___rust_alloc_zeroed must lower to __rt.alloc_raw_u8_zeroed:\n{zeroed_js}"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies generic AdtField isolation, cross-crate ThinLTO same-instantiation unification, and taint soundness"
)]
fn adt_field_isolates_distinct_generic_instantiations_and_unifies_same_instantiation() {
    let result_def = DefinitionId {
        crate_id: 2,
        local_hash: 500,
    };

    // Crate A interns: holds `Result<*mut u8, *mut u8>` and `Result<&mut DirtyStruct, *mut u8>`
    // (2-pointer-field enums so `AdtField` with `type_hash` is exercised rather than the
    // single-pointer-field enum value-flow fast path).
    let mut tt_a = build_test_types();
    let ref_dirty_a = TypeId(200);
    let res_ptr_u8_a = TypeId(201);
    let res_ref_dirty_a = TypeId(202);
    tt_a.interns
        .types
        .insert(ref_desc(ref_dirty_a.0, tt_a.dirty_struct_ty));
    let res_ptr_desc_a = make_result_enum_desc(
        res_ptr_u8_a.0,
        result_def,
        &mut tt_a.interns,
        tt_a.ptr_u8,
        tt_a.ptr_u8,
    );
    let res_dirty_desc_a = make_result_enum_desc(
        res_ref_dirty_a.0,
        result_def,
        &mut tt_a.interns,
        ref_dirty_a,
        tt_a.ptr_u8,
    );
    tt_a.interns.types.insert(res_ptr_desc_a);
    tt_a.interns.types.insert(res_dirty_desc_a);
    let s_alloc_a = tt_a
        .interns
        .intern_str("_RNvCs4s8WHiLhFPb_7___rustc12___rust_alloc");
    let s_foreign_escape = tt_a.interns.intern_str("js_opaque_sink");
    let interns_a = Arc::new(tt_a.interns);

    // Crate B interns (completely different `TypeId` numbering!) for cross-crate ThinLTO parity:
    // holds `Result<*mut u8, ()>`, `&mut Result<*mut u8, ()>`, `bool`, and `*mut bool`.
    let mut interns_b = Interns::default();
    let u8_b = TypeId(8001);
    let usize_b = TypeId(8002);
    let unit_b = TypeId(8003);
    let ptr_u8_b = TypeId(8004);
    let res_ptr_u8_b = TypeId(8005);
    let ref_res_ptr_u8_b = TypeId(8006);
    let bool_b = TypeId(8007);
    let ptr_bool_b = TypeId(8008);
    interns_b.types.insert(make_desc(
        u8_b.0,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W8,
        },
        1,
        false,
    ));
    interns_b.types.insert(make_desc(
        usize_b.0,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        4,
        false,
    ));
    interns_b
        .types
        .insert(make_desc(unit_b.0, TypeKind::Tuple(Vec::new()), 0, false));
    interns_b.types.insert(ptr_desc(ptr_u8_b.0, u8_b));
    let res_ptr_desc_b = make_result_enum_desc(
        res_ptr_u8_b.0,
        result_def,
        &mut interns_b,
        ptr_u8_b,
        ptr_u8_b,
    );
    interns_b.types.insert(res_ptr_desc_b);
    interns_b
        .types
        .insert(ref_desc(ref_res_ptr_u8_b.0, res_ptr_u8_b));
    interns_b
        .types
        .insert(make_desc(bool_b.0, TypeKind::Bool, 1, false));
    interns_b.types.insert(ptr_desc(ptr_bool_b.0, bool_b));
    let s_dealloc_b = interns_b.intern_str("_RNvCs4s8WHiLhFPb_7___rustc14___rust_dealloc");
    let interns_b = Arc::new(interns_b);

    // Function 1 (Crate A): allocates raw u8 buffer and wraps it in `Result::<*mut u8, ()>::Ok`.
    let alloc_res_id = mk_item_id(120);
    let ar_sz = ValueId::new(0);
    let ar_al = ValueId::new(1);
    let ar_raw = ValueId::new(2);
    let ar_ok = ValueId::new(3);
    let f_alloc_res = mk_func(
        alloc_res_id,
        vec![tt_a.usize_ty],
        res_ptr_u8_a,
        vec![
            val_def(tt_a.usize_ty),
            val_def(tt_a.usize_ty),
            val_def(tt_a.ptr_u8),
            val_def(res_ptr_u8_a),
        ],
        Vec::new(),
        vec![RBlock {
            params: vec![ar_sz],
            plain_ops: vec![
                mk_op(
                    OpKind::Const(ConstTree::Scalar {
                        bits: 8,
                        width: IntWidth::W32,
                    }),
                    Some(ar_al),
                ),
                mk_op(
                    OpKind::Call {
                        callee: RCallee::Foreign {
                            definition: DefinitionId {
                                crate_id: 0,
                                local_hash: 1,
                            },
                            symbol: s_alloc_a,
                        },
                        args: vec![ar_sz, ar_al],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::RawParts,
                    },
                    Some(ar_raw),
                ),
                mk_op(
                    OpKind::Aggregate {
                        ty: res_ptr_u8_a,
                        variant: 0,
                        active_field: None,
                        fields: vec![ar_raw],
                    },
                    Some(ar_ok),
                ),
            ],
            term: RTerm::Return(Some(ar_ok)),
        }],
    );

    // Function 2 (Crate A): unrelated `Result::<&mut DirtyStruct, ()>::Ok` (World-1 object +
    // opaque external escape) sharing the exact same `Result` `DefinitionId`!
    let dirty_res_id = mk_item_id(121);
    let dr_cell = mires_jir_ssa::repr::CellId::new(0);
    let dr_ref = ValueId::new(0);
    let dr_ok = ValueId::new(1);
    let dr_ext = ValueId::new(2);
    let dr_val = ValueId::new(3);
    let f_dirty_res = mk_func(
        dirty_res_id,
        Vec::new(),
        tt_a.dirty_struct_ty,
        vec![
            val_def(ref_dirty_a),
            val_def(res_ref_dirty_a),
            val_def(ref_dirty_a),
            val_def(tt_a.dirty_struct_ty),
        ],
        vec![CellDef {
            ty: tt_a.dirty_struct_ty,
            boxed: true,
            preserve_identity: false,
            origin: OriginId(0),
        }],
        vec![RBlock {
            params: Vec::new(),
            plain_ops: vec![
                mk_op(OpKind::CellAlloc(dr_cell), None),
                mk_op(
                    OpKind::BorrowView {
                        root: Root::Cell(dr_cell),
                        path: Vec::new(),
                        mutable: true,
                    },
                    Some(dr_ref),
                ),
                mk_op(
                    OpKind::Aggregate {
                        ty: res_ref_dirty_a,
                        variant: 0,
                        active_field: None,
                        fields: vec![dr_ref],
                    },
                    Some(dr_ok),
                ),
                mk_op(
                    OpKind::Field {
                        base: dr_ok,
                        variant: Some(0),
                        field: 0,
                    },
                    Some(dr_ext),
                ),
                mk_op(OpKind::Deref(dr_ext), Some(dr_val)),
                mk_op(
                    OpKind::Call {
                        callee: RCallee::Foreign {
                            definition: DefinitionId {
                                crate_id: 0,
                                local_hash: 77,
                            },
                            symbol: s_foreign_escape,
                        },
                        args: vec![dr_ext],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                    None,
                ),
            ],
            term: RTerm::Return(Some(dr_val)),
        }],
    );

    // Function 3 (Crate B, different `TypeId`s!): extracts `Result::<*mut u8, ()>::Ok.0`, reads u8,
    // and passes to v0-mangled `___rust_dealloc`. Must unify with `f_alloc_res` across crates!
    let use_res_id = mk_item_id(122);
    let ur_res = ValueId::new(0);
    let ur_sz = ValueId::new(1);
    let ur_al = ValueId::new(2);
    let ur_ptr = ValueId::new(3);
    let ur_b = ValueId::new(4);
    let f_use_res = mk_func(
        use_res_id,
        vec![res_ptr_u8_b, usize_b],
        u8_b,
        vec![
            val_def(res_ptr_u8_b),
            val_def(usize_b),
            val_def(usize_b),
            val_def(ptr_u8_b),
            val_def(u8_b),
        ],
        Vec::new(),
        vec![RBlock {
            params: vec![ur_res, ur_sz],
            plain_ops: vec![
                mk_op(
                    OpKind::Const(ConstTree::Scalar {
                        bits: 8,
                        width: IntWidth::W32,
                    }),
                    Some(ur_al),
                ),
                mk_op(
                    OpKind::Field {
                        base: ur_res,
                        variant: Some(0),
                        field: 0,
                    },
                    Some(ur_ptr),
                ),
                mk_op(OpKind::Deref(ur_ptr), Some(ur_b)),
                mk_op(
                    OpKind::Call {
                        callee: RCallee::Foreign {
                            definition: DefinitionId {
                                crate_id: 0,
                                local_hash: 3,
                            },
                            symbol: s_dealloc_b,
                        },
                        args: vec![ur_ptr, ur_sz, ur_al],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                    None,
                ),
            ],
            term: RTerm::Return(Some(ur_b)),
        }],
    );

    // Function 4 (Crate B): projects `&mut Result<*mut u8, ()>` via `RawView`
    // `[Deref, Downcast(0), Field(0)]` and loads `*mut u8`, unifying with the same `AdtField`!
    let use_ref_id = mk_item_id(123);
    let rf_res = ValueId::new(0);
    let rf_slot = ValueId::new(1);
    let rf_ptr = ValueId::new(2);
    let rf_b = ValueId::new(3);
    let ptr_ptr_u8_b = TypeId(8009);
    let mut interns_b_ext = (*interns_b).clone();
    interns_b_ext
        .types
        .insert(ptr_desc(ptr_ptr_u8_b.0, ptr_u8_b));
    let interns_b = Arc::new(interns_b_ext);
    let f_use_ref = mk_func(
        use_ref_id,
        vec![ref_res_ptr_u8_b],
        u8_b,
        vec![
            val_def(ref_res_ptr_u8_b),
            val_def(ptr_ptr_u8_b),
            val_def(ptr_u8_b),
            val_def(u8_b),
        ],
        Vec::new(),
        vec![RBlock {
            params: vec![rf_res],
            plain_ops: vec![
                mk_op(
                    OpKind::RawView {
                        root: Root::Value(rf_res),
                        path: vec![
                            Proj::Deref,
                            Proj::Downcast { variant: 0 },
                            Proj::Field {
                                field: 0,
                                ty: ptr_u8_b,
                            },
                        ],
                        mutable: true,
                    },
                    Some(rf_slot),
                ),
                mk_op(OpKind::Deref(rf_slot), Some(rf_ptr)),
                mk_op(OpKind::Deref(rf_ptr), Some(rf_b)),
            ],
            term: RTerm::Return(Some(rf_b)),
        }],
    );

    let mut items = BTreeMap::new();
    items.insert(
        JsName::from("alloc_res"),
        make_item("alloc_res", &f_alloc_res, &interns_a),
    );
    items.insert(
        JsName::from("dirty_res"),
        make_item("dirty_res", &f_dirty_res, &interns_a),
    );
    items.insert(
        JsName::from("use_res"),
        make_item("use_res", &f_use_res, &interns_b),
    );
    items.insert(
        JsName::from("use_ref"),
        make_item("use_ref", &f_use_ref, &interns_b),
    );
    let mut funcs: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::new();
    funcs.insert(JsName::from("alloc_res"), Ok(f_alloc_res));
    funcs.insert(JsName::from("dirty_res"), Ok(f_dirty_res));
    funcs.insert(JsName::from("use_res"), Ok(f_use_res));
    funcs.insert(JsName::from("use_ref"), Ok(f_use_ref.clone()));

    let all_reach: BTreeSet<JsName> = items.keys().cloned().collect();
    let part_a: BTreeSet<JsName> = [JsName::from("alloc_res"), JsName::from("dirty_res")]
        .into_iter()
        .collect();
    let part_b: BTreeSet<JsName> = [JsName::from("use_res"), JsName::from("use_ref")]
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
    // ThinLTO wire round-trip across separate partitions with different `TypeId` tables.
    let sum_a = extract_partition_ptr_world(&items, &funcs, &part_a, &BTreeSet::new(), &skip);
    let sum_b = extract_partition_ptr_world(&items, &funcs, &part_b, &BTreeSet::new(), &skip);
    let dec_a = PtrWorldPartitionSummary::from_wire_bytes(&sum_a.to_wire_bytes())
        .expect("decode partition A summary with AdtField type_hash");
    let dec_b = PtrWorldPartitionSummary::from_wire_bytes(&sum_b.to_wire_bytes())
        .expect("decode partition B summary with AdtField type_hash");
    let thin_plan = solve_ptr_world(
        &PtrWorldPartitionSummary::merge_all([&dec_a, &dec_b]),
        config,
    );
    assert_eq!(
        mono_plan, thin_plan,
        "ThinLTO merge with AdtField type_hash must match monolithic solve bit-for-bit"
    );

    let alloc_site = PtrNode::AllocSite {
        item: alloc_res_id,
        block: 0,
        op_idx: 1,
    };
    let dealloc_site = PtrNode::AllocSite {
        item: use_res_id,
        block: 0,
        op_idx: 3,
    };
    let alloc_cid = thin_plan
        .component_of(&alloc_site)
        .expect("alloc_res AllocSite");
    let dealloc_cid = thin_plan
        .component_of(&dealloc_site)
        .expect("use_res Dealloc AllocSite");
    assert_eq!(
        alloc_cid, dealloc_cid,
        "same Result<*mut u8, ()>::Ok.0 instantiation across crates must unify"
    );
    assert_ne!(
        alloc_cid, thin_plan.opaque_component,
        "Result<&mut DirtyStruct, ()>::Ok.0 opaque taint must NOT leak into Result<*mut u8, ()>"
    );
    assert!(
        thin_plan.components[alloc_cid].scalar_only_raw_alloc,
        "isolated Result<*mut u8, ()> raw scalar alloc must keep scalar_only_raw_alloc = true"
    );

    let dirty_field_node =
        super::graph::field_node_for_type(&interns_a.types, res_ref_dirty_a, Some(0), 0)
            .expect("dirty Result AdtField");
    let ptr_field_node_a =
        super::graph::field_node_for_type(&interns_a.types, res_ptr_u8_a, Some(0), 0)
            .expect("ptr Result AdtField A");
    let ptr_field_node_b =
        super::graph::field_node_for_type(&interns_b.types, res_ptr_u8_b, Some(0), 0)
            .expect("ptr Result AdtField B");
    assert_eq!(
        ptr_field_node_a, ptr_field_node_b,
        "cross-crate Result<*mut u8, ()>::Ok.0 must hash identically despite distinct TypeIds"
    );
    assert_ne!(
        ptr_field_node_a, dirty_field_node,
        "Result<*mut u8, ()> and Result<&mut DirtyStruct, ()> must have distinct AdtField nodes"
    );
    assert_eq!(
        thin_plan.component_of(&dirty_field_node),
        Some(thin_plan.opaque_component)
    );
    assert_eq!(thin_plan.component_of(&ptr_field_node_a), Some(alloc_cid));

    let heap = HeapPlan::default();
    // Phase-C resolution in `use_ref` (via `RawView` `[Deref, Downcast(0), Field(0)]`) must see
    // the unified `may_be_raw_alloc` + `scalar_only_raw_alloc` summary on `rf_ptr`.
    let resolved_ref = thin_plan.resolve_func(use_ref_id, &f_use_ref, &interns_b, &items, &heap);
    assert!(resolved_ref.summary_of(rf_ptr).may_be_raw_alloc);
    assert!(resolved_ref.summary_of(rf_ptr).scalar_only_raw_alloc);

    verify_ptr_world_plan(&thin_plan, &items, &funcs, &all_reach, &heap)
        .expect("isolated generic Result plan must pass static witness verification");

    // Soundness check: a consumer in Crate B accessing the SAME instantiation `Result<*mut u8, ()>`
    // and dereferencing as `bool` MUST unify with `alloc_res` and disable `scalar_only_raw_alloc`!
    let taint_same_id = mk_item_id(124);
    let ts_res = ValueId::new(0);
    let ts_ptr = ValueId::new(1);
    let ts_pbool = ValueId::new(2);
    let ts_b = ValueId::new(3);
    let f_taint_same = mk_func(
        taint_same_id,
        vec![res_ptr_u8_b],
        bool_b,
        vec![
            val_def(res_ptr_u8_b),
            val_def(ptr_u8_b),
            val_def(ptr_bool_b),
            val_def(bool_b),
        ],
        Vec::new(),
        vec![RBlock {
            params: vec![ts_res],
            plain_ops: vec![
                mk_op(
                    OpKind::Field {
                        base: ts_res,
                        variant: Some(0),
                        field: 0,
                    },
                    Some(ts_ptr),
                ),
                mk_op(
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ts_ptr,
                        from: ptr_u8_b,
                        to: ptr_bool_b,
                    },
                    Some(ts_pbool),
                ),
                mk_op(OpKind::Deref(ts_pbool), Some(ts_b)),
            ],
            term: RTerm::Return(Some(ts_b)),
        }],
    );

    items.insert(
        JsName::from("taint_same"),
        make_item("taint_same", &f_taint_same, &interns_b),
    );
    funcs.insert(JsName::from("taint_same"), Ok(f_taint_same));
    let all_reach_tainted: BTreeSet<JsName> = items.keys().cloned().collect();
    let tainted_plan = analyze_ptr_world(
        &items,
        &funcs,
        &all_reach_tainted,
        &BTreeSet::new(),
        &skip,
        config,
    );
    let tainted_alloc = tainted_plan
        .node_summary(&alloc_site)
        .expect("tainted alloc_res AllocSite");
    assert!(tainted_alloc.may_be_raw_alloc);
    assert!(
        !tainted_alloc.scalar_only_raw_alloc,
        "non-numeric deref on SAME Result<*mut u8, ()> instantiation must propagate and fail closed"
    );
    verify_ptr_world_plan(&tainted_plan, &items, &funcs, &all_reach_tainted, &heap)
        .expect("same-instantiation tainted plan must pass static witness verification");
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "covers single-pointer-field tuple call-site isolation, ThinLTO parity, witness check, and Phase-C alloc_raw_u8 lowering"
)]
fn single_ptr_field_tuple_isolates_unrelated_call_sites_and_tracks_field_flow() {
    let mut tt = build_test_types();
    let tup_ref_u32 = TypeId(220);
    let bool_ty = TypeId(221);
    let ptr_bool = TypeId(222);
    tt.interns.types.insert(make_desc(
        tup_ref_u32.0,
        TypeKind::Tuple(vec![tt.ref_u32]),
        4,
        false,
    ));
    tt.interns
        .types
        .insert(make_desc(bool_ty.0, TypeKind::Bool, 1, false));
    tt.interns.types.insert(ptr_desc(ptr_bool.0, bool_ty));

    let s_alloc = tt
        .interns
        .intern_str("_RNvCs4s8WHiLhFPb_7___rustc12___rust_alloc");
    let s_empty_group = tt.interns.intern_str("EMPTY_GROUP");
    let s_eq_call = tt.interns.intern_str("hashbrown_eq_call");
    let s_clone_call = tt.interns.intern_str("unrelated_clone_call");
    let interns = Arc::new(tt.interns);

    let foreign_alloc = RCallee::Foreign {
        definition: DefinitionId {
            crate_id: 0,
            local_hash: 401,
        },
        symbol: s_alloc,
    };

    // 1. `hashbrown_eq_call(args: (&u32,)) -> u32`: extracts `Field(args, 0)` and derefs `u32`.
    let eq_id = mk_item_id(130);
    let eq_arg = ValueId::new(0);
    let eq_ref = ValueId::new(1);
    let eq_val = ValueId::new(2);
    let f_eq = mk_func(
        eq_id,
        vec![tup_ref_u32],
        tt.u32_ty,
        vec![
            val_def(tup_ref_u32),
            val_def(tt.ref_u32),
            val_def(tt.u32_ty),
        ],
        Vec::new(),
        vec![RBlock {
            params: vec![eq_arg],
            plain_ops: vec![
                mk_op(
                    OpKind::Field {
                        base: eq_arg,
                        variant: None,
                        field: 0,
                    },
                    Some(eq_ref),
                ),
                mk_op(OpKind::Deref(eq_ref), Some(eq_val)),
            ],
            term: RTerm::Return(Some(eq_val)),
        }],
    );

    // 2. `hashbrown_alloc_and_find(cond: usize) -> u32`:
    //    allocates raw memory (MixedStraddling via static W1 byte table), casts `*mut u8 -> &u32`,
    //    packs into 1-tuple `(&u32,)` and calls `hashbrown_eq_call`.
    let alloc_find_id = mk_item_id(131);
    let af_cond = ValueId::new(0);
    let af_sz = ValueId::new(1);
    let af_al = ValueId::new(2);
    let af_raw = ValueId::new(3);
    let af_stat = ValueId::new(4);
    let af_phi = ValueId::new(5);
    let af_ref = ValueId::new(6);
    let af_tup = ValueId::new(7);
    let af_out = ValueId::new(8);
    let f_alloc_find = mk_func(
        alloc_find_id,
        vec![tt.usize_ty],
        tt.u32_ty,
        vec![
            val_def(tt.usize_ty),
            val_def(tt.usize_ty),
            val_def(tt.usize_ty),
            val_def(tt.ptr_u8),
            val_def(tt.ptr_u8),
            val_def(tt.ptr_u8),
            val_def(tt.ref_u32),
            val_def(tup_ref_u32),
            val_def(tt.u32_ty),
        ],
        Vec::new(),
        vec![
            RBlock {
                params: vec![af_cond],
                plain_ops: vec![
                    mk_op(
                        OpKind::Const(ConstTree::Scalar {
                            bits: 64,
                            width: IntWidth::W32,
                        }),
                        Some(af_sz),
                    ),
                    mk_op(
                        OpKind::Const(ConstTree::Scalar {
                            bits: 8,
                            width: IntWidth::W32,
                        }),
                        Some(af_al),
                    ),
                ],
                term: RTerm::Switch {
                    scrut: af_cond,
                    scrut_ty: tt.usize_ty,
                    cases: vec![SwitchCase {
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
                        callee: foreign_alloc,
                        args: vec![af_sz, af_al],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                    Some(af_raw),
                )],
                term: RTerm::Goto(BlockTarget {
                    block: RBlockId::new(3),
                    args: vec![af_raw],
                }),
            },
            RBlock {
                params: Vec::new(),
                plain_ops: vec![mk_op(
                    OpKind::Const(ConstTree::Global {
                        target: GlobalReference::Static(StaticRef {
                            definition: DefinitionId {
                                crate_id: 1,
                                local_hash: 930,
                            },
                            link_name: s_empty_group,
                        }),
                        offset: 0,
                    }),
                    Some(af_stat),
                )],
                term: RTerm::Goto(BlockTarget {
                    block: RBlockId::new(3),
                    args: vec![af_stat],
                }),
            },
            RBlock {
                params: vec![af_phi],
                plain_ops: vec![
                    mk_op(
                        OpKind::Cast {
                            kind: CastKind::PtrToPtr,
                            v: af_phi,
                            from: tt.ptr_u8,
                            to: tt.ref_u32,
                        },
                        Some(af_ref),
                    ),
                    mk_op(
                        OpKind::Aggregate {
                            ty: tup_ref_u32,
                            variant: 0,
                            fields: vec![af_ref],
                            active_field: None,
                        },
                        Some(af_tup),
                    ),
                    mk_op(
                        OpKind::Call {
                            callee: RCallee::Direct {
                                item: eq_id,
                                link_name: s_eq_call,
                            },
                            args: vec![af_tup],
                            track_caller: CallerLocation::None,
                            semantic: CallSemantic::Ordinary,
                        },
                        Some(af_out),
                    ),
                ],
                term: RTerm::Return(Some(af_out)),
            },
        ],
    );

    // 3. `unrelated_clone_call(args: (&u32,)) -> u32`: completely unrelated FnOnce-style callee
    //    taking the EXACT SAME 1-tuple type `(&u32,)` (from a World-1 struct field borrow).
    let clone_id = mk_item_id(132);
    let cl_arg = ValueId::new(0);
    let cl_ref = ValueId::new(1);
    let cl_val = ValueId::new(2);
    let f_clone = mk_func(
        clone_id,
        vec![tup_ref_u32],
        tt.u32_ty,
        vec![
            val_def(tup_ref_u32),
            val_def(tt.ref_u32),
            val_def(tt.u32_ty),
        ],
        Vec::new(),
        vec![RBlock {
            params: vec![cl_arg],
            plain_ops: vec![
                mk_op(
                    OpKind::Field {
                        base: cl_arg,
                        variant: None,
                        field: 0,
                    },
                    Some(cl_ref),
                ),
                mk_op(OpKind::Deref(cl_ref), Some(cl_val)),
            ],
            term: RTerm::Return(Some(cl_val)),
        }],
    );

    // 4. `unrelated_struct_borrow(s: *mut DirtyStruct) -> u32`:
    //    borrows `&(*s).0` (`path.len() > 1`, setting `has_non_numeric_raw_u8_pointee = true` and
    //    unioning with `s`), packs into `(&u32,)`, and calls `unrelated_clone_call`.
    let struct_borrow_id = mk_item_id(133);
    let sb_s = ValueId::new(0);
    let sb_field_ref = ValueId::new(1);
    let sb_tup = ValueId::new(2);
    let sb_out = ValueId::new(3);
    let f_struct_borrow = mk_func(
        struct_borrow_id,
        vec![tt.ptr_dirty_struct],
        tt.u32_ty,
        vec![
            val_def(tt.ptr_dirty_struct),
            val_def(tt.ref_u32),
            val_def(tup_ref_u32),
            val_def(tt.u32_ty),
        ],
        Vec::new(),
        vec![RBlock {
            params: vec![sb_s],
            plain_ops: vec![
                mk_op(
                    OpKind::BorrowView {
                        root: Root::Value(sb_s),
                        path: vec![
                            Proj::Deref,
                            Proj::Field {
                                field: 0,
                                ty: tt.u32_ty,
                            },
                        ],
                        mutable: false,
                    },
                    Some(sb_field_ref),
                ),
                mk_op(
                    OpKind::Aggregate {
                        ty: tup_ref_u32,
                        variant: 0,
                        fields: vec![sb_field_ref],
                        active_field: None,
                    },
                    Some(sb_tup),
                ),
                mk_op(
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: clone_id,
                            link_name: s_clone_call,
                        },
                        args: vec![sb_tup],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                    Some(sb_out),
                ),
            ],
            term: RTerm::Return(Some(sb_out)),
        }],
    );

    let mut items = BTreeMap::new();
    let mut funcs = BTreeMap::new();
    for (name, f) in [
        ("hashbrown_eq_call", f_eq),
        ("hashbrown_alloc_and_find", f_alloc_find),
        ("unrelated_clone_call", f_clone),
        ("unrelated_struct_borrow", f_struct_borrow),
    ] {
        items.insert(JsName::from(name), make_item(name, &f, &interns));
        funcs.insert(JsName::from(name), Ok(f));
    }

    let all_reach: BTreeSet<JsName> = items.keys().cloned().collect();
    let skip = PtrSkipContext::baseline();
    let config = PtrWorldSolveConfig::from_modes(
        true,
        true,
        World2Mode::Active { all_raw: false },
        ByteViewMode::RawByteDerefs,
        true,
        false,
    );

    // Monolithic vs ThinLTO wire round-trip parity.
    let mono_plan = analyze_ptr_world(&items, &funcs, &all_reach, &BTreeSet::new(), &skip, config);
    let part_a: BTreeSet<JsName> = ["hashbrown_eq_call", "hashbrown_alloc_and_find"]
        .into_iter()
        .map(JsName::from)
        .collect();
    let part_b: BTreeSet<JsName> = ["unrelated_clone_call", "unrelated_struct_borrow"]
        .into_iter()
        .map(JsName::from)
        .collect();
    let sum_a = extract_partition_ptr_world(&items, &funcs, &part_a, &BTreeSet::new(), &skip);
    let sum_b = extract_partition_ptr_world(&items, &funcs, &part_b, &BTreeSet::new(), &skip);
    let mut merged = PtrWorldPartitionSummary::from_wire_bytes(&sum_a.to_wire_bytes())
        .expect("part_a wire round-trip");
    merged.merge(
        &PtrWorldPartitionSummary::from_wire_bytes(&sum_b.to_wire_bytes())
            .expect("part_b wire round-trip"),
    );
    let thin_plan = solve_ptr_world(&merged, config);
    assert_eq!(mono_plan, thin_plan);

    let alloc_site = PtrNode::AllocSite {
        item: alloc_find_id,
        block: 1,
        op_idx: 0,
    };
    let alloc_cid = thin_plan
        .component_of(&alloc_site)
        .expect("hashbrown_alloc_and_find AllocSite");
    let eq_param_cid = thin_plan
        .component_of(&PtrNode::FnParam {
            item: eq_id,
            param_idx: 0,
        })
        .expect("hashbrown_eq_call param 0");
    let clone_param_cid = thin_plan
        .component_of(&PtrNode::FnParam {
            item: clone_id,
            param_idx: 0,
        })
        .expect("unrelated_clone_call param 0");

    assert_eq!(
        alloc_cid, eq_param_cid,
        "1-tuple (&u32,) must still connect caller raw alloc to its own callee's FnParam"
    );
    assert_ne!(
        alloc_cid, clone_param_cid,
        "unrelated 1-tuple (&u32,) call sites must NOT merge through a global AnonField"
    );
    let alloc_s = thin_plan.components[alloc_cid];
    assert!(matches!(
        alloc_s.world,
        PtrWorldKind::MixedStraddling { .. }
    ));
    assert!(
        alloc_s.scalar_only_raw_alloc,
        "raw numeric alloc passed via 1-tuple (&u32,) must keep scalar_only_raw_alloc = true: {alloc_s:?}"
    );

    let mut heap = HeapPlan::default();
    verify_ptr_world_plan(&thin_plan, &items, &funcs, &all_reach, &heap)
        .expect("single-ptr-field tuple plan must pass static witness verification");

    // End-to-end Phase-C lowering check: `hashbrown_alloc_and_find` must emit `__rt.alloc_raw_u8`.
    heap.set_ptr_world(thin_plan);
    let opts = Opts::default();
    let item_index = ItemIndex::default();
    let drop_glue = DropGlueIndex::default();
    let vtables = VtableIndex::default();
    let af_name = JsName::from("hashbrown_alloc_and_find");
    let af_item = &items[&af_name];
    let af_body = af_item.jir.body_ref().expect("body");
    let f_af = funcs
        .remove(&af_name)
        .expect("hashbrown_alloc_and_find")
        .expect("ok func");
    let verified = f_af
        .into_verified_with_interns::<PreAbi>(&interns)
        .expect("valid test SSA");
    let plans = WholeProgramPlans {
        items: &item_index,
        drop_glue: &drop_glue,
        vtables: &vtables,
        heap: &heap,
        ..WholeProgramPlans::default()
    };
    let input = LowerInput {
        name: &af_name,
        summary: af_item.jir.summary().expect("summary"),
        body: af_body,
        origins: None,
        origin_object: None,
        interns: &interns,
        table: &interns.types,
        opts: &opts,
        plans: &plans,
        call_retargets: EMPTY_CALL_RETARGETS,
        str_repr: StrWireRepr::Bytes,
        ascii: None,
    };
    let lowered = lower_func_probe(&input, &verified)
        .expect("hashbrown_alloc_and_find lowering must succeed");
    let js = jsast::stmt_to_string(&lowered.decl);
    assert!(
        js.contains("__rt.alloc_raw_u8("),
        "single-ptr-field tuple isolated raw alloc must lower to __rt.alloc_raw_u8:\n{js}"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies 4 fail-closed propagation paths for single-pointer-field tuples plus witness rejection"
)]
fn single_ptr_field_tuple_fails_closed_on_callee_borrow_and_copy_taint() {
    let mut tt = build_test_types();
    let unit_ty = TypeId(9);
    let bool_ty = TypeId(230);
    let ptr_bool = TypeId(231);
    let tup_ptr_u8_usize = TypeId(232);
    let ref_tup = TypeId(233);
    let ptr_tup = TypeId(234);
    let ref_ptr_u8 = TypeId(235);
    tt.interns
        .types
        .insert(make_desc(bool_ty.0, TypeKind::Bool, 1, false));
    tt.interns.types.insert(ptr_desc(ptr_bool.0, bool_ty));
    tt.interns.types.insert(make_desc(
        tup_ptr_u8_usize.0,
        TypeKind::Tuple(vec![tt.ptr_u8, tt.usize_ty]),
        8,
        false,
    ));
    tt.interns
        .types
        .insert(ref_desc(ref_tup.0, tup_ptr_u8_usize));
    tt.interns
        .types
        .insert(ptr_desc(ptr_tup.0, tup_ptr_u8_usize));
    tt.interns.types.insert(ref_desc(ref_ptr_u8.0, tt.ptr_u8));

    let s_alloc = tt
        .interns
        .intern_str("_RNvCs4s8WHiLhFPb_7___rustc12___rust_alloc");
    let s_copy = tt.interns.intern_str("copy_nonoverlapping");
    let s_taint_callee = tt.interns.intern_str("taint_tuple_callee");
    let s_borrow_callee = tt.interns.intern_str("taint_ref_tuple_callee");
    let interns = Arc::new(tt.interns);

    let foreign_alloc = |lh: u64| RCallee::Foreign {
        definition: DefinitionId {
            crate_id: 0,
            local_hash: lh,
        },
        symbol: s_alloc,
    };

    // Case 1: Callee extracts `Field(args, 0)` from `(*mut u8, usize)` and derefs `*mut bool`.
    let callee1_id = mk_item_id(140);
    let f_callee1 = mk_func(
        callee1_id,
        vec![tup_ptr_u8_usize],
        bool_ty,
        vec![
            val_def(tup_ptr_u8_usize),
            val_def(tt.ptr_u8),
            val_def(ptr_bool),
            val_def(bool_ty),
        ],
        Vec::new(),
        vec![RBlock {
            params: vec![ValueId::new(0)],
            plain_ops: vec![
                mk_op(
                    OpKind::Field {
                        base: ValueId::new(0),
                        variant: None,
                        field: 0,
                    },
                    Some(ValueId::new(1)),
                ),
                mk_op(
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId::new(1),
                        from: tt.ptr_u8,
                        to: ptr_bool,
                    },
                    Some(ValueId::new(2)),
                ),
                mk_op(OpKind::Deref(ValueId::new(2)), Some(ValueId::new(3))),
            ],
            term: RTerm::Return(Some(ValueId::new(3))),
        }],
    );

    let caller1_id = mk_item_id(141);
    let f_caller1 = mk_func(
        caller1_id,
        Vec::new(),
        bool_ty,
        vec![
            val_def(tt.usize_ty),
            val_def(tt.usize_ty),
            val_def(tt.ptr_u8),
            val_def(tup_ptr_u8_usize),
            val_def(bool_ty),
        ],
        Vec::new(),
        vec![RBlock {
            params: Vec::new(),
            plain_ops: vec![
                mk_op(
                    OpKind::Const(ConstTree::Scalar {
                        bits: 16,
                        width: IntWidth::W32,
                    }),
                    Some(ValueId::new(0)),
                ),
                mk_op(
                    OpKind::Const(ConstTree::Scalar {
                        bits: 1,
                        width: IntWidth::W32,
                    }),
                    Some(ValueId::new(1)),
                ),
                mk_op(
                    OpKind::Call {
                        callee: foreign_alloc(501),
                        args: vec![ValueId::new(0), ValueId::new(1)],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                    Some(ValueId::new(2)),
                ),
                mk_op(
                    OpKind::Aggregate {
                        ty: tup_ptr_u8_usize,
                        variant: 0,
                        fields: vec![ValueId::new(2), ValueId::new(0)],
                        active_field: None,
                    },
                    Some(ValueId::new(3)),
                ),
                mk_op(
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: callee1_id,
                            link_name: s_taint_callee,
                        },
                        args: vec![ValueId::new(3)],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                    Some(ValueId::new(4)),
                ),
            ],
            term: RTerm::Return(Some(ValueId::new(4))),
        }],
    );

    // Case 2: Local `Cell<(*mut u8, usize)>` borrowed via `BorrowView(Cell, [Field(0)])` -> `Deref`
    // -> cast `*mut bool` -> `Deref`.
    let case2_id = mk_item_id(142);
    let cell2 = mires_jir_ssa::repr::CellId::new(0);
    let f_case2 = mk_func(
        case2_id,
        Vec::new(),
        bool_ty,
        vec![
            val_def(tt.usize_ty),
            val_def(tt.usize_ty),
            val_def(tt.ptr_u8),
            val_def(tup_ptr_u8_usize),
            val_def(ref_ptr_u8),
            val_def(tt.ptr_u8),
            val_def(ptr_bool),
            val_def(bool_ty),
        ],
        vec![CellDef {
            ty: tup_ptr_u8_usize,
            boxed: true,
            preserve_identity: false,
            origin: OriginId(0),
        }],
        vec![RBlock {
            params: Vec::new(),
            plain_ops: vec![
                mk_op(OpKind::CellAlloc(cell2), None),
                mk_op(
                    OpKind::Const(ConstTree::Scalar {
                        bits: 16,
                        width: IntWidth::W32,
                    }),
                    Some(ValueId::new(0)),
                ),
                mk_op(
                    OpKind::Const(ConstTree::Scalar {
                        bits: 1,
                        width: IntWidth::W32,
                    }),
                    Some(ValueId::new(1)),
                ),
                mk_op(
                    OpKind::Call {
                        callee: foreign_alloc(502),
                        args: vec![ValueId::new(0), ValueId::new(1)],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                    Some(ValueId::new(2)),
                ),
                mk_op(
                    OpKind::Aggregate {
                        ty: tup_ptr_u8_usize,
                        variant: 0,
                        fields: vec![ValueId::new(2), ValueId::new(0)],
                        active_field: None,
                    },
                    Some(ValueId::new(3)),
                ),
                mk_op(
                    OpKind::CellStore {
                        cell: cell2,
                        v: ValueId::new(3),
                    },
                    None,
                ),
                mk_op(
                    OpKind::BorrowView {
                        root: Root::Cell(cell2),
                        path: vec![Proj::Field {
                            field: 0,
                            ty: tt.ptr_u8,
                        }],
                        mutable: false,
                    },
                    Some(ValueId::new(4)),
                ),
                mk_op(OpKind::Deref(ValueId::new(4)), Some(ValueId::new(5))),
                mk_op(
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId::new(5),
                        from: tt.ptr_u8,
                        to: ptr_bool,
                    },
                    Some(ValueId::new(6)),
                ),
                mk_op(OpKind::Deref(ValueId::new(6)), Some(ValueId::new(7))),
            ],
            term: RTerm::Return(Some(ValueId::new(7))),
        }],
    );

    // Case 3: Callee takes `&mut (*mut u8, usize)`, projects `[Deref, Field(0)]` through
    // `ParamPointee`, derefs `*mut u8`, casts to `*mut bool`, and derefs `bool`.
    let callee3_id = mk_item_id(143);
    let f_callee3 = mk_func(
        callee3_id,
        vec![ref_tup],
        bool_ty,
        vec![
            val_def(ref_tup),
            val_def(ref_ptr_u8),
            val_def(tt.ptr_u8),
            val_def(ptr_bool),
            val_def(bool_ty),
        ],
        Vec::new(),
        vec![RBlock {
            params: vec![ValueId::new(0)],
            plain_ops: vec![
                mk_op(
                    OpKind::BorrowView {
                        root: Root::Value(ValueId::new(0)),
                        path: vec![
                            Proj::Deref,
                            Proj::Field {
                                field: 0,
                                ty: tt.ptr_u8,
                            },
                        ],
                        mutable: false,
                    },
                    Some(ValueId::new(1)),
                ),
                mk_op(OpKind::Deref(ValueId::new(1)), Some(ValueId::new(2))),
                mk_op(
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId::new(2),
                        from: tt.ptr_u8,
                        to: ptr_bool,
                    },
                    Some(ValueId::new(3)),
                ),
                mk_op(OpKind::Deref(ValueId::new(3)), Some(ValueId::new(4))),
            ],
            term: RTerm::Return(Some(ValueId::new(4))),
        }],
    );

    let caller3_id = mk_item_id(144);
    let cell3 = mires_jir_ssa::repr::CellId::new(0);
    let f_caller3 = mk_func(
        caller3_id,
        Vec::new(),
        bool_ty,
        vec![
            val_def(tt.usize_ty),
            val_def(tt.usize_ty),
            val_def(tt.ptr_u8),
            val_def(tup_ptr_u8_usize),
            val_def(ref_tup),
            val_def(bool_ty),
        ],
        vec![CellDef {
            ty: tup_ptr_u8_usize,
            boxed: true,
            preserve_identity: false,
            origin: OriginId(0),
        }],
        vec![RBlock {
            params: Vec::new(),
            plain_ops: vec![
                mk_op(OpKind::CellAlloc(cell3), None),
                mk_op(
                    OpKind::Const(ConstTree::Scalar {
                        bits: 16,
                        width: IntWidth::W32,
                    }),
                    Some(ValueId::new(0)),
                ),
                mk_op(
                    OpKind::Const(ConstTree::Scalar {
                        bits: 1,
                        width: IntWidth::W32,
                    }),
                    Some(ValueId::new(1)),
                ),
                mk_op(
                    OpKind::Call {
                        callee: foreign_alloc(503),
                        args: vec![ValueId::new(0), ValueId::new(1)],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                    Some(ValueId::new(2)),
                ),
                mk_op(
                    OpKind::Aggregate {
                        ty: tup_ptr_u8_usize,
                        variant: 0,
                        fields: vec![ValueId::new(2), ValueId::new(0)],
                        active_field: None,
                    },
                    Some(ValueId::new(3)),
                ),
                mk_op(
                    OpKind::CellStore {
                        cell: cell3,
                        v: ValueId::new(3),
                    },
                    None,
                ),
                mk_op(
                    OpKind::BorrowView {
                        root: Root::Cell(cell3),
                        path: Vec::new(),
                        mutable: true,
                    },
                    Some(ValueId::new(4)),
                ),
                mk_op(
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: callee3_id,
                            link_name: s_borrow_callee,
                        },
                        args: vec![ValueId::new(4)],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                    Some(ValueId::new(5)),
                ),
            ],
            term: RTerm::Return(Some(ValueId::new(5))),
        }],
    );

    // Case 4: `copy_nonoverlapping` of `*const (*mut u8, usize)` -> `*mut (*mut u8, usize)`
    // between two local cells, followed by loading `Field(0)` from `dst` and derefing `*mut bool`.
    let case4_id = mk_item_id(145);
    let c4_src = mires_jir_ssa::repr::CellId::new(0);
    let c4_dst = mires_jir_ssa::repr::CellId::new(1);
    let f_case4 = mk_func(
        case4_id,
        Vec::new(),
        bool_ty,
        vec![
            val_def(tt.usize_ty),
            val_def(tt.usize_ty),
            val_def(tt.ptr_u8),
            val_def(tup_ptr_u8_usize),
            val_def(ptr_tup),
            val_def(ptr_tup),
            val_def(tup_ptr_u8_usize),
            val_def(tt.ptr_u8),
            val_def(ptr_bool),
            val_def(bool_ty),
            val_def(unit_ty),
        ],
        vec![
            CellDef {
                ty: tup_ptr_u8_usize,
                boxed: true,
                preserve_identity: false,
                origin: OriginId(0),
            },
            CellDef {
                ty: tup_ptr_u8_usize,
                boxed: true,
                preserve_identity: false,
                origin: OriginId(0),
            },
        ],
        vec![RBlock {
            params: Vec::new(),
            plain_ops: vec![
                mk_op(OpKind::CellAlloc(c4_src), None),
                mk_op(OpKind::CellAlloc(c4_dst), None),
                mk_op(
                    OpKind::Const(ConstTree::Scalar {
                        bits: 16,
                        width: IntWidth::W32,
                    }),
                    Some(ValueId::new(0)),
                ),
                mk_op(
                    OpKind::Const(ConstTree::Scalar {
                        bits: 1,
                        width: IntWidth::W32,
                    }),
                    Some(ValueId::new(1)),
                ),
                mk_op(
                    OpKind::Call {
                        callee: foreign_alloc(504),
                        args: vec![ValueId::new(0), ValueId::new(1)],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                    Some(ValueId::new(2)),
                ),
                mk_op(
                    OpKind::Aggregate {
                        ty: tup_ptr_u8_usize,
                        variant: 0,
                        fields: vec![ValueId::new(2), ValueId::new(0)],
                        active_field: None,
                    },
                    Some(ValueId::new(3)),
                ),
                mk_op(
                    OpKind::CellStore {
                        cell: c4_src,
                        v: ValueId::new(3),
                    },
                    None,
                ),
                mk_op(
                    OpKind::RawView {
                        root: Root::Cell(c4_src),
                        path: Vec::new(),
                        mutable: false,
                    },
                    Some(ValueId::new(4)),
                ),
                mk_op(
                    OpKind::RawView {
                        root: Root::Cell(c4_dst),
                        path: Vec::new(),
                        mutable: true,
                    },
                    Some(ValueId::new(5)),
                ),
                mk_op(
                    OpKind::Intrinsic {
                        name: s_copy,
                        types: vec![tup_ptr_u8_usize],
                        fallback: None,
                        args: vec![ValueId::new(4), ValueId::new(5), ValueId::new(1)],
                        track_caller: CallerLocation::None,
                    },
                    Some(ValueId::new(10)),
                ),
                mk_op(OpKind::CellLoad(c4_dst), Some(ValueId::new(6))),
                mk_op(
                    OpKind::Field {
                        base: ValueId::new(6),
                        variant: None,
                        field: 0,
                    },
                    Some(ValueId::new(7)),
                ),
                mk_op(
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId::new(7),
                        from: tt.ptr_u8,
                        to: ptr_bool,
                    },
                    Some(ValueId::new(8)),
                ),
                mk_op(OpKind::Deref(ValueId::new(8)), Some(ValueId::new(9))),
            ],
            term: RTerm::Return(Some(ValueId::new(9))),
        }],
    );

    let mut items = BTreeMap::new();
    let mut funcs = BTreeMap::new();
    for (name, f) in [
        ("taint_tuple_callee", f_callee1),
        ("caller1", f_caller1),
        ("case2", f_case2),
        ("taint_ref_tuple_callee", f_callee3),
        ("caller3", f_caller3),
        ("case4", f_case4),
    ] {
        items.insert(JsName::from(name), make_item(name, &f, &interns));
        funcs.insert(JsName::from(name), Ok(f));
    }

    let reach: BTreeSet<JsName> = items.keys().cloned().collect();
    let skip = PtrSkipContext::baseline();
    let config = PtrWorldSolveConfig::from_modes(
        true,
        true,
        World2Mode::Active { all_raw: false },
        ByteViewMode::RawByteDerefs,
        true,
        false,
    );
    let plan = analyze_ptr_world(&items, &funcs, &reach, &BTreeSet::new(), &skip, config);

    let sites = [
        ("callee1", caller1_id, 0, 2),
        ("cell_borrow_field0", case2_id, 0, 3),
        ("param_pointee_deref_field0", caller3_id, 0, 3),
        ("copy_nonoverlapping_tuple", case4_id, 0, 4),
    ];
    for (label, item, block, op_idx) in sites {
        let site = PtrNode::AllocSite {
            item,
            block,
            op_idx,
        };
        let s = plan
            .node_summary(&site)
            .unwrap_or_else(|| panic!("missing AllocSite for {label}"));
        assert!(s.may_be_raw_alloc, "{label} must track may_be_raw_alloc");
        assert!(
            !s.scalar_only_raw_alloc,
            "{label} must fail closed (scalar_only_raw_alloc == false): {s:?}"
        );
    }

    let heap = HeapPlan::default();
    verify_ptr_world_plan(&plan, &items, &funcs, &reach, &heap)
        .expect("fail-closed single-ptr-field tuple plan must pass static witness verification");

    // Corrupting `caller1`'s component to `scalar_only_raw_alloc = true` MUST fail witness check!
    let mut bad = plan;
    let cid = bad
        .component_of(&PtrNode::AllocSite {
            item: caller1_id,
            block: 0,
            op_idx: 2,
        })
        .unwrap();
    bad.components[cid].scalar_only_raw_alloc = true;
    assert!(
        verify_ptr_world_plan(&bad, &items, &funcs, &reach, &heap).is_err(),
        "corrupted scalar_only_raw_alloc flowing through 1-ptr tuple to *mut bool must be rejected"
    );
}

#[test]
fn raw_alloc_wrapper_fn_unifies_with_callers_and_fails_closed_on_struct_retype() {
    let mut tt = build_test_types();
    let s_rust_alloc = tt
        .interns
        .intern_str("_RNvCs4s8WHiLhFPb_7___rustc12___rust_alloc");
    let s_wrapper = tt.interns.intern_str("alloc$alloc$alloc");
    let interns = Arc::new(tt.interns);

    // Wrapper named `alloc::alloc::alloc` (matching `is_global_alloc_impl_item`) calling the
    // foreign `__rust_alloc` symbol. `classify_raw_alloc_call` MUST NOT intercept direct calls
    // to this JIR wrapper without linking `FnParam`/`FnRet`.
    let wrapper_id = mk_item_id(150);
    let f_wrapper = mk_func(
        wrapper_id,
        vec![tt.usize_ty, tt.usize_ty],
        tt.ptr_u8,
        vec![
            val_def(tt.usize_ty),
            val_def(tt.usize_ty),
            val_def(tt.ptr_u8),
        ],
        Vec::new(),
        vec![RBlock {
            params: vec![ValueId::new(0), ValueId::new(1)],
            plain_ops: vec![mk_op(
                OpKind::Call {
                    callee: RCallee::Foreign {
                        definition: DefinitionId {
                            crate_id: 0,
                            local_hash: 601,
                        },
                        symbol: s_rust_alloc,
                    },
                    args: vec![ValueId::new(0), ValueId::new(1)],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                Some(ValueId::new(2)),
            )],
            term: RTerm::Return(Some(ValueId::new(2))),
        }],
    );

    // Caller calls `alloc::alloc::alloc` directly, casts `*mut u8 -> *mut DirtyStruct`, and derefs.
    let caller_id = mk_item_id(151);
    let f_caller = mk_func(
        caller_id,
        Vec::new(),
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
            params: Vec::new(),
            plain_ops: vec![
                mk_op(
                    OpKind::Const(ConstTree::Scalar {
                        bits: 8,
                        width: IntWidth::W32,
                    }),
                    Some(ValueId::new(0)),
                ),
                mk_op(
                    OpKind::Const(ConstTree::Scalar {
                        bits: 4,
                        width: IntWidth::W32,
                    }),
                    Some(ValueId::new(1)),
                ),
                mk_op(
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: wrapper_id,
                            link_name: s_wrapper,
                        },
                        args: vec![ValueId::new(0), ValueId::new(1)],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                    Some(ValueId::new(2)),
                ),
                mk_op(
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId::new(2),
                        from: tt.ptr_u8,
                        to: tt.ptr_dirty_struct,
                    },
                    Some(ValueId::new(3)),
                ),
                mk_op(OpKind::Deref(ValueId::new(3)), Some(ValueId::new(4))),
            ],
            term: RTerm::Return(Some(ValueId::new(4))),
        }],
    );

    let mut wrapper_item = make_item("alloc$alloc$alloc", &f_wrapper, &interns);
    wrapper_item.debug_path = "alloc::alloc::alloc".to_owned();
    let caller_item = make_item("retype_caller", &f_caller, &interns);

    let mut items = BTreeMap::new();
    let mut funcs = BTreeMap::new();
    items.insert(JsName::from("alloc$alloc$alloc"), wrapper_item);
    items.insert(JsName::from("retype_caller"), caller_item);
    funcs.insert(JsName::from("alloc$alloc$alloc"), Ok(f_wrapper));
    funcs.insert(JsName::from("retype_caller"), Ok(f_caller));

    let reach: BTreeSet<JsName> = items.keys().cloned().collect();
    let skip = PtrSkipContext::baseline();
    let config = PtrWorldSolveConfig::from_modes(
        true,
        true,
        World2Mode::Active { all_raw: false },
        ByteViewMode::RawByteDerefs,
        true,
        false,
    );
    let plan = analyze_ptr_world(&items, &funcs, &reach, &BTreeSet::new(), &skip, config);

    let site = PtrNode::AllocSite {
        item: wrapper_id,
        block: 0,
        op_idx: 0,
    };
    let s = plan.node_summary(&site).expect("wrapper AllocSite");
    assert!(s.may_be_raw_alloc);
    assert!(
        !s.scalar_only_raw_alloc,
        "wrapper AllocSite must unify with struct-retyping caller and fail closed: {s:?}"
    );
    assert!(
        !s.world.is_world2_linear(),
        "struct-retyping caller must keep wrapper out of World2Linear: {s:?}"
    );

    let heap = HeapPlan::default();
    verify_ptr_world_plan(&plan, &items, &funcs, &reach, &heap)
        .expect("unified wrapper plan must pass witness verification");

    // Corrupting the wrapper's component to `scalar_only_raw_alloc = true` must be rejected.
    let mut bad = plan;
    let cid = bad.component_of(&site).unwrap();
    bad.components[cid].scalar_only_raw_alloc = true;
    assert!(
        verify_ptr_world_plan(&bad, &items, &funcs, &reach, &heap).is_err(),
        "corrupted scalar_only_raw_alloc on wrapper flowing to *mut DirtyStruct must be rejected"
    );
}

#[test]
fn unzeroed_retype_without_byte_access_stays_fresh_world1() {
    let mut tt = build_test_types();
    let u64_ty = TypeId(240);
    let ptr_u64 = TypeId(241);
    tt.interns.types.insert(make_desc(
        u64_ty.0,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W64,
        },
        8,
        false,
    ));
    tt.interns.types.insert(ptr_desc(ptr_u64.0, u64_ty));
    let s_rust_alloc = tt
        .interns
        .intern_str("_RNvCs4s8WHiLhFPb_7___rustc12___rust_alloc");
    let interns = Arc::new(tt.interns);

    // Mirrors `guard_heap_retype`: `alloc(16, 4)` -> `*mut u32` write 1 word -> `*mut u64` read.
    // Neither `World2Linear` nor `scalar_only_raw_alloc` may activate because uninitialized-slot
    // fail-closed checks require fresh World-1 `alloc` when there is no byte access or W2 demand.
    let f_id = mk_item_id(152);
    let f = mk_func(
        f_id,
        Vec::new(),
        u64_ty,
        vec![
            val_def(tt.usize_ty),
            val_def(tt.usize_ty),
            val_def(tt.ptr_u8),
            val_def(tt.ptr_u32),
            val_def(tt.u32_ty),
            val_def(ptr_u64),
            val_def(u64_ty),
        ],
        Vec::new(),
        vec![RBlock {
            params: Vec::new(),
            plain_ops: vec![
                mk_op(
                    OpKind::Const(ConstTree::Scalar {
                        bits: 16,
                        width: IntWidth::W32,
                    }),
                    Some(ValueId::new(0)),
                ),
                mk_op(
                    OpKind::Const(ConstTree::Scalar {
                        bits: 4,
                        width: IntWidth::W32,
                    }),
                    Some(ValueId::new(1)),
                ),
                mk_op(
                    OpKind::Call {
                        callee: RCallee::Foreign {
                            definition: DefinitionId {
                                crate_id: 0,
                                local_hash: 602,
                            },
                            symbol: s_rust_alloc,
                        },
                        args: vec![ValueId::new(0), ValueId::new(1)],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                    Some(ValueId::new(2)),
                ),
                mk_op(
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId::new(2),
                        from: tt.ptr_u8,
                        to: tt.ptr_u32,
                    },
                    Some(ValueId::new(3)),
                ),
                mk_op(
                    OpKind::Const(ConstTree::Scalar {
                        bits: 7,
                        width: IntWidth::W32,
                    }),
                    Some(ValueId::new(4)),
                ),
                mk_op(
                    OpKind::StoreThrough {
                        ptr: ValueId::new(3),
                        v: ValueId::new(4),
                    },
                    None,
                ),
                mk_op(
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId::new(2),
                        from: tt.ptr_u8,
                        to: ptr_u64,
                    },
                    Some(ValueId::new(5)),
                ),
                mk_op(OpKind::Deref(ValueId::new(5)), Some(ValueId::new(6))),
            ],
            term: RTerm::Return(Some(ValueId::new(6))),
        }],
    );

    let mut items = BTreeMap::new();
    let mut funcs = BTreeMap::new();
    items.insert(
        JsName::from("guard_retype_shape"),
        make_item("guard_retype_shape", &f, &interns),
    );
    funcs.insert(JsName::from("guard_retype_shape"), Ok(f));
    let reach: BTreeSet<JsName> = items.keys().cloned().collect();
    let skip = PtrSkipContext::baseline();
    let config = PtrWorldSolveConfig::from_modes(
        true,
        true,
        World2Mode::Active { all_raw: false },
        ByteViewMode::RawByteDerefs,
        true,
        false,
    );
    let plan = analyze_ptr_world(&items, &funcs, &reach, &BTreeSet::new(), &skip, config);
    let s = plan
        .node_summary(&PtrNode::AllocSite {
            item: f_id,
            block: 0,
            op_idx: 2,
        })
        .expect("AllocSite");
    assert!(s.may_be_raw_alloc);
    assert!(
        !s.world.is_world2_linear(),
        "bare *mut u8 -> *mut u32/u64 without overalign/wide->byte must not enter World2Linear: {s:?}"
    );
    assert!(
        !s.scalar_only_raw_alloc,
        "unzeroed scalar retype without byte deref or W1 source must stay fresh World-1: {s:?}"
    );

    let heap = HeapPlan::default();
    verify_ptr_world_plan(&plan, &items, &funcs, &reach, &heap)
        .expect("guard_retype_shape plan must pass witness verification");
}

#[test]
fn raw_pointer_aggregate_and_intrinsic_taint_scalar_only_raw_alloc() {
    let mut tt = build_test_types();
    let s_rust_alloc = tt
        .interns
        .intern_str("_RNvCs4s8WHiLhFPb_7___rustc12___rust_alloc");
    let s_agg_raw_ptr = tt.interns.intern_str("aggregate_raw_ptr");
    let interns = Arc::new(tt.interns);

    let mk_foreign_alloc = |lh: u64| RCallee::Foreign {
        definition: DefinitionId {
            crate_id: 0,
            local_hash: lh,
        },
        symbol: s_rust_alloc,
    };

    // Case A: `OpKind::Aggregate` constructing `*mut DirtyStruct` from raw alloc `*mut u8`.
    let f_agg_id = mk_item_id(153);
    let f_agg = mk_func(
        f_agg_id,
        Vec::new(),
        tt.ptr_dirty_struct,
        vec![
            val_def(tt.usize_ty),
            val_def(tt.usize_ty),
            val_def(tt.ptr_u8),
            val_def(tt.u8_ty),
            val_def(tt.ptr_dirty_struct),
        ],
        Vec::new(),
        vec![RBlock {
            params: Vec::new(),
            plain_ops: vec![
                mk_op(
                    OpKind::Const(ConstTree::Scalar {
                        bits: 16,
                        width: IntWidth::W32,
                    }),
                    Some(ValueId::new(0)),
                ),
                mk_op(
                    OpKind::Const(ConstTree::Scalar {
                        bits: 1,
                        width: IntWidth::W32,
                    }),
                    Some(ValueId::new(1)),
                ),
                mk_op(
                    OpKind::Call {
                        callee: mk_foreign_alloc(603),
                        args: vec![ValueId::new(0), ValueId::new(1)],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                    Some(ValueId::new(2)),
                ),
                mk_op(OpKind::Deref(ValueId::new(2)), Some(ValueId::new(3))),
                mk_op(
                    OpKind::Aggregate {
                        ty: tt.ptr_dirty_struct,
                        variant: 0,
                        fields: vec![ValueId::new(2), ValueId::new(0)],
                        active_field: None,
                    },
                    Some(ValueId::new(4)),
                ),
            ],
            term: RTerm::Return(Some(ValueId::new(4))),
        }],
    );

    // Case B: `OpKind::Intrinsic { name: "aggregate_raw_ptr" }` constructing `*mut DirtyStruct`.
    let f_intr_id = mk_item_id(154);
    let f_intr = mk_func(
        f_intr_id,
        Vec::new(),
        tt.ptr_dirty_struct,
        vec![
            val_def(tt.usize_ty),
            val_def(tt.usize_ty),
            val_def(tt.ptr_u8),
            val_def(tt.u8_ty),
            val_def(tt.ptr_dirty_struct),
        ],
        Vec::new(),
        vec![RBlock {
            params: Vec::new(),
            plain_ops: vec![
                mk_op(
                    OpKind::Const(ConstTree::Scalar {
                        bits: 16,
                        width: IntWidth::W32,
                    }),
                    Some(ValueId::new(0)),
                ),
                mk_op(
                    OpKind::Const(ConstTree::Scalar {
                        bits: 1,
                        width: IntWidth::W32,
                    }),
                    Some(ValueId::new(1)),
                ),
                mk_op(
                    OpKind::Call {
                        callee: mk_foreign_alloc(604),
                        args: vec![ValueId::new(0), ValueId::new(1)],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                    Some(ValueId::new(2)),
                ),
                mk_op(OpKind::Deref(ValueId::new(2)), Some(ValueId::new(3))),
                mk_op(
                    OpKind::Intrinsic {
                        name: s_agg_raw_ptr,
                        types: vec![tt.ptr_dirty_struct],
                        fallback: None,
                        args: vec![ValueId::new(2), ValueId::new(0)],
                        track_caller: CallerLocation::None,
                    },
                    Some(ValueId::new(4)),
                ),
            ],
            term: RTerm::Return(Some(ValueId::new(4))),
        }],
    );

    let mut items = BTreeMap::new();
    let mut funcs = BTreeMap::new();
    items.insert(
        JsName::from("agg_raw_ptr_op"),
        make_item("agg_raw_ptr_op", &f_agg, &interns),
    );
    items.insert(
        JsName::from("agg_raw_ptr_intr"),
        make_item("agg_raw_ptr_intr", &f_intr, &interns),
    );
    funcs.insert(JsName::from("agg_raw_ptr_op"), Ok(f_agg));
    funcs.insert(JsName::from("agg_raw_ptr_intr"), Ok(f_intr));
    let reach: BTreeSet<JsName> = items.keys().cloned().collect();
    let skip = PtrSkipContext::baseline();
    let config = PtrWorldSolveConfig::from_modes(
        true,
        true,
        World2Mode::Active { all_raw: false },
        ByteViewMode::RawByteDerefs,
        true,
        false,
    );
    let plan = analyze_ptr_world(&items, &funcs, &reach, &BTreeSet::new(), &skip, config);
    let heap = HeapPlan::default();
    verify_ptr_world_plan(&plan, &items, &funcs, &reach, &heap)
        .expect("raw ptr aggregate/intrinsic plan must pass witness verification");

    for (label, item) in [("Aggregate", f_agg_id), ("aggregate_raw_ptr", f_intr_id)] {
        let site = PtrNode::AllocSite {
            item,
            block: 0,
            op_idx: 2,
        };
        let s = plan.node_summary(&site).expect(label);
        assert!(
            !s.scalar_only_raw_alloc,
            "{label} with non-numeric pointee must fail closed: {s:?}"
        );
        let mut bad = plan.clone();
        let cid = bad.component_of(&site).unwrap();
        bad.components[cid].scalar_only_raw_alloc = true;
        assert!(
            verify_ptr_world_plan(&bad, &items, &funcs, &reach, &heap).is_err(),
            "corrupted scalar_only_raw_alloc on {label} with non-numeric pointee must be rejected"
        );
    }
}

#[test]
fn typed_swap_nonoverlapping_preserves_inner_ptr_field_scalar_only_raw_alloc() {
    let mut tt = build_test_types();
    let unit_ty = TypeId(9);
    let table_ty = TypeId(245);
    let ptr_table = TypeId(246);
    let table_def = DefinitionId {
        crate_id: 1,
        local_hash: 245,
    };
    let table_desc = make_struct_desc(
        table_ty.0,
        table_def,
        &mut tt.interns,
        "TableInner",
        vec![("buckets", tt.usize_ty), ("ctrl", tt.ptr_u8)],
        8,
    );
    tt.interns.types.insert(table_desc);
    tt.interns.types.insert(ptr_desc(ptr_table.0, table_ty));

    let s_rust_alloc = tt
        .interns
        .intern_str("_RNvCs4s8WHiLhFPb_7___rustc12___rust_alloc");
    let s_typed_swap = tt.interns.intern_str("typed_swap_nonoverlapping");
    let interns = Arc::new(tt.interns);

    // Mirrors `hashbrown::raw::RawTableInner::resize_inner`:
    // allocates pure byte buffer -> stores into `TableInner.ctrl` -> swaps `&mut TableInner`
    // via `typed_swap_nonoverlapping::<TableInner>`. The outer `*mut TableInner` MUST NOT taint
    // the inner `TableInner.ctrl` field's `scalar_only_raw_alloc`.
    let f_id = mk_item_id(155);
    let c_a = mires_jir_ssa::repr::CellId::new(0);
    let c_b = mires_jir_ssa::repr::CellId::new(1);
    let f = mk_func(
        f_id,
        Vec::new(),
        tt.u8_ty,
        vec![
            val_def(tt.usize_ty),
            val_def(tt.usize_ty),
            val_def(tt.ptr_u8),
            val_def(tt.u8_ty),
            val_def(table_ty),
            val_def(ptr_table),
            val_def(ptr_table),
            val_def(unit_ty),
            val_def(table_ty),
            val_def(tt.ptr_u8),
            val_def(tt.u8_ty),
        ],
        vec![
            CellDef {
                ty: table_ty,
                boxed: true,
                preserve_identity: false,
                origin: OriginId(0),
            },
            CellDef {
                ty: table_ty,
                boxed: true,
                preserve_identity: false,
                origin: OriginId(0),
            },
        ],
        vec![RBlock {
            params: Vec::new(),
            plain_ops: vec![
                mk_op(OpKind::CellAlloc(c_a), None),
                mk_op(OpKind::CellAlloc(c_b), None),
                mk_op(
                    OpKind::Const(ConstTree::Scalar {
                        bits: 32,
                        width: IntWidth::W32,
                    }),
                    Some(ValueId::new(0)),
                ),
                mk_op(
                    OpKind::Const(ConstTree::Scalar {
                        bits: 1,
                        width: IntWidth::W32,
                    }),
                    Some(ValueId::new(1)),
                ),
                mk_op(
                    OpKind::Call {
                        callee: RCallee::Foreign {
                            definition: DefinitionId {
                                crate_id: 0,
                                local_hash: 605,
                            },
                            symbol: s_rust_alloc,
                        },
                        args: vec![ValueId::new(0), ValueId::new(1)],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                    Some(ValueId::new(2)),
                ),
                mk_op(
                    OpKind::Const(ConstTree::Scalar {
                        bits: 0xff,
                        width: IntWidth::W8,
                    }),
                    Some(ValueId::new(3)),
                ),
                mk_op(
                    OpKind::StoreThrough {
                        ptr: ValueId::new(2),
                        v: ValueId::new(3),
                    },
                    None,
                ),
                mk_op(
                    OpKind::Aggregate {
                        ty: table_ty,
                        variant: 0,
                        fields: vec![ValueId::new(0), ValueId::new(2)],
                        active_field: None,
                    },
                    Some(ValueId::new(4)),
                ),
                mk_op(
                    OpKind::CellStore {
                        cell: c_a,
                        v: ValueId::new(4),
                    },
                    None,
                ),
                mk_op(
                    OpKind::CellStore {
                        cell: c_b,
                        v: ValueId::new(4),
                    },
                    None,
                ),
                mk_op(
                    OpKind::RawView {
                        root: Root::Cell(c_a),
                        path: Vec::new(),
                        mutable: true,
                    },
                    Some(ValueId::new(5)),
                ),
                mk_op(
                    OpKind::RawView {
                        root: Root::Cell(c_b),
                        path: Vec::new(),
                        mutable: true,
                    },
                    Some(ValueId::new(6)),
                ),
                mk_op(
                    OpKind::Intrinsic {
                        name: s_typed_swap,
                        types: vec![table_ty],
                        fallback: None,
                        args: vec![ValueId::new(5), ValueId::new(6)],
                        track_caller: CallerLocation::None,
                    },
                    Some(ValueId::new(7)),
                ),
                mk_op(OpKind::CellLoad(c_b), Some(ValueId::new(8))),
                mk_op(
                    OpKind::Field {
                        base: ValueId::new(8),
                        variant: None,
                        field: 1,
                    },
                    Some(ValueId::new(9)),
                ),
                mk_op(OpKind::Deref(ValueId::new(9)), Some(ValueId::new(10))),
            ],
            term: RTerm::Return(Some(ValueId::new(10))),
        }],
    );

    let mut items = BTreeMap::new();
    let mut funcs = BTreeMap::new();
    items.insert(
        JsName::from("table_swap"),
        make_item("table_swap", &f, &interns),
    );
    funcs.insert(JsName::from("table_swap"), Ok(f));
    let reach: BTreeSet<JsName> = items.keys().cloned().collect();
    let skip = PtrSkipContext::baseline();
    let config = PtrWorldSolveConfig::from_modes(
        true,
        true,
        World2Mode::Active { all_raw: false },
        ByteViewMode::RawByteDerefs,
        true,
        false,
    );
    let plan = analyze_ptr_world(&items, &funcs, &reach, &BTreeSet::new(), &skip, config);
    let site = PtrNode::AllocSite {
        item: f_id,
        block: 0,
        op_idx: 4,
    };
    let s = plan.node_summary(&site).expect("ctrl AllocSite");
    assert!(s.may_be_raw_alloc);
    assert!(
        s.scalar_only_raw_alloc,
        "typed_swap_nonoverlapping::<TableInner> must not taint inner TableInner.ctrl: {s:?}"
    );

    let heap = HeapPlan::default();
    verify_ptr_world_plan(&plan, &items, &funcs, &reach, &heap)
        .expect("typed_swap_nonoverlapping plan must pass witness verification");
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "builds synthetic JIR fixtures testing transparent field and byte-slice DerefView ptr-world classification"
)]
fn transparent_field_and_byte_slice_deref_view_preserves_scalar_only_raw_alloc_and_rejects_struct_field(
) {
    use mires_object::jir::types::{FieldIdx, TransparentField};

    let mut tt = build_test_types();
    let tag_ty = TypeId(250);
    let ptr_tag = TypeId(251);
    let ref_u8 = TypeId(252);
    let slice_u8 = TypeId(253);
    let ptr_slice_u8 = TypeId(254);
    let tag_def = DefinitionId {
        crate_id: 1,
        local_hash: 250,
    };
    let mut tag_desc = make_struct_desc(
        tag_ty.0,
        tag_def,
        &mut tt.interns,
        "Tag",
        vec![("0", tt.u8_ty)],
        1,
    );
    tag_desc.js.is_indirect = false;
    tag_desc.js.needs_clone = false;
    tag_desc.js.peeled = tt.u8_ty;
    tag_desc.js.transparent = Some(TransparentField {
        field: FieldIdx(0),
        ty: tt.u8_ty,
    });
    tt.interns.types.insert(tag_desc);
    tt.interns.types.insert(ptr_desc(ptr_tag.0, tag_ty));
    tt.interns.types.insert(ref_desc(ref_u8.0, tt.u8_ty));
    let mut slice_desc = make_desc(slice_u8.0, TypeKind::Slice(tt.u8_ty), 0, true);
    slice_desc.layout = LayoutFacts::unsized_layout(0, NonZeroU64::new(1).expect("non-zero"));
    tt.interns.types.insert(slice_desc);
    tt.interns.types.insert(ptr_desc(ptr_slice_u8.0, slice_u8));

    let s_rust_alloc = tt
        .interns
        .intern_str("_RNvCs4s8WHiLhFPb_7___rustc12___rust_alloc");
    let interns = Arc::new(tt.interns);

    // Function 1 (safe): alloc(*mut u8) -> cast *mut Tag -> BorrowView [Deref, Field(0)] (&u8)
    // AND RawParts *mut [u8] -> BorrowView [Deref, Index(idx)] (&u8).
    // Mirrors `#[derive(PartialEq)] struct Tag(u8)` + byte-slice indexing on raw byte tables.
    let f_safe_id = mk_item_id(160);
    let f_safe = mk_func(
        f_safe_id,
        vec![tt.usize_ty],
        tt.u8_ty,
        vec![
            val_def(tt.usize_ty),
            val_def(tt.usize_ty),
            val_def(tt.usize_ty),
            val_def(tt.ptr_u8),
            val_def(ptr_tag),
            val_def(ref_u8),
            val_def(tt.u8_ty),
            val_def(ptr_slice_u8),
            val_def(ref_u8),
            val_def(tt.u8_ty),
        ],
        Vec::new(),
        vec![RBlock {
            params: vec![ValueId::new(0)],
            plain_ops: vec![
                mk_op(
                    OpKind::Const(ConstTree::Scalar {
                        bits: 32,
                        width: IntWidth::W32,
                    }),
                    Some(ValueId::new(1)),
                ),
                mk_op(
                    OpKind::Const(ConstTree::Scalar {
                        bits: 8,
                        width: IntWidth::W32,
                    }),
                    Some(ValueId::new(2)),
                ),
                mk_op(
                    OpKind::Call {
                        callee: RCallee::Foreign {
                            definition: DefinitionId {
                                crate_id: 0,
                                local_hash: 610,
                            },
                            symbol: s_rust_alloc,
                        },
                        args: vec![ValueId::new(1), ValueId::new(2)],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                    Some(ValueId::new(3)),
                ),
                mk_op(
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId::new(3),
                        from: tt.ptr_u8,
                        to: ptr_tag,
                    },
                    Some(ValueId::new(4)),
                ),
                mk_op(
                    OpKind::BorrowView {
                        root: Root::Value(ValueId::new(4)),
                        path: vec![
                            Proj::Deref,
                            Proj::Field {
                                field: 0,
                                ty: tt.u8_ty,
                            },
                        ],
                        mutable: false,
                    },
                    Some(ValueId::new(5)),
                ),
                mk_op(OpKind::Deref(ValueId::new(5)), Some(ValueId::new(6))),
                mk_op(
                    OpKind::Aggregate {
                        ty: ptr_slice_u8,
                        variant: 0,
                        fields: vec![ValueId::new(3), ValueId::new(1)],
                        active_field: None,
                    },
                    Some(ValueId::new(7)),
                ),
                mk_op(
                    OpKind::BorrowView {
                        root: Root::Value(ValueId::new(7)),
                        path: vec![Proj::Deref, Proj::Index(ValueId::new(0))],
                        mutable: false,
                    },
                    Some(ValueId::new(8)),
                ),
                mk_op(OpKind::Deref(ValueId::new(8)), Some(ValueId::new(9))),
            ],
            term: RTerm::Return(Some(ValueId::new(9))),
        }],
    );

    // Function 2 (unsafe): alloc(*mut u8) -> cast *mut DirtyStruct -> BorrowView [Deref, Field(0)]
    // MUST fail closed (`scalar_only_raw_alloc == false`) and witness MUST reject corruption.
    let f_bad_id = mk_item_id(161);
    let f_bad = mk_func(
        f_bad_id,
        Vec::new(),
        tt.u32_ty,
        vec![
            val_def(tt.usize_ty),
            val_def(tt.usize_ty),
            val_def(tt.ptr_u8),
            val_def(tt.u8_ty),
            val_def(tt.ptr_dirty_struct),
            val_def(tt.ref_u32),
            val_def(tt.u32_ty),
        ],
        Vec::new(),
        vec![RBlock {
            params: Vec::new(),
            plain_ops: vec![
                mk_op(
                    OpKind::Const(ConstTree::Scalar {
                        bits: 16,
                        width: IntWidth::W32,
                    }),
                    Some(ValueId::new(0)),
                ),
                mk_op(
                    OpKind::Const(ConstTree::Scalar {
                        bits: 4,
                        width: IntWidth::W32,
                    }),
                    Some(ValueId::new(1)),
                ),
                mk_op(
                    OpKind::Call {
                        callee: RCallee::Foreign {
                            definition: DefinitionId {
                                crate_id: 0,
                                local_hash: 611,
                            },
                            symbol: s_rust_alloc,
                        },
                        args: vec![ValueId::new(0), ValueId::new(1)],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                    Some(ValueId::new(2)),
                ),
                mk_op(OpKind::Deref(ValueId::new(2)), Some(ValueId::new(3))),
                mk_op(
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId::new(2),
                        from: tt.ptr_u8,
                        to: tt.ptr_dirty_struct,
                    },
                    Some(ValueId::new(4)),
                ),
                mk_op(
                    OpKind::BorrowView {
                        root: Root::Value(ValueId::new(4)),
                        path: vec![
                            Proj::Deref,
                            Proj::Field {
                                field: 0,
                                ty: tt.u32_ty,
                            },
                        ],
                        mutable: false,
                    },
                    Some(ValueId::new(5)),
                ),
                mk_op(OpKind::Deref(ValueId::new(5)), Some(ValueId::new(6))),
            ],
            term: RTerm::Return(Some(ValueId::new(6))),
        }],
    );

    let mut items = BTreeMap::new();
    let mut funcs = BTreeMap::new();
    items.insert(
        JsName::from("safe_tag_view"),
        make_item("safe_tag_view", &f_safe, &interns),
    );
    items.insert(
        JsName::from("bad_struct_view"),
        make_item("bad_struct_view", &f_bad, &interns),
    );
    funcs.insert(JsName::from("safe_tag_view"), Ok(f_safe));
    funcs.insert(JsName::from("bad_struct_view"), Ok(f_bad));
    let reach: BTreeSet<JsName> = items.keys().cloned().collect();
    let config = PtrWorldSolveConfig::from_modes(
        true,
        true,
        World2Mode::Active { all_raw: false },
        ByteViewMode::RawByteDerefs,
        true,
        false,
    );
    let plan = analyze_ptr_world(
        &items,
        &funcs,
        &reach,
        &BTreeSet::new(),
        &PtrSkipContext::baseline(),
        config,
    );

    let safe_site = PtrNode::AllocSite {
        item: f_safe_id,
        block: 0,
        op_idx: 2,
    };
    let safe_s = plan.node_summary(&safe_site).expect("safe AllocSite");
    assert!(
        safe_s.scalar_only_raw_alloc,
        "transparent Tag(u8).0 + byte-slice [u8][i] BorrowView must preserve scalar_only_raw_alloc: {safe_s:?}"
    );

    let bad_site = PtrNode::AllocSite {
        item: f_bad_id,
        block: 0,
        op_idx: 2,
    };
    let bad_s = plan.node_summary(&bad_site).expect("bad AllocSite");
    assert!(
        !bad_s.scalar_only_raw_alloc,
        "non-transparent DirtyStruct field BorrowView must fail closed: {bad_s:?}"
    );

    let heap = HeapPlan::default();
    verify_ptr_world_plan(&plan, &items, &funcs, &reach, &heap)
        .expect("transparent/byte-slice deref view plan must pass witness verification");

    let mut corrupted = plan;
    let bad_cid = corrupted.component_of(&bad_site).unwrap();
    corrupted.components[bad_cid].scalar_only_raw_alloc = true;
    assert!(
        verify_ptr_world_plan(&corrupted, &items, &funcs, &reach, &heap).is_err(),
        "corrupted scalar_only_raw_alloc on non-transparent struct field view must be rejected"
    );
}

#[test]
fn byte_deref_plus_byte_to_wide_cast_promotes_to_world2_linear_and_round_trips_wire() {
    let mut tt = build_test_types();
    let u64_ty = TypeId(260);
    let ptr_u64 = TypeId(261);
    tt.interns.types.insert(make_desc(
        u64_ty.0,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W64,
        },
        8,
        false,
    ));
    tt.interns.types.insert(ptr_desc(ptr_u64.0, u64_ty));
    let s_rust_alloc = tt
        .interns
        .intern_str("_RNvCs4s8WHiLhFPb_7___rustc12___rust_alloc");
    let interns = Arc::new(tt.interns);

    // Pure raw byte-slab allocation (align = 8, NOT over-aligned): writes control byte (`u8`)
    // AND reads/writes wide scalar (`u64`) via `*mut u8 -> *mut u64` (no W1 source, no wide->byte).
    let f_id = mk_item_id(162);
    let f = mk_func(
        f_id,
        vec![u64_ty],
        u64_ty,
        vec![
            val_def(u64_ty),
            val_def(tt.usize_ty),
            val_def(tt.usize_ty),
            val_def(tt.ptr_u8),
            val_def(tt.u8_ty),
            val_def(ptr_u64),
            val_def(u64_ty),
        ],
        Vec::new(),
        vec![RBlock {
            params: vec![ValueId::new(0)],
            plain_ops: vec![
                mk_op(
                    OpKind::Const(ConstTree::Scalar {
                        bits: 128,
                        width: IntWidth::W32,
                    }),
                    Some(ValueId::new(1)),
                ),
                mk_op(
                    OpKind::Const(ConstTree::Scalar {
                        bits: 8,
                        width: IntWidth::W32,
                    }),
                    Some(ValueId::new(2)),
                ),
                mk_op(
                    OpKind::Call {
                        callee: RCallee::Foreign {
                            definition: DefinitionId {
                                crate_id: 0,
                                local_hash: 612,
                            },
                            symbol: s_rust_alloc,
                        },
                        args: vec![ValueId::new(1), ValueId::new(2)],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                    Some(ValueId::new(3)),
                ),
                mk_op(
                    OpKind::Const(ConstTree::Scalar {
                        bits: 0xff,
                        width: IntWidth::W8,
                    }),
                    Some(ValueId::new(4)),
                ),
                mk_op(
                    OpKind::StoreThrough {
                        ptr: ValueId::new(3),
                        v: ValueId::new(4),
                    },
                    None,
                ),
                mk_op(
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId::new(3),
                        from: tt.ptr_u8,
                        to: ptr_u64,
                    },
                    Some(ValueId::new(5)),
                ),
                mk_op(
                    OpKind::StoreThrough {
                        ptr: ValueId::new(5),
                        v: ValueId::new(0),
                    },
                    None,
                ),
                mk_op(OpKind::Deref(ValueId::new(5)), Some(ValueId::new(6))),
            ],
            term: RTerm::Return(Some(ValueId::new(6))),
        }],
    );

    let mut items = BTreeMap::new();
    let mut funcs = BTreeMap::new();
    items.insert(
        JsName::from("byte_slab_w2"),
        make_item("byte_slab_w2", &f, &interns),
    );
    funcs.insert(JsName::from("byte_slab_w2"), Ok(f));
    let reach: BTreeSet<JsName> = items.keys().cloned().collect();
    let skip = PtrSkipContext::baseline();
    let config = PtrWorldSolveConfig::from_modes(
        true,
        true,
        World2Mode::Off,
        ByteViewMode::RawByteDerefs,
        true,
        false,
    );

    // Verify ThinLTO wire round-trip preserves `HAS_BYTE_TO_WIDE_CAST` bit-for-bit.
    let part = extract_partition_ptr_world(&items, &funcs, &reach, &BTreeSet::new(), &skip);
    let wire = part.to_wire_bytes();
    let decoded = PtrWorldPartitionSummary::from_wire_bytes(&wire).expect("valid wire");
    let thin_plan = solve_ptr_world(&decoded, config);
    let mono_plan = analyze_ptr_world(&items, &funcs, &reach, &BTreeSet::new(), &skip, config);
    assert_eq!(mono_plan.components, thin_plan.components);

    let site = PtrNode::AllocSite {
        item: f_id,
        block: 0,
        op_idx: 2,
    };
    let s = thin_plan.node_summary(&site).expect("byte_slab AllocSite");
    assert_eq!(
        s.world,
        PtrWorldKind::World2Linear,
        "align=8 raw alloc with byte deref + byte->wide cast must promote to World2Linear: {s:?}"
    );
    assert!(thin_plan.any_world2_linear());

    let heap = HeapPlan::default();
    verify_ptr_world_plan(&thin_plan, &items, &funcs, &reach, &heap)
        .expect("byte-slab World2Linear plan must pass witness verification");
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end SSA fixture exercising thin Direct RawParts W2 promotion plus fat-slice and arg-escape fail-closed cases"
)]
fn direct_raw_parts_thin_helper_stays_world2_linear_and_fat_or_escaping_fails_closed() {
    let mut tt = build_test_types();
    let u64_ty = TypeId(270);
    let ptr_u64 = TypeId(271);
    let slice_u8 = TypeId(272);
    let ptr_slice_u8 = TypeId(273);
    let unit_ty = TypeId(274);
    tt.interns.types.insert(make_desc(
        u64_ty.0,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W64,
        },
        8,
        false,
    ));
    tt.interns.types.insert(ptr_desc(ptr_u64.0, u64_ty));
    // Non-byte fat slice (`*mut [u64]`) must fail closed out of World2Linear (raw byte slices
    // `*mut [u8]` are explicitly supported for World-2 linear allocators).
    tt.interns
        .types
        .insert(make_desc(slice_u8.0, TypeKind::Slice(u64_ty), 0, true));
    tt.interns.types.insert(ptr_desc(ptr_slice_u8.0, slice_u8));
    tt.interns
        .types
        .insert(make_desc(unit_ty.0, TypeKind::Tuple(Vec::new()), 0, true));
    let s_rust_alloc = tt
        .interns
        .intern_str("_RNvCs4s8WHiLhFPb_7___rustc12___rust_alloc");
    let s_thin_step = tt.interns.intern_str("thin_step");
    let s_make_fat = tt.interns.intern_str("make_fat_slice");
    let s_escape_second = tt.interns.intern_str("escape_second");
    let s_ext_sink = tt.interns.intern_str("ext_raw_sink");
    let interns = Arc::new(tt.interns);

    // Helper A: pure thin raw-pointer helper (`fn thin_step(p: *mut u8, off: usize) -> *mut u8`).
    let thin_step_id = mk_item_id(170);
    let f_thin_step = mk_func(
        thin_step_id,
        vec![tt.ptr_u8, tt.usize_ty],
        tt.ptr_u8,
        vec![val_def(tt.ptr_u8), val_def(tt.usize_ty), val_def(tt.ptr_u8)],
        Vec::new(),
        vec![RBlock {
            params: vec![ValueId::new(0), ValueId::new(1)],
            plain_ops: vec![mk_op(
                OpKind::Binary {
                    op: BinaryOp::Offset,
                    l: ValueId::new(0),
                    r: ValueId::new(1),
                    ty: tt.ptr_u8,
                },
                Some(ValueId::new(2)),
            )],
            term: RTerm::Return(Some(ValueId::new(2))),
        }],
    );

    // Caller A (positive): raw alloc -> byte store -> Direct RawParts thin_step -> *mut u64 read.
    let caller_ok_id = mk_item_id(171);
    let f_caller_ok = mk_func(
        caller_ok_id,
        vec![tt.usize_ty],
        u64_ty,
        vec![
            val_def(tt.usize_ty),
            val_def(tt.usize_ty),
            val_def(tt.usize_ty),
            val_def(tt.ptr_u8),
            val_def(tt.u8_ty),
            val_def(tt.ptr_u8),
            val_def(ptr_u64),
            val_def(u64_ty),
        ],
        Vec::new(),
        vec![RBlock {
            params: vec![ValueId::new(0)],
            plain_ops: vec![
                mk_op(
                    OpKind::Const(ConstTree::Scalar {
                        bits: 64,
                        width: IntWidth::W32,
                    }),
                    Some(ValueId::new(1)),
                ),
                mk_op(
                    OpKind::Const(ConstTree::Scalar {
                        bits: 8,
                        width: IntWidth::W32,
                    }),
                    Some(ValueId::new(2)),
                ),
                mk_op(
                    OpKind::Call {
                        callee: RCallee::Foreign {
                            definition: DefinitionId {
                                crate_id: 0,
                                local_hash: 620,
                            },
                            symbol: s_rust_alloc,
                        },
                        args: vec![ValueId::new(1), ValueId::new(2)],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                    Some(ValueId::new(3)),
                ),
                mk_op(
                    OpKind::Const(ConstTree::Scalar {
                        bits: 0xff,
                        width: IntWidth::W8,
                    }),
                    Some(ValueId::new(4)),
                ),
                mk_op(
                    OpKind::StoreThrough {
                        ptr: ValueId::new(3),
                        v: ValueId::new(4),
                    },
                    None,
                ),
                mk_op(
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: thin_step_id,
                            link_name: s_thin_step,
                        },
                        args: vec![ValueId::new(3), ValueId::new(0)],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::RawParts,
                    },
                    Some(ValueId::new(5)),
                ),
                mk_op(
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId::new(5),
                        from: tt.ptr_u8,
                        to: ptr_u64,
                    },
                    Some(ValueId::new(6)),
                ),
                mk_op(OpKind::Deref(ValueId::new(6)), Some(ValueId::new(7))),
            ],
            term: RTerm::Return(Some(ValueId::new(7))),
        }],
    );

    // Helper B: fat slice return (`fn make_fat_slice(p: *mut u8, n: usize) -> *mut [u8]`).
    let make_fat_id = mk_item_id(172);
    let f_make_fat = mk_func(
        make_fat_id,
        vec![tt.ptr_u8, tt.usize_ty],
        ptr_slice_u8,
        vec![
            val_def(tt.ptr_u8),
            val_def(tt.usize_ty),
            val_def(ptr_slice_u8),
        ],
        Vec::new(),
        vec![RBlock {
            params: vec![ValueId::new(0), ValueId::new(1)],
            plain_ops: vec![mk_op(
                OpKind::Aggregate {
                    ty: ptr_slice_u8,
                    variant: 0,
                    fields: vec![ValueId::new(0), ValueId::new(1)],
                    active_field: None,
                },
                Some(ValueId::new(2)),
            )],
            term: RTerm::Return(Some(ValueId::new(2))),
        }],
    );

    // Caller B (negative): raw alloc flowing through fat-slice Direct RawParts must fail closed.
    let caller_fat_id = mk_item_id(173);
    let f_caller_fat = mk_func(
        caller_fat_id,
        vec![tt.usize_ty],
        u64_ty,
        vec![
            val_def(tt.usize_ty),
            val_def(tt.usize_ty),
            val_def(tt.usize_ty),
            val_def(tt.ptr_u8),
            val_def(tt.u8_ty),
            val_def(ptr_slice_u8),
            val_def(ptr_u64),
            val_def(u64_ty),
        ],
        Vec::new(),
        vec![RBlock {
            params: vec![ValueId::new(0)],
            plain_ops: vec![
                mk_op(
                    OpKind::Const(ConstTree::Scalar {
                        bits: 64,
                        width: IntWidth::W32,
                    }),
                    Some(ValueId::new(1)),
                ),
                mk_op(
                    OpKind::Const(ConstTree::Scalar {
                        bits: 8,
                        width: IntWidth::W32,
                    }),
                    Some(ValueId::new(2)),
                ),
                mk_op(
                    OpKind::Call {
                        callee: RCallee::Foreign {
                            definition: DefinitionId {
                                crate_id: 0,
                                local_hash: 621,
                            },
                            symbol: s_rust_alloc,
                        },
                        args: vec![ValueId::new(1), ValueId::new(2)],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                    Some(ValueId::new(3)),
                ),
                mk_op(
                    OpKind::Const(ConstTree::Scalar {
                        bits: 0xff,
                        width: IntWidth::W8,
                    }),
                    Some(ValueId::new(4)),
                ),
                mk_op(
                    OpKind::StoreThrough {
                        ptr: ValueId::new(3),
                        v: ValueId::new(4),
                    },
                    None,
                ),
                mk_op(
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: make_fat_id,
                            link_name: s_make_fat,
                        },
                        args: vec![ValueId::new(3), ValueId::new(1)],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::RawParts,
                    },
                    Some(ValueId::new(5)),
                ),
                mk_op(
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId::new(3),
                        from: tt.ptr_u8,
                        to: ptr_u64,
                    },
                    Some(ValueId::new(6)),
                ),
                mk_op(OpKind::Deref(ValueId::new(6)), Some(ValueId::new(7))),
            ],
            term: RTerm::Return(Some(ValueId::new(7))),
        }],
    );

    // Helper C: escapes arg 1 (`*mut u8`) to a Foreign sink.
    let escape_second_id = mk_item_id(174);
    let f_escape_second = mk_func(
        escape_second_id,
        vec![tt.usize_ty, tt.ptr_u8],
        unit_ty,
        vec![val_def(tt.usize_ty), val_def(tt.ptr_u8)],
        Vec::new(),
        vec![RBlock {
            params: vec![ValueId::new(0), ValueId::new(1)],
            plain_ops: vec![mk_op(
                OpKind::Call {
                    callee: RCallee::Foreign {
                        definition: DefinitionId {
                            crate_id: 0,
                            local_hash: 622,
                        },
                        symbol: s_ext_sink,
                    },
                    args: vec![ValueId::new(1)],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                None,
            )],
            term: RTerm::Return(None),
        }],
    );

    // Caller C (negative): passes raw alloc as `args[1]` into Direct RawParts `escape_second`.
    // Must connect `FnParam(1)` and fail closed out of World2Linear!
    let caller_esc_id = mk_item_id(175);
    let f_caller_esc = mk_func(
        caller_esc_id,
        vec![tt.usize_ty],
        u64_ty,
        vec![
            val_def(tt.usize_ty),
            val_def(tt.usize_ty),
            val_def(tt.usize_ty),
            val_def(tt.ptr_u8),
            val_def(tt.u8_ty),
            val_def(ptr_u64),
            val_def(u64_ty),
        ],
        Vec::new(),
        vec![RBlock {
            params: vec![ValueId::new(0)],
            plain_ops: vec![
                mk_op(
                    OpKind::Const(ConstTree::Scalar {
                        bits: 64,
                        width: IntWidth::W32,
                    }),
                    Some(ValueId::new(1)),
                ),
                mk_op(
                    OpKind::Const(ConstTree::Scalar {
                        bits: 8,
                        width: IntWidth::W32,
                    }),
                    Some(ValueId::new(2)),
                ),
                mk_op(
                    OpKind::Call {
                        callee: RCallee::Foreign {
                            definition: DefinitionId {
                                crate_id: 0,
                                local_hash: 623,
                            },
                            symbol: s_rust_alloc,
                        },
                        args: vec![ValueId::new(1), ValueId::new(2)],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                    Some(ValueId::new(3)),
                ),
                mk_op(
                    OpKind::Const(ConstTree::Scalar {
                        bits: 0xff,
                        width: IntWidth::W8,
                    }),
                    Some(ValueId::new(4)),
                ),
                mk_op(
                    OpKind::StoreThrough {
                        ptr: ValueId::new(3),
                        v: ValueId::new(4),
                    },
                    None,
                ),
                mk_op(
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: escape_second_id,
                            link_name: s_escape_second,
                        },
                        args: vec![ValueId::new(0), ValueId::new(3)],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::RawParts,
                    },
                    None,
                ),
                mk_op(
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId::new(3),
                        from: tt.ptr_u8,
                        to: ptr_u64,
                    },
                    Some(ValueId::new(5)),
                ),
                mk_op(OpKind::Deref(ValueId::new(5)), Some(ValueId::new(6))),
            ],
            term: RTerm::Return(Some(ValueId::new(6))),
        }],
    );

    let mut items = BTreeMap::new();
    let mut funcs = BTreeMap::new();
    for (name, f) in [
        ("thin_step", f_thin_step),
        ("caller_ok", f_caller_ok),
        ("make_fat_slice", f_make_fat),
        ("caller_fat", f_caller_fat),
        ("escape_second", f_escape_second),
        ("caller_esc", f_caller_esc),
    ] {
        items.insert(JsName::from(name), make_item(name, &f, &interns));
        funcs.insert(JsName::from(name), Ok(f));
    }
    let reach: BTreeSet<JsName> = items.keys().cloned().collect();
    let skip = PtrSkipContext::baseline();
    let config = PtrWorldSolveConfig::from_modes(
        true,
        true,
        World2Mode::Off,
        ByteViewMode::RawByteDerefs,
        true,
        false,
    );

    let part = extract_partition_ptr_world(&items, &funcs, &reach, &BTreeSet::new(), &skip);
    let wire = part.to_wire_bytes();
    let decoded = PtrWorldPartitionSummary::from_wire_bytes(&wire).expect("valid wire");
    let thin_plan = solve_ptr_world(&decoded, config);
    let mono_plan = analyze_ptr_world(&items, &funcs, &reach, &BTreeSet::new(), &skip, config);
    assert_eq!(mono_plan.components, thin_plan.components);

    let s_ok = thin_plan
        .node_summary(&PtrNode::AllocSite {
            item: caller_ok_id,
            block: 0,
            op_idx: 2,
        })
        .expect("caller_ok AllocSite");
    assert_eq!(
        s_ok.world,
        PtrWorldKind::World2Linear,
        "thin Direct RawParts helper must allow World2Linear: {s_ok:?}"
    );
    let s_step_ret = thin_plan
        .node_summary(&PtrNode::FnRet { item: thin_step_id })
        .expect("thin_step FnRet");
    assert_eq!(s_step_ret.world, PtrWorldKind::World2Linear);

    let s_fat = thin_plan
        .node_summary(&PtrNode::AllocSite {
            item: caller_fat_id,
            block: 0,
            op_idx: 2,
        })
        .expect("caller_fat AllocSite");
    assert_ne!(
        s_fat.world,
        PtrWorldKind::World2Linear,
        "fat-slice Direct RawParts return must fail closed out of World2Linear: {s_fat:?}"
    );

    let s_esc = thin_plan
        .node_summary(&PtrNode::AllocSite {
            item: caller_esc_id,
            block: 0,
            op_idx: 2,
        })
        .expect("caller_esc AllocSite");
    assert_ne!(
        s_esc.world,
        PtrWorldKind::World2Linear,
        "Direct RawParts call escaping args[1] must fail closed out of World2Linear: {s_esc:?}"
    );

    let heap = HeapPlan::default();
    verify_ptr_world_plan(&thin_plan, &items, &funcs, &reach, &heap)
        .expect("Direct RawParts World2/fail-closed plan must pass witness verification");
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end SSA fixture mirroring Global::allocate + RawTableInner with EMPTY_GROUP static across Direct RawParts FnRet"
)]
fn direct_raw_parts_allocator_connects_fn_ret_for_scalar_only_raw_alloc() {
    let mut tt = build_test_types();
    let u64_ty = TypeId(280);
    let ptr_u64 = TypeId(281);
    let slice_u8 = TypeId(282);
    let ptr_slice_u8 = TypeId(283);
    let arr_u8_16 = TypeId(284);
    let ref_arr_u8_16 = TypeId(285);
    tt.interns.types.insert(make_desc(
        u64_ty.0,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W64,
        },
        8,
        false,
    ));
    tt.interns.types.insert(ptr_desc(ptr_u64.0, u64_ty));
    // Non-byte fat slice (`*mut [u64]`) must fail closed out of World2Linear (raw byte slices
    // `*mut [u8]` are explicitly supported for World-2 linear allocators).
    tt.interns
        .types
        .insert(make_desc(slice_u8.0, TypeKind::Slice(u64_ty), 0, true));
    tt.interns.types.insert(ptr_desc(ptr_slice_u8.0, slice_u8));
    tt.interns.types.insert(make_desc(
        arr_u8_16.0,
        TypeKind::Array {
            element: tt.u8_ty,
            length: 16,
        },
        16,
        true,
    ));
    tt.interns
        .types
        .insert(ref_desc(ref_arr_u8_16.0, arr_u8_16));
    let s_rust_alloc = tt
        .interns
        .intern_str("_RNvCs4s8WHiLhFPb_7___rustc12___rust_alloc");
    let s_global_alloc = tt.interns.intern_str("global_allocate");
    let s_empty_group = tt.interns.intern_str("EMPTY_GROUP");
    let interns = Arc::new(tt.interns);

    // Helper: mirrors `Global::allocate(size, align) -> *mut [u8]` (returns fat byte slice,
    // no derefs inside the allocator wrapper itself).
    let alloc_fn_id = mk_item_id(180);
    let f_alloc = mk_func(
        alloc_fn_id,
        vec![tt.usize_ty, tt.usize_ty],
        ptr_slice_u8,
        vec![
            val_def(tt.usize_ty),
            val_def(tt.usize_ty),
            val_def(tt.ptr_u8),
            val_def(ptr_slice_u8),
        ],
        Vec::new(),
        vec![RBlock {
            params: vec![ValueId::new(0), ValueId::new(1)],
            plain_ops: vec![
                mk_op(
                    OpKind::Call {
                        callee: RCallee::Foreign {
                            definition: DefinitionId {
                                crate_id: 0,
                                local_hash: 630,
                            },
                            symbol: s_rust_alloc,
                        },
                        args: vec![ValueId::new(0), ValueId::new(1)],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                    Some(ValueId::new(2)),
                ),
                mk_op(
                    OpKind::Aggregate {
                        ty: ptr_slice_u8,
                        variant: 0,
                        fields: vec![ValueId::new(2), ValueId::new(0)],
                        active_field: None,
                    },
                    Some(ValueId::new(3)),
                ),
            ],
            term: RTerm::Return(Some(ValueId::new(3))),
        }],
    );

    // Caller: mirrors `RawTableInner::new_uninitialized` calling `Global::allocate` via Direct
    // `CallSemantic::RawParts`, mixing with `EMPTY_GROUP` static, and reading `u8` + `u64`.
    let table_id = mk_item_id(181);
    let f_table = mk_func(
        table_id,
        vec![tt.usize_ty],
        u64_ty,
        vec![
            val_def(tt.usize_ty),   // 0: cond
            val_def(tt.usize_ty),   // 1: sz
            val_def(tt.usize_ty),   // 2: align
            val_def(ptr_slice_u8),  // 3: slice from global_allocate
            val_def(tt.ptr_u8),     // 4: thin data ptr
            val_def(ref_arr_u8_16), // 5: EMPTY_GROUP static
            val_def(tt.ptr_u8),     // 6: static as *mut u8
            val_def(tt.ptr_u8),     // 7: merged ctrl ptr
            val_def(tt.u8_ty),      // 8: ctrl byte load
            val_def(ptr_u64),       // 9: group u64 ptr
            val_def(u64_ty),        // 10: group u64 load
        ],
        Vec::new(),
        vec![
            RBlock {
                params: vec![ValueId::new(0)],
                plain_ops: vec![
                    mk_op(
                        OpKind::Const(ConstTree::Scalar {
                            bits: 64,
                            width: IntWidth::W32,
                        }),
                        Some(ValueId::new(1)),
                    ),
                    mk_op(
                        OpKind::Const(ConstTree::Scalar {
                            bits: 8,
                            width: IntWidth::W32,
                        }),
                        Some(ValueId::new(2)),
                    ),
                ],
                term: RTerm::Switch {
                    scrut: ValueId::new(0),
                    scrut_ty: tt.usize_ty,
                    cases: vec![SwitchCase {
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
                plain_ops: vec![
                    mk_op(
                        OpKind::Call {
                            callee: RCallee::Direct {
                                item: alloc_fn_id,
                                link_name: s_global_alloc,
                            },
                            args: vec![ValueId::new(1), ValueId::new(2)],
                            track_caller: CallerLocation::None,
                            semantic: CallSemantic::RawParts,
                        },
                        Some(ValueId::new(3)),
                    ),
                    mk_op(
                        OpKind::Cast {
                            kind: CastKind::PtrToPtr,
                            v: ValueId::new(3),
                            from: ptr_slice_u8,
                            to: tt.ptr_u8,
                        },
                        Some(ValueId::new(4)),
                    ),
                ],
                term: RTerm::Goto(BlockTarget {
                    block: RBlockId::new(3),
                    args: vec![ValueId::new(4)],
                }),
            },
            RBlock {
                params: Vec::new(),
                plain_ops: vec![
                    mk_op(
                        OpKind::Const(ConstTree::Global {
                            target: GlobalReference::Static(StaticRef {
                                definition: DefinitionId {
                                    crate_id: 0,
                                    local_hash: 631,
                                },
                                link_name: s_empty_group,
                            }),
                            offset: 0,
                        }),
                        Some(ValueId::new(5)),
                    ),
                    mk_op(
                        OpKind::Cast {
                            kind: CastKind::PtrToPtr,
                            v: ValueId::new(5),
                            from: ref_arr_u8_16,
                            to: tt.ptr_u8,
                        },
                        Some(ValueId::new(6)),
                    ),
                ],
                term: RTerm::Goto(BlockTarget {
                    block: RBlockId::new(3),
                    args: vec![ValueId::new(6)],
                }),
            },
            RBlock {
                params: vec![ValueId::new(7)],
                plain_ops: vec![
                    mk_op(OpKind::Deref(ValueId::new(7)), Some(ValueId::new(8))),
                    mk_op(
                        OpKind::Cast {
                            kind: CastKind::PtrToPtr,
                            v: ValueId::new(7),
                            from: tt.ptr_u8,
                            to: ptr_u64,
                        },
                        Some(ValueId::new(9)),
                    ),
                    mk_op(OpKind::Deref(ValueId::new(9)), Some(ValueId::new(10))),
                ],
                term: RTerm::Return(Some(ValueId::new(10))),
            },
        ],
    );

    let mut items = BTreeMap::new();
    let mut funcs = BTreeMap::new();
    items.insert(
        JsName::from("global_allocate"),
        make_item("global_allocate", &f_alloc, &interns),
    );
    funcs.insert(JsName::from("global_allocate"), Ok(f_alloc));
    items.insert(
        JsName::from("table_new"),
        make_item("table_new", &f_table, &interns),
    );
    funcs.insert(JsName::from("table_new"), Ok(f_table));
    let reach: BTreeSet<JsName> = items.keys().cloned().collect();
    let skip = PtrSkipContext::baseline();
    let config = PtrWorldSolveConfig::from_modes(
        true,
        true,
        World2Mode::Off,
        ByteViewMode::RawByteDerefs,
        true,
        false,
    );

    let part = extract_partition_ptr_world(&items, &funcs, &reach, &BTreeSet::new(), &skip);
    let wire = part.to_wire_bytes();
    let decoded = PtrWorldPartitionSummary::from_wire_bytes(&wire).expect("valid wire");
    let thin_plan = solve_ptr_world(&decoded, config);
    let mono_plan = analyze_ptr_world(&items, &funcs, &reach, &BTreeSet::new(), &skip, config);
    assert_eq!(mono_plan.components, thin_plan.components);

    let alloc_site = PtrNode::AllocSite {
        item: alloc_fn_id,
        block: 0,
        op_idx: 0,
    };
    let s = thin_plan
        .node_summary(&alloc_site)
        .expect("global_allocate AllocSite");
    assert_ne!(
        s.world,
        PtrWorldKind::World2Linear,
        "fat slice + EMPTY_GROUP static must stay out of World2Linear: {s:?}"
    );
    assert!(
        s.scalar_only_raw_alloc,
        "connecting Direct RawParts FnRet must promote global_allocate AllocSite to scalar_only_raw_alloc: {s:?}"
    );

    let heap = HeapPlan::default();
    verify_ptr_world_plan(&thin_plan, &items, &funcs, &reach, &heap)
        .expect("Global::allocate + RawTableInner plan must pass witness verification");
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end World2Linear test for W2Static + ConstSlot + mixed-W1 fail-closed + ThinLTO parity + witness verification"
)]
fn w2_static_and_const_slot_allow_world2_linear_and_fail_closed_when_mixed_with_world1() {
    use mires_object::jir::semantic::{GlobalReference, StaticBody, StaticRef};

    let mut tt = build_test_types();
    let u64_ty = TypeId(310);
    let ptr_u64 = TypeId(311);
    let arr16_u8 = TypeId(312);
    let ref_arr16_u8 = TypeId(313);
    tt.interns.types.insert(make_desc(
        u64_ty.0,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W64,
        },
        8,
        false,
    ));
    tt.interns.types.insert(ptr_desc(ptr_u64.0, u64_ty));
    tt.interns.types.insert(make_desc(
        arr16_u8.0,
        TypeKind::Array {
            element: tt.u8_ty,
            length: 16,
        },
        16,
        true,
    ));
    tt.interns.types.insert(ref_desc(ref_arr16_u8.0, arr16_u8));

    let s_rust_alloc = tt
        .interns
        .intern_str("_RNvCs4s8WHiLhFPb_7___rustc12___rust_alloc");
    let s_empty_w2 = tt.interns.intern_str("EMPTY_W2_GROUP");
    let s_empty_mixed = tt.interns.intern_str("EMPTY_MIXED_GROUP");
    let interns = Arc::new(tt.interns);

    let make_static_item = |name: &str, def_hash: u64, mutable: bool| -> LinkItem {
        let init = ConstTree::Aggregate(
            (0..16)
                .map(|_| ConstTree::Scalar {
                    bits: 0xff,
                    width: IntWidth::W8,
                })
                .collect(),
        );
        let item_id = ItemId {
            definition: DefinitionId {
                crate_id: 9,
                local_hash: def_hash,
            },
            instantiation: 0,
        };
        let sb = StaticBody {
            item: item_id,
            ty: arr16_u8,
            mutable,
            init,
        };
        let summary = mires_object::jir::summary::ItemSummary::synthetic_available(
            JsName::from(name),
            Some(item_id),
        );
        LinkItem {
            name: JsName::from(name),
            kind: ItemKind::Static,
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
                Body::Static(sb),
                mires_object::jir::origin::OriginTable::empty(mires_object::jir::interns::StrId(0)),
                Arc::clone(&interns),
            ),
        }
    };

    // Pure World-2 consumer: merges `EMPTY_W2_GROUP` static + `ConstSlot` + raw alloc -> byte + u64 read.
    let pure_fn_id = mk_item_id(210);
    let f_pure = mk_func(
        pure_fn_id,
        vec![tt.usize_ty],
        u64_ty,
        vec![
            val_def(tt.usize_ty), // 0: cond
            val_def(tt.usize_ty), // 1: size
            val_def(tt.usize_ty), // 2: align
            val_def(tt.ptr_u8),   // 3: alloc ptr
            val_def(tt.ptr_u8),   // 4: static ptr
            val_def(tt.ptr_u8),   // 5: const_slot ptr
            val_def(tt.ptr_u8),   // 6: merged phi
            val_def(tt.u8_ty),    // 7: byte read
            val_def(ptr_u64),     // 8: cast *mut u64
            val_def(u64_ty),      // 9: u64 read
        ],
        Vec::new(),
        vec![
            RBlock {
                params: vec![ValueId::new(0)],
                plain_ops: vec![
                    mk_op(
                        OpKind::Const(ConstTree::Scalar {
                            bits: 64,
                            width: IntWidth::W32,
                        }),
                        Some(ValueId::new(1)),
                    ),
                    mk_op(
                        OpKind::Const(ConstTree::Scalar {
                            bits: 8,
                            width: IntWidth::W32,
                        }),
                        Some(ValueId::new(2)),
                    ),
                    mk_op(
                        OpKind::Call {
                            callee: RCallee::Foreign {
                                definition: DefinitionId {
                                    crate_id: 0,
                                    local_hash: 701,
                                },
                                symbol: s_rust_alloc,
                            },
                            args: vec![ValueId::new(1), ValueId::new(2)],
                            track_caller: CallerLocation::None,
                            semantic: CallSemantic::Ordinary,
                        },
                        Some(ValueId::new(3)),
                    ),
                    mk_op(
                        OpKind::Const(ConstTree::Global {
                            target: GlobalReference::Static(StaticRef {
                                definition: DefinitionId {
                                    crate_id: 9,
                                    local_hash: 710,
                                },
                                link_name: s_empty_w2,
                            }),
                            offset: 0,
                        }),
                        Some(ValueId::new(4)),
                    ),
                    mk_op(
                        OpKind::Const(ConstTree::ConstSlot {
                            elements: (0..16)
                                .map(|_| ConstTree::Scalar {
                                    bits: 0xff,
                                    width: IntWidth::W8,
                                })
                                .collect(),
                            index: 0,
                        }),
                        Some(ValueId::new(5)),
                    ),
                ],
                term: RTerm::Switch {
                    scrut: ValueId::new(0),
                    scrut_ty: tt.usize_ty,
                    cases: vec![
                        SwitchCase {
                            value: 0,
                            target: BlockTarget {
                                block: RBlockId::new(1),
                                args: vec![ValueId::new(4)],
                            },
                        },
                        SwitchCase {
                            value: 1,
                            target: BlockTarget {
                                block: RBlockId::new(1),
                                args: vec![ValueId::new(5)],
                            },
                        },
                    ],
                    default: BlockTarget {
                        block: RBlockId::new(1),
                        args: vec![ValueId::new(3)],
                    },
                },
            },
            RBlock {
                params: vec![ValueId::new(6)],
                plain_ops: vec![
                    mk_op(OpKind::Deref(ValueId::new(6)), Some(ValueId::new(7))),
                    mk_op(
                        OpKind::Cast {
                            kind: CastKind::PtrToPtr,
                            v: ValueId::new(6),
                            from: tt.ptr_u8,
                            to: ptr_u64,
                        },
                        Some(ValueId::new(8)),
                    ),
                    mk_op(OpKind::Deref(ValueId::new(8)), Some(ValueId::new(9))),
                ],
                term: RTerm::Return(Some(ValueId::new(9))),
            },
        ],
    );

    // Mixed static consumer: merges `EMPTY_MIXED_GROUP` with a World-1 stack local -> MUST fail closed!
    let mixed_fn_id = mk_item_id(211);
    let f_mixed = mk_func(
        mixed_fn_id,
        vec![tt.usize_ty, tt.u8_ty],
        u64_ty,
        vec![
            val_def(tt.usize_ty), // 0: cond
            val_def(tt.u8_ty),    // 1: stack byte
            val_def(tt.usize_ty), // 2: size
            val_def(tt.usize_ty), // 3: align
            val_def(tt.ptr_u8),   // 4: alloc ptr
            val_def(tt.ptr_u8),   // 5: static ptr
            val_def(tt.ptr_u8),   // 6: stack raw view
            val_def(tt.ptr_u8),   // 7: merged phi
            val_def(tt.u8_ty),    // 8: byte read
            val_def(ptr_u64),     // 9: cast *mut u64
            val_def(u64_ty),      // 10: u64 read
        ],
        Vec::new(),
        vec![
            RBlock {
                params: vec![ValueId::new(0), ValueId::new(1)],
                plain_ops: vec![
                    mk_op(
                        OpKind::Const(ConstTree::Scalar {
                            bits: 64,
                            width: IntWidth::W32,
                        }),
                        Some(ValueId::new(2)),
                    ),
                    mk_op(
                        OpKind::Const(ConstTree::Scalar {
                            bits: 8,
                            width: IntWidth::W32,
                        }),
                        Some(ValueId::new(3)),
                    ),
                    mk_op(
                        OpKind::Call {
                            callee: RCallee::Foreign {
                                definition: DefinitionId {
                                    crate_id: 0,
                                    local_hash: 702,
                                },
                                symbol: s_rust_alloc,
                            },
                            args: vec![ValueId::new(2), ValueId::new(3)],
                            track_caller: CallerLocation::None,
                            semantic: CallSemantic::Ordinary,
                        },
                        Some(ValueId::new(4)),
                    ),
                    mk_op(
                        OpKind::Const(ConstTree::Global {
                            target: GlobalReference::Static(StaticRef {
                                definition: DefinitionId {
                                    crate_id: 9,
                                    local_hash: 711,
                                },
                                link_name: s_empty_mixed,
                            }),
                            offset: 0,
                        }),
                        Some(ValueId::new(5)),
                    ),
                    mk_op(
                        OpKind::RawView {
                            root: Root::Value(ValueId::new(1)),
                            path: Vec::new(),
                            mutable: false,
                        },
                        Some(ValueId::new(6)),
                    ),
                ],
                term: RTerm::Switch {
                    scrut: ValueId::new(0),
                    scrut_ty: tt.usize_ty,
                    cases: vec![
                        SwitchCase {
                            value: 0,
                            target: BlockTarget {
                                block: RBlockId::new(1),
                                args: vec![ValueId::new(5)],
                            },
                        },
                        SwitchCase {
                            value: 1,
                            target: BlockTarget {
                                block: RBlockId::new(1),
                                args: vec![ValueId::new(6)],
                            },
                        },
                    ],
                    default: BlockTarget {
                        block: RBlockId::new(1),
                        args: vec![ValueId::new(4)],
                    },
                },
            },
            RBlock {
                params: vec![ValueId::new(7)],
                plain_ops: vec![
                    mk_op(OpKind::Deref(ValueId::new(7)), Some(ValueId::new(8))),
                    mk_op(
                        OpKind::Cast {
                            kind: CastKind::PtrToPtr,
                            v: ValueId::new(7),
                            from: tt.ptr_u8,
                            to: ptr_u64,
                        },
                        Some(ValueId::new(9)),
                    ),
                    mk_op(OpKind::Deref(ValueId::new(9)), Some(ValueId::new(10))),
                ],
                term: RTerm::Return(Some(ValueId::new(10))),
            },
        ],
    );

    let mut items = BTreeMap::new();
    let mut funcs = BTreeMap::new();
    items.insert(
        JsName::from("EMPTY_W2_GROUP"),
        make_static_item("EMPTY_W2_GROUP", 710, false),
    );
    items.insert(
        JsName::from("EMPTY_MIXED_GROUP"),
        make_static_item("EMPTY_MIXED_GROUP", 711, false),
    );
    items.insert(
        JsName::from("pure_w2_table"),
        make_item("pure_w2_table", &f_pure, &interns),
    );
    funcs.insert(JsName::from("pure_w2_table"), Ok(f_pure));
    items.insert(
        JsName::from("mixed_table"),
        make_item("mixed_table", &f_mixed, &interns),
    );
    funcs.insert(JsName::from("mixed_table"), Ok(f_mixed));

    let reach: BTreeSet<JsName> = items.keys().cloned().collect();
    let skip = PtrSkipContext::baseline();
    let config = PtrWorldSolveConfig::from_modes(
        true,
        true,
        World2Mode::Active { all_raw: false },
        ByteViewMode::RawByteDerefs,
        true,
        false,
    );

    let part = extract_partition_ptr_world(&items, &funcs, &reach, &BTreeSet::new(), &skip);
    let decoded =
        PtrWorldPartitionSummary::from_wire_bytes(&part.to_wire_bytes()).expect("wire round-trip");
    let thin_plan = solve_ptr_world(&decoded, config);
    let mono_plan = analyze_ptr_world(&items, &funcs, &reach, &BTreeSet::new(), &skip, config);
    assert_eq!(mono_plan.components, thin_plan.components);

    let s_w2_static = thin_plan
        .node_summary(&PtrNode::Static {
            name_hash: super::static_name_hash("EMPTY_W2_GROUP"),
        })
        .expect("EMPTY_W2_GROUP summary");
    assert_eq!(
        s_w2_static.world,
        PtrWorldKind::World2Linear,
        "immutable scalar static + ConstSlot in isolated raw-alloc component must promote to World2Linear: {s_w2_static:?}"
    );
    let s_mixed_static = thin_plan
        .node_summary(&PtrNode::Static {
            name_hash: super::static_name_hash("EMPTY_MIXED_GROUP"),
        })
        .expect("EMPTY_MIXED_GROUP summary");
    assert_ne!(
        s_mixed_static.world,
        PtrWorldKind::World2Linear,
        "static mixed with World-1 stack pointer must fail closed out of World2Linear: {s_mixed_static:?}"
    );

    let heap = HeapPlan::default();
    verify_ptr_world_plan(&thin_plan, &items, &funcs, &reach, &heap)
        .expect("W2Static + ConstSlot plan must pass witness verification");
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies full hashbrown World2Linear pattern: single-ptr-field Result isolation, metadata-only &[u8] borrow, size_of_val, MaybeUninit<[u8; 4]> typed_swap, &usize scalar ref, and fail-closed escaping &[u8] / &[u8; 4]"
)]
fn w2_hashbrown_pattern_byte_slice_borrow_size_of_val_byte_array_swap_and_scalar_ref() {
    use mires_object::jir::types::{FieldDescriptor, FieldKey, LayoutFacts};

    let mut tt = build_test_types();
    let result_def = DefinitionId {
        crate_id: 7,
        local_hash: 900,
    };
    let mu_def = DefinitionId {
        crate_id: 7,
        local_hash: 901,
    };
    let u64_ty = TypeId(410);
    let ptr_u64 = TypeId(411);
    let slice_u8 = TypeId(412);
    let ptr_slice_u8 = TypeId(413);
    let ref_slice_u8 = TypeId(414);
    let arr4_u8 = TypeId(415);
    let mu_arr4_u8 = TypeId(416);
    let ptr_mu_arr4_u8 = TypeId(417);
    let ref_mu_arr4_u8 = TypeId(418);
    let ref_arr4_u8 = TypeId(419);
    let ptr_usize = TypeId(420);
    let ref_usize = TypeId(421);
    let unit_ty = TypeId(422);
    let res_ptr_slice = TypeId(423);
    let ptr_arr4_u8 = TypeId(424);

    tt.interns.types.insert(make_desc(
        u64_ty.0,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W64,
        },
        8,
        false,
    ));
    tt.interns.types.insert(ptr_desc(ptr_u64.0, u64_ty));
    tt.interns
        .types
        .insert(make_desc(slice_u8.0, TypeKind::Slice(tt.u8_ty), 0, true));
    tt.interns.types.insert(ptr_desc(ptr_slice_u8.0, slice_u8));
    tt.interns.types.insert(ref_desc(ref_slice_u8.0, slice_u8));
    tt.interns.types.insert(make_desc(
        arr4_u8.0,
        TypeKind::Array {
            element: tt.u8_ty,
            length: 4,
        },
        4,
        true,
    ));
    // `MaybeUninit<[u8; 4]>`: transparent union peeling to `[u8; 4]` with `is_indirect = false` (`PointerForm::Slot`).
    let mu_name = tt.interns.intern_str("MaybeUninit");
    let mut mu_desc = make_desc(
        mu_arr4_u8.0,
        TypeKind::Adt {
            def: mu_def,
            args: Vec::new(),
            abi: NominalAbi::Transparent,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Union {
                name: mu_name,
                fields: vec![FieldDescriptor {
                    key: FieldKey::Transparent,
                    ty: arr4_u8,
                    offset: 0,
                }]
                .into(),
                opaque: false,
            },
        },
        4,
        false,
    );
    mu_desc.js.peeled = arr4_u8;
    mu_desc.js.crosses_transparent_union = true;
    tt.interns.types.insert(mu_desc);
    tt.interns
        .types
        .insert(ptr_desc(ptr_mu_arr4_u8.0, mu_arr4_u8));
    tt.interns
        .types
        .insert(ref_desc(ref_mu_arr4_u8.0, mu_arr4_u8));
    tt.interns.types.insert(ptr_desc(ptr_arr4_u8.0, arr4_u8));
    tt.interns.types.insert(ref_desc(ref_arr4_u8.0, arr4_u8));
    tt.interns.types.insert(ptr_desc(ptr_usize.0, tt.usize_ty));
    tt.interns.types.insert(ref_desc(ref_usize.0, tt.usize_ty));
    tt.interns
        .types
        .insert(make_desc(unit_ty.0, TypeKind::Tuple(Vec::new()), 0, false));
    let mut res_desc = make_result_enum_desc(
        res_ptr_slice.0,
        result_def,
        &mut tt.interns,
        ptr_slice_u8,
        unit_ty,
    );
    res_desc.layout = LayoutFacts::sized(12, std::num::NonZeroU64::new(4).unwrap());
    tt.interns.types.insert(res_desc);

    let s_rust_alloc = tt
        .interns
        .intern_str("_RNvCs4s8WHiLhFPb_7___rustc12___rust_alloc");
    let s_write_bytes = tt.interns.intern_str("write_bytes");
    let s_size_of_val = tt.interns.intern_str("size_of_val");
    let s_typed_swap = tt.interns.intern_str("typed_swap_nonoverlapping");
    let s_ext_sink = tt.interns.intern_str("ext_sink");
    let interns = Arc::new(tt.interns);

    // 1. Positive: full hashbrown pattern in one component -> MUST promote to World2Linear!
    let hb_id = mk_item_id(220);
    let f_hb = mk_func(
        hb_id,
        vec![tt.usize_ty],
        tt.usize_ty,
        vec![
            val_def(tt.usize_ty),    // 0: len
            val_def(tt.usize_ty),    // 1: align
            val_def(tt.ptr_u8),      // 2: raw alloc
            val_def(ptr_slice_u8),   // 3: SliceView *mut [u8]
            val_def(res_ptr_slice),  // 4: Result::Ok(*mut [u8]) (single-ptr-field enum)
            val_def(ptr_slice_u8),   // 5: extracted *mut [u8]
            val_def(ref_slice_u8),   // 6: metadata/addr-only &mut [u8]
            val_def(ptr_slice_u8),   // 7: RawView([Deref]) *mut [u8]
            val_def(tt.ptr_u8),      // 8: Cast *mut [u8] -> *mut u8
            val_def(tt.u8_ty),       // 9: 0xff
            val_def(tt.usize_ty),    // 10: size_of_val(*mut [u8])
            val_def(ptr_mu_arr4_u8), // 11: *mut MaybeUninit<[u8; 4]>
            val_def(ref_mu_arr4_u8), // 12: &mut MaybeUninit<[u8; 4]>
            val_def(ptr_usize),      // 13: *mut usize
            val_def(ref_usize),      // 14: &usize
            val_def(tt.usize_ty),    // 15: *(&usize)
            val_def(tt.u8_ty),       // 16: byte deref
        ],
        Vec::new(),
        vec![RBlock {
            params: vec![ValueId::new(0)],
            plain_ops: vec![
                mk_op(
                    OpKind::Const(ConstTree::Scalar {
                        bits: 8,
                        width: IntWidth::W32,
                    }),
                    Some(ValueId::new(1)),
                ),
                mk_op(
                    OpKind::Call {
                        callee: RCallee::Foreign {
                            definition: DefinitionId {
                                crate_id: 0,
                                local_hash: 801,
                            },
                            symbol: s_rust_alloc,
                        },
                        args: vec![ValueId::new(0), ValueId::new(1)],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                    Some(ValueId::new(2)),
                ),
                mk_op(
                    OpKind::SliceView {
                        ptr: ValueId::new(2),
                        len: ValueId::new(0),
                    },
                    Some(ValueId::new(3)),
                ),
                mk_op(
                    OpKind::Aggregate {
                        ty: res_ptr_slice,
                        variant: 0,
                        fields: vec![ValueId::new(3)],
                        active_field: None,
                    },
                    Some(ValueId::new(4)),
                ),
                mk_op(
                    OpKind::Field {
                        base: ValueId::new(4),
                        variant: Some(0),
                        field: 0,
                    },
                    Some(ValueId::new(5)),
                ),
                mk_op(
                    OpKind::BorrowView {
                        root: Root::Value(ValueId::new(5)),
                        path: vec![Proj::Deref],
                        mutable: true,
                    },
                    Some(ValueId::new(6)),
                ),
                mk_op(
                    OpKind::RawView {
                        root: Root::Value(ValueId::new(6)),
                        path: vec![Proj::Deref],
                        mutable: true,
                    },
                    Some(ValueId::new(7)),
                ),
                mk_op(
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId::new(7),
                        from: ptr_slice_u8,
                        to: tt.ptr_u8,
                    },
                    Some(ValueId::new(8)),
                ),
                mk_op(
                    OpKind::Const(ConstTree::Scalar {
                        bits: 0xff,
                        width: IntWidth::W8,
                    }),
                    Some(ValueId::new(9)),
                ),
                mk_op(
                    OpKind::Intrinsic {
                        name: s_write_bytes,
                        types: vec![tt.u8_ty],
                        args: vec![ValueId::new(8), ValueId::new(9), ValueId::new(0)],
                        fallback: None,
                        track_caller: CallerLocation::None,
                    },
                    None,
                ),
                mk_op(
                    OpKind::Intrinsic {
                        name: s_size_of_val,
                        types: vec![slice_u8],
                        args: vec![ValueId::new(7)],
                        fallback: None,
                        track_caller: CallerLocation::None,
                    },
                    Some(ValueId::new(10)),
                ),
                mk_op(
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId::new(8),
                        from: tt.ptr_u8,
                        to: ptr_mu_arr4_u8,
                    },
                    Some(ValueId::new(11)),
                ),
                mk_op(
                    OpKind::BorrowView {
                        root: Root::Value(ValueId::new(11)),
                        path: vec![Proj::Deref],
                        mutable: true,
                    },
                    Some(ValueId::new(12)),
                ),
                mk_op(
                    OpKind::Intrinsic {
                        name: s_typed_swap,
                        types: vec![mu_arr4_u8],
                        args: vec![ValueId::new(12), ValueId::new(11)],
                        fallback: None,
                        track_caller: CallerLocation::None,
                    },
                    None,
                ),
                mk_op(
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId::new(8),
                        from: tt.ptr_u8,
                        to: ptr_usize,
                    },
                    Some(ValueId::new(13)),
                ),
                mk_op(
                    OpKind::BorrowView {
                        root: Root::Value(ValueId::new(13)),
                        path: vec![Proj::Deref],
                        mutable: false,
                    },
                    Some(ValueId::new(14)),
                ),
                mk_op(OpKind::Deref(ValueId::new(14)), Some(ValueId::new(15))),
                mk_op(OpKind::Deref(ValueId::new(8)), Some(ValueId::new(16))),
            ],
            term: RTerm::Return(Some(ValueId::new(15))),
        }],
    );

    // 2. Unrelated World-1 `Result<*mut [u8], ()>` producer/sink: MUST NOT poison `f_hb`!
    let w1_res_id = mk_item_id(221);
    let f_w1_res = mk_func(
        w1_res_id,
        vec![tt.u8_ty, tt.usize_ty],
        res_ptr_slice,
        vec![
            val_def(tt.u8_ty),
            val_def(tt.usize_ty),
            val_def(tt.ptr_u8),
            val_def(ptr_slice_u8),
            val_def(res_ptr_slice),
        ],
        Vec::new(),
        vec![RBlock {
            params: vec![ValueId::new(0), ValueId::new(1)],
            plain_ops: vec![
                mk_op(
                    OpKind::RawView {
                        root: Root::Value(ValueId::new(0)),
                        path: Vec::new(),
                        mutable: false,
                    },
                    Some(ValueId::new(2)),
                ),
                mk_op(
                    OpKind::SliceView {
                        ptr: ValueId::new(2),
                        len: ValueId::new(1),
                    },
                    Some(ValueId::new(3)),
                ),
                mk_op(
                    OpKind::Aggregate {
                        ty: res_ptr_slice,
                        variant: 0,
                        fields: vec![ValueId::new(3)],
                        active_field: None,
                    },
                    Some(ValueId::new(4)),
                ),
            ],
            term: RTerm::Return(Some(ValueId::new(4))),
        }],
    );

    // 3. Negative A: escaping `&mut [u8]` passed to foreign call -> MUST fail closed out of World2Linear!
    let esc_slice_id = mk_item_id(222);
    let f_esc_slice = mk_func(
        esc_slice_id,
        vec![tt.usize_ty],
        u64_ty,
        vec![
            val_def(tt.usize_ty),
            val_def(tt.usize_ty),
            val_def(tt.ptr_u8),
            val_def(ptr_slice_u8),
            val_def(ref_slice_u8),
            val_def(ptr_u64),
            val_def(u64_ty),
            val_def(tt.u8_ty),
        ],
        Vec::new(),
        vec![RBlock {
            params: vec![ValueId::new(0)],
            plain_ops: vec![
                mk_op(
                    OpKind::Const(ConstTree::Scalar {
                        bits: 8,
                        width: IntWidth::W32,
                    }),
                    Some(ValueId::new(1)),
                ),
                mk_op(
                    OpKind::Call {
                        callee: RCallee::Foreign {
                            definition: DefinitionId {
                                crate_id: 0,
                                local_hash: 802,
                            },
                            symbol: s_rust_alloc,
                        },
                        args: vec![ValueId::new(0), ValueId::new(1)],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                    Some(ValueId::new(2)),
                ),
                mk_op(
                    OpKind::SliceView {
                        ptr: ValueId::new(2),
                        len: ValueId::new(0),
                    },
                    Some(ValueId::new(3)),
                ),
                mk_op(
                    OpKind::BorrowView {
                        root: Root::Value(ValueId::new(3)),
                        path: vec![Proj::Deref],
                        mutable: true,
                    },
                    Some(ValueId::new(4)),
                ),
                mk_op(
                    OpKind::Call {
                        callee: RCallee::Foreign {
                            definition: DefinitionId {
                                crate_id: 0,
                                local_hash: 803,
                            },
                            symbol: s_ext_sink,
                        },
                        args: vec![ValueId::new(4)],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                    None,
                ),
                mk_op(
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId::new(2),
                        from: tt.ptr_u8,
                        to: ptr_u64,
                    },
                    Some(ValueId::new(5)),
                ),
                mk_op(OpKind::Deref(ValueId::new(5)), Some(ValueId::new(6))),
                mk_op(OpKind::Deref(ValueId::new(2)), Some(ValueId::new(7))),
            ],
            term: RTerm::Return(Some(ValueId::new(6))),
        }],
    );

    // 4. Negative B: direct `&mut [u8; 4]` (indirect pointee, NOT MaybeUninit) -> MUST fail closed!
    let ind_arr_ref_id = mk_item_id(223);
    let f_ind_arr_ref = mk_func(
        ind_arr_ref_id,
        vec![tt.usize_ty],
        u64_ty,
        vec![
            val_def(tt.usize_ty),
            val_def(tt.usize_ty),
            val_def(tt.ptr_u8),
            val_def(ptr_arr4_u8),
            val_def(ref_arr4_u8),
            val_def(ptr_u64),
            val_def(u64_ty),
            val_def(tt.u8_ty),
        ],
        Vec::new(),
        vec![RBlock {
            params: vec![ValueId::new(0)],
            plain_ops: vec![
                mk_op(
                    OpKind::Const(ConstTree::Scalar {
                        bits: 8,
                        width: IntWidth::W32,
                    }),
                    Some(ValueId::new(1)),
                ),
                mk_op(
                    OpKind::Call {
                        callee: RCallee::Foreign {
                            definition: DefinitionId {
                                crate_id: 0,
                                local_hash: 804,
                            },
                            symbol: s_rust_alloc,
                        },
                        args: vec![ValueId::new(0), ValueId::new(1)],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                    Some(ValueId::new(2)),
                ),
                mk_op(
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId::new(2),
                        from: tt.ptr_u8,
                        to: ptr_arr4_u8,
                    },
                    Some(ValueId::new(3)),
                ),
                mk_op(
                    OpKind::BorrowView {
                        root: Root::Value(ValueId::new(3)),
                        path: vec![Proj::Deref],
                        mutable: true,
                    },
                    Some(ValueId::new(4)),
                ),
                mk_op(
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId::new(2),
                        from: tt.ptr_u8,
                        to: ptr_u64,
                    },
                    Some(ValueId::new(5)),
                ),
                mk_op(OpKind::Deref(ValueId::new(5)), Some(ValueId::new(6))),
                mk_op(OpKind::Deref(ValueId::new(2)), Some(ValueId::new(7))),
            ],
            term: RTerm::Return(Some(ValueId::new(6))),
        }],
    );

    let mut items = BTreeMap::new();
    let mut funcs = BTreeMap::new();
    for (name, f) in [
        ("hb_table", f_hb),
        ("w1_res_user", f_w1_res),
        ("esc_slice_user", f_esc_slice),
        ("ind_arr_ref_user", f_ind_arr_ref),
    ] {
        items.insert(JsName::from(name), make_item(name, &f, &interns));
        funcs.insert(JsName::from(name), Ok(f));
    }

    let reach: BTreeSet<JsName> = items.keys().cloned().collect();
    let skip = PtrSkipContext::baseline();
    let config = PtrWorldSolveConfig::from_modes(
        true,
        true,
        World2Mode::Active { all_raw: false },
        ByteViewMode::RawByteDerefs,
        true,
        false,
    );

    let part = extract_partition_ptr_world(&items, &funcs, &reach, &BTreeSet::new(), &skip);
    let decoded =
        PtrWorldPartitionSummary::from_wire_bytes(&part.to_wire_bytes()).expect("wire round-trip");
    let thin_plan = solve_ptr_world(&decoded, config);
    let mono_plan = analyze_ptr_world(&items, &funcs, &reach, &BTreeSet::new(), &skip, config);
    assert_eq!(mono_plan.components, thin_plan.components);

    let s_hb = thin_plan
        .node_summary(&PtrNode::AllocSite {
            item: hb_id,
            block: 0,
            op_idx: 1,
        })
        .expect("hb_table AllocSite");
    assert_eq!(
        s_hb.world,
        PtrWorldKind::World2Linear,
        "full hashbrown pattern must promote to World2Linear even alongside unrelated World-1 Result<*mut [u8], ()>: {s_hb:?}"
    );

    let s_esc = thin_plan
        .node_summary(&PtrNode::AllocSite {
            item: esc_slice_id,
            block: 0,
            op_idx: 1,
        })
        .expect("esc_slice AllocSite");
    assert_ne!(
        s_esc.world,
        PtrWorldKind::World2Linear,
        "escaping &mut [u8] borrow must fail closed out of World2Linear: {s_esc:?}"
    );

    let s_ind = thin_plan
        .node_summary(&PtrNode::AllocSite {
            item: ind_arr_ref_id,
            block: 0,
            op_idx: 1,
        })
        .expect("ind_arr_ref AllocSite");
    assert_ne!(
        s_ind.world,
        PtrWorldKind::World2Linear,
        "direct &mut [u8; 4] (indirect pointee) borrow must fail closed out of World2Linear: {s_ind:?}"
    );

    let heap = HeapPlan::default();
    verify_ptr_world_plan(&thin_plan, &items, &funcs, &reach, &heap)
        .expect("hashbrown World2Linear + fail-closed plan must pass witness verification");
}

#[test]
fn int_to_ptr_component_and_local_class_require_w2_guard_when_world2_active() {
    let mut tt = build_test_types();
    let alloc_sym = tt.interns.intern_str("__rust_alloc");
    let interns = Arc::new(tt.interns);
    let vd = |ty| ValueDef {
        ty,
        carrier: Carrier::Baseline,
        origin: OriginId(0),
    };

    // Function 1: pure W2 linear raw allocation that exposes its address (`PointerExposeProvenance`).
    let w2_id = mk_item_id(910);
    let sz = ValueId::new(0);
    let align = ValueId::new(1);
    let raw = ValueId::new(2);
    let exposed = ValueId::new(3);
    let f_w2 = mk_func(
        w2_id,
        vec![tt.usize_ty, tt.usize_ty],
        tt.usize_ty,
        vec![
            vd(tt.usize_ty),
            vd(tt.usize_ty),
            vd(tt.ptr_u8),
            vd(tt.usize_ty),
        ],
        Vec::new(),
        vec![RBlock {
            params: Vec::new(),
            plain_ops: vec![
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
                        semantic: CallSemantic::GlobalAllocator,
                    },
                    Some(raw),
                ),
                mk_op(
                    OpKind::Cast {
                        kind: CastKind::PointerExposeProvenance,
                        v: raw,
                        from: tt.ptr_u8,
                        to: tt.usize_ty,
                    },
                    Some(exposed),
                ),
            ],
            term: RTerm::Return(Some(exposed)),
        }],
    );

    // Function 2: recovers a `*mut u8` purely locally from a `usize` (`PointerWithExposedProvenance`)
    // and dereferences it — mirrors MIR-inlined `tag_ptr`/`untag_ptr` with zero whole-program
    // `PtrNode`s attached to `rec`.
    let rec_id = mk_item_id(911);
    let addr_in = ValueId::new(0);
    let rec_ptr = ValueId::new(1);
    let read_b = ValueId::new(2);
    let f_rec = mk_func(
        rec_id,
        vec![tt.usize_ty],
        tt.u8_ty,
        vec![vd(tt.usize_ty), vd(tt.ptr_u8), vd(tt.u8_ty)],
        Vec::new(),
        vec![RBlock {
            params: Vec::new(),
            plain_ops: vec![
                mk_op(
                    OpKind::Cast {
                        kind: CastKind::PointerWithExposedProvenance,
                        v: addr_in,
                        from: tt.usize_ty,
                        to: tt.ptr_u8,
                    },
                    Some(rec_ptr),
                ),
                mk_op(OpKind::Deref(rec_ptr), Some(read_b)),
            ],
            term: RTerm::Return(Some(read_b)),
        }],
    );

    let mut items = BTreeMap::new();
    items.insert(
        JsName::from("alloc_expose"),
        make_item("alloc_expose", &f_w2, &interns),
    );
    items.insert(
        JsName::from("recover_local"),
        make_item("recover_local", &f_rec, &interns),
    );
    let mut funcs: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::new();
    funcs.insert(JsName::from("alloc_expose"), Ok(f_w2));
    funcs.insert(JsName::from("recover_local"), Ok(f_rec.clone()));

    let reach: BTreeSet<JsName> = items.keys().cloned().collect();
    let skip = PtrSkipContext::baseline();
    let config = PtrWorldSolveConfig::from_modes(
        true,
        true,
        World2Mode::Active { all_raw: false },
        ByteViewMode::RawByteDerefs,
        true,
        true,
    );
    let plan = analyze_ptr_world(&items, &funcs, &reach, &BTreeSet::new(), &skip, config);
    assert!(
        plan.any_world2_linear,
        "alloc_expose must promote to World2Linear"
    );

    let heap = HeapPlan::default();
    let fn_world = plan.resolve_func(rec_id, &f_rec, &interns, &items, &heap);
    let rec_s = fn_world.summary_of(rec_ptr);
    assert!(
        rec_s.world.needs_w2_guard(),
        "function-local PointerWithExposedProvenance must require W2 guard when World-2 is active: {rec_s:?}"
    );
    assert_eq!(
        rec_s.byte_view,
        ComponentByteView::RawByteDerefs,
        "PointerWithExposedProvenance must inherit global RawByteDerefs byte_view: {rec_s:?}"
    );
    verify_ptr_world_plan(&plan, &items, &funcs, &reach, &heap)
        .expect("World2Linear + guarded PointerWithExposedProvenance plan must verify");
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies component-scoped raw-alloc isolation across structs, enums, tuples, and u16 with both isolated and connected raw allocations"
)]
fn component_scoped_raw_alloc_isolation_keeps_unrelated_types_free_and_fails_closed_on_connected() {
    let mut tt = build_test_types();
    let alloc_sym = tt.interns.intern_str("__rust_alloc");
    let clean_enum_def = DefinitionId {
        crate_id: 1,
        local_hash: 301,
    };
    let dirty_enum_def = DefinitionId {
        crate_id: 1,
        local_hash: 302,
    };
    let clean_struct_ty = TypeId(10);
    let clean_enum_ty = TypeId(50);
    let dirty_enum_ty = TypeId(51);
    let ptr_dirty_enum = TypeId(52);
    let clean_tuple_ty = TypeId(53);
    let dirty_tuple_ty = TypeId(54);
    let ptr_dirty_tuple = TypeId(55);
    let ref_clean_struct = TypeId(56);
    let ref_clean_enum = TypeId(57);
    let ref_clean_tuple = TypeId(58);
    let ref_u16 = TypeId(59);

    let make_enum_desc = |id: TypeId, def: DefinitionId, interns: &mut Interns, name: &str| {
        let v0 = interns.intern_str(name);
        let f0 = FieldKey::Index(0);
        make_desc(
            id.0,
            TypeKind::Adt {
                def,
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Enum {
                    variants: IndexVec::from(vec![VariantDescriptor {
                        name: v0,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: f0,
                            ty: tt.u32_ty,
                            offset: 0,
                        }]),
                        logical_discr: 0,
                    }]),
                    tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                    result_ok_variant: None,
                    tag_key: None,
                    meta: EnumMeta::default(),
                },
            },
            8,
            true,
        )
    };
    let ce_desc = make_enum_desc(clean_enum_ty, clean_enum_def, &mut tt.interns, "CleanA");
    let de_desc = make_enum_desc(dirty_enum_ty, dirty_enum_def, &mut tt.interns, "DirtyA");
    tt.interns.types.insert(ce_desc);
    tt.interns.types.insert(de_desc);
    tt.interns
        .types
        .insert(ptr_desc(ptr_dirty_enum.0, dirty_enum_ty));
    tt.interns.types.insert(make_desc(
        clean_tuple_ty.0,
        TypeKind::Tuple(vec![tt.u16_ty, tt.u32_ty]),
        8,
        true,
    ));
    tt.interns.types.insert(make_desc(
        dirty_tuple_ty.0,
        TypeKind::Tuple(vec![tt.u32_ty, tt.u32_ty]),
        8,
        true,
    ));
    tt.interns
        .types
        .insert(ptr_desc(ptr_dirty_tuple.0, dirty_tuple_ty));
    tt.interns
        .types
        .insert(ref_desc(ref_clean_struct.0, clean_struct_ty));
    tt.interns
        .types
        .insert(ref_desc(ref_clean_enum.0, clean_enum_ty));
    tt.interns
        .types
        .insert(ref_desc(ref_clean_tuple.0, clean_tuple_ty));
    tt.interns.types.insert(ref_desc(ref_u16.0, tt.u16_ty));
    let interns = Arc::new(tt.interns);

    // Function A: purely World-1 references to `CleanStruct`, `CleanEnum`, `(u16, u32)`, and `u16`.
    let fn_a_id = mk_item_id(950);
    let fn_a = mk_func(
        fn_a_id,
        vec![ref_clean_struct, ref_clean_enum, ref_clean_tuple, ref_u16],
        tt.u16_ty,
        vec![
            val_def(ref_clean_struct),
            val_def(ref_clean_enum),
            val_def(ref_clean_tuple),
            val_def(ref_u16),
            val_def(tt.u16_ty),
        ],
        Vec::new(),
        vec![RBlock {
            params: Vec::new(),
            plain_ops: vec![mk_op(OpKind::Deref(ValueId::new(3)), Some(ValueId::new(4)))],
            term: RTerm::Return(Some(ValueId::new(4))),
        }],
    );

    // Function B: calls `__rust_alloc` and casts it into `*mut DirtyStruct`, `*mut DirtyEnum`,
    // and `*mut (u32, u32)` (leaving `CleanStruct`, `CleanEnum`, `(u16, u32)`, and `u16` untouched).
    let fn_b_id = mk_item_id(951);
    let fn_b = mk_func(
        fn_b_id,
        vec![tt.usize_ty, tt.usize_ty],
        tt.u8_ty,
        vec![
            val_def(tt.usize_ty),
            val_def(tt.usize_ty),
            val_def(tt.ptr_u8),
            val_def(tt.ptr_dirty_struct),
            val_def(ptr_dirty_enum),
            val_def(ptr_dirty_tuple),
            val_def(tt.u8_ty),
        ],
        Vec::new(),
        vec![RBlock {
            params: Vec::new(),
            plain_ops: vec![
                mk_op(
                    OpKind::Call {
                        callee: RCallee::Foreign {
                            definition: DefinitionId {
                                crate_id: 0,
                                local_hash: 99,
                            },
                            symbol: alloc_sym,
                        },
                        args: vec![ValueId::new(0), ValueId::new(1)],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::GlobalAllocator,
                    },
                    Some(ValueId::new(2)),
                ),
                mk_op(
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId::new(2),
                        from: tt.ptr_u8,
                        to: tt.ptr_dirty_struct,
                    },
                    Some(ValueId::new(3)),
                ),
                mk_op(
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId::new(2),
                        from: tt.ptr_u8,
                        to: ptr_dirty_enum,
                    },
                    Some(ValueId::new(4)),
                ),
                mk_op(
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId::new(2),
                        from: tt.ptr_u8,
                        to: ptr_dirty_tuple,
                    },
                    Some(ValueId::new(5)),
                ),
                mk_op(OpKind::Deref(ValueId::new(2)), Some(ValueId::new(6))),
            ],
            term: RTerm::Return(Some(ValueId::new(6))),
        }],
    );

    let mut items = BTreeMap::new();
    items.insert(JsName::from("fn_a"), make_item("fn_a", &fn_a, &interns));
    items.insert(JsName::from("fn_b"), make_item("fn_b", &fn_b, &interns));
    let mut funcs: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::new();
    funcs.insert(JsName::from("fn_a"), Ok(fn_a));
    funcs.insert(JsName::from("fn_b"), Ok(fn_b));

    let reach: BTreeSet<JsName> = items.keys().cloned().collect();
    let skip = PtrSkipContext::baseline();
    let config = PtrWorldSolveConfig::from_modes(
        true,
        true,
        World2Mode::Off,
        ByteViewMode::ProxyFreeElideScalar,
        true,
        false,
    );
    let plan = analyze_ptr_world(&items, &funcs, &reach, &BTreeSet::new(), &skip, config);
    let table = &interns.types;

    // Isolated types in `fn_a` stay free of raw-alloc taint despite `__rust_alloc` in `fn_b`.
    assert!(
        plan.type_is_free_of_raw_alloc(table, clean_struct_ty),
        "unrelated raw alloc in fn_b must not disqualify isolated CleanStruct"
    );
    assert!(
        plan.type_is_free_of_raw_alloc(table, clean_enum_ty),
        "unrelated raw alloc in fn_b must not disqualify isolated CleanEnum"
    );
    assert!(
        plan.type_is_free_of_raw_alloc(table, clean_tuple_ty),
        "unrelated raw alloc in fn_b must not disqualify isolated (u16, u32) tuple"
    );
    assert!(
        plan.u16_component_is_pure_world1() && plan.type_is_free_of_raw_alloc(table, tt.u16_ty),
        "unrelated raw alloc in fn_b must keep u16 pure World-1"
    );

    // Connected types in `fn_b` and opaque/bare non-u16 primitives MUST fail closed.
    assert!(
        !plan.type_is_free_of_raw_alloc(table, tt.dirty_struct_ty),
        "raw-alloc-connected DirtyStruct must fail closed"
    );
    assert!(
        !plan.type_is_free_of_raw_alloc(table, dirty_enum_ty),
        "raw-alloc-connected DirtyEnum must fail closed"
    );
    assert!(
        !plan.type_is_free_of_raw_alloc(table, dirty_tuple_ty),
        "raw-alloc-connected (u32, u32) tuple must fail closed"
    );
    assert!(
        !plan.type_is_free_of_raw_alloc(table, tt.u8_ty),
        "bare non-u16 primitive must fail closed when raw allocations exist"
    );
    assert!(
        plan.component_has_raw_alloc(plan.opaque_component),
        "opaque component must report raw-alloc taint when global raw alloc is reachable"
    );

    // Adding a connected raw alloc to `*mut u16` MUST fail closed on `u16`.
    let fn_c_id = mk_item_id(952);
    let fn_c = mk_func(
        fn_c_id,
        vec![tt.usize_ty, tt.usize_ty],
        tt.u16_ty,
        vec![
            val_def(tt.usize_ty),
            val_def(tt.usize_ty),
            val_def(tt.ptr_u8),
            val_def(tt.ptr_u16),
            val_def(tt.u16_ty),
        ],
        Vec::new(),
        vec![RBlock {
            params: Vec::new(),
            plain_ops: vec![
                mk_op(
                    OpKind::Call {
                        callee: RCallee::Foreign {
                            definition: DefinitionId {
                                crate_id: 0,
                                local_hash: 99,
                            },
                            symbol: alloc_sym,
                        },
                        args: vec![ValueId::new(0), ValueId::new(1)],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::GlobalAllocator,
                    },
                    Some(ValueId::new(2)),
                ),
                mk_op(
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId::new(2),
                        from: tt.ptr_u8,
                        to: tt.ptr_u16,
                    },
                    Some(ValueId::new(3)),
                ),
                mk_op(OpKind::Deref(ValueId::new(3)), Some(ValueId::new(4))),
            ],
            term: RTerm::Return(Some(ValueId::new(4))),
        }],
    );
    items.insert(JsName::from("fn_c"), make_item("fn_c", &fn_c, &interns));
    funcs.insert(JsName::from("fn_c"), Ok(fn_c));
    let reach_c: BTreeSet<JsName> = items.keys().cloned().collect();
    let plan_c = analyze_ptr_world(&items, &funcs, &reach_c, &BTreeSet::new(), &skip, config);
    assert!(
        !plan_c.u16_component_is_pure_world1()
            && !plan_c.type_is_free_of_raw_alloc(table, tt.u16_ty),
        "raw-alloc cast to *mut u16 must fail closed on u16 isolation"
    );
    assert!(
        plan_c.type_is_free_of_raw_alloc(table, clean_struct_ty),
        "raw-alloc cast to *mut u16 must still leave unrelated CleanStruct isolated"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end ptr_world + ThinLTO parity test for const-folded and transmuted erased fn pointers"
)]
fn transmuted_fn_ptr_const_and_cast_propagate_byte_view_and_world2_to_callee_param() {
    let mut tt = build_test_types();
    let unit_ty = TypeId(9);
    let ref_u8 = TypeId(60);
    let ptr_unit = TypeId(61);
    let fn_ptr_u8 = TypeId(62);
    let fn_ptr_erased = TypeId(63);

    tt.interns.types.insert(ref_desc(ref_u8.0, tt.u8_ty));
    tt.interns.types.insert(ptr_desc(ptr_unit.0, unit_ty));

    let sig_u8 = tt
        .interns
        .intern_sig(mires_object::jir::types::SigDescriptor {
            inputs: vec![ref_u8],
            output: tt.u8_ty,
            abi: mires_object::jir::types::SigAbi::Rust,
            track_caller: false,
            unwind: false,
        });
    let sig_erased = tt
        .interns
        .intern_sig(mires_object::jir::types::SigDescriptor {
            inputs: vec![ptr_unit],
            output: tt.u8_ty,
            abi: mires_object::jir::types::SigAbi::Rust,
            track_caller: false,
            unwind: false,
        });
    tt.interns.types.insert(make_desc(
        fn_ptr_u8.0,
        TypeKind::FnPtr { sig: sig_u8 },
        4,
        false,
    ));
    tt.interns.types.insert(make_desc(
        fn_ptr_erased.0,
        TypeKind::FnPtr { sig: sig_erased },
        4,
        false,
    ));

    let alloc_sym = tt.interns.intern_str("__rust_alloc");
    let fmt_const_sym = tt.interns.intern_str("fmt_const");
    let fmt_transmute_sym = tt.interns.intern_str("fmt_transmute");
    let interns = Arc::new(tt.interns);

    let mk_fmt = |id: ItemId| {
        mk_func(
            id,
            vec![ref_u8],
            tt.u8_ty,
            vec![val_def(ref_u8), val_def(tt.u8_ty)],
            Vec::new(),
            vec![RBlock {
                params: vec![ValueId::new(0)],
                plain_ops: vec![mk_op(OpKind::Deref(ValueId::new(0)), Some(ValueId::new(1)))],
                term: RTerm::Return(Some(ValueId::new(1))),
            }],
        )
    };
    let mk_caller = |caller_id: ItemId,
                     callee_id: ItemId,
                     callee_sym: mires_object::jir::interns::StrId,
                     via_transmute: bool| {
        let mut vals = vec![
            val_def(tt.usize_ty),
            val_def(tt.usize_ty),
            val_def(tt.ptr_u8),
            val_def(tt.ptr_u32),
            val_def(ptr_unit),
            val_def(if via_transmute {
                fn_ptr_u8
            } else {
                fn_ptr_erased
            }),
        ];
        let mut ops = vec![
            mk_op(
                OpKind::Call {
                    callee: RCallee::Foreign {
                        definition: DefinitionId {
                            crate_id: 0,
                            local_hash: 99,
                        },
                        symbol: alloc_sym,
                    },
                    args: vec![ValueId::new(0), ValueId::new(1)],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::GlobalAllocator,
                },
                Some(ValueId::new(2)),
            ),
            mk_op(
                OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: ValueId::new(2),
                    from: tt.ptr_u8,
                    to: tt.ptr_u32,
                },
                Some(ValueId::new(3)),
            ),
            mk_op(
                OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: ValueId::new(2),
                    from: tt.ptr_u8,
                    to: ptr_unit,
                },
                Some(ValueId::new(4)),
            ),
            mk_op(
                OpKind::Const(ConstTree::Global {
                    target: GlobalReference::Function(mires_object::jir::semantic::DirectItemRef {
                        item: callee_id,
                        link_name: callee_sym,
                    }),
                    offset: 0,
                }),
                Some(ValueId::new(5)),
            ),
        ];
        let callee_val = if via_transmute {
            vals.push(val_def(fn_ptr_erased));
            ops.push(mk_op(
                OpKind::Cast {
                    kind: CastKind::Transmute,
                    v: ValueId::new(5),
                    from: fn_ptr_u8,
                    to: fn_ptr_erased,
                },
                Some(ValueId::new(6)),
            ));
            ValueId::new(6)
        } else {
            ValueId::new(5)
        };
        let res_val = ValueId::new(vals.len());
        vals.push(val_def(tt.u8_ty));
        ops.push(mk_op(
            OpKind::Call {
                callee: RCallee::Indirect {
                    function: callee_val,
                    signature: fn_ptr_erased,
                },
                args: vec![ValueId::new(4)],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            Some(res_val),
        ));
        mk_func(
            caller_id,
            vec![tt.usize_ty, tt.usize_ty],
            tt.u8_ty,
            vals,
            Vec::new(),
            vec![RBlock {
                params: vec![ValueId::new(0), ValueId::new(1)],
                plain_ops: ops,
                term: RTerm::Return(Some(res_val)),
            }],
        )
    };

    let fmt_const_id = mk_item_id(960);
    let fmt_transmute_id = mk_item_id(961);
    let fmt_const = mk_fmt(fmt_const_id);
    let fmt_transmute = mk_fmt(fmt_transmute_id);
    let caller_a = mk_caller(mk_item_id(962), fmt_const_id, fmt_const_sym, false);
    let caller_b = mk_caller(mk_item_id(963), fmt_transmute_id, fmt_transmute_sym, true);

    let mut items = BTreeMap::new();
    items.insert(
        JsName::from("fmt_const"),
        make_item("fmt_const", &fmt_const, &interns),
    );
    items.insert(
        JsName::from("fmt_transmute"),
        make_item("fmt_transmute", &fmt_transmute, &interns),
    );
    items.insert(
        JsName::from("caller_a"),
        make_item("caller_a", &caller_a, &interns),
    );
    items.insert(
        JsName::from("caller_b"),
        make_item("caller_b", &caller_b, &interns),
    );
    let mut funcs: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::new();
    funcs.insert(JsName::from("fmt_const"), Ok(fmt_const));
    funcs.insert(JsName::from("fmt_transmute"), Ok(fmt_transmute));
    funcs.insert(JsName::from("caller_a"), Ok(caller_a));
    funcs.insert(JsName::from("caller_b"), Ok(caller_b));
    let reach: BTreeSet<JsName> = items.keys().cloned().collect();
    let skip = PtrSkipContext::baseline();
    let heap = HeapPlan::default();

    // 1. Under World2Mode::Off + global RawByteDerefs: both callees' param 0 must see
    //    `raw_byte_derefs()` (NOT `ProxyFreeElideScalar`), fixing `r02`.
    let cfg_w1 = PtrWorldSolveConfig::from_modes(
        true,
        true,
        World2Mode::Off,
        ByteViewMode::RawByteDerefs,
        true,
        false,
    );
    let plan_w1 = analyze_ptr_world(&items, &funcs, &reach, &BTreeSet::new(), &skip, cfg_w1);
    verify_ptr_world_plan(&plan_w1, &items, &funcs, &reach, &heap).expect("verify w1");
    for (label, id) in [("const", fmt_const_id), ("transmute", fmt_transmute_id)] {
        let s = plan_w1
            .node_summary(&PtrNode::FnParam {
                item: id,
                param_idx: 0,
            })
            .expect("callee param summary");
        assert!(
            s.byte_view.raw_byte_derefs(),
            "{label}: transmuted fn ptr callee param must keep raw_byte_derefs: {s:?}"
        );
    }

    // 2. Under World2Mode::Active { all_raw: true }: both callees' param 0 must require a
    //    World-2 guard (`needs_w2_guard()`, fixing `r03`), and ThinLTO wire round-trip must
    //    match monolithic bit-for-bit.
    let cfg_w2 = PtrWorldSolveConfig::from_modes(
        true,
        true,
        World2Mode::Active { all_raw: true },
        ByteViewMode::RawByteDerefs,
        true,
        false,
    );
    let plan_w2 = analyze_ptr_world(&items, &funcs, &reach, &BTreeSet::new(), &skip, cfg_w2);
    verify_ptr_world_plan(&plan_w2, &items, &funcs, &reach, &heap).expect("verify w2");
    for (label, id) in [("const", fmt_const_id), ("transmute", fmt_transmute_id)] {
        let s = plan_w2
            .node_summary(&PtrNode::FnParam {
                item: id,
                param_idx: 0,
            })
            .expect("callee param summary");
        assert!(
            (s.world.is_world2_linear() || s.world.needs_w2_guard())
                && s.byte_view.raw_byte_derefs(),
            "{label}: transmuted fn ptr callee param must enable World-2 guard + raw_byte_derefs: {s:?}"
        );
    }

    let part_a: BTreeSet<JsName> = [JsName::from("caller_a"), JsName::from("fmt_const")]
        .into_iter()
        .collect();
    let part_b: BTreeSet<JsName> = [JsName::from("caller_b"), JsName::from("fmt_transmute")]
        .into_iter()
        .collect();
    let dec_a = PtrWorldPartitionSummary::from_wire_bytes(
        &extract_partition_ptr_world(&items, &funcs, &part_a, &BTreeSet::new(), &skip)
            .to_wire_bytes(),
    )
    .expect("decode a");
    let dec_b = PtrWorldPartitionSummary::from_wire_bytes(
        &extract_partition_ptr_world(&items, &funcs, &part_b, &BTreeSet::new(), &skip)
            .to_wire_bytes(),
    )
    .expect("decode b");
    let thin_w2 = solve_ptr_world(
        &PtrWorldPartitionSummary::merge_all([&dec_a, &dec_b]),
        cfg_w2,
    );
    assert_eq!(plan_w2, thin_w2, "ThinLTO plan must match monolithic");
}

#[test]
fn raw_alloc_pod_struct_with_byte_deref_promotes_to_world2_while_one_way_stays_world1() {
    let mut tt = build_test_types();
    let nopad_ty = TypeId(70);
    let ptr_nopad = TypeId(71);
    let pad_ty = TypeId(72);
    let ptr_pad = TypeId(73);

    let nz4 = NonZeroU64::new(4).expect("non-zero");
    let s_nopad = tt.interns.intern_str("NoPad8");
    let s_pad = tt.interns.intern_str("Pad8");
    let f_a = FieldKey::Name(tt.interns.intern_str("a"));
    let f_b = FieldKey::Name(tt.interns.intern_str("b"));

    let mut nopad_desc = make_desc(
        nopad_ty.0,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 970,
            },
            args: Vec::new(),
            abi: NominalAbi::C,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_nopad,
                fields: IndexVec::from(vec![
                    FieldDescriptor {
                        key: f_a,
                        ty: tt.u32_ty,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: f_b,
                        ty: tt.u32_ty,
                        offset: 4,
                    },
                ]),
                meta: StructMeta::default(),
            },
        },
        8,
        true,
    );
    nopad_desc.layout = LayoutFacts::sized(8, nz4);
    tt.interns.types.insert(nopad_desc);
    tt.interns.types.insert(ptr_desc(ptr_nopad.0, nopad_ty));

    let mut pad_desc = make_desc(
        pad_ty.0,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 971,
            },
            args: Vec::new(),
            abi: NominalAbi::C,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_pad,
                fields: IndexVec::from(vec![
                    FieldDescriptor {
                        key: f_a,
                        ty: tt.u32_ty,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: f_b,
                        ty: tt.u8_ty,
                        offset: 4,
                    },
                ]),
                meta: StructMeta::default(),
            },
        },
        8,
        true,
    );
    pad_desc.layout = LayoutFacts::sized(8, nz4);
    tt.interns.types.insert(pad_desc);
    tt.interns.types.insert(ptr_desc(ptr_pad.0, pad_ty));

    let alloc_sym = tt.interns.intern_str("__rust_alloc");
    let interns = Arc::new(tt.interns);

    let build_fn = |local_hash: u64, ptr_pod: TypeId, deref_byte: bool| -> Func {
        let mut ops = vec![
            mk_op(
                OpKind::Call {
                    callee: RCallee::Foreign {
                        definition: DefinitionId {
                            crate_id: 0,
                            local_hash: 99,
                        },
                        symbol: alloc_sym,
                    },
                    args: vec![ValueId::new(0), ValueId::new(1)],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::GlobalAllocator,
                },
                Some(ValueId::new(2)),
            ),
            mk_op(
                OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: ValueId::new(2),
                    from: tt.ptr_u8,
                    to: ptr_pod,
                },
                Some(ValueId::new(3)),
            ),
        ];
        let mut vals = vec![
            val_def(tt.usize_ty),
            val_def(tt.usize_ty),
            val_def(tt.ptr_u8),
            val_def(ptr_pod),
        ];
        let ret = if deref_byte {
            vals.push(val_def(tt.u8_ty));
            ops.push(mk_op(OpKind::Deref(ValueId::new(2)), Some(ValueId::new(4))));
            Some(ValueId::new(4))
        } else {
            vals.push(val_def(tt.u8_ty));
            ops.push(mk_op(
                OpKind::Const(ConstTree::Scalar {
                    bits: 0,
                    width: IntWidth::W8,
                }),
                Some(ValueId::new(4)),
            ));
            Some(ValueId::new(4))
        };
        mk_func(
            mk_item_id(local_hash),
            vec![tt.usize_ty, tt.usize_ty],
            tt.u8_ty,
            vals,
            Vec::new(),
            vec![RBlock {
                params: vec![ValueId::new(0), ValueId::new(1)],
                plain_ops: ops,
                term: RTerm::Return(ret),
            }],
        )
    };

    let fn_nopad_bv = build_fn(972, ptr_nopad, true);
    let fn_pad_bv = build_fn(973, ptr_pad, true);
    let fn_nopad_oneway = build_fn(974, ptr_nopad, false);

    let mut items = BTreeMap::new();
    items.insert(
        JsName::from("nopad_bv"),
        make_item("nopad_bv", &fn_nopad_bv, &interns),
    );
    items.insert(
        JsName::from("pad_bv"),
        make_item("pad_bv", &fn_pad_bv, &interns),
    );
    items.insert(
        JsName::from("nopad_oneway"),
        make_item("nopad_oneway", &fn_nopad_oneway, &interns),
    );
    let mut funcs: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::new();
    funcs.insert(JsName::from("nopad_bv"), Ok(fn_nopad_bv));
    funcs.insert(JsName::from("pad_bv"), Ok(fn_pad_bv));
    funcs.insert(JsName::from("nopad_oneway"), Ok(fn_nopad_oneway));
    let reach: BTreeSet<JsName> = items.keys().cloned().collect();
    let skip = PtrSkipContext::baseline();
    let cfg = PtrWorldSolveConfig::from_modes(
        true,
        true,
        World2Mode::Active { all_raw: false },
        ByteViewMode::RawByteDerefs,
        true,
        false,
    );
    let plan = analyze_ptr_world(&items, &funcs, &reach, &BTreeSet::new(), &skip, cfg);

    assert_eq!(
        plan.node_summary(&PtrNode::AllocSite {
            item: mk_item_id(972),
            block: 0,
            op_idx: 0,
        })
        .expect("nopad alloc site")
        .world,
        PtrWorldKind::World2Linear,
        "NoPad8 raw alloc with byte deref must promote to World2Linear"
    );
    assert_eq!(
        plan.node_summary(&PtrNode::AllocSite {
            item: mk_item_id(973),
            block: 0,
            op_idx: 0,
        })
        .expect("pad alloc site")
        .world,
        PtrWorldKind::World2Linear,
        "Pad8 (tail-padded) raw alloc with byte deref must promote to World2Linear"
    );
    assert!(
        !plan
            .node_summary(&PtrNode::AllocSite {
                item: mk_item_id(974),
                block: 0,
                op_idx: 0,
            })
            .expect("oneway alloc site")
            .world
            .is_world2_linear(),
        "pure one-way alloc -> *mut NoPad8 with no byte deref must not promote to World2Linear"
    );
}
