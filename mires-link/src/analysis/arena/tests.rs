#![allow(
    clippy::too_many_lines,
    reason = "unit tests construct multi-block arena fixtures inline"
)]

use super::*;
use crate::analysis::heap::HeapPlan;
use crate::item::LinkJir;
use crate::jir::repr::FuncBuilder;
use crate::jir::semantic::{AbiSignature, BinaryOp, Body, FnBody, Signature, UnaryOp};
use crate::jir::types::{
    AdtKind, FieldDescriptor, FieldKey, HeapAllocator, IntFacts, IntWidth, JsFacts, JsShape,
    LayoutFacts, NominalAbi, PinnedBoundary, PointerForm, StructCandidate, StructMeta,
    TypeDescriptor,
};
use crate::jir::{CallerLocation, OriginId};
use mires_jir_ssa::repr::{BlockTarget, RAssertMessage, RCallee, RTerm, SwitchCase};
use mires_object::index_vec::IndexVec;
use mires_object::item::AllocatorProvider;
use mires_object::object::Linkage;

const UNIT: TypeId = TypeId(1);
const U32: TypeId = TypeId(2);
const BOOL: TypeId = TypeId(3);
const NODE: TypeId = TypeId(10);
const VEC_NODE: TypeId = TypeId(11);
const REF_MUT_VEC_NODE: TypeId = TypeId(12);
const SLICE_NODE: TypeId = TypeId(13);
const REF_SLICE_NODE: TypeId = TypeId(14);
const REF_MUT_SLICE_NODE: TypeId = TypeId(15);
const REF_MUT_U32: TypeId = TypeId(16);
const RAW_NODE: TypeId = TypeId(17);
const VEC_U32: TypeId = TypeId(18);
const REF_MUT_VEC_U32: TypeId = TypeId(19);
const NO_ORIGIN: OriginId = OriginId(0);

const NODE_DEF: DefinitionId = DefinitionId {
    crate_id: 99,
    local_hash: 1001,
};
const VEC_DEF: DefinitionId = DefinitionId {
    crate_id: 2,
    local_hash: 2002,
};

fn make_desc(id: TypeId, kind: TypeKind, size: u64, is_indirect: bool) -> TypeDescriptor {
    let int = match kind {
        TypeKind::Integer { signed, width } => Some(IntFacts { signed, width }),
        _ => None,
    };
    let sized = !matches!(kind, TypeKind::Slice(_));
    let align = std::num::NonZeroU64::new(size.clamp(1, 8)).unwrap();
    let layout = if sized {
        LayoutFacts::sized(size, align)
    } else {
        LayoutFacts::unsized_layout(0, align)
    };
    TypeDescriptor {
        id,
        name: None,
        kind,
        layout,
        js: JsFacts {
            is_indirect,
            shape: int.map_or(JsShape::Plain, JsShape::Int),
            ..JsFacts::plain(id)
        },
    }
}

fn make_arena_interns() -> Interns {
    let mut interns = Interns::new();
    let prev_k = interns.intern_str("prev");
    let next_z_k = interns.intern_str("next_z");
    let len_k = interns.intern_str("len");
    let node_k = interns.intern_str("Node");
    let vec_k = interns.intern_str("Vec");
    let _hook = interns.intern_str("std_hook");

    interns
        .types
        .insert(make_desc(UNIT, TypeKind::Tuple(Vec::new()), 0, false));
    interns.types.insert(make_desc(
        U32,
        TypeKind::Integer {
            signed: false,
            width: mires_object::jir::types::IntWidth::W32,
        },
        4,
        false,
    ));
    interns
        .types
        .insert(make_desc(BOOL, TypeKind::Bool, 1, false));
    interns.types.insert(make_desc(
        NODE,
        TypeKind::Adt {
            def: NODE_DEF,
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: node_k,
                fields: IndexVec::from(vec![
                    FieldDescriptor {
                        key: FieldKey::Name(prev_k),
                        ty: U32,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: FieldKey::Name(next_z_k),
                        ty: U32,
                        offset: 4,
                    },
                ]),
                meta: StructMeta::default(),
            },
        },
        8,
        true,
    ));

    let vec_node = make_desc(
        VEC_NODE,
        TypeKind::Adt {
            def: VEC_DEF,
            args: vec![NODE],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: vec_k,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Name(len_k),
                    ty: U32,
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
    interns.types.insert(vec_node);

    let mut ref_mut_vec_node = make_desc(
        REF_MUT_VEC_NODE,
        TypeKind::Reference {
            pointee: VEC_NODE,
            mutable: true,
        },
        4,
        false,
    );
    ref_mut_vec_node.js.shape = JsShape::Pointer(PointerForm::Thin);
    interns.types.insert(ref_mut_vec_node);

    interns
        .types
        .insert(make_desc(SLICE_NODE, TypeKind::Slice(NODE), 0, false));
    let mut ref_sl = make_desc(
        REF_SLICE_NODE,
        TypeKind::Reference {
            pointee: SLICE_NODE,
            mutable: false,
        },
        8,
        false,
    );
    ref_sl.js.shape = JsShape::Pointer(PointerForm::FatSlice);
    interns.types.insert(ref_sl);

    let mut ref_mut_sl = make_desc(
        REF_MUT_SLICE_NODE,
        TypeKind::Reference {
            pointee: SLICE_NODE,
            mutable: true,
        },
        8,
        false,
    );
    ref_mut_sl.js.shape = JsShape::Pointer(PointerForm::FatSlice);
    interns.types.insert(ref_mut_sl);

    let mut ref_mut_u32 = make_desc(
        REF_MUT_U32,
        TypeKind::Reference {
            pointee: U32,
            mutable: true,
        },
        4,
        false,
    );
    ref_mut_u32.js.shape = JsShape::Pointer(PointerForm::Slot);
    interns.types.insert(ref_mut_u32);

    let mut raw_node = make_desc(
        RAW_NODE,
        TypeKind::RawPointer {
            pointee: NODE,
            mutable: true,
        },
        4,
        false,
    );
    raw_node.js.shape = JsShape::Pointer(PointerForm::Slot);
    interns.types.insert(raw_node);

    let vec_u32 = make_desc(
        VEC_U32,
        TypeKind::Adt {
            def: VEC_DEF,
            args: vec![U32],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: vec_k,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Name(len_k),
                    ty: U32,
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
    interns.types.insert(vec_u32);

    let mut ref_mut_vec_u32 = make_desc(
        REF_MUT_VEC_U32,
        TypeKind::Reference {
            pointee: VEC_U32,
            mutable: true,
        },
        4,
        false,
    );
    ref_mut_vec_u32.js.shape = JsShape::Pointer(PointerForm::Thin);
    interns.types.insert(ref_mut_vec_u32);

    interns
}

fn make_link_item(
    name: &str,
    item_id: ItemId,
    root: bool,
    interns: Interns,
    sig: Signature,
) -> LinkItem {
    let linkage = if root {
        Linkage::rooted(name.into())
    } else {
        Linkage::internal()
    };
    let body = Body::Function(FnBody {
        item: item_id,
        locals: IndexVec::new(),
        blocks: IndexVec::new(),
        semantic: BodySemantic::Ordinary,
        signature: sig,
    });
    let summary =
        crate::jir::summary::ItemSummary::synthetic_available(JsName::from(name), Some(item_id))
            .with_linkage(linkage.clone());
    let jir = LinkJir::from_decoded(
        summary,
        body,
        crate::jir::origin::OriginTable::empty(crate::jir::interns::StrId(0)),
        std::sync::Arc::new(interns),
    );
    LinkItem {
        name: JsName::new(name.to_owned()),
        kind: ItemKind::Fn,
        crate_name: "arena_test".to_owned(),
        debug_path: format!("arena_test::{name}"),
        js: String::new(),
        refs: BTreeSet::new(),
        zombies: Vec::new(),
        linkage,
        synthesized: None,
        map: Default::default(),
        dts: None,
        optimization: Default::default(),
        allocator_provider: AllocatorProvider::Default,
        jir,
    }
}

fn std_call_op(
    b: &mut FuncBuilder,
    blk: RBlockId,
    std_op: StandardOperation,
    args: Vec<ValueId>,
    ret_ty: Option<TypeId>,
) -> Option<ValueId> {
    let kind = OpKind::Call {
        callee: RCallee::Direct {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 2,
                    local_hash: 9000,
                },
                instantiation: 0,
            },
            link_name: mires_object::jir::StrId(5),
        },
        args,
        track_caller: CallerLocation::None,
        semantic: CallSemantic::Standard(std_op),
    };
    if let Some(ty) = ret_ty {
        Some(b.op(blk, kind, ty, NO_ORIGIN))
    } else {
        b.effect(blk, kind, NO_ORIGIN);
        None
    }
}

#[derive(Clone, Copy)]
enum ArenaMutation {
    Clean,
    VecPop,
    VecTruncate,
    VecClear,
    VecResize,
    UnverifiedPrevStore,
    SubsliceView,
    RawPointerView,
    RootExposesElem,
}

fn run_arena_scenario(mode: ArenaMutation) -> ProgramBoundsFacts {
    let interns = make_arena_interns();
    let entry_id = ItemId {
        definition: DefinitionId {
            crate_id: 99,
            local_hash: 1,
        },
        instantiation: 0,
    };
    let sig = if matches!(mode, ArenaMutation::RootExposesElem) {
        Signature {
            abi: AbiSignature {
                parameters: 2,
                ..AbiSignature::default()
            },
            arguments: vec![U32, REF_SLICE_NODE],
            result: U32,
        }
    } else {
        Signature {
            abi: AbiSignature {
                parameters: 1,
                ..AbiSignature::default()
            },
            arguments: vec![U32],
            result: U32,
        }
    };
    let mut b = FuncBuilder::new(entry_id, sig.clone());
    let entry = FuncBuilder::ENTRY;
    let ext = b.param(U32, NO_ORIGIN);
    if matches!(mode, ArenaMutation::RootExposesElem) {
        let _exposed = b.param(REF_SLICE_NODE, NO_ORIGIN);
    }
    let nodes_cell = b.cell(VEC_NODE, true, NO_ORIGIN);
    b.effect(entry, OpKind::CellAlloc(nodes_cell), NO_ORIGIN);
    let init_vec = std_call_op(
        &mut b,
        entry,
        StandardOperation::VecNew,
        vec![],
        Some(VEC_NODE),
    )
    .expect("vec new");
    b.effect(
        entry,
        OpKind::CellStore {
            cell: nodes_cell,
            v: init_vec,
        },
        NO_ORIGIN,
    );
    let vec_ref = b.op(
        entry,
        OpKind::BorrowView {
            root: Root::Cell(nodes_cell),
            path: Vec::new(),
            mutable: true,
        },
        REF_MUT_VEC_NODE,
        NO_ORIGIN,
    );
    let pos = std_call_op(
        &mut b,
        entry,
        StandardOperation::VecLen,
        vec![vec_ref],
        Some(U32),
    )
    .expect("len");
    let sentinel = b.op(
        entry,
        OpKind::Const(ConstTree::Scalar {
            bits: u32::MAX as u128,
            width: IntWidth::W32,
        }),
        U32,
        NO_ORIGIN,
    );
    let node = b.op(
        entry,
        OpKind::Aggregate {
            ty: NODE,
            variant: 0,
            active_field: None,
            fields: vec![pos, sentinel],
        },
        NODE,
        NO_ORIGIN,
    );
    std_call_op(
        &mut b,
        entry,
        StandardOperation::VecPush,
        vec![vec_ref, node],
        None,
    );
    let sl = std_call_op(
        &mut b,
        entry,
        StandardOperation::VecAsMutSlice,
        vec![vec_ref],
        Some(REF_MUT_SLICE_NODE),
    )
    .expect("as_mut_slice");
    let sl_len = b.op(
        entry,
        OpKind::Unary {
            op: UnaryOp::PtrMetadata,
            v: sl,
            ty: REF_MUT_SLICE_NODE,
        },
        U32,
        NO_ORIGIN,
    );
    let zero = b.op(
        entry,
        OpKind::Const(ConstTree::Scalar {
            bits: 0,
            width: IntWidth::W32,
        }),
        U32,
        NO_ORIGIN,
    );
    let ok0 = b.op(
        entry,
        OpKind::Binary {
            op: BinaryOp::Lt,
            l: zero,
            r: sl_len,
            ty: U32,
        },
        BOOL,
        NO_ORIGIN,
    );
    b.effect(
        entry,
        OpKind::Assert {
            cond: ok0,
            expected: true,
            msg: RAssertMessage::BoundsCheck {
                length: sl_len,
                index: zero,
            },
            track_caller: CallerLocation::None,
        },
        NO_ORIGIN,
    );
    // Valid write: `sl[0].next_z = pos` (pre-push len of `nodes`, proven `< nodes.len`).
    let next_z_ptr = b.op(
        entry,
        OpKind::BorrowView {
            root: Root::Value(sl),
            path: vec![
                Proj::Deref,
                Proj::Index(zero),
                Proj::Field { field: 1, ty: U32 },
            ],
            mutable: true,
        },
        REF_MUT_U32,
        NO_ORIGIN,
    );
    b.effect(
        entry,
        OpKind::StoreThrough {
            ptr: next_z_ptr,
            v: pos,
        },
        NO_ORIGIN,
    );

    match mode {
        ArenaMutation::Clean | ArenaMutation::RootExposesElem => {}
        ArenaMutation::VecPop => {
            std_call_op(
                &mut b,
                entry,
                StandardOperation::VecPop,
                vec![vec_ref],
                None,
            );
        }
        ArenaMutation::VecTruncate => {
            std_call_op(
                &mut b,
                entry,
                StandardOperation::VecTruncate,
                vec![vec_ref, zero],
                None,
            );
        }
        ArenaMutation::VecClear => {
            std_call_op(
                &mut b,
                entry,
                StandardOperation::VecClear,
                vec![vec_ref],
                None,
            );
        }
        ArenaMutation::VecResize => {
            std_call_op(
                &mut b,
                entry,
                StandardOperation::VecResize,
                vec![vec_ref, zero],
                None,
            );
        }
        ArenaMutation::UnverifiedPrevStore => {
            let prev_ptr = b.op(
                entry,
                OpKind::BorrowView {
                    root: Root::Value(sl),
                    path: vec![
                        Proj::Deref,
                        Proj::Index(zero),
                        Proj::Field { field: 0, ty: U32 },
                    ],
                    mutable: true,
                },
                REF_MUT_U32,
                NO_ORIGIN,
            );
            b.effect(
                entry,
                OpKind::StoreThrough {
                    ptr: prev_ptr,
                    v: ext,
                },
                NO_ORIGIN,
            );
        }
        ArenaMutation::SubsliceView => {
            let _sub = b.op(
                entry,
                OpKind::SliceView { ptr: sl, len: zero },
                REF_SLICE_NODE,
                NO_ORIGIN,
            );
        }
        ArenaMutation::RawPointerView => {
            let _raw = b.op(
                entry,
                OpKind::RawView {
                    root: Root::Value(sl),
                    path: vec![Proj::Deref, Proj::Index(zero)],
                    mutable: true,
                },
                RAW_NODE,
                NO_ORIGIN,
            );
        }
    }

    b.terminate(entry, RTerm::Return(Some(zero)));
    let func = b.finish();

    let name = JsName::new("arena_entry".to_owned());
    let mut table = BTreeMap::new();
    table.insert(
        name.clone(),
        make_link_item("arena_entry", entry_id, true, interns, sig),
    );
    let mut funcs = BTreeMap::new();
    funcs.insert(name.clone(), Ok(func));
    let mut live = BTreeSet::new();
    live.insert(name);
    let opts = Opts::default();
    let heap = HeapPlan::default();
    analyze(&table, &funcs, &BTreeMap::new(), &live, &opts, &heap)
}

#[test]
fn monotone_arena_proves_always_valid_and_sentinel_fields() {
    let facts = run_arena_scenario(ArenaMutation::Clean);
    let inv = facts
        .arenas
        .get(&NODE_DEF)
        .expect("clean monotone arena must be proven");
    assert_eq!(inv.fields.get(&0), Some(&ArenaFieldKind::AlwaysValid));
    assert_eq!(
        inv.fields.get(&1),
        Some(&ArenaFieldKind::ValidOrSentinel {
            sentinel: u32::MAX as u128
        })
    );
}

#[test]
fn adversarial_arena_shrink_escape_subslice_and_raw_disqualify() {
    for mode in [
        ArenaMutation::VecPop,
        ArenaMutation::VecTruncate,
        ArenaMutation::VecClear,
        ArenaMutation::VecResize,
        ArenaMutation::SubsliceView,
        ArenaMutation::RawPointerView,
        ArenaMutation::RootExposesElem,
    ] {
        let facts = run_arena_scenario(mode);
        assert!(
            facts.arenas.is_empty(),
            "adversarial arena mutation must disqualify NODE_DEF"
        );
    }
}

#[test]
fn adversarial_unverified_external_write_kills_only_that_field() {
    let facts = run_arena_scenario(ArenaMutation::UnverifiedPrevStore);
    let inv = facts
        .arenas
        .get(&NODE_DEF)
        .expect("other valid field on NODE_DEF remains sound");
    assert!(
        !inv.fields.contains_key(&0),
        "field 0 (prev) received unchecked external param and must be rejected"
    );
    assert_eq!(
        inv.fields.get(&1),
        Some(&ArenaFieldKind::ValidOrSentinel {
            sentinel: u32::MAX as u128
        })
    );
}

#[test]
fn return_vec_len_proves_one_shl_and_cond_bool_and_rejects_mutated_vec() {
    let interns = make_arena_interns();

    // 1. Clean `fn make_pow2(mb: u32) -> Vec<u32>` returning `NativeVecFromElemZeroed(1 << mb)`.
    let pow2_id = ItemId {
        definition: DefinitionId {
            crate_id: 99,
            local_hash: 20,
        },
        instantiation: 0,
    };
    let pow2_sig = Signature {
        abi: AbiSignature {
            parameters: 1,
            ..AbiSignature::default()
        },
        arguments: vec![U32],
        result: VEC_U32,
    };
    let mut b1 = FuncBuilder::new(pow2_id, pow2_sig.clone());
    let mb1 = b1.param(U32, NO_ORIGIN);
    let one1 = b1.op(
        FuncBuilder::ENTRY,
        OpKind::Const(ConstTree::Scalar {
            bits: 1,
            width: IntWidth::W32,
        }),
        U32,
        NO_ORIGIN,
    );
    let shl1 = b1.op(
        FuncBuilder::ENTRY,
        OpKind::Binary {
            op: BinaryOp::Shl,
            l: one1,
            r: mb1,
            ty: U32,
        },
        U32,
        NO_ORIGIN,
    );
    let v1 = std_call_op(
        &mut b1,
        FuncBuilder::ENTRY,
        StandardOperation::NativeVecFromElemZeroed,
        vec![shl1],
        Some(VEC_U32),
    )
    .expect("zeroed vec");
    b1.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(v1)));

    // 2. Clean conditional `fn h_map_like(mb: u32, r: bool) -> Vec<u32>`.
    let cond_id = ItemId {
        definition: DefinitionId {
            crate_id: 99,
            local_hash: 21,
        },
        instantiation: 0,
    };
    let cond_sig = Signature {
        abi: AbiSignature {
            parameters: 2,
            ..AbiSignature::default()
        },
        arguments: vec![U32, BOOL],
        result: VEC_U32,
    };
    let mut b2 = FuncBuilder::new(cond_id, cond_sig.clone());
    let mb2 = b2.param(U32, NO_ORIGIN);
    let flag = b2.param(BOOL, NO_ORIGIN);
    let b_true = b2.block();
    let b_false = b2.block();
    b2.terminate(
        FuncBuilder::ENTRY,
        RTerm::Switch {
            scrut: flag,
            scrut_ty: BOOL,
            cases: vec![SwitchCase::bare(0, b_false)],
            default: BlockTarget::bare(b_true),
        },
    );
    let one_t = b2.op(
        b_true,
        OpKind::Const(ConstTree::Scalar {
            bits: 1,
            width: IntWidth::W32,
        }),
        U32,
        NO_ORIGIN,
    );
    let shl_t = b2.op(
        b_true,
        OpKind::Binary {
            op: BinaryOp::Shl,
            l: one_t,
            r: mb2,
            ty: U32,
        },
        U32,
        NO_ORIGIN,
    );
    let vt = std_call_op(
        &mut b2,
        b_true,
        StandardOperation::NativeVecFromElemZeroed,
        vec![shl_t],
        Some(VEC_U32),
    )
    .expect("vt");
    b2.terminate(b_true, RTerm::Return(Some(vt)));
    let vf = std_call_op(
        &mut b2,
        b_false,
        StandardOperation::NativeVecFromElemZeroed,
        vec![mb2],
        Some(VEC_U32),
    )
    .expect("vf");
    b2.terminate(b_false, RTerm::Return(Some(vf)));

    // 3. Adversarial: allocates `1 << mb`, then pushes one more element -> must NOT summarize!
    let bad_id = ItemId {
        definition: DefinitionId {
            crate_id: 99,
            local_hash: 22,
        },
        instantiation: 0,
    };
    let mut b3 = FuncBuilder::new(bad_id, pow2_sig.clone());
    let mb3 = b3.param(U32, NO_ORIGIN);
    let cell3 = b3.cell(VEC_U32, true, NO_ORIGIN);
    b3.effect(FuncBuilder::ENTRY, OpKind::CellAlloc(cell3), NO_ORIGIN);
    let one3 = b3.op(
        FuncBuilder::ENTRY,
        OpKind::Const(ConstTree::Scalar {
            bits: 1,
            width: IntWidth::W32,
        }),
        U32,
        NO_ORIGIN,
    );
    let shl3 = b3.op(
        FuncBuilder::ENTRY,
        OpKind::Binary {
            op: BinaryOp::Shl,
            l: one3,
            r: mb3,
            ty: U32,
        },
        U32,
        NO_ORIGIN,
    );
    let v3 = std_call_op(
        &mut b3,
        FuncBuilder::ENTRY,
        StandardOperation::NativeVecFromElemZeroed,
        vec![shl3],
        Some(VEC_U32),
    )
    .expect("v3");
    b3.effect(
        FuncBuilder::ENTRY,
        OpKind::CellStore { cell: cell3, v: v3 },
        NO_ORIGIN,
    );
    let v3_ref = b3.op(
        FuncBuilder::ENTRY,
        OpKind::BorrowView {
            root: Root::Cell(cell3),
            path: Vec::new(),
            mutable: true,
        },
        REF_MUT_VEC_U32,
        NO_ORIGIN,
    );
    std_call_op(
        &mut b3,
        FuncBuilder::ENTRY,
        StandardOperation::VecPush,
        vec![v3_ref, one3],
        None,
    );
    let loaded = b3.op(
        FuncBuilder::ENTRY,
        OpKind::CellLoad(cell3),
        VEC_U32,
        NO_ORIGIN,
    );
    b3.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(loaded)));

    // 4. Adversarial: direct SSA `NativeVecWithCapacity` mutated in place via `NativeVecPush`
    //    (without a Cell) and returned directly -> must NOT summarize as `Const(0)`!
    let bad_ssa_id = ItemId {
        definition: DefinitionId {
            crate_id: 99,
            local_hash: 23,
        },
        instantiation: 0,
    };
    let mut b4 = FuncBuilder::new(bad_ssa_id, pow2_sig.clone());
    let cap4 = b4.param(U32, NO_ORIGIN);
    let v4 = std_call_op(
        &mut b4,
        FuncBuilder::ENTRY,
        StandardOperation::NativeVecWithCapacity,
        vec![cap4],
        Some(VEC_U32),
    )
    .expect("v4");
    std_call_op(
        &mut b4,
        FuncBuilder::ENTRY,
        StandardOperation::NativeVecPush,
        vec![v4, cap4],
        None,
    );
    b4.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(v4)));

    let n1 = JsName::new("make_pow2".to_owned());
    let n2 = JsName::new("h_map_like".to_owned());
    let n3 = JsName::new("make_pow2_mutated".to_owned());
    let n4 = JsName::new("make_ssa_vec_pushed".to_owned());
    let mut table = BTreeMap::new();
    table.insert(
        n1.clone(),
        make_link_item(
            "make_pow2",
            pow2_id,
            true,
            interns.clone(),
            pow2_sig.clone(),
        ),
    );
    table.insert(
        n2.clone(),
        make_link_item("h_map_like", cond_id, true, interns.clone(), cond_sig),
    );
    table.insert(
        n3.clone(),
        make_link_item(
            "make_pow2_mutated",
            bad_id,
            true,
            interns.clone(),
            pow2_sig.clone(),
        ),
    );
    table.insert(
        n4.clone(),
        make_link_item("make_ssa_vec_pushed", bad_ssa_id, true, interns, pow2_sig),
    );
    let mut funcs = BTreeMap::new();
    funcs.insert(n1.clone(), Ok(b1.finish()));
    funcs.insert(n2.clone(), Ok(b2.finish()));
    funcs.insert(n3.clone(), Ok(b3.finish()));
    funcs.insert(n4.clone(), Ok(b4.finish()));
    let live: BTreeSet<JsName> = [n1, n2, n3, n4].into_iter().collect();

    let facts = analyze(
        &table,
        &funcs,
        &BTreeMap::new(),
        &live,
        &Opts::default(),
        &HeapPlan::default(),
    );
    assert_eq!(
        facts.return_vec_len.get(&pow2_id),
        Some(&ReturnVecLen::OneShlParam {
            shift_param: 0,
            bits: 32
        })
    );
    assert_eq!(
        facts.return_vec_len.get(&cond_id),
        Some(&ReturnVecLen::CondBoolParam {
            cond_param: 1,
            when_true: Box::new(ReturnVecLen::OneShlParam {
                shift_param: 0,
                bits: 32
            }),
            when_false: Box::new(ReturnVecLen::Param(0)),
        })
    );
    assert!(
        !facts.return_vec_len.contains_key(&bad_id),
        "mutated Vec with extra push must NOT be summarized with initial alloc length"
    );
    assert!(
        !facts.return_vec_len.contains_key(&bad_ssa_id),
        "mutated SSA NativeVec with in-place push must NOT be summarized as Const(0)"
    );
}

#[test]
fn cond_bool_return_declines_when_true_branch_falls_into_false_return() {
    let const_u32 = |b: &mut FuncBuilder, blk, val: u32| {
        b.op(
            blk,
            OpKind::Const(ConstTree::Scalar {
                bits: u128::from(val),
                width: IntWidth::W32,
            }),
            U32,
            NO_ORIGIN,
        )
    };
    // Regression for `if cond { if other { return vec![0; 20]; } } vec![0; 10]`:
    // `false_blk` is reachable from `true_blk`, so `cond == true` does NOT guarantee len 20!
    let interns = make_arena_interns();
    let fn_id = ItemId {
        definition: DefinitionId {
            crate_id: 99,
            local_hash: 401,
        },
        instantiation: 0,
    };
    let sig = Signature {
        arguments: vec![BOOL, BOOL],
        result: VEC_U32,
        abi: AbiSignature::default(),
    };
    let mut b = FuncBuilder::new(fn_id, sig.clone());
    let cond = b.param(BOOL, NO_ORIGIN);
    let other = b.param(BOOL, NO_ORIGIN);
    let true_blk = b.block();
    let ret20_blk = b.block();
    let false_blk = b.block();
    b.terminate(
        FuncBuilder::ENTRY,
        RTerm::Switch {
            scrut: cond,
            scrut_ty: BOOL,
            cases: vec![SwitchCase::bare(0, false_blk)],
            default: BlockTarget::bare(true_blk),
        },
    );
    b.terminate(
        true_blk,
        RTerm::Switch {
            scrut: other,
            scrut_ty: BOOL,
            cases: vec![SwitchCase::bare(0, false_blk)],
            default: BlockTarget::bare(ret20_blk),
        },
    );
    let c20 = const_u32(&mut b, ret20_blk, 20);
    let v20 = std_call_op(
        &mut b,
        ret20_blk,
        StandardOperation::NativeVecFromElemZeroed,
        vec![c20],
        Some(VEC_U32),
    )
    .expect("v20");
    b.terminate(ret20_blk, RTerm::Return(Some(v20)));

    let c10 = const_u32(&mut b, false_blk, 10);
    let v10 = std_call_op(
        &mut b,
        false_blk,
        StandardOperation::NativeVecFromElemZeroed,
        vec![c10],
        Some(VEC_U32),
    )
    .expect("v10");
    b.terminate(false_blk, RTerm::Return(Some(v10)));

    let fname = JsName::new("nested_if_vec".to_owned());
    let mut table = BTreeMap::new();
    table.insert(
        fname.clone(),
        make_link_item("nested_if_vec", fn_id, true, interns, sig),
    );
    let mut funcs = BTreeMap::new();
    funcs.insert(fname.clone(), Ok(b.finish()));
    let live: BTreeSet<JsName> = [fname].into_iter().collect();

    let facts = analyze(
        &table,
        &funcs,
        &BTreeMap::new(),
        &live,
        &Opts::default(),
        &HeapPlan::default(),
    );
    assert!(
        !facts.return_vec_len.contains_key(&fn_id),
        "must decline CondBoolParam when true branch can fall through into false_blk: {:?}",
        facts.return_vec_len.get(&fn_id)
    );
}

#[test]
fn pre_push_len_requires_push_dominance_and_post_assert_rejects_intervening_vec_index() {
    let interns = make_arena_interns();

    // 1. Undominated pre-push length:
    //    `let id = arena.len(); if cond { arena.push(Node { prev: 0, next_z: 0 }); }
    //     else { arena[0].prev = id; }` -> `id` is OOB in the `else` branch and must disqualify `prev`!
    let undom_id = ItemId {
        definition: DefinitionId {
            crate_id: 99,
            local_hash: 402,
        },
        instantiation: 0,
    };
    let undom_sig = Signature {
        arguments: vec![BOOL],
        result: UNIT,
        abi: AbiSignature::default(),
    };
    let mut b = FuncBuilder::new(undom_id, undom_sig.clone());
    let cond = b.param(BOOL, NO_ORIGIN);
    let entry = FuncBuilder::ENTRY;
    let then_b = b.block();
    let else_b = b.block();
    let join_b = b.block();

    let const_u32 = |b: &mut FuncBuilder, blk, val: u32| {
        b.op(
            blk,
            OpKind::Const(ConstTree::Scalar {
                bits: u128::from(val),
                width: IntWidth::W32,
            }),
            U32,
            NO_ORIGIN,
        )
    };
    let cell = b.cell(VEC_NODE, false, NO_ORIGIN);
    b.effect(entry, OpKind::CellAlloc(cell), NO_ORIGIN);
    let empty = std_call_op(
        &mut b,
        entry,
        StandardOperation::VecNew,
        vec![],
        Some(VEC_NODE),
    )
    .expect("empty");
    b.effect(entry, OpKind::CellStore { cell, v: empty }, NO_ORIGIN);
    let z0 = const_u32(&mut b, entry, 0);
    let n0 = b.op(
        entry,
        OpKind::Aggregate {
            ty: NODE,
            variant: 0,
            active_field: None,
            fields: vec![z0, z0],
        },
        NODE,
        NO_ORIGIN,
    );
    let vref0 = b.op(
        entry,
        OpKind::BorrowView {
            root: Root::Cell(cell),
            path: Vec::new(),
            mutable: true,
        },
        REF_MUT_VEC_NODE,
        NO_ORIGIN,
    );
    std_call_op(
        &mut b,
        entry,
        StandardOperation::VecPush,
        vec![vref0, n0],
        None,
    );
    let id_val = std_call_op(
        &mut b,
        entry,
        StandardOperation::VecLen,
        vec![vref0],
        Some(U32),
    )
    .expect("len");
    b.terminate(
        entry,
        RTerm::Switch {
            scrut: cond,
            scrut_ty: BOOL,
            cases: vec![SwitchCase::bare(0, else_b)],
            default: BlockTarget::bare(then_b),
        },
    );

    // `then_b` pushes (making `id_val` valid ONLY on `then_b`, NOT on `else_b`!).
    let vref_t = b.op(
        then_b,
        OpKind::BorrowView {
            root: Root::Cell(cell),
            path: Vec::new(),
            mutable: true,
        },
        REF_MUT_VEC_NODE,
        NO_ORIGIN,
    );
    let nt = b.op(
        then_b,
        OpKind::Aggregate {
            ty: NODE,
            variant: 0,
            active_field: None,
            fields: vec![id_val, z0],
        },
        NODE,
        NO_ORIGIN,
    );
    std_call_op(
        &mut b,
        then_b,
        StandardOperation::VecPush,
        vec![vref_t, nt],
        None,
    );
    b.terminate(then_b, RTerm::Goto(BlockTarget::bare(join_b)));

    // `else_b` writes `id_val` into `arena[0].prev` WITHOUT pushing!
    let vref_e = b.op(
        else_b,
        OpKind::BorrowView {
            root: Root::Cell(cell),
            path: Vec::new(),
            mutable: true,
        },
        REF_MUT_VEC_NODE,
        NO_ORIGIN,
    );
    let fref_e = b.op(
        else_b,
        OpKind::BorrowView {
            root: Root::Value(vref_e),
            path: vec![Proj::Deref, Proj::Field { field: 0, ty: U32 }],
            mutable: true,
        },
        REF_MUT_U32,
        NO_ORIGIN,
    );
    let elem_e = std_call_op(
        &mut b,
        else_b,
        StandardOperation::VecIndexMut,
        vec![vref_e, z0],
        Some(RAW_NODE),
    )
    .expect("idx");
    let _ = fref_e;
    let prev_ref = b.op(
        else_b,
        OpKind::BorrowView {
            root: Root::Value(elem_e),
            path: vec![Proj::Deref, Proj::Field { field: 0, ty: U32 }],
            mutable: true,
        },
        REF_MUT_U32,
        NO_ORIGIN,
    );
    b.effect(
        else_b,
        OpKind::StoreThrough {
            ptr: prev_ref,
            v: id_val,
        },
        NO_ORIGIN,
    );
    b.terminate(else_b, RTerm::Goto(BlockTarget::bare(join_b)));
    b.terminate(join_b, RTerm::Return(None));

    // 2. Unchecked write followed by an intervening `VecIndex` BEFORE the post-assert!
    let post_id = ItemId {
        definition: DefinitionId {
            crate_id: 99,
            local_hash: 403,
        },
        instantiation: 0,
    };
    let post_sig = Signature {
        arguments: vec![U32],
        result: UNIT,
        abi: AbiSignature::default(),
    };
    let mut b2 = FuncBuilder::new(post_id, post_sig.clone());
    let unk = b2.param(U32, NO_ORIGIN);
    let e2 = FuncBuilder::ENTRY;
    let cell2 = b2.cell(VEC_NODE, false, NO_ORIGIN);
    b2.effect(e2, OpKind::CellAlloc(cell2), NO_ORIGIN);
    let empty2 = std_call_op(
        &mut b2,
        e2,
        StandardOperation::VecNew,
        vec![],
        Some(VEC_NODE),
    )
    .expect("empty2");
    b2.effect(
        e2,
        OpKind::CellStore {
            cell: cell2,
            v: empty2,
        },
        NO_ORIGIN,
    );
    let z2 = const_u32(&mut b2, e2, 0);
    let vref2 = b2.op(
        e2,
        OpKind::BorrowView {
            root: Root::Cell(cell2),
            path: Vec::new(),
            mutable: true,
        },
        REF_MUT_VEC_NODE,
        NO_ORIGIN,
    );
    let n2 = b2.op(
        e2,
        OpKind::Aggregate {
            ty: NODE,
            variant: 0,
            active_field: None,
            fields: vec![unk, z2],
        },
        NODE,
        NO_ORIGIN,
    );
    // Push node containing unvalidated `unk` into `prev`.
    std_call_op(
        &mut b2,
        e2,
        StandardOperation::VecPush,
        vec![vref2, n2],
        None,
    );
    // Intervening `VecIndex` read of `arena[0]` BEFORE the post-assert on `unk`!
    let _intervening_read = std_call_op(
        &mut b2,
        e2,
        StandardOperation::VecIndex,
        vec![vref2, z2],
        Some(RAW_NODE),
    );
    // Post-assert `unk < arena.len()` comes TOO LATE (after the read)!
    let _late_check = std_call_op(
        &mut b2,
        e2,
        StandardOperation::VecIndex,
        vec![vref2, unk],
        Some(RAW_NODE),
    );
    b2.terminate(e2, RTerm::Return(None));

    let n_undom = JsName::new("undom_pre_push".to_owned());
    let n_post = JsName::new("intervening_vec_index".to_owned());
    let mut table = BTreeMap::new();
    table.insert(
        n_undom.clone(),
        make_link_item("undom_pre_push", undom_id, true, interns.clone(), undom_sig),
    );
    table.insert(
        n_post.clone(),
        make_link_item("intervening_vec_index", post_id, true, interns, post_sig),
    );

    // Check case 1 independently.
    let mut f1 = BTreeMap::new();
    f1.insert(n_undom.clone(), Ok(b.finish()));
    let facts1 = analyze(
        &table,
        &f1,
        &BTreeMap::new(),
        &[n_undom].into_iter().collect(),
        &Opts::default(),
        &HeapPlan::default(),
    );
    assert!(
        facts1
            .arenas
            .get(&NODE_DEF)
            .and_then(|inv| inv.fields.get(&0))
            .is_none(),
        "undominated pre-push length must NOT prove field 0 AlwaysValid: {:?}",
        facts1.arenas.get(&NODE_DEF)
    );

    // Check case 2 independently.
    let mut f2 = BTreeMap::new();
    f2.insert(n_post.clone(), Ok(b2.finish()));
    let facts2 = analyze(
        &table,
        &f2,
        &BTreeMap::new(),
        &[n_post].into_iter().collect(),
        &Opts::default(),
        &HeapPlan::default(),
    );
    assert!(
        facts2
            .arenas
            .get(&NODE_DEF)
            .and_then(|inv| inv.fields.get(&0))
            .is_none(),
        "intervening VecIndex before post-assert must NOT prove field 0 AlwaysValid: {:?}",
        facts2.arenas.get(&NODE_DEF)
    );
}

#[test]
fn nested_counted_push_loop_does_not_prove_param_slice_eq_len() {
    // Regression for:
    //   let mut v = Vec::new();
    //   for _ in 0..2 { for i in 0..s.len() { v.push(i); } }
    // `v.len()` is `2 * s.len()`, NOT `s.len()`!
    let interns = make_arena_interns();
    let fn_id = ItemId {
        definition: DefinitionId {
            crate_id: 99,
            local_hash: 404,
        },
        instantiation: 0,
    };
    let sig = Signature {
        arguments: vec![REF_SLICE_NODE],
        result: VEC_U32,
        abi: AbiSignature::default(),
    };
    let mut b = FuncBuilder::new(fn_id, sig);
    let s = b.param(REF_SLICE_NODE, NO_ORIGIN);
    let entry = FuncBuilder::ENTRY;
    let outer_hdr = b.block();
    let outer_body = b.block();
    let inner_hdr = b.block();
    let inner_body = b.block();
    let inner_exit = b.block();
    let outer_exit = b.block();

    let const_u32 = |b: &mut FuncBuilder, blk, val: u32| {
        b.op(
            blk,
            OpKind::Const(ConstTree::Scalar {
                bits: u128::from(val),
                width: IntWidth::W32,
            }),
            U32,
            NO_ORIGIN,
        )
    };
    let cell = b.cell(VEC_U32, false, NO_ORIGIN);
    b.effect(entry, OpKind::CellAlloc(cell), NO_ORIGIN);
    let empty = std_call_op(
        &mut b,
        entry,
        StandardOperation::VecNew,
        vec![],
        Some(VEC_U32),
    )
    .expect("empty");
    b.effect(entry, OpKind::CellStore { cell, v: empty }, NO_ORIGIN);
    let slen = b.op(
        entry,
        OpKind::Unary {
            op: UnaryOp::PtrMetadata,
            v: s,
            ty: REF_SLICE_NODE,
        },
        U32,
        NO_ORIGIN,
    );
    let c0 = const_u32(&mut b, entry, 0);
    let c1 = const_u32(&mut b, entry, 1);
    let c2 = const_u32(&mut b, entry, 2);
    b.terminate(entry, RTerm::Goto(BlockTarget::new(outer_hdr, vec![c0])));

    // Outer loop: `outer_i < 2`
    let outer_i = b.block_param(outer_hdr, U32, NO_ORIGIN);
    let outer_cond = b.op(
        outer_hdr,
        OpKind::Binary {
            op: BinaryOp::Lt,
            l: outer_i,
            r: c2,
            ty: U32,
        },
        BOOL,
        NO_ORIGIN,
    );
    b.terminate(
        outer_hdr,
        RTerm::Switch {
            scrut: outer_cond,
            scrut_ty: BOOL,
            cases: vec![SwitchCase::bare(0, outer_exit)],
            default: BlockTarget::bare(outer_body),
        },
    );
    b.terminate(
        outer_body,
        RTerm::Goto(BlockTarget::new(inner_hdr, vec![c0])),
    );

    // Inner loop: `i < s.len() { v.push(i); }`
    let inner_i = b.block_param(inner_hdr, U32, NO_ORIGIN);
    let inner_cond = b.op(
        inner_hdr,
        OpKind::Binary {
            op: BinaryOp::Lt,
            l: inner_i,
            r: slen,
            ty: U32,
        },
        BOOL,
        NO_ORIGIN,
    );
    b.terminate(
        inner_hdr,
        RTerm::Switch {
            scrut: inner_cond,
            scrut_ty: BOOL,
            cases: vec![SwitchCase::bare(0, inner_exit)],
            default: BlockTarget::bare(inner_body),
        },
    );
    let vref = b.op(
        inner_body,
        OpKind::BorrowView {
            root: Root::Cell(cell),
            path: Vec::new(),
            mutable: true,
        },
        REF_MUT_VEC_U32,
        NO_ORIGIN,
    );
    std_call_op(
        &mut b,
        inner_body,
        StandardOperation::VecPush,
        vec![vref, inner_i],
        None,
    );
    let next_inner = b.op(
        inner_body,
        OpKind::Binary {
            op: BinaryOp::Add,
            l: inner_i,
            r: c1,
            ty: U32,
        },
        U32,
        NO_ORIGIN,
    );
    b.terminate(
        inner_body,
        RTerm::Goto(BlockTarget::new(inner_hdr, vec![next_inner])),
    );

    let next_outer = b.op(
        inner_exit,
        OpKind::Binary {
            op: BinaryOp::Add,
            l: outer_i,
            r: c1,
            ty: U32,
        },
        U32,
        NO_ORIGIN,
    );
    b.terminate(
        inner_exit,
        RTerm::Goto(BlockTarget::new(outer_hdr, vec![next_outer])),
    );
    let out = b.op(outer_exit, OpKind::CellLoad(cell), VEC_U32, NO_ORIGIN);
    b.terminate(outer_exit, RTerm::Return(Some(out)));

    let func = b.finish();
    let doms = mires_jir_ssa::repr::Dominators::of(&func);
    let mut defs = vec![None; func.values.len()];
    for (bid, blk) in func.blocks.iter_enumerated() {
        for (oi, op) in blk.all_ops().enumerate() {
            if let Some(res) = op.result {
                defs[res.0 as usize] = Some((bid, oi));
            }
        }
    }
    let canon: Vec<ValueId> = (0..func.values.len()).map(|i| ValueId(i as u32)).collect();
    let mut cell_borrows = BTreeMap::new();
    cell_borrows.insert(vref, cell);

    assert!(
        find_counted_push_loop_len(
            &func,
            &interns.types,
            &doms,
            &defs,
            &canon,
            cell,
            &cell_borrows,
        )
        .is_none(),
        "nested counted push loop over outer-initialized Vec must NOT prove v.len() == s.len()"
    );
}
