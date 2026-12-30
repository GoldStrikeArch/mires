#![expect(
    clippy::too_many_lines,
    reason = "unit test builds synthetic multi-function JIR fixture covering positive and adversarial cases"
)]

use std::num::NonZeroU64;
use std::sync::Arc;

use mires_jir_ssa::repr::{
    Carrier, CellDef, CellId, Func, Op, OpKind, Proj, RBlock, RCallee, RTerm, Root, ValueDef,
    ValueId,
};
use mires_object::index_vec::IndexVec;
use mires_object::item::AllocatorProvider;
use mires_object::jir::interns::{Interns, StrId};
use mires_object::jir::origin::{CallerLocation, OriginId, OriginTable};
use mires_object::jir::semantic::{
    AbiSignature, BinaryOp, Body, BodySemantic, CallSemantic, CastKind, ConstTree, DefinitionId,
    DirectItemRef, DropGlue, FnBody, ItemId, Signature, StandardOperation, VtableMethod,
};
use mires_object::jir::summary::ItemSummary;
use mires_object::jir::types::{
    AdtKind, EnumMeta, FieldDescriptor, FieldIdx, FieldKey, IntFacts, IntWidth, JsFacts, JsShape,
    LayoutFacts, NominalAbi, PinnedBoundary, PointerForm, StructMeta, TypeDescriptor, TypeId,
    TypeKind,
};
use mires_object::object::{ItemKind, Linkage};

use super::*;
use crate::item::{LinkItem, LinkJir};

const O: OriginId = OriginId(0);

fn vdef(ty: TypeId) -> ValueDef {
    ValueDef {
        ty,
        origin: O,
        carrier: Carrier::Baseline,
    }
}

fn mk_item(name: &str, interns: Arc<Interns>, local_hash: u64) -> LinkItem {
    let item_id = ItemId {
        definition: DefinitionId {
            crate_id: 7,
            local_hash,
        },
        instantiation: 0,
    };
    let body = Body::Function(FnBody {
        item: item_id,
        locals: IndexVec::new(),
        blocks: IndexVec::new(),
        semantic: BodySemantic::Ordinary,
        signature: Signature {
            arguments: Vec::new(),
            result: TypeId(1),
            abi: AbiSignature::default(),
        },
    });
    let summary = ItemSummary::synthetic_available(JsName::from(name), Some(item_id));
    let jir = LinkJir::from_decoded(
        summary,
        body,
        OriginTable::empty(mires_object::jir::interns::StrId(0)),
        interns,
    );
    LinkItem {
        name: JsName::from(name),
        kind: ItemKind::Fn,
        crate_name: "app".to_owned(),
        debug_path: format!("app::{name}"),
        js: String::new(),
        refs: BTreeSet::new(),
        zombies: Vec::new(),
        linkage: Linkage::internal(),
        synthesized: None,
        map: Default::default(),
        dts: None,
        optimization: Default::default(),
        allocator_provider: AllocatorProvider::Default,
        jir,
    }
}

fn mk_fn(
    local_hash: u64,
    args: Vec<TypeId>,
    result: TypeId,
    cells: Vec<CellDef>,
    values: Vec<ValueDef>,
    ops: Vec<Op>,
    term: RTerm,
) -> Func {
    let params: Vec<ValueId> = (0..args.len()).map(|i| ValueId(i as u32)).collect();
    Func {
        item: ItemId {
            definition: DefinitionId {
                crate_id: 7,
                local_hash,
            },
            instantiation: 0,
        },
        sig: Signature {
            arguments: args,
            result,
            abi: AbiSignature::default(),
        },
        cells: IndexVec::from(cells),
        values: IndexVec::from(values),
        blocks: IndexVec::from(vec![RBlock {
            params,
            plain_ops: ops,
            term,
        }]),
    }
}

#[test]
fn addr_free_ref_params_soundness_and_precision_matrix() {
    let mut interns = Interns::default();
    let s_inner = interns.intern_str("Inner");
    let s_wrap = interns.intern_str("Wrap");
    let s_x = interns.intern_str("x");
    let s_r = interns.intern_str("r");
    let s_fn_pure = interns.intern_str("pure_read");
    let s_fn_addr = interns.intern_str("obs_addr");
    let s_fn_rec_ok = interns.intern_str("rec_ok");
    let s_fn_rec_bad = interns.intern_str("rec_bad");

    let t_unit = TypeId(1);
    let t_u32 = TypeId(2);
    let t_usize = TypeId(3);
    let t_u8 = TypeId(4);
    let t_inner = TypeId(10);
    let t_ref_inner = TypeId(11);
    let t_raw_inner = TypeId(12);
    let t_raw_u8 = TypeId(13);
    let t_arr_u32 = TypeId(14);
    let t_raw_arr_u32 = TypeId(15);
    let t_raw_u32 = TypeId(16);
    let t_wrap_ref = TypeId(17);
    let t_ref_ref_inner = TypeId(18);

    let desc = |id, kind: TypeKind, size: u64, align: u64, indirect, peeled, ptr_form| {
        let shape = match (&kind, ptr_form) {
            (_, Some(pf)) => JsShape::Pointer(pf),
            (TypeKind::Integer { signed, width }, None) => JsShape::Int(IntFacts {
                signed: *signed,
                width: *width,
            }),
            _ => JsShape::Plain,
        };
        TypeDescriptor {
            id,
            name: None,
            kind,
            layout: LayoutFacts::sized(size, NonZeroU64::new(align.max(1)).unwrap()),
            js: JsFacts {
                is_indirect: indirect,
                shape,
                ..JsFacts::plain(peeled)
            },
        }
    };

    interns.types.insert(desc(
        t_unit,
        TypeKind::Tuple(Vec::new()),
        0,
        1,
        false,
        t_unit,
        None,
    ));
    interns.types.insert(desc(
        t_u32,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        4,
        4,
        false,
        t_u32,
        None,
    ));
    interns.types.insert(desc(
        t_usize,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        4,
        4,
        false,
        t_usize,
        None,
    ));
    interns.types.insert(desc(
        t_u8,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W8,
        },
        1,
        1,
        false,
        t_u8,
        None,
    ));
    interns.types.insert(desc(
        t_inner,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 7,
                local_hash: 1,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_inner,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Name(s_x),
                    ty: t_u32,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
        },
        8,
        4,
        true,
        t_inner,
        None,
    ));
    interns.types.insert(desc(
        t_ref_inner,
        TypeKind::Reference {
            pointee: t_inner,
            mutable: false,
        },
        4,
        4,
        false,
        t_ref_inner,
        Some(PointerForm::Slot),
    ));
    interns.types.insert(desc(
        t_raw_inner,
        TypeKind::RawPointer {
            pointee: t_inner,
            mutable: false,
        },
        4,
        4,
        false,
        t_raw_inner,
        Some(PointerForm::Slot),
    ));
    interns.types.insert(desc(
        t_raw_u8,
        TypeKind::RawPointer {
            pointee: t_u8,
            mutable: false,
        },
        4,
        4,
        false,
        t_raw_u8,
        Some(PointerForm::Slot),
    ));
    interns.types.insert(desc(
        t_arr_u32,
        TypeKind::Array {
            element: t_u32,
            length: 4,
        },
        16,
        4,
        true,
        t_arr_u32,
        None,
    ));
    interns.types.insert(desc(
        t_raw_arr_u32,
        TypeKind::RawPointer {
            pointee: t_arr_u32,
            mutable: false,
        },
        4,
        4,
        false,
        t_raw_arr_u32,
        Some(PointerForm::Slot),
    ));
    interns.types.insert(desc(
        t_raw_u32,
        TypeKind::RawPointer {
            pointee: t_u32,
            mutable: false,
        },
        4,
        4,
        false,
        t_raw_u32,
        Some(PointerForm::Slot),
    ));
    interns.types.insert(desc(
        t_wrap_ref,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 7,
                local_hash: 2,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_wrap,
                fields: IndexVec::from(vec![
                    FieldDescriptor {
                        key: FieldKey::Name(s_r),
                        ty: t_ref_inner,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: FieldKey::Name(s_x),
                        ty: t_u32,
                        offset: 4,
                    },
                ]),
                meta: StructMeta::default(),
            },
        },
        8,
        4,
        true,
        t_wrap_ref,
        None,
    ));
    interns.types.insert(desc(
        t_ref_ref_inner,
        TypeKind::Reference {
            pointee: t_ref_inner,
            mutable: true,
        },
        4,
        4,
        false,
        t_ref_ref_inner,
        Some(PointerForm::Slot),
    ));

    let shared = Arc::new(interns);
    let direct_callee = |local_hash, link_name| RCallee::Direct {
        item: ItemId {
            definition: DefinitionId {
                crate_id: 7,
                local_hash,
            },
            instantiation: 0,
        },
        link_name,
    };

    // 1. pure_read(p: &Inner) -> u32: Deref only => NoAddrNoRet
    let f_pure = mk_fn(
        1,
        vec![t_ref_inner],
        t_unit,
        Vec::new(),
        vec![vdef(t_ref_inner), vdef(t_inner)],
        vec![Op::value(ValueId(1), O, OpKind::Deref(ValueId(0)))],
        RTerm::Return(None),
    );
    // 2. ret_ref(p: &Inner) -> &Inner: returns p => NoAddrMayRet (NOT NoAddrNoRet)
    let f_ret = mk_fn(
        2,
        vec![t_ref_inner],
        t_ref_inner,
        Vec::new(),
        vec![vdef(t_ref_inner)],
        Vec::new(),
        RTerm::Return(Some(ValueId(0))),
    );
    // 3. obs_addr(p: &Inner) -> usize: PtrToInt => MayObserveOrEscape
    let f_addr = mk_fn(
        3,
        vec![t_ref_inner],
        t_usize,
        Vec::new(),
        vec![vdef(t_ref_inner), vdef(t_usize)],
        vec![Op::value(
            ValueId(1),
            O,
            OpKind::Cast {
                kind: CastKind::PointerExposeProvenance,
                v: ValueId(0),
                from: t_ref_inner,
                to: t_usize,
            },
        )],
        RTerm::Return(Some(ValueId(1))),
    );
    // 4. ref_to_raw_fail(p: &Inner): Cast(&Inner -> *const Inner) => MayObserveOrEscape
    let f_ref_to_raw = mk_fn(
        4,
        vec![t_ref_inner],
        t_unit,
        Vec::new(),
        vec![vdef(t_ref_inner), vdef(t_raw_inner), vdef(t_inner)],
        vec![
            Op::value(
                ValueId(1),
                O,
                OpKind::Cast {
                    kind: CastKind::PointerCoercion,
                    v: ValueId(0),
                    from: t_ref_inner,
                    to: t_raw_inner,
                },
            ),
            Op::value(ValueId(2), O, OpKind::Deref(ValueId(1))),
        ],
        RTerm::Return(None),
    );
    // 5. store_escape(dst: &mut &Inner, src: &Inner): *dst = src => dst is NoAddrNoRet, src fails
    let f_store_escape = mk_fn(
        5,
        vec![t_ref_ref_inner, t_ref_inner],
        t_unit,
        Vec::new(),
        vec![vdef(t_ref_ref_inner), vdef(t_ref_inner)],
        vec![Op::effect(
            O,
            OpKind::StoreThrough {
                ptr: ValueId(0),
                v: ValueId(1),
            },
        )],
        RTerm::Return(None),
    );
    // 6. cell_deref_ok(p: &Inner): CellStore + BorrowView(Cell(0), [Deref]) + Deref => NoAddrNoRet
    let f_cell_deref_ok = mk_fn(
        6,
        vec![t_ref_inner],
        t_unit,
        vec![CellDef {
            ty: t_ref_inner,
            origin: O,
            boxed: false,
            preserve_identity: false,
        }],
        vec![vdef(t_ref_inner), vdef(t_ref_inner), vdef(t_inner)],
        vec![
            Op::effect(O, OpKind::CellAlloc(CellId(0))),
            Op::effect(
                O,
                OpKind::CellStore {
                    cell: CellId(0),
                    v: ValueId(0),
                },
            ),
            Op::value(
                ValueId(1),
                O,
                OpKind::BorrowView {
                    root: Root::Cell(CellId(0)),
                    path: vec![Proj::Deref],
                    mutable: false,
                },
            ),
            Op::value(ValueId(2), O, OpKind::Deref(ValueId(1))),
        ],
        RTerm::Return(None),
    );
    // 7. cell_addr_taken(p: &Inner): CellStore + BorrowView(Cell(0), []) passed to
    //    address-observing deref => MayObserveOrEscape (sound fail-closed through cell ref).
    let f_cell_addr_taken = mk_fn(
        7,
        vec![t_ref_inner],
        t_unit,
        vec![CellDef {
            ty: t_ref_inner,
            origin: O,
            boxed: false,
            preserve_identity: false,
        }],
        vec![vdef(t_ref_inner), vdef(t_ref_ref_inner), vdef(t_usize)],
        vec![
            Op::effect(O, OpKind::CellAlloc(CellId(0))),
            Op::effect(
                O,
                OpKind::CellStore {
                    cell: CellId(0),
                    v: ValueId(0),
                },
            ),
            Op::value(
                ValueId(1),
                O,
                OpKind::BorrowView {
                    root: Root::Cell(CellId(0)),
                    path: Vec::new(),
                    mutable: false,
                },
            ),
            Op::value(
                ValueId(2),
                O,
                OpKind::Cast {
                    kind: CastKind::PointerExposeProvenance,
                    v: ValueId(1),
                    from: t_ref_ref_inner,
                    to: t_usize,
                },
            ),
        ],
        RTerm::Return(None),
    );
    // 8. wrap_ok(w: Wrap) -> WrappedInAgg field 0 passed to pure_read => NoAddrNoRet
    let f_wrap_ok = mk_fn(
        8,
        vec![t_wrap_ref],
        t_unit,
        Vec::new(),
        vec![vdef(t_wrap_ref), vdef(t_ref_inner)],
        vec![
            Op::value(
                ValueId(1),
                O,
                OpKind::Field {
                    base: ValueId(0),
                    variant: None,
                    field: 0,
                },
            ),
            Op::effect(
                O,
                OpKind::Call {
                    callee: direct_callee(1, s_fn_pure),
                    args: vec![ValueId(1)],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
            ),
        ],
        RTerm::Return(None),
    );
    // 9. wrap_bad(w: Wrap) -> WrappedInAgg field 0 passed to obs_addr => MayObserveOrEscape
    let f_wrap_bad = mk_fn(
        9,
        vec![t_wrap_ref],
        t_unit,
        Vec::new(),
        vec![vdef(t_wrap_ref), vdef(t_ref_inner), vdef(t_usize)],
        vec![
            Op::value(
                ValueId(1),
                O,
                OpKind::Field {
                    base: ValueId(0),
                    variant: None,
                    field: 0,
                },
            ),
            Op::value(
                ValueId(2),
                O,
                OpKind::Call {
                    callee: direct_callee(3, s_fn_addr),
                    args: vec![ValueId(1)],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
            ),
        ],
        RTerm::Return(None),
    );
    // 10. raw_arr_offset_ok(p: *const [u32; 4], idx: usize): PtrToPtr(*[u32;4]->*u32) + Offset + Deref => NoAddrNoRet
    let f_raw_arr_ok = mk_fn(
        10,
        vec![t_raw_arr_u32, t_usize],
        t_unit,
        Vec::new(),
        vec![
            vdef(t_raw_arr_u32),
            vdef(t_usize),
            vdef(t_raw_u32),
            vdef(t_raw_u32),
            vdef(t_u32),
        ],
        vec![
            Op::value(
                ValueId(2),
                O,
                OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: ValueId(0),
                    from: t_raw_arr_u32,
                    to: t_raw_u32,
                },
            ),
            Op::value(
                ValueId(3),
                O,
                OpKind::Binary {
                    op: BinaryOp::Offset,
                    l: ValueId(2),
                    r: ValueId(1),
                    ty: t_raw_u32,
                },
            ),
            Op::value(ValueId(4), O, OpKind::Deref(ValueId(3))),
        ],
        RTerm::Return(None),
    );
    // 11. raw_cross_type_fail(p: *const Inner): PtrToPtr(*const Inner -> *const u8) => MayObserveOrEscape
    let f_raw_cross_fail = mk_fn(
        11,
        vec![t_raw_inner],
        t_unit,
        Vec::new(),
        vec![vdef(t_raw_inner), vdef(t_raw_u8), vdef(t_u8)],
        vec![
            Op::value(
                ValueId(1),
                O,
                OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: ValueId(0),
                    from: t_raw_inner,
                    to: t_raw_u8,
                },
            ),
            Op::value(ValueId(2), O, OpKind::Deref(ValueId(1))),
        ],
        RTerm::Return(None),
    );
    // 12 & 13. Self-recursive pure vs self-recursive addr-observing
    let f_rec_ok = mk_fn(
        12,
        vec![t_ref_inner],
        t_unit,
        Vec::new(),
        vec![vdef(t_ref_inner)],
        vec![Op::effect(
            O,
            OpKind::Call {
                callee: direct_callee(12, s_fn_rec_ok),
                args: vec![ValueId(0)],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
        )],
        RTerm::Return(None),
    );
    let f_rec_bad = mk_fn(
        13,
        vec![t_ref_inner],
        t_unit,
        Vec::new(),
        vec![vdef(t_ref_inner), vdef(t_usize)],
        vec![
            Op::effect(
                O,
                OpKind::Call {
                    callee: direct_callee(13, s_fn_rec_bad),
                    args: vec![ValueId(0)],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
            ),
            Op::value(
                ValueId(1),
                O,
                OpKind::Call {
                    callee: direct_callee(3, s_fn_addr),
                    args: vec![ValueId(0)],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
            ),
        ],
        RTerm::Return(None),
    );

    let entries: Vec<(JsName, LinkItem, Func)> = vec![
        (
            JsName::from("pure_read"),
            mk_item("pure_read", shared.clone(), 1),
            f_pure,
        ),
        (
            JsName::from("ret_ref"),
            mk_item("ret_ref", shared.clone(), 2),
            f_ret,
        ),
        (
            JsName::from("obs_addr"),
            mk_item("obs_addr", shared.clone(), 3),
            f_addr,
        ),
        (
            JsName::from("ref_to_raw_fail"),
            mk_item("ref_to_raw_fail", shared.clone(), 4),
            f_ref_to_raw,
        ),
        (
            JsName::from("store_escape"),
            mk_item("store_escape", shared.clone(), 5),
            f_store_escape,
        ),
        (
            JsName::from("cell_deref_ok"),
            mk_item("cell_deref_ok", shared.clone(), 6),
            f_cell_deref_ok,
        ),
        (
            JsName::from("cell_addr_taken"),
            mk_item("cell_addr_taken", shared.clone(), 7),
            f_cell_addr_taken,
        ),
        (
            JsName::from("wrap_ok"),
            mk_item("wrap_ok", shared.clone(), 8),
            f_wrap_ok,
        ),
        (
            JsName::from("wrap_bad"),
            mk_item("wrap_bad", shared.clone(), 9),
            f_wrap_bad,
        ),
        (
            JsName::from("raw_arr_ok"),
            mk_item("raw_arr_ok", shared.clone(), 10),
            f_raw_arr_ok,
        ),
        (
            JsName::from("raw_cross_fail"),
            mk_item("raw_cross_fail", shared.clone(), 11),
            f_raw_cross_fail,
        ),
        (
            JsName::from("rec_ok"),
            mk_item("rec_ok", shared.clone(), 12),
            f_rec_ok,
        ),
        (
            JsName::from("rec_bad"),
            mk_item("rec_bad", shared.clone(), 13),
            f_rec_bad,
        ),
    ];
    let refs: Vec<(&JsName, &LinkItem, &Func, &Interns)> = entries
        .iter()
        .map(|(n, it, f)| (n, it, f, shared.as_ref()))
        .collect();
    let solved = compute_addr_free_ref_params(&refs);

    assert_eq!(solved.lookup("pure_read", 0), StdOpArgAddrMode::NoAddrNoRet);
    assert_eq!(solved.lookup("ret_ref", 0), StdOpArgAddrMode::NoAddrMayRet);
    assert_eq!(
        solved.lookup("obs_addr", 0),
        StdOpArgAddrMode::MayObserveOrEscape
    );
    assert_eq!(
        solved.lookup("ref_to_raw_fail", 0),
        StdOpArgAddrMode::MayObserveOrEscape
    );
    assert_eq!(
        solved.lookup("store_escape", 0),
        StdOpArgAddrMode::NoAddrNoRet
    );
    assert_eq!(
        solved.lookup("store_escape", 1),
        StdOpArgAddrMode::MayObserveOrEscape
    );
    assert_eq!(
        solved.lookup("cell_deref_ok", 0),
        StdOpArgAddrMode::NoAddrNoRet
    );
    assert_eq!(
        solved.lookup("cell_addr_taken", 0),
        StdOpArgAddrMode::MayObserveOrEscape
    );
    assert_eq!(solved.lookup("wrap_ok", 0), StdOpArgAddrMode::NoAddrNoRet);
    assert_eq!(
        solved.lookup("wrap_bad", 0),
        StdOpArgAddrMode::MayObserveOrEscape
    );
    assert_eq!(
        solved.lookup("raw_arr_ok", 0),
        StdOpArgAddrMode::NoAddrNoRet
    );
    assert_eq!(
        solved.lookup("raw_cross_fail", 0),
        StdOpArgAddrMode::MayObserveOrEscape
    );
    assert_eq!(solved.lookup("rec_ok", 0), StdOpArgAddrMode::NoAddrNoRet);
    assert_eq!(
        solved.lookup("rec_bad", 0),
        StdOpArgAddrMode::MayObserveOrEscape
    );
    assert_eq!(
        solved.lookup("unknown_fn", 0),
        StdOpArgAddrMode::MayObserveOrEscape
    );

    // Spot-check single-source StandardOperation table boundaries.
    assert_eq!(
        std_op_addr_free_arg_mode(StandardOperation::VecLen, 0),
        StdOpArgAddrMode::NoAddrNoRet
    );
    assert_eq!(
        std_op_addr_free_arg_mode(StandardOperation::VecPush, 0),
        StdOpArgAddrMode::NoAddrNoRet
    );
    assert_eq!(
        std_op_addr_free_arg_mode(StandardOperation::VecPush, 1),
        StdOpArgAddrMode::MayObserveOrEscape
    );
    assert_eq!(
        std_op_addr_free_arg_mode(StandardOperation::StrTrim, 0),
        StdOpArgAddrMode::NoAddrMayRet
    );
    assert_eq!(
        std_op_addr_free_arg_mode(StandardOperation::TypedAlloc, 0),
        StdOpArgAddrMode::MayObserveOrEscape
    );
}

#[test]
fn atomic_intrinsics_and_unsafe_cell_casts_preserve_addr_free_soundness() {
    let mut interns = Interns::default();
    let u32_ty = TypeId(1);
    let unsafe_cell_u32 = TypeId(2);
    let raw_cell_ptr = TypeId(3);
    let raw_u32_ptr = TypeId(4);
    let raw_ptr_ptr = TypeId(5);
    let unit_ty = TypeId(6);
    let val_name = interns.intern_str("value");
    let load_name = interns.intern_str("atomic_load_relaxed");
    let xadd_name = interns.intern_str("atomic_xadd_seqcst");
    let cxchg_name = interns.intern_str("atomic_cxchg_acqrel_relaxed");
    let store_name = interns.intern_str("atomic_store_release");

    let desc = |id, kind: TypeKind, size: u64, align: u64, indirect, ptr_form| {
        let shape = match (&kind, ptr_form) {
            (_, Some(pf)) => JsShape::Pointer(pf),
            (TypeKind::Integer { signed, width }, None) => JsShape::Int(IntFacts {
                signed: *signed,
                width: *width,
            }),
            _ => JsShape::Plain,
        };
        TypeDescriptor {
            id,
            name: None,
            kind,
            layout: LayoutFacts::sized(size, NonZeroU64::new(align.max(1)).unwrap()),
            js: JsFacts {
                is_indirect: indirect,
                shape,
                ..JsFacts::plain(id)
            },
        }
    };

    interns.types.insert(desc(
        u32_ty,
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
        unsafe_cell_u32,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 10,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: val_name,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Name(val_name),
                    ty: u32_ty,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
        },
        4,
        4,
        true,
        None,
    ));
    interns.types.insert(desc(
        raw_cell_ptr,
        TypeKind::RawPointer {
            pointee: unsafe_cell_u32,
            mutable: true,
        },
        4,
        4,
        false,
        Some(PointerForm::Slot),
    ));
    interns.types.insert(desc(
        raw_u32_ptr,
        TypeKind::RawPointer {
            pointee: u32_ty,
            mutable: true,
        },
        4,
        4,
        false,
        Some(PointerForm::Slot),
    ));
    interns.types.insert(desc(
        raw_ptr_ptr,
        TypeKind::RawPointer {
            pointee: raw_u32_ptr,
            mutable: true,
        },
        4,
        4,
        false,
        Some(PointerForm::Slot),
    ));
    interns.types.insert(desc(
        unit_ty,
        TypeKind::Tuple(Vec::new()),
        0,
        1,
        false,
        None,
    ));

    assert!(is_addr_free_same_raw_ptr_cast(
        &interns.types,
        raw_cell_ptr,
        raw_u32_ptr
    ));
    assert!(is_addr_free_intrinsic(
        &interns,
        load_name,
        &[ValueId(0)],
        ValueId(0)
    ));
    assert!(is_addr_free_intrinsic(
        &interns,
        xadd_name,
        &[ValueId(0), ValueId(1)],
        ValueId(0)
    ));
    assert!(!is_addr_free_intrinsic(
        &interns,
        store_name,
        &[ValueId(1), ValueId(0)],
        ValueId(0)
    ));
    assert!(is_addr_free_intrinsic(
        &interns,
        cxchg_name,
        &[ValueId(0), ValueId(1), ValueId(2)],
        ValueId(0)
    ));
    assert!(!is_addr_free_intrinsic(
        &interns,
        cxchg_name,
        &[ValueId(1), ValueId(0), ValueId(2)],
        ValueId(0)
    ));

    let shared = Arc::new(interns);
    // Cast `*mut UnsafeCell<u32> -> *mut u32` then `atomic_xadd_seqcst(p, 1)` -> NoAddrNoRet.
    let f_ok = mk_fn(
        101,
        vec![raw_cell_ptr, u32_ty],
        u32_ty,
        vec![],
        vec![
            vdef(raw_cell_ptr),
            vdef(u32_ty),
            vdef(raw_u32_ptr),
            vdef(u32_ty),
        ],
        vec![
            Op {
                result: Some(ValueId(2)),
                kind: OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: ValueId(0),
                    from: raw_cell_ptr,
                    to: raw_u32_ptr,
                },
                origin: O,
            },
            Op {
                result: Some(ValueId(3)),
                kind: OpKind::Intrinsic {
                    name: xadd_name,
                    args: vec![ValueId(2), ValueId(1)],
                    types: vec![u32_ty],
                    fallback: None,
                    track_caller: CallerLocation::None,
                },
                origin: O,
            },
        ],
        RTerm::Return(Some(ValueId(3))),
    );
    // Storing tracked pointer as value via `atomic_store_release(dst, tracked)` -> fails closed.
    let f_escape = mk_fn(
        102,
        vec![raw_ptr_ptr, raw_u32_ptr],
        unit_ty,
        vec![],
        vec![vdef(raw_ptr_ptr), vdef(raw_u32_ptr)],
        vec![Op {
            result: None,
            kind: OpKind::Intrinsic {
                name: store_name,
                args: vec![ValueId(0), ValueId(1)],
                types: vec![raw_u32_ptr],
                fallback: None,
                track_caller: CallerLocation::None,
            },
            origin: O,
        }],
        RTerm::Return(None),
    );
    let entries = [
        (
            JsName::from("atomic_ok"),
            mk_item("atomic_ok", shared.clone(), 101),
            f_ok,
        ),
        (
            JsName::from("atomic_escape"),
            mk_item("atomic_escape", shared.clone(), 102),
            f_escape,
        ),
    ];
    let refs: Vec<(&JsName, &LinkItem, &Func, &Interns)> = entries
        .iter()
        .map(|(n, it, f)| (n, it, f, shared.as_ref()))
        .collect();
    let solved = compute_addr_free_ref_params(&refs);
    assert_eq!(solved.lookup("atomic_ok", 0), StdOpArgAddrMode::NoAddrNoRet);
    assert_eq!(
        solved.lookup("atomic_escape", 0),
        StdOpArgAddrMode::NoAddrNoRet
    );
    assert_eq!(
        solved.lookup("atomic_escape", 1),
        StdOpArgAddrMode::MayObserveOrEscape
    );
}

#[test]
fn deep_param0_drop_glue_two_step_unsafe_cell_and_sync_std_ops() {
    use mires_object::jir::semantic::ConstTree;

    let mut interns = Interns::new();
    let unit_ty = TypeId(0);
    let u32_ty = TypeId(1);
    let isize_ty = TypeId(2);
    let cell_u32_ty = TypeId(3);
    let ref_cell_u32 = TypeId(4);
    let const_cell_u32 = TypeId(5);
    let mut_u32_ptr = TypeId(6);
    let ref_mut_isize = TypeId(7);
    let mut_isize_ptr = TypeId(8);
    let ref_u32 = TypeId(9);
    let const_u32_ptr = TypeId(10);
    let guard_safe_ty = TypeId(11);
    let ref_mut_guard_safe = TypeId(12);
    let guard_evil_ty = TypeId(13);
    let ref_mut_guard_evil = TypeId(14);
    let rwlock_ty = TypeId(15);
    let ref_rwlock = TypeId(16);

    let k_val = interns.intern_str("value");
    let k_inner = interns.intern_str("inner");
    let k_uc = interns.intern_str("UnsafeCell");
    let k_gs = interns.intern_str("SafeGuard");
    let k_ge = interns.intern_str("EvilGuard");
    let k_rw = interns.intern_str("RwLock");
    let s_cxchg = interns.intern_str("atomic_cxchg_acqrel");
    let s_read = interns.intern_str("read_via_copy");
    let s_write = interns.intern_str("write_via_move");
    let s_rw_read = interns.intern_str("std_rwlock_read");

    let mk_desc = |id: TypeId,
                   kind: TypeKind,
                   size: u64,
                   indirect: bool,
                   pf: Option<PointerForm>| {
        let shape = match (&kind, pf) {
            (_, Some(pf)) => JsShape::Pointer(pf),
            (TypeKind::Integer { signed, width }, None) => JsShape::Int(IntFacts {
                signed: *signed,
                width: *width,
            }),
            _ => JsShape::Plain,
        };
        TypeDescriptor {
            id,
            name: None,
            kind,
            layout: LayoutFacts::sized(size, std::num::NonZeroU64::new(size.clamp(1, 8)).unwrap()),
            js: JsFacts {
                is_indirect: indirect,
                needs_clone: indirect,
                shape,
                ..JsFacts::plain(id)
            },
        }
    };
    let mk_struct = |id: TypeId, hash: u64, name, field_name, field_ty: TypeId, sz: u64| {
        mk_desc(
            id,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: hash,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(field_name),
                        ty: field_ty,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            sz,
            true,
            None,
        )
    };
    let mk_ptr = |id: TypeId, pointee: TypeId, raw: bool, mutable: bool| {
        let kind = if raw {
            TypeKind::RawPointer { pointee, mutable }
        } else {
            TypeKind::Reference { pointee, mutable }
        };
        mk_desc(
            id,
            kind,
            4,
            false,
            Some(if raw {
                PointerForm::Slot
            } else {
                PointerForm::Thin
            }),
        )
    };

    interns.types.insert(mk_desc(
        unit_ty,
        TypeKind::Tuple(Vec::new()),
        0,
        false,
        None,
    ));
    interns.types.insert(mk_desc(
        u32_ty,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        4,
        false,
        None,
    ));
    interns.types.insert(mk_desc(
        isize_ty,
        TypeKind::Integer {
            signed: true,
            width: IntWidth::W32,
        },
        4,
        false,
        None,
    ));
    interns
        .types
        .insert(mk_struct(cell_u32_ty, 11, k_uc, k_val, u32_ty, 4));
    interns
        .types
        .insert(mk_ptr(ref_cell_u32, cell_u32_ty, false, false));
    interns
        .types
        .insert(mk_ptr(const_cell_u32, cell_u32_ty, true, false));
    interns
        .types
        .insert(mk_ptr(mut_u32_ptr, u32_ty, true, true));
    interns
        .types
        .insert(mk_ptr(ref_mut_isize, isize_ty, false, true));
    interns
        .types
        .insert(mk_ptr(mut_isize_ptr, isize_ty, true, true));
    interns.types.insert(mk_ptr(ref_u32, u32_ty, false, false));
    interns
        .types
        .insert(mk_ptr(const_u32_ptr, u32_ty, true, false));
    interns.types.insert(mk_struct(
        guard_safe_ty,
        12,
        k_gs,
        k_inner,
        ref_mut_isize,
        4,
    ));
    interns
        .types
        .insert(mk_ptr(ref_mut_guard_safe, guard_safe_ty, false, true));
    interns
        .types
        .insert(mk_struct(guard_evil_ty, 13, k_ge, k_inner, ref_u32, 4));
    interns
        .types
        .insert(mk_ptr(ref_mut_guard_evil, guard_evil_ty, false, true));
    interns
        .types
        .insert(mk_struct(rwlock_ty, 14, k_rw, k_val, u32_ty, 4));
    interns
        .types
        .insert(mk_ptr(ref_rwlock, rwlock_ty, false, false));

    let shared = Arc::new(interns);
    let mk_item_sem = |name: &str, hash: u64, sem: BodySemantic| {
        let item_id = ItemId {
            definition: DefinitionId {
                crate_id: 7,
                local_hash: hash,
            },
            instantiation: 0,
        };
        let body = Body::Function(FnBody {
            item: item_id,
            locals: IndexVec::new(),
            blocks: IndexVec::new(),
            semantic: sem,
            signature: Signature {
                arguments: Vec::new(),
                result: unit_ty,
                abi: AbiSignature::default(),
            },
        });
        let summary = ItemSummary::synthetic_available(JsName::from(name), Some(item_id));
        let jir = LinkJir::from_decoded(
            summary,
            body,
            OriginTable::empty(mires_object::jir::interns::StrId(0)),
            shared.clone(),
        );
        LinkItem {
            name: JsName::from(name),
            kind: ItemKind::Fn,
            crate_name: "app".to_owned(),
            debug_path: format!("app::{name}"),
            js: String::new(),
            refs: BTreeSet::new(),
            zombies: Vec::new(),
            linkage: Linkage::internal(),
            synthesized: None,
            map: Default::default(),
            dts: None,
            optimization: Default::default(),
            allocator_provider: AllocatorProvider::Default,
            jir,
        }
    };

    // 1. Two-step `UnsafeCell::get` (`&UnsafeCell<u32> -> *const UnsafeCell<u32> -> *mut u32`)
    //    feeding `atomic_cxchg_acqrel` -> `NoAddrNoRet` on param 0.
    let f_uc_two_step = mk_fn(
        201,
        vec![ref_cell_u32, u32_ty, u32_ty],
        u32_ty,
        vec![],
        vec![
            vdef(ref_cell_u32),
            vdef(u32_ty),
            vdef(u32_ty),
            vdef(const_cell_u32),
            vdef(mut_u32_ptr),
            vdef(u32_ty),
        ],
        vec![
            Op {
                result: Some(ValueId(3)),
                kind: OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: ValueId(0),
                    from: ref_cell_u32,
                    to: const_cell_u32,
                },
                origin: O,
            },
            Op {
                result: Some(ValueId(4)),
                kind: OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: ValueId(3),
                    from: const_cell_u32,
                    to: mut_u32_ptr,
                },
                origin: O,
            },
            Op {
                result: Some(ValueId(5)),
                kind: OpKind::Intrinsic {
                    name: s_cxchg,
                    args: vec![ValueId(4), ValueId(1), ValueId(2)],
                    types: vec![u32_ty],
                    fallback: None,
                    track_caller: CallerLocation::None,
                },
                origin: O,
            },
        ],
        RTerm::Return(Some(ValueId(5))),
    );

    // 2. Adversarial two-step cast whose intermediate `*const UnsafeCell<u32>` exposes addr ->
    //    MUST fail closed (`MayObserveOrEscape`).
    let f_uc_two_step_bad = mk_fn(
        202,
        vec![ref_cell_u32],
        u32_ty,
        vec![],
        vec![vdef(ref_cell_u32), vdef(const_cell_u32), vdef(u32_ty)],
        vec![
            Op {
                result: Some(ValueId(1)),
                kind: OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: ValueId(0),
                    from: ref_cell_u32,
                    to: const_cell_u32,
                },
                origin: O,
            },
            Op {
                result: Some(ValueId(2)),
                kind: OpKind::Cast {
                    kind: CastKind::PointerExposeProvenance,
                    v: ValueId(1),
                    from: const_cell_u32,
                    to: u32_ty,
                },
                origin: O,
            },
        ],
        RTerm::Return(Some(ValueId(2))),
    );

    // 3. Identity direct ref<->raw cast (`&mut isize -> *mut isize` + read/write) ->
    //    `NoAddrNoRet` on param 0 (mirrors `Cell::replace` / `mem::replace`).
    let f_mem_replace = mk_fn(
        203,
        vec![ref_mut_isize, isize_ty],
        isize_ty,
        vec![],
        vec![
            vdef(ref_mut_isize),
            vdef(isize_ty),
            vdef(mut_isize_ptr),
            vdef(isize_ty),
        ],
        vec![
            Op {
                result: Some(ValueId(2)),
                kind: OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: ValueId(0),
                    from: ref_mut_isize,
                    to: mut_isize_ptr,
                },
                origin: O,
            },
            Op {
                result: Some(ValueId(3)),
                kind: OpKind::Intrinsic {
                    name: s_read,
                    args: vec![ValueId(2)],
                    types: vec![isize_ty],
                    fallback: None,
                    track_caller: CallerLocation::None,
                },
                origin: O,
            },
            Op {
                result: None,
                kind: OpKind::Intrinsic {
                    name: s_write,
                    args: vec![ValueId(2), ValueId(1)],
                    types: vec![isize_ty],
                    fallback: None,
                    track_caller: CallerLocation::None,
                },
                origin: O,
            },
        ],
        RTerm::Return(Some(ValueId(3))),
    );

    // 4. `SafeGuard::drop(&mut SafeGuard<'_>)`: derefs `self`, loads `self.inner: &mut isize`,
    //    and writes through it -> BOTH param 0 AND `DEEP_PARAM0_SLOT` must be `NoAddrNoRet`.
    let f_safe_drop = mk_fn(
        204,
        vec![ref_mut_guard_safe],
        unit_ty,
        vec![],
        vec![
            vdef(ref_mut_guard_safe),
            vdef(guard_safe_ty),
            vdef(ref_mut_isize),
            vdef(isize_ty),
        ],
        vec![
            Op {
                result: Some(ValueId(1)),
                kind: OpKind::Deref(ValueId(0)),
                origin: O,
            },
            Op {
                result: Some(ValueId(2)),
                kind: OpKind::Field {
                    base: ValueId(1),
                    variant: None,
                    field: 0,
                },
                origin: O,
            },
            Op {
                result: Some(ValueId(3)),
                kind: OpKind::Const(ConstTree::Scalar {
                    bits: 0,
                    width: IntWidth::W32,
                }),
                origin: O,
            },
            Op {
                result: None,
                kind: OpKind::StoreThrough {
                    ptr: ValueId(2),
                    v: ValueId(3),
                },
                origin: O,
            },
        ],
        RTerm::Return(None),
    );

    // 5. Adversarial `EvilGuard::drop(&mut EvilGuard<'_>)`: loads `self.inner: &u32` and
    //    exposes its address (`self.inner as *const u32 as usize`). Param 0 itself is only
    //    dereferenced (`DirectRef`), BUT `DEEP_PARAM0_SLOT` (63) MUST fail closed!
    let f_evil_drop = mk_fn(
        205,
        vec![ref_mut_guard_evil],
        unit_ty,
        vec![],
        vec![
            vdef(ref_mut_guard_evil),
            vdef(guard_evil_ty),
            vdef(ref_u32),
            vdef(const_u32_ptr),
            vdef(u32_ty),
        ],
        vec![
            Op {
                result: Some(ValueId(1)),
                kind: OpKind::Deref(ValueId(0)),
                origin: O,
            },
            Op {
                result: Some(ValueId(2)),
                kind: OpKind::Field {
                    base: ValueId(1),
                    variant: None,
                    field: 0,
                },
                origin: O,
            },
            Op {
                result: Some(ValueId(3)),
                kind: OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: ValueId(2),
                    from: ref_u32,
                    to: const_u32_ptr,
                },
                origin: O,
            },
            Op {
                result: Some(ValueId(4)),
                kind: OpKind::Cast {
                    kind: CastKind::PointerExposeProvenance,
                    v: ValueId(3),
                    from: const_u32_ptr,
                    to: u32_ty,
                },
                origin: O,
            },
        ],
        RTerm::Return(None),
    );

    // 6. Wrapper calling `StandardOperation::RwLockRead` -> `NoAddrMayRet` on param 0.
    let f_rw_wrapper = mk_fn(
        206,
        vec![ref_rwlock],
        guard_safe_ty,
        vec![],
        vec![vdef(ref_rwlock), vdef(guard_safe_ty)],
        vec![Op {
            result: Some(ValueId(1)),
            kind: OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 7,
                            local_hash: 207,
                        },
                        instantiation: 0,
                    },
                    link_name: s_rw_read,
                },
                args: vec![ValueId(0)],
                semantic: CallSemantic::Standard(StandardOperation::RwLockRead),
                track_caller: CallerLocation::None,
            },
            origin: O,
        }],
        RTerm::Return(Some(ValueId(1))),
    );
    let f_rw_std = mk_fn(
        207,
        vec![ref_rwlock],
        guard_safe_ty,
        vec![],
        vec![vdef(ref_rwlock)],
        vec![],
        RTerm::Unreachable,
    );

    let entries = [
        (
            JsName::from("uc_two_step"),
            mk_item_sem("uc_two_step", 201, BodySemantic::Ordinary),
            f_uc_two_step,
        ),
        (
            JsName::from("uc_two_step_bad"),
            mk_item_sem("uc_two_step_bad", 202, BodySemantic::Ordinary),
            f_uc_two_step_bad,
        ),
        (
            JsName::from("mem_replace_isize"),
            mk_item_sem("mem_replace_isize", 203, BodySemantic::Ordinary),
            f_mem_replace,
        ),
        (
            JsName::from("safe_guard_drop"),
            mk_item_sem("safe_guard_drop", 204, BodySemantic::Ordinary),
            f_safe_drop,
        ),
        (
            JsName::from("evil_guard_drop"),
            mk_item_sem("evil_guard_drop", 205, BodySemantic::Ordinary),
            f_evil_drop,
        ),
        (
            JsName::from("rw_wrapper"),
            mk_item_sem("rw_wrapper", 206, BodySemantic::Ordinary),
            f_rw_wrapper,
        ),
        (
            JsName::from("std_rwlock_read"),
            mk_item_sem(
                "std_rwlock_read",
                207,
                BodySemantic::Standard(StandardOperation::RwLockRead),
            ),
            f_rw_std,
        ),
    ];
    let refs: Vec<(&JsName, &LinkItem, &Func, &Interns)> = entries
        .iter()
        .map(|(n, it, f)| (n, it, f, shared.as_ref()))
        .collect();
    let solved = compute_addr_free_ref_params(&refs);

    assert_eq!(
        solved.lookup("uc_two_step", 0),
        StdOpArgAddrMode::NoAddrNoRet
    );
    assert_eq!(
        solved.lookup("uc_two_step_bad", 0),
        StdOpArgAddrMode::MayObserveOrEscape
    );
    assert_eq!(
        solved.lookup("mem_replace_isize", 0),
        StdOpArgAddrMode::NoAddrNoRet
    );
    assert_eq!(
        solved.lookup("safe_guard_drop", 0),
        StdOpArgAddrMode::NoAddrNoRet
    );
    assert_eq!(
        solved.lookup("safe_guard_drop", DEEP_PARAM0_SLOT),
        StdOpArgAddrMode::NoAddrNoRet
    );
    assert_eq!(
        solved.lookup("evil_guard_drop", DEEP_PARAM0_SLOT),
        StdOpArgAddrMode::MayObserveOrEscape,
        "EvilGuard::drop observing inner ref address MUST fail closed on DEEP_PARAM0_SLOT"
    );
    assert_eq!(
        solved.lookup("rw_wrapper", 0),
        StdOpArgAddrMode::NoAddrMayRet
    );
}

#[test]
fn rc_drop_clone_deref_are_addr_free_direct_and_fail_closed_deep() {
    for op in [
        StandardOperation::RcDrop,
        StandardOperation::RcClone,
        StandardOperation::RcDeref,
    ] {
        assert_eq!(
            std_op_addr_free_arg_mode(op, 0),
            StdOpArgAddrMode::NoAddrNoRet,
            "{op:?} arg 0 must be NoAddrNoRet"
        );
        assert_eq!(
            std_op_addr_free_arg_mode(op, 1),
            StdOpArgAddrMode::MayObserveOrEscape,
            "{op:?} arg 1 must fail closed"
        );
        assert_eq!(
            std_op_deep_param0_addr_mode(op),
            StdOpArgAddrMode::MayObserveOrEscape,
            "{op:?} deep param 0 must fail closed"
        );
    }

    let mut interns = Interns::new();
    let unit_ty = TypeId(1);
    let u32_ty = TypeId(2);
    let ptr_u32_ty = TypeId(3);
    let rc_ty = TypeId(4);
    let ref_mut_rc = TypeId(5);
    let s_rc = interns.intern_str("Rc");
    let s_ptr = interns.intern_str("ptr");
    let s_rc_drop = interns.intern_str("alloc$rc$drop");

    interns.types.insert(TypeDescriptor {
        id: unit_ty,
        name: None,
        kind: TypeKind::Tuple(Vec::new()),
        layout: LayoutFacts::sized(0, std::num::NonZeroU64::new(1).unwrap()),
        js: JsFacts::plain(unit_ty),
    });
    interns.types.insert(TypeDescriptor {
        id: u32_ty,
        name: None,
        kind: TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts::plain(u32_ty),
    });
    interns.types.insert(TypeDescriptor {
        id: ptr_u32_ty,
        name: None,
        kind: TypeKind::RawPointer {
            pointee: u32_ty,
            mutable: true,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts::plain(ptr_u32_ty),
    });
    interns.types.insert(TypeDescriptor {
        id: rc_ty,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 500,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_rc,
                fields: IndexVec::from(vec![mires_object::jir::types::FieldDescriptor {
                    key: FieldKey::Name(s_ptr),
                    ty: ptr_u32_ty,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            is_indirect: true,
            ..JsFacts::plain(rc_ty)
        },
    });
    interns.types.insert(TypeDescriptor {
        id: ref_mut_rc,
        name: None,
        kind: TypeKind::Reference {
            pointee: rc_ty,
            mutable: true,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts::plain(ref_mut_rc),
    });

    let shared = std::sync::Arc::new(interns);
    let mk_item = |name: &str, hash: u64, sem: BodySemantic| {
        let item_id = ItemId {
            definition: DefinitionId {
                crate_id: 2,
                local_hash: hash,
            },
            instantiation: 0,
        };
        let body = Body::Function(FnBody {
            item: item_id,
            locals: IndexVec::new(),
            blocks: IndexVec::new(),
            semantic: sem,
            signature: Signature {
                arguments: vec![ref_mut_rc],
                result: unit_ty,
                abi: AbiSignature::default(),
            },
        });
        let summary = ItemSummary::synthetic_available(JsName::from(name), Some(item_id));
        LinkItem {
            name: JsName::from(name),
            kind: ItemKind::Fn,
            crate_name: "alloc".to_owned(),
            debug_path: format!("alloc::{name}"),
            js: String::new(),
            refs: BTreeSet::new(),
            zombies: Vec::new(),
            linkage: Linkage::internal(),
            synthesized: None,
            map: Default::default(),
            dts: None,
            optimization: Default::default(),
            allocator_provider: AllocatorProvider::Default,
            jir: LinkJir::from_decoded(summary, body, OriginTable::empty(StrId(0)), shared.clone()),
        }
    };
    const O: OriginId = OriginId(0);
    let vdef = |ty: TypeId| ValueDef {
        ty,
        carrier: Carrier::Baseline,
        origin: O,
    };
    let f_rc_drop_std = Func {
        item: ItemId {
            definition: DefinitionId {
                crate_id: 2,
                local_hash: 501,
            },
            instantiation: 0,
        },
        sig: Signature {
            arguments: vec![ref_mut_rc],
            result: unit_ty,
            abi: AbiSignature::default(),
        },
        cells: IndexVec::new(),
        values: IndexVec::from(vec![vdef(ref_mut_rc)]),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![ValueId(0)],
            // Realistic MIR body invoking GlobalAllocator (like `Rc::drop_slow` -> `Weak::drop`):
            // audited `StandardOperation::RcDrop` table must still prove arg 0 `NoAddrNoRet`
            // while keeping `DEEP_PARAM0_SLOT` fail-closed.
            plain_ops: vec![Op {
                result: None,
                kind: OpKind::Call {
                    callee: RCallee::Direct {
                        item: ItemId {
                            definition: DefinitionId {
                                crate_id: 2,
                                local_hash: 999,
                            },
                            instantiation: 0,
                        },
                        link_name: s_rc_drop,
                    },
                    args: vec![ValueId(0)],
                    semantic: CallSemantic::GlobalAllocator,
                    track_caller: CallerLocation::None,
                },
                origin: O,
            }],
            term: RTerm::Return(None),
        }]),
    };
    // `drop_in_place` calling `Rc::drop` via `DropGlue::Direct`!
    let f_drop_in_place = Func {
        item: ItemId {
            definition: DefinitionId {
                crate_id: 2,
                local_hash: 502,
            },
            instantiation: 0,
        },
        sig: Signature {
            arguments: vec![ref_mut_rc],
            result: unit_ty,
            abi: AbiSignature::default(),
        },
        cells: IndexVec::new(),
        values: IndexVec::from(vec![vdef(ref_mut_rc)]),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![ValueId(0)],
            plain_ops: vec![Op {
                result: None,
                kind: OpKind::Drop {
                    root: Root::Value(ValueId(0)),
                    path: vec![Proj::Deref],
                    glue: DropGlue::Direct(DirectItemRef {
                        item: f_rc_drop_std.item,
                        link_name: s_rc_drop,
                    }),
                },
                origin: O,
            }],
            term: RTerm::Return(None),
        }]),
    };

    let it_rc_drop = mk_item(
        "alloc$rc$drop",
        501,
        BodySemantic::Standard(StandardOperation::RcDrop),
    );
    let it_dip = mk_item("drop_in_place_rc", 502, BodySemantic::Ordinary);
    let n_rc = JsName::from("alloc$rc$drop");
    let n_dip = JsName::from("drop_in_place_rc");
    let solved = compute_addr_free_ref_params(&[
        (&n_rc, &it_rc_drop, &f_rc_drop_std, shared.as_ref()),
        (&n_dip, &it_dip, &f_drop_in_place, shared.as_ref()),
    ]);

    assert_eq!(
        solved.lookup("alloc$rc$drop", 0),
        StdOpArgAddrMode::NoAddrNoRet
    );
    assert_eq!(
        solved.lookup("alloc$rc$drop", DEEP_PARAM0_SLOT),
        StdOpArgAddrMode::MayObserveOrEscape,
        "RcDrop must stay fail-closed on DEEP_PARAM0_SLOT"
    );
    assert_eq!(
        solved.lookup("drop_in_place_rc", 0),
        StdOpArgAddrMode::NoAddrNoRet
    );
    assert_eq!(
        solved.lookup("drop_in_place_rc", DEEP_PARAM0_SLOT),
        StdOpArgAddrMode::MayObserveOrEscape,
        "drop_in_place::<Rc<T>> must stay fail-closed on DEEP_PARAM0_SLOT"
    );
}

#[test]
fn dyn_debug_unsize_vtable_and_fmt_placeholder_soundness() {
    use mires_object::jir::semantic::VtableBody;
    use mires_object::jir::types::{EnumTagLayout, SigAbi, SigDescriptor, VariantDescriptor};

    let mut interns = Interns::new();
    const CORE_CRATE: u64 = 1;
    const USER_CRATE: u64 = 9;
    let std_crate_ids: BTreeSet<u64> = [CORE_CRATE].into_iter().collect();

    let trait_debug = DefinitionId {
        crate_id: CORE_CRATE,
        local_hash: 1001,
    };
    let trait_sub = DefinitionId {
        crate_id: USER_CRATE,
        local_hash: 1002,
    };

    let s_lock = interns.intern_str("Lock");
    let s_guard = interns.intern_str("Guard");
    let s_poison = interns.intern_str("PoisonError");
    let s_evil_poison = interns.intern_str("EvilPoisonError");
    let s_evil_self = interns.intern_str("EvilSelf");
    let s_f0 = interns.intern_str("_0");
    let s_placeholder = interns.intern_str("Placeholder");
    let s_count = interns.intern_str("Count");
    let s_value = interns.intern_str("value");
    let s_formatter = interns.intern_str("formatter");
    let s_lifetime = interns.intern_str("_lifetime");
    let s_poison_fmt = interns.intern_str("poison_fmt");
    let s_evil_guard_fmt = interns.intern_str("evil_guard_fmt");
    let s_evil_self_fmt = interns.intern_str("evil_self_fmt");
    let s_dyn_ref_fmt = interns.intern_str("dyn_ref_fmt");
    let s_unwrap_failed = interns.intern_str("unwrap_failed");
    let s_rw_read = interns.intern_str("rw_read");
    let s_super_vtable = interns.intern_str("vtable$super");

    let t_unit = TypeId(1);
    let t_u32 = TypeId(2);
    let t_lock = TypeId(3);
    let t_ref_lock = TypeId(4);
    let t_guard = TypeId(5);
    let t_poison = TypeId(6);
    let t_ref_poison = TypeId(7);
    let t_evil_poison = TypeId(8);
    let t_ref_evil_poison = TypeId(9);
    let t_evil_self = TypeId(10);
    let t_ref_evil_self = TypeId(11);
    let t_dyn_debug = TypeId(12);
    let t_ref_dyn_debug = TypeId(13);
    let t_ref_ref_dyn_debug = TypeId(14);
    let t_ptr_ref_dyn_debug = TypeId(15);
    let t_ptr_opaque = TypeId(16);
    let t_fn_ptr_fmt = TypeId(17);
    let t_fndef_dyn_ref_fmt = TypeId(18);
    let t_core_arg_type = TypeId(19);
    let t_user_arg_type = TypeId(20);
    let t_dyn_sub = TypeId(21);
    let t_ref_dyn_sub = TypeId(22);
    let t_ptr_lock = TypeId(23);
    let t_ptr_evil_self = TypeId(24);
    let t_ref_u32 = TypeId(25);
    let t_ptr_u32 = TypeId(26);

    let mk_plain = |id: TypeId, kind: TypeKind, size: u64, is_indirect: bool| TypeDescriptor {
        id,
        name: None,
        kind,
        layout: LayoutFacts::sized(size, std::num::NonZeroU64::new(size.max(1)).unwrap()),
        js: JsFacts {
            is_indirect,
            ..JsFacts::plain(id)
        },
    };
    let mk_struct = |id: TypeId, crate_id: u64, hash: u64, name: StrId, field_ty: TypeId| {
        mk_plain(
            id,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id,
                    local_hash: hash,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_f0),
                        ty: field_ty,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            4,
            true,
        )
    };

    let sig_fmt = interns.intern_sig(SigDescriptor {
        inputs: vec![t_ptr_opaque],
        output: t_unit,
        abi: SigAbi::Rust,
        track_caller: false,
        unwind: false,
    });
    let item_dyn_ref_fmt = ItemId {
        definition: DefinitionId {
            crate_id: CORE_CRATE,
            local_hash: 604,
        },
        instantiation: 0,
    };
    let item_poison_fmt = ItemId {
        definition: DefinitionId {
            crate_id: CORE_CRATE,
            local_hash: 601,
        },
        instantiation: 0,
    };
    let item_evil_guard_fmt = ItemId {
        definition: DefinitionId {
            crate_id: USER_CRATE,
            local_hash: 602,
        },
        instantiation: 0,
    };
    let item_evil_self_fmt = ItemId {
        definition: DefinitionId {
            crate_id: USER_CRATE,
            local_hash: 603,
        },
        instantiation: 0,
    };
    let item_unwrap_failed = ItemId {
        definition: DefinitionId {
            crate_id: CORE_CRATE,
            local_hash: 605,
        },
        instantiation: 0,
    };
    let item_rw_read = ItemId {
        definition: DefinitionId {
            crate_id: CORE_CRATE,
            local_hash: 606,
        },
        instantiation: 0,
    };

    interns
        .types
        .insert(mk_plain(t_unit, TypeKind::Tuple(Vec::new()), 0, false));
    interns.types.insert(mk_plain(
        t_u32,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        4,
        false,
    ));
    interns
        .types
        .insert(mk_struct(t_lock, CORE_CRATE, 701, s_lock, t_u32));
    interns.types.insert(mk_plain(
        t_ref_lock,
        TypeKind::Reference {
            pointee: t_lock,
            mutable: false,
        },
        4,
        false,
    ));
    interns
        .types
        .insert(mk_struct(t_guard, CORE_CRATE, 702, s_guard, t_ref_lock));
    interns
        .types
        .insert(mk_struct(t_poison, CORE_CRATE, 703, s_poison, t_guard));
    interns.types.insert(mk_plain(
        t_ref_poison,
        TypeKind::Reference {
            pointee: t_poison,
            mutable: false,
        },
        4,
        false,
    ));
    interns.types.insert(mk_struct(
        t_evil_poison,
        USER_CRATE,
        704,
        s_evil_poison,
        t_guard,
    ));
    interns.types.insert(mk_plain(
        t_ref_evil_poison,
        TypeKind::Reference {
            pointee: t_evil_poison,
            mutable: false,
        },
        4,
        false,
    ));
    interns
        .types
        .insert(mk_struct(t_evil_self, USER_CRATE, 705, s_evil_self, t_u32));
    interns.types.insert(mk_plain(
        t_ref_evil_self,
        TypeKind::Reference {
            pointee: t_evil_self,
            mutable: false,
        },
        4,
        false,
    ));
    interns.types.insert(TypeDescriptor {
        id: t_dyn_debug,
        name: None,
        kind: TypeKind::Dynamic {
            principal: Some(mires_object::jir::semantic::TraitRefKey::non_generic(
                trait_debug,
            )),
            auto: Vec::new(),
        },
        layout: LayoutFacts::unsized_layout(0, NonZeroU64::MIN),
        js: JsFacts::plain(t_dyn_debug),
    });
    interns.types.insert(mk_plain(
        t_ref_dyn_debug,
        TypeKind::Reference {
            pointee: t_dyn_debug,
            mutable: false,
        },
        8,
        false,
    ));
    interns.types.insert(mk_plain(
        t_ref_ref_dyn_debug,
        TypeKind::Reference {
            pointee: t_ref_dyn_debug,
            mutable: false,
        },
        4,
        false,
    ));
    interns.types.insert(mk_plain(
        t_ptr_ref_dyn_debug,
        TypeKind::RawPointer {
            pointee: t_ref_dyn_debug,
            mutable: false,
        },
        4,
        false,
    ));
    interns.types.insert(mk_plain(
        t_ptr_opaque,
        TypeKind::RawPointer {
            pointee: t_unit,
            mutable: false,
        },
        4,
        false,
    ));
    interns.types.insert(mk_plain(
        t_fn_ptr_fmt,
        TypeKind::FnPtr { sig: sig_fmt },
        4,
        false,
    ));
    interns.types.insert(mk_plain(
        t_fndef_dyn_ref_fmt,
        TypeKind::FnDef {
            def: item_dyn_ref_fmt.definition,
            instance: Some(DirectItemRef {
                item: item_dyn_ref_fmt,
                link_name: s_dyn_ref_fmt,
            }),
            sig: sig_fmt,
        },
        0,
        false,
    ));
    let mk_arg_enum = |id: TypeId, crate_id: u64, hash: u64| {
        mk_plain(
            id,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id,
                    local_hash: hash,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Enum {
                    variants: IndexVec::from(vec![
                        VariantDescriptor {
                            name: s_placeholder,
                            logical_discr: 0,
                            fields: IndexVec::from(vec![
                                FieldDescriptor {
                                    key: FieldKey::Name(s_value),
                                    ty: t_ptr_opaque,
                                    offset: 0,
                                },
                                FieldDescriptor {
                                    key: FieldKey::Name(s_formatter),
                                    ty: t_fn_ptr_fmt,
                                    offset: 4,
                                },
                                FieldDescriptor {
                                    key: FieldKey::Name(s_lifetime),
                                    ty: t_unit,
                                    offset: 8,
                                },
                            ]),
                        },
                        VariantDescriptor {
                            name: s_count,
                            logical_discr: 1,
                            fields: IndexVec::from(vec![FieldDescriptor {
                                key: FieldKey::Index(0),
                                ty: t_u32,
                                offset: 0,
                            }]),
                        },
                    ]),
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
    interns
        .types
        .insert(mk_arg_enum(t_core_arg_type, CORE_CRATE, 706));
    interns
        .types
        .insert(mk_arg_enum(t_user_arg_type, USER_CRATE, 707));
    interns.types.insert(TypeDescriptor {
        id: t_dyn_sub,
        name: None,
        kind: TypeKind::Dynamic {
            principal: Some(mires_object::jir::semantic::TraitRefKey::non_generic(
                trait_sub,
            )),
            auto: Vec::new(),
        },
        layout: LayoutFacts::unsized_layout(0, NonZeroU64::MIN),
        js: JsFacts::plain(t_dyn_sub),
    });
    interns.types.insert(mk_plain(
        t_ref_dyn_sub,
        TypeKind::Reference {
            pointee: t_dyn_sub,
            mutable: false,
        },
        8,
        false,
    ));
    interns.types.insert(mk_plain(
        t_ptr_lock,
        TypeKind::RawPointer {
            pointee: t_lock,
            mutable: false,
        },
        4,
        false,
    ));
    interns.types.insert(mk_plain(
        t_ptr_evil_self,
        TypeKind::RawPointer {
            pointee: t_evil_self,
            mutable: false,
        },
        4,
        false,
    ));
    interns.types.insert(mk_plain(
        t_ref_u32,
        TypeKind::Reference {
            pointee: t_u32,
            mutable: false,
        },
        4,
        false,
    ));
    interns.types.insert(mk_plain(
        t_ptr_u32,
        TypeKind::RawPointer {
            pointee: t_u32,
            mutable: false,
        },
        4,
        false,
    ));

    let shared = std::sync::Arc::new(interns);
    const O: OriginId = OriginId(0);
    let vdef = |ty: TypeId| ValueDef {
        ty,
        carrier: Carrier::Baseline,
        origin: O,
    };
    let mk_fn_item = |name: &str, item_id: ItemId, sem: BodySemantic, sig: Signature| {
        let body = Body::Function(FnBody {
            item: item_id,
            locals: IndexVec::new(),
            blocks: IndexVec::new(),
            semantic: sem,
            signature: sig,
        });
        let summary = ItemSummary::synthetic_available(JsName::from(name), Some(item_id));
        LinkItem {
            name: JsName::from(name),
            kind: ItemKind::Fn,
            crate_name: "test".to_owned(),
            debug_path: format!("test::{name}"),
            js: String::new(),
            refs: BTreeSet::new(),
            zombies: Vec::new(),
            linkage: Linkage::internal(),
            synthesized: None,
            map: Default::default(),
            dts: None,
            optimization: Default::default(),
            allocator_provider: AllocatorProvider::Default,
            jir: LinkJir::from_decoded(summary, body, OriginTable::empty(StrId(0)), shared.clone()),
        }
    };
    let mk_vtable_item = |name: &str,
                          hash: u64,
                          concrete: TypeId,
                          trait_ref: DefinitionId,
                          methods: Vec<VtableMethod>| {
        let item_id = ItemId {
            definition: DefinitionId {
                crate_id: USER_CRATE,
                local_hash: hash,
            },
            instantiation: 0,
        };
        let body = Body::Vtable(VtableBody {
            item: item_id,
            concrete,
            trait_ref: Some(mires_object::jir::semantic::TraitRefKey::non_generic(
                trait_ref,
            )),
            drop_in_place: None,
            size: 4,
            align: std::num::NonZeroU64::new(4).unwrap(),
            methods,
        });
        let summary = ItemSummary::synthetic_available(JsName::from(name), Some(item_id));
        LinkItem {
            name: JsName::from(name),
            kind: ItemKind::Vtable,
            crate_name: "test".to_owned(),
            debug_path: format!("test::{name}"),
            js: String::new(),
            refs: BTreeSet::new(),
            zombies: Vec::new(),
            linkage: Linkage::internal(),
            synthesized: None,
            map: Default::default(),
            dts: None,
            optimization: Default::default(),
            allocator_provider: AllocatorProvider::Default,
            jir: LinkJir::from_decoded(summary, body, OriginTable::empty(StrId(0)), shared.clone()),
        }
    };

    // 1. `poison_fmt(&PoisonError<Guard>) -> ()`: ignores `self` -> NoAddrNoRet on 0 AND 63.
    let f_poison_fmt = Func {
        item: item_poison_fmt,
        sig: Signature {
            arguments: vec![t_ref_poison],
            result: t_unit,
            abi: AbiSignature::default(),
        },
        cells: IndexVec::new(),
        values: IndexVec::from(vec![vdef(t_ref_poison)]),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![ValueId(0)],
            plain_ops: Vec::new(),
            term: RTerm::Return(None),
        }]),
    };

    // 2. `evil_guard_fmt(&EvilPoisonError<Guard>) -> ()`: reads `self.0.0` (`&Lock`) and
    //    exposes its address -> passes slot 0, FAILS CLOSED on DEEP_PARAM0_SLOT (63)!
    let f_evil_guard_fmt = Func {
        item: item_evil_guard_fmt,
        sig: Signature {
            arguments: vec![t_ref_evil_poison],
            result: t_unit,
            abi: AbiSignature::default(),
        },
        cells: IndexVec::new(),
        values: IndexVec::from(vec![
            vdef(t_ref_evil_poison),
            vdef(t_evil_poison),
            vdef(t_guard),
            vdef(t_ref_lock),
            vdef(t_ptr_lock),
            vdef(t_u32),
        ]),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![ValueId(0)],
            plain_ops: vec![
                Op::value(ValueId(1), O, OpKind::Deref(ValueId(0))),
                Op::value(
                    ValueId(2),
                    O,
                    OpKind::Field {
                        base: ValueId(1),
                        variant: None,
                        field: 0,
                    },
                ),
                Op::value(
                    ValueId(3),
                    O,
                    OpKind::Field {
                        base: ValueId(2),
                        variant: None,
                        field: 0,
                    },
                ),
                Op::value(
                    ValueId(4),
                    O,
                    OpKind::Cast {
                        kind: CastKind::PointerCoercion,
                        v: ValueId(3),
                        from: t_ref_lock,
                        to: t_ptr_lock,
                    },
                ),
                Op::value(
                    ValueId(5),
                    O,
                    OpKind::Cast {
                        kind: CastKind::PointerExposeProvenance,
                        v: ValueId(4),
                        from: t_ptr_lock,
                        to: t_u32,
                    },
                ),
            ],
            term: RTerm::Return(None),
        }]),
    };

    // 3. `evil_self_fmt(&EvilSelf) -> ()`: exposes `&self`'s own address -> FAILS CLOSED on 0!
    let f_evil_self_fmt = Func {
        item: item_evil_self_fmt,
        sig: Signature {
            arguments: vec![t_ref_evil_self],
            result: t_unit,
            abi: AbiSignature::default(),
        },
        cells: IndexVec::new(),
        values: IndexVec::from(vec![
            vdef(t_ref_evil_self),
            vdef(t_ptr_evil_self),
            vdef(t_u32),
        ]),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![ValueId(0)],
            plain_ops: vec![
                Op::value(
                    ValueId(1),
                    O,
                    OpKind::Cast {
                        kind: CastKind::PointerCoercion,
                        v: ValueId(0),
                        from: t_ref_evil_self,
                        to: t_ptr_evil_self,
                    },
                ),
                Op::value(
                    ValueId(2),
                    O,
                    OpKind::Cast {
                        kind: CastKind::PointerExposeProvenance,
                        v: ValueId(1),
                        from: t_ptr_evil_self,
                        to: t_u32,
                    },
                ),
            ],
            term: RTerm::Return(None),
        }]),
    };

    // 4. `<&dyn Debug as Debug>::fmt(&&dyn Debug) -> ()`: Deref + Virtual dispatch.
    let f_dyn_ref_fmt = Func {
        item: item_dyn_ref_fmt,
        sig: Signature {
            arguments: vec![t_ref_ref_dyn_debug],
            result: t_unit,
            abi: AbiSignature::default(),
        },
        cells: IndexVec::new(),
        values: IndexVec::from(vec![vdef(t_ref_ref_dyn_debug), vdef(t_ref_dyn_debug)]),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![ValueId(0)],
            plain_ops: vec![
                Op::value(ValueId(1), O, OpKind::Deref(ValueId(0))),
                Op {
                    result: None,
                    origin: O,
                    kind: OpKind::Call {
                        callee: RCallee::Virtual {
                            slot: 3,
                            receiver: t_ref_dyn_debug,
                        },
                        args: vec![ValueId(1)],
                        semantic: CallSemantic::Ordinary,
                        track_caller: CallerLocation::None,
                    },
                },
            ],
            term: RTerm::Return(None),
        }]),
    };

    // 5. `unwrap_failed(msg: u32, error: &dyn Debug) -> !`: stores `error` in a cell, borrows
    //    `&&dyn Debug`, erases to `*const Opaque`, builds core `ArgumentType::Placeholder` with
    //    `formatter = dyn_ref_fmt`.
    let f_unwrap_failed = Func {
        item: item_unwrap_failed,
        sig: Signature {
            arguments: vec![t_u32, t_ref_dyn_debug],
            result: t_unit,
            abi: AbiSignature::default(),
        },
        cells: IndexVec::from(vec![mires_jir_ssa::repr::CellDef {
            ty: t_ref_dyn_debug,
            boxed: false,
            preserve_identity: false,
            origin: O,
        }]),
        values: IndexVec::from(vec![
            vdef(t_u32),               // 0: msg
            vdef(t_ref_dyn_debug),     // 1: error
            vdef(t_ref_ref_dyn_debug), // 2: &cell(error)
            vdef(t_ptr_ref_dyn_debug), // 3: *const &dyn Debug
            vdef(t_ptr_opaque),        // 4: *const Opaque
            vdef(t_fndef_dyn_ref_fmt), // 5: FnDef(dyn_ref_fmt)
            vdef(t_fn_ptr_fmt),        // 6: FnPtr
            vdef(t_unit),              // 7: _lifetime
            vdef(t_core_arg_type),     // 8: Placeholder
        ]),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![ValueId(0), ValueId(1)],
            plain_ops: vec![
                Op {
                    result: None,
                    origin: O,
                    kind: OpKind::CellAlloc(CellId(0)),
                },
                Op {
                    result: None,
                    origin: O,
                    kind: OpKind::CellStore {
                        cell: CellId(0),
                        v: ValueId(1),
                    },
                },
                Op::value(
                    ValueId(2),
                    O,
                    OpKind::BorrowView {
                        root: Root::Cell(CellId(0)),
                        path: Vec::new(),
                        mutable: false,
                    },
                ),
                Op::value(
                    ValueId(3),
                    O,
                    OpKind::Cast {
                        kind: CastKind::PointerCoercion,
                        v: ValueId(2),
                        from: t_ref_ref_dyn_debug,
                        to: t_ptr_ref_dyn_debug,
                    },
                ),
                Op::value(
                    ValueId(4),
                    O,
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId(3),
                        from: t_ptr_ref_dyn_debug,
                        to: t_ptr_opaque,
                    },
                ),
                Op::value(ValueId(5), O, OpKind::Const(ConstTree::Unit)),
                Op::value(
                    ValueId(6),
                    O,
                    OpKind::Cast {
                        kind: CastKind::PointerCoercion,
                        v: ValueId(5),
                        from: t_fndef_dyn_ref_fmt,
                        to: t_fn_ptr_fmt,
                    },
                ),
                Op::value(ValueId(7), O, OpKind::Const(ConstTree::Unit)),
                Op::value(
                    ValueId(8),
                    O,
                    OpKind::Aggregate {
                        ty: t_core_arg_type,
                        variant: 0,
                        fields: vec![ValueId(4), ValueId(6), ValueId(7)],
                        active_field: None,
                    },
                ),
            ],
            term: RTerm::Unreachable,
        }]),
    };

    // 6. Fake user-crate `Placeholder` enum: MUST FAIL CLOSED (`def.crate_id` not in std!).
    let f_fake_placeholder = Func {
        item: ItemId {
            definition: DefinitionId {
                crate_id: USER_CRATE,
                local_hash: 607,
            },
            instantiation: 0,
        },
        sig: Signature {
            arguments: vec![t_ref_u32],
            result: t_unit,
            abi: AbiSignature::default(),
        },
        cells: IndexVec::new(),
        values: IndexVec::from(vec![
            vdef(t_ref_u32),
            vdef(t_ptr_u32),
            vdef(t_ptr_opaque),
            vdef(t_fndef_dyn_ref_fmt),
            vdef(t_fn_ptr_fmt),
            vdef(t_unit),
            vdef(t_user_arg_type),
        ]),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![ValueId(0)],
            plain_ops: vec![
                Op::value(
                    ValueId(1),
                    O,
                    OpKind::Cast {
                        kind: CastKind::PointerCoercion,
                        v: ValueId(0),
                        from: t_ref_u32,
                        to: t_ptr_u32,
                    },
                ),
                Op::value(
                    ValueId(2),
                    O,
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: ValueId(1),
                        from: t_ptr_u32,
                        to: t_ptr_opaque,
                    },
                ),
                Op::value(ValueId(3), O, OpKind::Const(ConstTree::Unit)),
                Op::value(
                    ValueId(4),
                    O,
                    OpKind::Cast {
                        kind: CastKind::PointerCoercion,
                        v: ValueId(3),
                        from: t_fndef_dyn_ref_fmt,
                        to: t_fn_ptr_fmt,
                    },
                ),
                Op::value(ValueId(5), O, OpKind::Const(ConstTree::Unit)),
                Op::value(
                    ValueId(6),
                    O,
                    OpKind::Aggregate {
                        ty: t_user_arg_type,
                        variant: 0,
                        fields: vec![ValueId(2), ValueId(4), ValueId(5)],
                        active_field: None,
                    },
                ),
            ],
            term: RTerm::Return(None),
        }]),
    };

    // 7. `caller_ok(&Lock)`: RwLockRead -> PoisonError<Guard> -> &dyn Debug -> unwrap_failed.
    let mk_lock_caller = |hash: u64, err_ty: TypeId, ref_err_ty: TypeId, target_dyn: TypeId| {
        Func {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: USER_CRATE,
                    local_hash: hash,
                },
                instantiation: 0,
            },
            sig: Signature {
                arguments: vec![t_ref_lock],
                result: t_unit,
                abi: AbiSignature::default(),
            },
            cells: IndexVec::from(vec![mires_jir_ssa::repr::CellDef {
                ty: err_ty,
                boxed: false,
                preserve_identity: false,
                origin: O,
            }]),
            values: IndexVec::from(vec![
                vdef(t_ref_lock), // 0: &Lock
                vdef(t_guard),    // 1: Guard from RwLockRead
                vdef(err_ty),     // 2: PoisonError(Guard)
                vdef(ref_err_ty), // 3: &PoisonError(Guard)
                vdef(target_dyn), // 4: &dyn Debug / &dyn Sub
                vdef(t_u32),      // 5: msg
            ]),
            blocks: IndexVec::from(vec![RBlock {
                params: vec![ValueId(0)],
                plain_ops: vec![
                    Op::value(
                        ValueId(1),
                        O,
                        OpKind::Call {
                            callee: RCallee::Direct {
                                item: item_rw_read,
                                link_name: s_rw_read,
                            },
                            args: vec![ValueId(0)],
                            semantic: CallSemantic::Standard(StandardOperation::RwLockRead),
                            track_caller: CallerLocation::None,
                        },
                    ),
                    Op::value(
                        ValueId(2),
                        O,
                        OpKind::Aggregate {
                            ty: err_ty,
                            variant: 0,
                            fields: vec![ValueId(1)],
                            active_field: None,
                        },
                    ),
                    Op {
                        result: None,
                        origin: O,
                        kind: OpKind::CellAlloc(CellId(0)),
                    },
                    Op {
                        result: None,
                        origin: O,
                        kind: OpKind::CellStore {
                            cell: CellId(0),
                            v: ValueId(2),
                        },
                    },
                    Op::value(
                        ValueId(3),
                        O,
                        OpKind::BorrowView {
                            root: Root::Cell(CellId(0)),
                            path: Vec::new(),
                            mutable: false,
                        },
                    ),
                    Op::value(
                        ValueId(4),
                        O,
                        OpKind::Cast {
                            kind: CastKind::PointerCoercion,
                            v: ValueId(3),
                            from: ref_err_ty,
                            to: target_dyn,
                        },
                    ),
                    Op::value(
                        ValueId(5),
                        O,
                        OpKind::Const(ConstTree::Scalar {
                            bits: 0,
                            width: IntWidth::W32,
                        }),
                    ),
                    Op {
                        result: None,
                        origin: O,
                        kind: OpKind::Call {
                            callee: RCallee::Direct {
                                item: item_unwrap_failed,
                                link_name: s_unwrap_failed,
                            },
                            args: vec![ValueId(5), ValueId(4)],
                            semantic: CallSemantic::Ordinary,
                            track_caller: CallerLocation::None,
                        },
                    },
                ],
                term: RTerm::Return(None),
            }]),
        }
    };
    let f_caller_ok = mk_lock_caller(608, t_poison, t_ref_poison, t_ref_dyn_debug);
    let f_caller_evil_guard =
        mk_lock_caller(609, t_evil_poison, t_ref_evil_poison, t_ref_dyn_debug);
    let f_caller_supertrait = mk_lock_caller(610, t_poison, t_ref_poison, t_ref_dyn_sub);

    // 8. `caller_evil_self(&EvilSelf)` -> unsize `&EvilSelf -> &dyn Debug` -> unwrap_failed.
    let f_caller_evil_self = Func {
        item: ItemId {
            definition: DefinitionId {
                crate_id: USER_CRATE,
                local_hash: 611,
            },
            instantiation: 0,
        },
        sig: Signature {
            arguments: vec![t_ref_evil_self],
            result: t_unit,
            abi: AbiSignature::default(),
        },
        cells: IndexVec::new(),
        values: IndexVec::from(vec![
            vdef(t_ref_evil_self),
            vdef(t_ref_dyn_debug),
            vdef(t_u32),
        ]),
        blocks: IndexVec::from(vec![RBlock {
            params: vec![ValueId(0)],
            plain_ops: vec![
                Op::value(
                    ValueId(1),
                    O,
                    OpKind::Cast {
                        kind: CastKind::PointerCoercion,
                        v: ValueId(0),
                        from: t_ref_evil_self,
                        to: t_ref_dyn_debug,
                    },
                ),
                Op::value(
                    ValueId(2),
                    O,
                    OpKind::Const(ConstTree::Scalar {
                        bits: 0,
                        width: IntWidth::W32,
                    }),
                ),
                Op {
                    result: None,
                    origin: O,
                    kind: OpKind::Call {
                        callee: RCallee::Direct {
                            item: item_unwrap_failed,
                            link_name: s_unwrap_failed,
                        },
                        args: vec![ValueId(2), ValueId(1)],
                        semantic: CallSemantic::Ordinary,
                        track_caller: CallerLocation::None,
                    },
                },
            ],
            term: RTerm::Return(None),
        }]),
    };

    let fn_entries = [
        (
            JsName::from("poison_fmt"),
            mk_fn_item(
                "poison_fmt",
                item_poison_fmt,
                BodySemantic::Ordinary,
                f_poison_fmt.sig.clone(),
            ),
            f_poison_fmt,
        ),
        (
            JsName::from("evil_guard_fmt"),
            mk_fn_item(
                "evil_guard_fmt",
                item_evil_guard_fmt,
                BodySemantic::Ordinary,
                f_evil_guard_fmt.sig.clone(),
            ),
            f_evil_guard_fmt,
        ),
        (
            JsName::from("evil_self_fmt"),
            mk_fn_item(
                "evil_self_fmt",
                item_evil_self_fmt,
                BodySemantic::Ordinary,
                f_evil_self_fmt.sig.clone(),
            ),
            f_evil_self_fmt,
        ),
        (
            JsName::from("dyn_ref_fmt"),
            mk_fn_item(
                "dyn_ref_fmt",
                item_dyn_ref_fmt,
                BodySemantic::Ordinary,
                f_dyn_ref_fmt.sig.clone(),
            ),
            f_dyn_ref_fmt,
        ),
        (
            JsName::from("unwrap_failed"),
            mk_fn_item(
                "unwrap_failed",
                item_unwrap_failed,
                BodySemantic::Ordinary,
                f_unwrap_failed.sig.clone(),
            ),
            f_unwrap_failed,
        ),
        (
            JsName::from("fake_placeholder"),
            mk_fn_item(
                "fake_placeholder",
                f_fake_placeholder.item,
                BodySemantic::Ordinary,
                f_fake_placeholder.sig.clone(),
            ),
            f_fake_placeholder,
        ),
        (
            JsName::from("caller_ok"),
            mk_fn_item(
                "caller_ok",
                f_caller_ok.item,
                BodySemantic::Ordinary,
                f_caller_ok.sig.clone(),
            ),
            f_caller_ok,
        ),
        (
            JsName::from("caller_evil_guard"),
            mk_fn_item(
                "caller_evil_guard",
                f_caller_evil_guard.item,
                BodySemantic::Ordinary,
                f_caller_evil_guard.sig.clone(),
            ),
            f_caller_evil_guard,
        ),
        (
            JsName::from("caller_supertrait"),
            mk_fn_item(
                "caller_supertrait",
                f_caller_supertrait.item,
                BodySemantic::Ordinary,
                f_caller_supertrait.sig.clone(),
            ),
            f_caller_supertrait,
        ),
        (
            JsName::from("caller_evil_self"),
            mk_fn_item(
                "caller_evil_self",
                f_caller_evil_self.item,
                BodySemantic::Ordinary,
                f_caller_evil_self.sig.clone(),
            ),
            f_caller_evil_self,
        ),
    ];

    let vt_poison = mk_vtable_item(
        "vtable$poison_debug",
        801,
        t_poison,
        trait_debug,
        vec![VtableMethod::Method(DirectItemRef {
            item: item_poison_fmt,
            link_name: s_poison_fmt,
        })],
    );
    let vt_evil_guard = mk_vtable_item(
        "vtable$evil_guard_debug",
        802,
        t_evil_poison,
        trait_debug,
        vec![VtableMethod::Method(DirectItemRef {
            item: item_evil_guard_fmt,
            link_name: s_evil_guard_fmt,
        })],
    );
    let vt_evil_self = mk_vtable_item(
        "vtable$evil_self_debug",
        803,
        t_evil_self,
        trait_debug,
        vec![VtableMethod::Method(DirectItemRef {
            item: item_evil_self_fmt,
            link_name: s_evil_self_fmt,
        })],
    );
    let vt_supertrait = mk_vtable_item(
        "vtable$poison_sub",
        804,
        t_poison,
        trait_sub,
        vec![
            VtableMethod::Method(DirectItemRef {
                item: item_poison_fmt,
                link_name: s_poison_fmt,
            }),
            VtableMethod::TraitVPtr(s_super_vtable),
        ],
    );

    let fn_refs: Vec<(&JsName, &LinkItem, &Func, &Interns)> = fn_entries
        .iter()
        .map(|(n, it, f)| (n, it, f, shared.as_ref()))
        .collect();
    let vt_refs = [
        ((t_poison, Some(trait_debug)), &vt_poison),
        ((t_evil_poison, Some(trait_debug)), &vt_evil_guard),
        ((t_evil_self, Some(trait_debug)), &vt_evil_self),
        ((t_poison, Some(trait_sub)), &vt_supertrait),
    ];
    let solved = compute_addr_free_ref_params_with_vtables(&fn_refs, &vt_refs, &std_crate_ids);

    assert_eq!(
        solved.params.lookup("dyn_ref_fmt", DEEP_PARAM0_SLOT),
        StdOpArgAddrMode::NoAddrNoRet,
        "<&dyn Debug as Debug>::fmt must be NoAddrNoRet on DEEP_PARAM0_SLOT"
    );
    assert_eq!(
        solved.params.lookup("unwrap_failed", 1),
        StdOpArgAddrMode::NoAddrNoRet,
        "unwrap_failed(msg, &dyn Debug) must be NoAddrNoRet on param 1"
    );
    assert_eq!(
        solved
            .unsize_vtables
            .get(&(t_poison, Some(trait_debug)))
            .copied(),
        Some(UNSIZE_VTABLE_DIRECT_BIT | UNSIZE_VTABLE_DEEP_BIT)
    );
    assert_eq!(
        solved
            .unsize_vtables
            .get(&(t_evil_poison, Some(trait_debug)))
            .copied(),
        Some(UNSIZE_VTABLE_DIRECT_BIT),
        "EvilGuard::fmt observing inner ref must NOT earn DEEP_BIT"
    );
    assert_eq!(
        solved
            .unsize_vtables
            .get(&(t_evil_self, Some(trait_debug)))
            .copied(),
        None,
        "EvilSelf::fmt observing &self must NOT earn any vtable bit"
    );
    assert_eq!(
        solved
            .unsize_vtables
            .get(&(t_poison, Some(trait_sub)))
            .copied(),
        None,
        "TraitVPtr supertrait vtable MUST fail closed"
    );
    assert_eq!(
        solved.params.lookup("caller_ok", 0),
        StdOpArgAddrMode::NoAddrNoRet,
        "RwLock::read().unwrap() with address-free PoisonError::fmt must be NoAddrNoRet"
    );
    assert_eq!(
        solved.params.lookup("caller_evil_guard", 0),
        StdOpArgAddrMode::MayObserveOrEscape,
        "RwLock::read().unwrap() with EvilGuard::fmt observing &Lock MUST fail closed"
    );
    assert_eq!(
        solved.params.lookup("caller_evil_self", 0),
        StdOpArgAddrMode::MayObserveOrEscape,
        "unsize to EvilSelf::fmt observing &self MUST fail closed"
    );
    assert_eq!(
        solved.params.lookup("caller_supertrait", 0),
        StdOpArgAddrMode::MayObserveOrEscape,
        "unsize through TraitVPtr supertrait vtable MUST fail closed"
    );
    assert_eq!(
        solved.params.lookup("fake_placeholder", 0),
        StdOpArgAddrMode::MayObserveOrEscape,
        "user-crate fake Placeholder enum MUST fail closed"
    );
}

#[test]
fn raw_single_field_cast_std_ops_offset0_only_and_copy_maps_soundness() {
    use crate::analysis::heap::HeapPlan;
    use mires_object::jir::origin::CallerLocation;
    use mires_object::jir::semantic::{BinaryOp, StandardOperation as S};
    use mires_object::jir::types::{
        AdtKind, FieldDescriptor, FieldKey, IntWidth, JsFacts, LayoutFacts, TransparentField,
        TypeDescriptor, TypeId, TypeKind,
    };
    use std::num::NonZeroU64;

    // 1. `std_op_addr_free_arg_mode` for newly added BoxDrop / RefCellReplace / RcSameAlloc / guard derefs.
    assert_eq!(
        std_op_addr_free_arg_mode(S::BoxDrop, 0),
        StdOpArgAddrMode::NoAddrNoRet
    );
    assert_eq!(
        std_op_addr_free_arg_mode(S::RefCellReplace, 0),
        StdOpArgAddrMode::NoAddrNoRet
    );
    assert_eq!(
        std_op_addr_free_arg_mode(S::RefCellReplace, 1),
        StdOpArgAddrMode::MayObserveOrEscape
    );
    assert_eq!(
        std_op_addr_free_arg_mode(S::RcSameAlloc, 0),
        StdOpArgAddrMode::NoAddrNoRet
    );
    assert_eq!(
        std_op_addr_free_arg_mode(S::RcSameAlloc, 1),
        StdOpArgAddrMode::NoAddrNoRet
    );
    assert_eq!(
        std_op_addr_free_arg_mode(S::RcPtrEq, 0),
        StdOpArgAddrMode::NoAddrNoRet
    );
    assert_eq!(
        std_op_addr_free_arg_mode(S::RcPtrEq, 1),
        StdOpArgAddrMode::NoAddrNoRet
    );
    assert_eq!(
        std_op_addr_free_arg_mode(S::RcPtrEq, 2),
        StdOpArgAddrMode::MayObserveOrEscape
    );
    assert_eq!(
        std_op_addr_free_arg_mode(S::RwLockReadGuardDeref, 0),
        StdOpArgAddrMode::NoAddrMayRet
    );
    assert_eq!(
        std_op_addr_free_arg_mode(S::RefCellRefMutDerefMut, 0),
        StdOpArgAddrMode::NoAddrMayRet
    );

    // 2. `is_addr_free_same_raw_ptr_cast`: single-field scalar peel positive + negative.
    let mut interns = Interns::new();
    let s_align = interns.intern_str("Align4");
    let s_pair = interns.intern_str("Pair");
    let s_mu = interns.intern_str("MaybeUninit");
    let s_load = interns.intern_str("atomic_load_relaxed");
    let s_add = interns.intern_str("atomic_xadd_relaxed");
    let s_read_wrap = interns.intern_str("read_wrap");
    let s_rw_wrap = interns.intern_str("rw_wrap");

    let t_u32 = TypeId(1);
    let t_isize = TypeId(2);
    let t_align4 = TypeId(3);
    let t_pair = TypeId(4);
    let t_mu_align4 = TypeId(5);
    let t_ptr_u32 = TypeId(6);
    let t_ptr_align4 = TypeId(7);
    let t_ptr_pair = TypeId(8);
    let t_ptr_mu_align4 = TypeId(9);

    let sized = |sz: u64, al: u64| LayoutFacts::sized(sz, NonZeroU64::new(al).unwrap());
    let plain_js = |peeled: TypeId, is_indirect: bool| JsFacts {
        is_indirect,
        needs_clone: is_indirect,
        ..JsFacts::plain(peeled)
    };
    let mk_int = |id: TypeId, signed: bool| TypeDescriptor {
        id,
        name: None,
        kind: TypeKind::Integer {
            signed,
            width: IntWidth::W32,
        },
        layout: sized(4, 4),
        js: JsFacts {
            shape: JsShape::Int(IntFacts {
                signed,
                width: IntWidth::W32,
            }),
            ..plain_js(id, false)
        },
    };
    interns.intern_type(mk_int(t_u32, false));
    interns.intern_type(mk_int(t_isize, true));

    let align_fields = IndexVec::from(vec![FieldDescriptor {
        key: FieldKey::Index(0),
        ty: t_u32,
        offset: 0,
    }]);
    interns.intern_type(TypeDescriptor {
        id: t_align4,
        name: Some(s_align),
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 1,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_align,
                fields: align_fields,
                meta: StructMeta::default(),
            },
        },
        layout: sized(4, 4),
        js: plain_js(t_align4, true),
    });
    let pair_fields = IndexVec::from(vec![
        FieldDescriptor {
            key: FieldKey::Index(0),
            ty: t_u32,
            offset: 0,
        },
        FieldDescriptor {
            key: FieldKey::Index(1),
            ty: t_u32,
            offset: 4,
        },
    ]);
    interns.intern_type(TypeDescriptor {
        id: t_pair,
        name: Some(s_pair),
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 2,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_pair,
                fields: pair_fields,
                meta: StructMeta::default(),
            },
        },
        layout: sized(8, 4),
        js: plain_js(t_pair, true),
    });
    interns.intern_type(TypeDescriptor {
        id: t_mu_align4,
        name: Some(s_mu),
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 3,
            },
            args: vec![t_align4],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Union {
                name: s_mu,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Transparent,
                    ty: t_align4,
                    offset: 0,
                }]),
                opaque: false,
            },
        },
        layout: sized(4, 4),
        js: JsFacts {
            crosses_transparent_union: true,
            transparent: Some(TransparentField {
                field: FieldIdx(0),
                ty: t_align4,
            }),
            ..plain_js(t_align4, true)
        },
    });
    for (id, pt) in [
        (t_ptr_u32, t_u32),
        (t_ptr_align4, t_align4),
        (t_ptr_pair, t_pair),
        (t_ptr_mu_align4, t_mu_align4),
    ] {
        interns.intern_type(TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::RawPointer {
                pointee: pt,
                mutable: true,
            },
            layout: sized(4, 4),
            js: JsFacts {
                shape: JsShape::Pointer(PointerForm::Slot),
                ..plain_js(id, false)
            },
        });
    }

    assert!(
        is_addr_free_same_raw_ptr_cast(&interns.types, t_ptr_align4, t_ptr_u32),
        "*mut Align4<u32> -> *mut u32 must be addr-free"
    );
    assert!(
        !is_addr_free_same_raw_ptr_cast(&interns.types, t_ptr_pair, t_ptr_u32),
        "multi-field *mut Pair -> *mut u32 MUST fail closed"
    );
    let _ = t_ptr_mu_align4;

    // 3. Whole-program `offset0_only` parameter analysis: positive (read, rw, transitive wrapper)
    //    and negative (pointer arithmetic / escaping return).
    const O: OriginId = OriginId(0);
    let vdef = |ty: TypeId| ValueDef {
        ty,
        carrier: Carrier::Baseline,
        origin: O,
    };
    let mk_fn = |lh: u64,
                 args: Vec<TypeId>,
                 ret: TypeId,
                 vals: Vec<ValueDef>,
                 params: Vec<ValueId>,
                 ops: Vec<Op>,
                 ret_v: Option<ValueId>| Func {
        item: ItemId {
            definition: DefinitionId {
                crate_id: 2,
                local_hash: lh,
            },
            instantiation: 0,
        },
        sig: Signature {
            arguments: args,
            result: ret,
            abi: AbiSignature::default(),
        },
        cells: IndexVec::new(),
        values: IndexVec::from(vals),
        blocks: IndexVec::from(vec![RBlock {
            params,
            plain_ops: ops,
            term: RTerm::Return(ret_v),
        }]),
    };

    let f_read = mk_fn(
        1,
        vec![t_ptr_u32],
        t_u32,
        vec![vdef(t_ptr_u32), vdef(t_u32)],
        vec![ValueId(0)],
        vec![Op::value(
            ValueId(1),
            O,
            OpKind::Intrinsic {
                name: s_load,
                types: vec![t_u32],
                fallback: None,
                args: vec![ValueId(0)],
                track_caller: CallerLocation::None,
            },
        )],
        Some(ValueId(1)),
    );
    let f_rw = mk_fn(
        2,
        vec![t_ptr_u32, t_u32],
        t_u32,
        vec![vdef(t_ptr_u32), vdef(t_u32), vdef(t_u32)],
        vec![ValueId(0), ValueId(1)],
        vec![Op::value(
            ValueId(2),
            O,
            OpKind::Intrinsic {
                name: s_add,
                types: vec![t_u32],
                fallback: None,
                args: vec![ValueId(0), ValueId(1)],
                track_caller: CallerLocation::None,
            },
        )],
        Some(ValueId(2)),
    );
    let f_read_chain = mk_fn(
        3,
        vec![t_ptr_u32],
        t_u32,
        vec![vdef(t_ptr_u32), vdef(t_u32)],
        vec![ValueId(0)],
        vec![Op::value(
            ValueId(1),
            O,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: f_read.item,
                    link_name: s_read_wrap,
                },
                args: vec![ValueId(0)],
                semantic: CallSemantic::Ordinary,
                track_caller: CallerLocation::None,
            },
        )],
        Some(ValueId(1)),
    );
    let f_rw_chain = mk_fn(
        4,
        vec![t_ptr_u32, t_u32],
        t_u32,
        vec![vdef(t_ptr_u32), vdef(t_u32), vdef(t_u32)],
        vec![ValueId(0), ValueId(1)],
        vec![Op::value(
            ValueId(2),
            O,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: f_rw.item,
                    link_name: s_rw_wrap,
                },
                args: vec![ValueId(0), ValueId(1)],
                semantic: CallSemantic::Ordinary,
                track_caller: CallerLocation::None,
            },
        )],
        Some(ValueId(2)),
    );
    // Negative: pointer arithmetic (`BinaryOp::Offset`) -> MUST fail closed!
    let f_offset = mk_fn(
        5,
        vec![t_ptr_u32, t_isize],
        t_u32,
        vec![vdef(t_ptr_u32), vdef(t_isize), vdef(t_ptr_u32), vdef(t_u32)],
        vec![ValueId(0), ValueId(1)],
        vec![
            Op::value(
                ValueId(2),
                O,
                OpKind::Binary {
                    op: BinaryOp::Offset,
                    l: ValueId(0),
                    r: ValueId(1),
                    ty: t_ptr_u32,
                },
            ),
            Op::value(ValueId(3), O, OpKind::Deref(ValueId(2))),
        ],
        Some(ValueId(3)),
    );
    // Negative: returns pointer -> MUST fail closed!
    let f_escape = mk_fn(
        6,
        vec![t_ptr_u32],
        t_ptr_u32,
        vec![vdef(t_ptr_u32)],
        vec![ValueId(0)],
        Vec::new(),
        Some(ValueId(0)),
    );

    let mk_item = |name: &str| LinkItem {
        name: JsName::from(name),
        kind: ItemKind::Fn,
        js: String::new(),
        refs: BTreeSet::new(),
        zombies: Vec::new(),
        linkage: Linkage::internal(),
        debug_path: String::new(),
        crate_name: "core".to_owned(),
        synthesized: None,
        map: Default::default(),
        dts: None,
        optimization: Default::default(),
        allocator_provider: Default::default(),
        jir: Default::default(),
    };
    let names = [
        (JsName::from("read_wrap"), &f_read),
        (JsName::from("rw_wrap"), &f_rw),
        (JsName::from("read_chain"), &f_read_chain),
        (JsName::from("rw_chain"), &f_rw_chain),
        (JsName::from("bad_offset"), &f_offset),
        (JsName::from("bad_escape"), &f_escape),
    ];
    let summaries: Vec<(JsName, Vec<Offset0ParamSummary>)> = names
        .iter()
        .map(|(n, f)| {
            let li = mk_item(n.as_str());
            (
                n.clone(),
                extract_func_offset0_only_param_summaries(&li, f, &interns),
            )
        })
        .collect();
    let (off0_read, off0_rw) = solve_offset0_only_params_from_summaries(
        summaries.iter().map(|(n, ps)| (n, ps.as_slice())),
    );
    assert_eq!(off0_read.get("read_wrap").copied(), Some(1));
    assert_eq!(off0_rw.get("read_wrap").copied(), Some(1));
    assert_eq!(off0_read.get("read_chain").copied(), Some(1));
    assert_eq!(off0_rw.get("read_chain").copied(), Some(1));
    assert_eq!(off0_read.get("rw_wrap"), None, "atomic_xadd writes");
    assert_eq!(off0_rw.get("rw_wrap").copied(), Some(1));
    assert_eq!(off0_read.get("rw_chain"), None, "rw_chain writes");
    assert_eq!(off0_rw.get("rw_chain").copied(), Some(1));
    assert_eq!(
        off0_rw.get("bad_offset"),
        None,
        "pointer offset MUST fail closed"
    );
    assert_eq!(
        off0_rw.get("bad_escape"),
        None,
        "escaping pointer MUST fail closed"
    );

    // 4. `HeapPlan::copy_addr_free_maps_from` must copy `unsize_vtables`, `offset0_only_*`,
    //    and `std_crate_ids` (ThinLTO Stage-2 soundness).
    let mut src = HeapPlan::default();
    src.unsize_vtables
        .insert((t_align4, None), UNSIZE_VTABLE_DIRECT_BIT);
    src.addr_free_ref_params.offset0_only_read = off0_read;
    src.addr_free_ref_params.offset0_only_rw = off0_rw;
    src.std_crate_ids.insert(777);

    let mut dst = HeapPlan::default();
    dst.copy_addr_free_maps_from(&src);
    assert_eq!(
        dst.unsize_vtables.get(&(t_align4, None)).copied(),
        Some(UNSIZE_VTABLE_DIRECT_BIT)
    );
    assert_eq!(
        dst.addr_free_ref_params
            .lookup_offset0_only("read_chain", 0),
        Some(false)
    );
    assert_eq!(
        dst.addr_free_ref_params.lookup_offset0_only("rw_chain", 0),
        Some(true)
    );
    assert!(dst.std_crate_ids().contains(&777));
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies host intrinsic addr-free table and end-to-end collector across map, marker, and block payloads"
)]
fn host_intrinsic_addr_free_allows_map_and_predicates_and_fails_closed() {
    use mires_marker_abi::host::{HostIntrinsic as H, MapIntrinsic as Map};
    use mires_object::jir::interns::BytesId;
    use mires_object::jir::semantic::HostPayload;

    // 1. Direct table checks across map intrinsics, predicates, byte crossings, and fail-closed ops.
    assert_eq!(
        host_intrinsic_addr_free_arg_mode(H::Map(Map::Len), 0),
        StdOpArgAddrMode::NoAddrNoRet
    );
    assert_eq!(
        host_intrinsic_addr_free_arg_mode(H::Map(Map::Has), 1),
        StdOpArgAddrMode::NoAddrNoRet
    );
    assert_eq!(
        host_intrinsic_addr_free_arg_mode(H::Map(Map::Del), 1),
        StdOpArgAddrMode::NoAddrNoRet
    );
    assert_eq!(
        host_intrinsic_addr_free_arg_mode(H::Map(Map::TryGet), 1),
        StdOpArgAddrMode::NoAddrNoRet
    );
    assert_eq!(
        host_intrinsic_addr_free_arg_mode(H::Map(Map::TryGetMut), 1),
        StdOpArgAddrMode::NoAddrNoRet
    );
    assert_eq!(
        host_intrinsic_addr_free_arg_mode(H::Map(Map::Set), 0),
        StdOpArgAddrMode::NoAddrNoRet
    );
    assert_eq!(
        host_intrinsic_addr_free_arg_mode(H::Map(Map::Set), 1),
        StdOpArgAddrMode::NoAddrNoRet
    );
    assert_eq!(
        host_intrinsic_addr_free_arg_mode(H::Map(Map::Set), 2),
        StdOpArgAddrMode::MayObserveOrEscape
    );
    assert_eq!(
        host_intrinsic_addr_free_arg_mode(H::IsNull, 0),
        StdOpArgAddrMode::NoAddrNoRet
    );
    assert_eq!(
        host_intrinsic_addr_free_arg_mode(H::Uint8ArrayFromBytes, 0),
        StdOpArgAddrMode::NoAddrNoRet
    );
    assert_eq!(
        host_intrinsic_addr_free_arg_mode(H::Uint8ArrayIntoBytes, 1),
        StdOpArgAddrMode::NoAddrNoRet
    );
    for fail_closed in [
        H::StrictEq,
        H::Invoke,
        H::Construct,
        H::BoxNew,
        H::RawToJs,
        H::RawFromJs,
        H::OpaqueToJs,
        H::OpaqueFromJs,
        H::ObjLit,
        H::Erase,
    ] {
        assert_eq!(
            host_intrinsic_addr_free_arg_mode(fail_closed, 0),
            StdOpArgAddrMode::MayObserveOrEscape,
            "{fail_closed:?} must fail closed"
        );
    }

    // 2. End-to-end collector checks on `HostPayload::Map`, `HostPayload::Marker`, and
    //    `HostPayload::Block`.
    let mut interns = Interns::default();
    let s_try_get = interns.intern_str("try_get");
    let s_set = interns.intern_str("set");
    let s_rawtojs = interns.intern_str("mires.host.rawtojs");
    let s_u8from = interns.intern_str("mires.host.u8arrayfrombytes");
    let s_callee = interns.intern_str("host_callee");

    let t_unit = TypeId(1);
    let t_u32 = TypeId(2);
    let t_ref_u32 = TypeId(3);
    let sized = |sz: u64, al: u64| LayoutFacts::sized(sz, NonZeroU64::new(al).unwrap());
    let mk_ty = |id, kind, sz, shape| TypeDescriptor {
        id,
        name: None,
        kind,
        layout: sized(sz, sz.max(1)),
        js: JsFacts {
            is_indirect: false,
            shape,
            ..JsFacts::plain(id)
        },
    };
    interns.types.insert(mk_ty(
        t_unit,
        TypeKind::Tuple(Vec::new()),
        0,
        JsShape::Plain,
    ));
    interns.types.insert(mk_ty(
        t_u32,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        4,
        JsShape::Int(IntFacts {
            signed: false,
            width: IntWidth::W32,
        }),
    ));
    interns.types.insert(mk_ty(
        t_ref_u32,
        TypeKind::Reference {
            pointee: t_u32,
            mutable: false,
        },
        4,
        JsShape::Pointer(PointerForm::Slot),
    ));
    let interns = Arc::new(interns);
    let direct_callee = RCallee::Direct {
        item: ItemId {
            definition: DefinitionId {
                crate_id: 7,
                local_hash: 999,
            },
            instantiation: 0,
        },
        link_name: s_callee,
    };

    // (a) `map_try_get(raw, key: &u32)` via `HostPayload::Map`: `param 1` (`key`) is addr-free.
    let f_map_get = mk_fn(
        801,
        vec![t_u32, t_ref_u32],
        t_unit,
        vec![],
        vec![vdef(t_u32), vdef(t_ref_u32), vdef(t_unit)],
        vec![Op {
            result: Some(ValueId(2)),
            kind: OpKind::Call {
                callee: direct_callee,
                args: vec![ValueId(0), ValueId(1)],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Host(HostPayload::Map { marker: s_try_get }),
            },
            origin: O,
        }],
        RTerm::Return(None),
    );
    // (b) `map_set(raw, key: &u32, val: &u32)`: `param 1` (`key`) is addr-free, `param 2` (`val`) escapes.
    let f_map_set = mk_fn(
        802,
        vec![t_u32, t_ref_u32, t_ref_u32],
        t_unit,
        vec![],
        vec![vdef(t_u32), vdef(t_ref_u32), vdef(t_ref_u32), vdef(t_unit)],
        vec![Op {
            result: Some(ValueId(3)),
            kind: OpKind::Call {
                callee: direct_callee,
                args: vec![ValueId(0), ValueId(1), ValueId(2)],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Host(HostPayload::Map { marker: s_set }),
            },
            origin: O,
        }],
        RTerm::Return(None),
    );
    // (c) `mires.host.u8arrayfrombytes(p)` via `HostPayload::Marker`: `param 0` is addr-free.
    let f_u8_from = mk_fn(
        803,
        vec![t_ref_u32],
        t_unit,
        vec![],
        vec![vdef(t_ref_u32), vdef(t_unit)],
        vec![Op {
            result: Some(ValueId(1)),
            kind: OpKind::Call {
                callee: direct_callee,
                args: vec![ValueId(0)],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Host(HostPayload::Marker {
                    section: s_u8from,
                    def: DefinitionId {
                        crate_id: 7,
                        local_hash: 880,
                    },
                    helpers: Vec::new(),
                }),
            },
            origin: O,
        }],
        RTerm::Return(None),
    );
    // (d) `mires.host.rawtojs(p)` fails closed: `param 0` NOT addr-free.
    let f_rawtojs = mk_fn(
        804,
        vec![t_ref_u32],
        t_unit,
        vec![],
        vec![vdef(t_ref_u32), vdef(t_unit)],
        vec![Op {
            result: Some(ValueId(1)),
            kind: OpKind::Call {
                callee: direct_callee,
                args: vec![ValueId(0)],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Host(HostPayload::Marker {
                    section: s_rawtojs,
                    def: DefinitionId {
                        crate_id: 7,
                        local_hash: 881,
                    },
                    helpers: Vec::new(),
                }),
            },
            origin: O,
        }],
        RTerm::Return(None),
    );
    // (e) `HostPayload::Block` fails closed: `param 0` NOT addr-free.
    let f_host_block = mk_fn(
        805,
        vec![t_ref_u32],
        t_unit,
        vec![],
        vec![vdef(t_ref_u32), vdef(t_unit)],
        vec![Op {
            result: Some(ValueId(1)),
            kind: OpKind::Call {
                callee: direct_callee,
                args: vec![ValueId(0)],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Host(HostPayload::Block(BytesId(0))),
            },
            origin: O,
        }],
        RTerm::Return(None),
    );

    let entries = [
        (
            JsName::from("host_map_get"),
            mk_item("host_map_get", interns.clone(), 801),
            f_map_get,
        ),
        (
            JsName::from("host_map_set"),
            mk_item("host_map_set", interns.clone(), 802),
            f_map_set,
        ),
        (
            JsName::from("host_u8_from"),
            mk_item("host_u8_from", interns.clone(), 803),
            f_u8_from,
        ),
        (
            JsName::from("host_rawtojs"),
            mk_item("host_rawtojs", interns.clone(), 804),
            f_rawtojs,
        ),
        (
            JsName::from("host_block"),
            mk_item("host_block", interns.clone(), 805),
            f_host_block,
        ),
    ];
    let refs: Vec<(&JsName, &LinkItem, &Func, &Interns)> = entries
        .iter()
        .map(|(n, it, f)| (n, it, f, interns.as_ref()))
        .collect();
    let solved = compute_addr_free_ref_params(&refs);

    assert_eq!(
        solved.lookup("host_map_get", 1),
        StdOpArgAddrMode::NoAddrNoRet,
        "mires.map.try_get key arg 1 must be addr-free no-ret"
    );
    assert_eq!(
        solved.lookup("host_map_set", 1),
        StdOpArgAddrMode::NoAddrNoRet,
        "mires.map.set key arg 1 must be addr-free no-ret"
    );
    assert_eq!(
        solved.lookup("host_map_set", 2),
        StdOpArgAddrMode::MayObserveOrEscape,
        "mires.map.set value arg 2 stores into map and MUST fail closed"
    );
    assert_eq!(
        solved.lookup("host_u8_from", 0),
        StdOpArgAddrMode::NoAddrNoRet,
        "mires.host.u8arrayfrombytes byte-slice arg 0 must be addr-free no-ret"
    );
    assert_eq!(
        solved.lookup("host_rawtojs", 0),
        StdOpArgAddrMode::MayObserveOrEscape,
        "mires.host.rawtojs must fail closed"
    );
    assert_eq!(
        solved.lookup("host_block", 0),
        StdOpArgAddrMode::MayObserveOrEscape,
        "HostPayload::Block must fail closed"
    );
}

#[test]
fn field_sensitive_wrapped_agg_heap_boundary_and_format_argument_display() {
    use mires_jir_ssa::repr::FuncBuilder;
    use mires_object::jir::semantic::StandardOperation;
    use mires_object::jir::types::{
        EnumTagLayout, HeapAllocator, SigAbi, SigDescriptor, StructCandidate, VariantDescriptor,
    };

    const CORE_CRATE: u64 = 1;
    const USER_CRATE: u64 = 9;
    let std_crate_ids: BTreeSet<u64> = [CORE_CRATE].into_iter().collect();

    let mut interns = Interns::new();
    let s_schema = interns.intern_str("Schema");
    let s_obj = interns.intern_str("ObjectDef");
    let s_node = interns.intern_str("OwnedNode");
    let s_ctx = interns.intern_str("Ctx");
    let s_rc = interns.intern_str("Rc");
    let s_box = interns.intern_str("Box");
    let s_vec = interns.intern_str("Vec");
    let s_str_ty = interns.intern_str("String");
    let s_frag = interns.intern_str("Fragment");
    let s_bad_frag = interns.intern_str("BadFragment");
    let s_placeholder = interns.intern_str("Placeholder");
    let s_count = interns.intern_str("Count");
    let s_value = interns.intern_str("value");
    let s_formatter = interns.intern_str("formatter");
    let s_f0 = interns.intern_str("f0");
    let s_f1 = interns.intern_str("f1");
    let s_f2 = interns.intern_str("f2");
    let s_f3 = interns.intern_str("f3");
    let s_ptr = interns.intern_str("ptr");
    let s_frag_fmt = interns.intern_str("frag_fmt");
    let s_bad_fmt = interns.intern_str("bad_fmt");
    let s_arg_new_ok = interns.intern_str("arg_new_display_ok");
    let s_arg_new_bad = interns.intern_str("arg_new_display_bad");
    let s_rc_deref = interns.intern_str("rc_deref");
    let s_vec_len = interns.intern_str("vec_len");
    let s_write_fmt = interns.intern_str("string_write_fmt");
    let s_ext = interns.intern_str("ext_sink");

    let t_unit = TypeId(1);
    let t_u32 = TypeId(2);
    let t_usize = TypeId(3);
    let t_schema = TypeId(4);
    let t_obj = TypeId(5);
    let t_ref_schema = TypeId(6);
    let t_ref_obj = TypeId(7);
    let t_tup_pair = TypeId(8);
    let t_raw_schema = TypeId(9);
    let t_node = TypeId(10);
    let t_raw_node = TypeId(11);
    let t_rc_node = TypeId(12);
    let t_box_node = TypeId(13);
    let t_vec_rc_node = TypeId(14);
    let t_string = TypeId(15);
    let t_ctx = TypeId(16);
    let t_ref_ctx = TypeId(17);
    let t_ref_rc_node = TypeId(18);
    let t_ref_vec_rc_node = TypeId(19);
    let t_ref_node = TypeId(20);
    let t_rc_ref_obj = TypeId(21);
    let t_box_ref_obj = TypeId(22);
    let t_raw_ref_obj = TypeId(23);
    let t_frag = TypeId(24);
    let t_ref_frag = TypeId(25);
    let t_raw_frag = TypeId(26);
    let t_bad_frag = TypeId(27);
    let t_ref_bad_frag = TypeId(28);
    let t_raw_bad_frag = TypeId(29);
    let t_raw_unit = TypeId(30);
    let t_fn_ptr = TypeId(31);
    let t_fndef_ok = TypeId(32);
    let t_fndef_bad = TypeId(33);
    let t_core_arg_type = TypeId(34);
    let t_mut_string = TypeId(35);
    let t_dyn_debug = TypeId(36);
    let t_ref_dyn_debug = TypeId(37);
    let t_ref_ref_dyn_debug = TypeId(38);
    let t_closure_dbg = TypeId(39);

    let ptr_layout = LayoutFacts::sized(4, NonZeroU64::new(4).expect("align"));
    let ptr_js = |id, form| JsFacts {
        shape: JsShape::Pointer(form),
        ..JsFacts::plain(id)
    };
    let mk_struct = |id: TypeId,
                     name: StrId,
                     def: DefinitionId,
                     args: Vec<TypeId>,
                     fields: Vec<FieldDescriptor>,
                     candidate: StructCandidate,
                     indirect: bool,
                     peeled: TypeId| TypeDescriptor {
        id,
        name: Some(name),
        kind: TypeKind::Adt {
            def,
            args,
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name,
                fields: IndexVec::from(fields),
                meta: StructMeta {
                    candidate,
                    ..StructMeta::default()
                },
            },
        },
        layout: LayoutFacts::sized(8, NonZeroU64::new(4).expect("align")),
        js: JsFacts {
            is_indirect: indirect,
            needs_clone: indirect,
            peeled,
            ..JsFacts::plain(id)
        },
    };

    interns.intern_type(TypeDescriptor {
        id: t_unit,
        name: None,
        kind: TypeKind::Tuple(vec![]),
        layout: LayoutFacts::sized(0, NonZeroU64::new(1).expect("align")),
        js: JsFacts::plain(t_unit),
    });
    interns.intern_type(TypeDescriptor {
        id: t_u32,
        name: None,
        kind: TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        layout: LayoutFacts::sized(4, NonZeroU64::new(4).expect("align")),
        js: JsFacts {
            shape: JsShape::Int(IntFacts {
                signed: false,
                width: IntWidth::W32,
            }),
            ..JsFacts::plain(t_u32)
        },
    });
    interns.intern_type(TypeDescriptor {
        id: t_usize,
        name: None,
        kind: TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        layout: LayoutFacts::sized(4, NonZeroU64::new(4).expect("align")),
        js: JsFacts {
            shape: JsShape::Int(IntFacts {
                signed: false,
                width: IntWidth::W32,
            }),
            ..JsFacts::plain(t_usize)
        },
    });
    interns.intern_type(mk_struct(
        t_schema,
        s_schema,
        DefinitionId {
            crate_id: USER_CRATE,
            local_hash: 1,
        },
        vec![],
        vec![FieldDescriptor {
            key: FieldKey::Name(s_f0),
            ty: t_u32,
            offset: 0,
        }],
        StructCandidate::None,
        true,
        t_schema,
    ));
    interns.intern_type(mk_struct(
        t_obj,
        s_obj,
        DefinitionId {
            crate_id: USER_CRATE,
            local_hash: 2,
        },
        vec![],
        vec![FieldDescriptor {
            key: FieldKey::Name(s_f0),
            ty: t_u32,
            offset: 0,
        }],
        StructCandidate::None,
        true,
        t_obj,
    ));
    interns.intern_type(TypeDescriptor {
        id: t_ref_schema,
        name: None,
        kind: TypeKind::Reference {
            pointee: t_schema,
            mutable: false,
        },
        layout: ptr_layout,
        js: ptr_js(t_ref_schema, PointerForm::Thin),
    });
    interns.intern_type(TypeDescriptor {
        id: t_ref_obj,
        name: None,
        kind: TypeKind::Reference {
            pointee: t_obj,
            mutable: false,
        },
        layout: ptr_layout,
        js: ptr_js(t_ref_obj, PointerForm::Thin),
    });
    interns.intern_type(TypeDescriptor {
        id: t_raw_schema,
        name: None,
        kind: TypeKind::RawPointer {
            pointee: t_schema,
            mutable: false,
        },
        layout: ptr_layout,
        js: ptr_js(t_raw_schema, PointerForm::Slot),
    });
    interns.intern_type(TypeDescriptor {
        id: t_tup_pair,
        name: None,
        kind: TypeKind::Tuple(vec![t_ref_schema, t_ref_obj]),
        layout: LayoutFacts::sized(8, NonZeroU64::new(4).expect("align")),
        js: JsFacts {
            is_indirect: true,
            shape: JsShape::PositionalFields(IndexVec::from(vec![
                FieldDescriptor {
                    key: FieldKey::Index(0),
                    ty: t_ref_schema,
                    offset: 0,
                },
                FieldDescriptor {
                    key: FieldKey::Index(1),
                    ty: t_ref_obj,
                    offset: 4,
                },
            ])),
            ..JsFacts::plain(t_tup_pair)
        },
    });
    interns.intern_type(mk_struct(
        t_node,
        s_node,
        DefinitionId {
            crate_id: USER_CRATE,
            local_hash: 3,
        },
        vec![],
        vec![FieldDescriptor {
            key: FieldKey::Name(s_f0),
            ty: t_u32,
            offset: 0,
        }],
        StructCandidate::None,
        true,
        t_node,
    ));
    interns.intern_type(TypeDescriptor {
        id: t_raw_node,
        name: None,
        kind: TypeKind::RawPointer {
            pointee: t_node,
            mutable: false,
        },
        layout: ptr_layout,
        js: ptr_js(t_raw_node, PointerForm::Slot),
    });
    interns.intern_type(TypeDescriptor {
        id: t_ref_node,
        name: None,
        kind: TypeKind::Reference {
            pointee: t_node,
            mutable: false,
        },
        layout: ptr_layout,
        js: ptr_js(t_ref_node, PointerForm::Thin),
    });
    interns.intern_type(mk_struct(
        t_rc_node,
        s_rc,
        DefinitionId {
            crate_id: CORE_CRATE,
            local_hash: 10,
        },
        vec![t_node],
        vec![FieldDescriptor {
            key: FieldKey::Name(s_ptr),
            ty: t_raw_node,
            offset: 0,
        }],
        StructCandidate::Rc(HeapAllocator::Global),
        true,
        t_rc_node,
    ));
    interns.intern_type(mk_struct(
        t_box_node,
        s_box,
        DefinitionId {
            crate_id: CORE_CRATE,
            local_hash: 11,
        },
        vec![t_node],
        vec![FieldDescriptor {
            key: FieldKey::Transparent,
            ty: t_raw_node,
            offset: 0,
        }],
        StructCandidate::Box(HeapAllocator::Global),
        false,
        t_raw_node,
    ));
    interns.intern_type(mk_struct(
        t_vec_rc_node,
        s_vec,
        DefinitionId {
            crate_id: CORE_CRATE,
            local_hash: 12,
        },
        vec![t_rc_node],
        vec![FieldDescriptor {
            key: FieldKey::Name(s_ptr),
            ty: t_raw_node,
            offset: 0,
        }],
        StructCandidate::Vec(HeapAllocator::Global),
        true,
        t_vec_rc_node,
    ));
    interns.intern_type(mk_struct(
        t_string,
        s_str_ty,
        DefinitionId {
            crate_id: CORE_CRATE,
            local_hash: 13,
        },
        vec![],
        vec![FieldDescriptor {
            key: FieldKey::Name(s_ptr),
            ty: t_raw_node,
            offset: 0,
        }],
        StructCandidate::String,
        true,
        t_string,
    ));
    interns.intern_type(mk_struct(
        t_ctx,
        s_ctx,
        DefinitionId {
            crate_id: USER_CRATE,
            local_hash: 14,
        },
        vec![],
        vec![
            FieldDescriptor {
                key: FieldKey::Name(s_f0),
                ty: t_ref_obj,
                offset: 0,
            },
            FieldDescriptor {
                key: FieldKey::Name(s_f1),
                ty: t_rc_node,
                offset: 4,
            },
            FieldDescriptor {
                key: FieldKey::Name(s_f2),
                ty: t_vec_rc_node,
                offset: 8,
            },
            FieldDescriptor {
                key: FieldKey::Name(s_f3),
                ty: t_string,
                offset: 12,
            },
        ],
        StructCandidate::None,
        true,
        t_ctx,
    ));
    interns.intern_type(TypeDescriptor {
        id: t_ref_ctx,
        name: None,
        kind: TypeKind::Reference {
            pointee: t_ctx,
            mutable: false,
        },
        layout: ptr_layout,
        js: ptr_js(t_ref_ctx, PointerForm::Thin),
    });
    interns.intern_type(TypeDescriptor {
        id: t_ref_rc_node,
        name: None,
        kind: TypeKind::Reference {
            pointee: t_rc_node,
            mutable: false,
        },
        layout: ptr_layout,
        js: ptr_js(t_ref_rc_node, PointerForm::Thin),
    });
    interns.intern_type(TypeDescriptor {
        id: t_ref_vec_rc_node,
        name: None,
        kind: TypeKind::Reference {
            pointee: t_vec_rc_node,
            mutable: false,
        },
        layout: ptr_layout,
        js: ptr_js(t_ref_vec_rc_node, PointerForm::Thin),
    });
    interns.intern_type(TypeDescriptor {
        id: t_raw_ref_obj,
        name: None,
        kind: TypeKind::RawPointer {
            pointee: t_ref_obj,
            mutable: false,
        },
        layout: ptr_layout,
        js: ptr_js(t_raw_ref_obj, PointerForm::Slot),
    });
    interns.intern_type(mk_struct(
        t_rc_ref_obj,
        s_rc,
        DefinitionId {
            crate_id: CORE_CRATE,
            local_hash: 10,
        },
        vec![t_ref_obj],
        vec![FieldDescriptor {
            key: FieldKey::Name(s_ptr),
            ty: t_raw_ref_obj,
            offset: 0,
        }],
        StructCandidate::Rc(HeapAllocator::Global),
        true,
        t_rc_ref_obj,
    ));
    interns.intern_type(mk_struct(
        t_box_ref_obj,
        s_box,
        DefinitionId {
            crate_id: CORE_CRATE,
            local_hash: 11,
        },
        vec![t_ref_obj],
        vec![FieldDescriptor {
            key: FieldKey::Transparent,
            ty: t_raw_ref_obj,
            offset: 0,
        }],
        StructCandidate::Box(HeapAllocator::Global),
        false,
        t_raw_ref_obj,
    ));
    interns.intern_type(mk_struct(
        t_frag,
        s_frag,
        DefinitionId {
            crate_id: USER_CRATE,
            local_hash: 20,
        },
        vec![],
        vec![FieldDescriptor {
            key: FieldKey::Name(s_f0),
            ty: t_vec_rc_node,
            offset: 0,
        }],
        StructCandidate::None,
        true,
        t_frag,
    ));
    interns.intern_type(TypeDescriptor {
        id: t_ref_frag,
        name: None,
        kind: TypeKind::Reference {
            pointee: t_frag,
            mutable: false,
        },
        layout: ptr_layout,
        js: ptr_js(t_ref_frag, PointerForm::Thin),
    });
    interns.intern_type(TypeDescriptor {
        id: t_raw_frag,
        name: None,
        kind: TypeKind::RawPointer {
            pointee: t_frag,
            mutable: false,
        },
        layout: ptr_layout,
        js: ptr_js(t_raw_frag, PointerForm::Slot),
    });
    interns.intern_type(mk_struct(
        t_bad_frag,
        s_bad_frag,
        DefinitionId {
            crate_id: USER_CRATE,
            local_hash: 21,
        },
        vec![],
        vec![FieldDescriptor {
            key: FieldKey::Name(s_f0),
            ty: t_u32,
            offset: 0,
        }],
        StructCandidate::None,
        true,
        t_bad_frag,
    ));
    interns.intern_type(TypeDescriptor {
        id: t_ref_bad_frag,
        name: None,
        kind: TypeKind::Reference {
            pointee: t_bad_frag,
            mutable: false,
        },
        layout: ptr_layout,
        js: ptr_js(t_ref_bad_frag, PointerForm::Thin),
    });
    interns.intern_type(TypeDescriptor {
        id: t_raw_bad_frag,
        name: None,
        kind: TypeKind::RawPointer {
            pointee: t_bad_frag,
            mutable: false,
        },
        layout: ptr_layout,
        js: ptr_js(t_raw_bad_frag, PointerForm::Slot),
    });
    interns.intern_type(TypeDescriptor {
        id: t_raw_unit,
        name: None,
        kind: TypeKind::RawPointer {
            pointee: t_unit,
            mutable: false,
        },
        layout: ptr_layout,
        js: ptr_js(t_raw_unit, PointerForm::Thin),
    });
    let sig_id = interns.intern_sig(SigDescriptor {
        inputs: vec![t_raw_unit],
        output: t_unit,
        abi: SigAbi::Rust,
        track_caller: false,
        unwind: false,
    });
    interns.intern_type(TypeDescriptor {
        id: t_fn_ptr,
        name: None,
        kind: TypeKind::FnPtr { sig: sig_id },
        layout: ptr_layout,
        js: JsFacts::plain(t_fn_ptr),
    });
    interns.intern_type(TypeDescriptor {
        id: t_fndef_ok,
        name: None,
        kind: TypeKind::FnDef {
            def: DefinitionId {
                crate_id: USER_CRATE,
                local_hash: 30,
            },
            sig: sig_id,
            instance: Some(DirectItemRef {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id: USER_CRATE,
                        local_hash: 30,
                    },
                    instantiation: 0,
                },
                link_name: s_frag_fmt,
            }),
        },
        layout: LayoutFacts::sized(0, NonZeroU64::new(1).expect("align")),
        js: JsFacts::plain(t_fndef_ok),
    });
    interns.intern_type(TypeDescriptor {
        id: t_fndef_bad,
        name: None,
        kind: TypeKind::FnDef {
            def: DefinitionId {
                crate_id: USER_CRATE,
                local_hash: 31,
            },
            sig: sig_id,
            instance: Some(DirectItemRef {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id: USER_CRATE,
                        local_hash: 31,
                    },
                    instantiation: 0,
                },
                link_name: s_bad_fmt,
            }),
        },
        layout: LayoutFacts::sized(0, NonZeroU64::new(1).expect("align")),
        js: JsFacts::plain(t_fndef_bad),
    });
    let mut ph_fields = IndexVec::new();
    ph_fields.push(FieldDescriptor {
        key: FieldKey::Name(s_value),
        ty: t_raw_unit,
        offset: 0,
    });
    ph_fields.push(FieldDescriptor {
        key: FieldKey::Name(s_formatter),
        ty: t_fn_ptr,
        offset: 4,
    });
    let mut count_fields = IndexVec::new();
    count_fields.push(FieldDescriptor {
        key: FieldKey::Index(0),
        ty: t_u32,
        offset: 0,
    });
    interns.intern_type(TypeDescriptor {
        id: t_core_arg_type,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: CORE_CRATE,
                local_hash: 40,
            },
            args: vec![],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Enum {
                variants: IndexVec::from(vec![
                    VariantDescriptor {
                        name: s_placeholder,
                        logical_discr: 0,
                        fields: ph_fields,
                    },
                    VariantDescriptor {
                        name: s_count,
                        logical_discr: 1,
                        fields: count_fields,
                    },
                ]),
                tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                result_ok_variant: None,
                tag_key: None,
                meta: EnumMeta::default(),
            },
        },
        layout: LayoutFacts::sized(8, NonZeroU64::new(4).expect("align")),
        js: JsFacts {
            is_indirect: true,
            ..JsFacts::plain(t_core_arg_type)
        },
    });
    interns.intern_type(TypeDescriptor {
        id: t_mut_string,
        name: None,
        kind: TypeKind::Reference {
            pointee: t_string,
            mutable: true,
        },
        layout: ptr_layout,
        js: ptr_js(t_mut_string, PointerForm::Thin),
    });
    let trait_debug = DefinitionId {
        crate_id: CORE_CRATE,
        local_hash: 900,
    };
    interns.intern_type(TypeDescriptor {
        id: t_dyn_debug,
        name: None,
        kind: TypeKind::Dynamic {
            principal: Some(mires_object::jir::semantic::TraitRefKey::non_generic(
                trait_debug,
            )),
            auto: vec![],
        },
        layout: LayoutFacts::unsized_layout(0, NonZeroU64::MIN),
        js: JsFacts {
            is_indirect: true,
            ..JsFacts::plain(t_dyn_debug)
        },
    });
    interns.intern_type(TypeDescriptor {
        id: t_ref_dyn_debug,
        name: None,
        kind: TypeKind::Reference {
            pointee: t_dyn_debug,
            mutable: false,
        },
        layout: LayoutFacts::sized(8, NonZeroU64::new(4).expect("align")),
        js: JsFacts::plain(t_ref_dyn_debug),
    });
    interns.intern_type(TypeDescriptor {
        id: t_ref_ref_dyn_debug,
        name: None,
        kind: TypeKind::Reference {
            pointee: t_ref_dyn_debug,
            mutable: false,
        },
        layout: ptr_layout,
        js: ptr_js(t_ref_ref_dyn_debug, PointerForm::Slot),
    });
    interns.intern_type(TypeDescriptor {
        id: t_closure_dbg,
        name: None,
        kind: TypeKind::Closure {
            def: DefinitionId {
                crate_id: CORE_CRATE,
                local_hash: 901,
            },
            upvars: vec![t_ref_schema, t_ref_ref_dyn_debug],
            fn_pointer_shim: None,
        },
        layout: LayoutFacts::sized(8, NonZeroU64::new(4).expect("align")),
        js: JsFacts {
            is_indirect: true,
            shape: JsShape::PositionalFields(IndexVec::from(vec![
                FieldDescriptor {
                    key: FieldKey::Index(0),
                    ty: t_ref_schema,
                    offset: 0,
                },
                FieldDescriptor {
                    key: FieldKey::Index(1),
                    ty: t_ref_ref_dyn_debug,
                    offset: 4,
                },
            ])),
            ..JsFacts::plain(t_closure_dbg)
        },
    });

    // 1. Verify `ty_may_contain_tracked_ref` stops at owning heap containers of ref-free payloads
    //    and fails closed on `Rc<&'a Obj>` / `Box<&'a Obj>`.
    assert!(
        !ty_may_contain_tracked_ref(&interns.types, t_rc_node),
        "Rc<OwnedNode> cannot hold a caller-tracked ref"
    );
    assert!(
        !ty_may_contain_tracked_ref(&interns.types, t_box_node),
        "Box<OwnedNode> cannot hold a caller-tracked ref"
    );
    assert!(
        !ty_may_contain_tracked_ref(&interns.types, t_vec_rc_node),
        "Vec<Rc<OwnedNode>> cannot hold a caller-tracked ref"
    );
    assert!(
        !ty_may_contain_tracked_ref(&interns.types, t_string),
        "String cannot hold a caller-tracked ref"
    );
    assert!(
        ty_may_contain_tracked_ref(&interns.types, t_rc_ref_obj),
        "Rc<&ObjectDef> MUST fail closed"
    );
    assert!(
        ty_may_contain_tracked_ref(&interns.types, t_box_ref_obj),
        "Box<&ObjectDef> MUST fail closed"
    );

    let interns = Arc::new(interns);
    let mk_std_item = |name: &str, hash: u64, sem: BodySemantic| -> LinkItem {
        let mut item = mk_item(name, interns.clone(), hash);
        let summary = item.jir.summary().expect("summary").clone();
        let body = Body::Function(FnBody {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: USER_CRATE,
                    local_hash: hash,
                },
                instantiation: 0,
            },
            locals: IndexVec::new(),
            blocks: IndexVec::new(),
            semantic: sem,
            signature: Signature {
                arguments: vec![],
                result: t_unit,
                abi: AbiSignature::default(),
            },
        });
        item.jir =
            LinkJir::from_decoded(summary, body, OriginTable::empty(StrId(0)), interns.clone());
        item
    };

    // 2. Field-sensitive tuple: `pair_fn(schema: &Schema, obj: &ObjectDef)` puts both into
    //    `(&Schema, &ObjectDef)`, exposes `pair.0` (`&Schema`) via `PointerExposeProvenance`,
    //    and only dereferences `pair.1` (`&ObjectDef`).
    let f_pair = {
        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: USER_CRATE,
                    local_hash: 910,
                },
                instantiation: 0,
            },
            Signature {
                arguments: vec![t_ref_schema, t_ref_obj],
                result: t_usize,
                abi: AbiSignature {
                    parameters: 2,
                    ..AbiSignature::default()
                },
            },
        );
        let e = FuncBuilder::ENTRY;
        let p_schema = b.param(t_ref_schema, O);
        let p_obj = b.param(t_ref_obj, O);
        let tup = b.op(
            e,
            OpKind::Aggregate {
                ty: t_tup_pair,
                variant: 0,
                active_field: None,
                fields: vec![p_schema, p_obj],
            },
            t_tup_pair,
            O,
        );
        let f0 = b.op(
            e,
            OpKind::Field {
                base: tup,
                variant: None,
                field: 0,
            },
            t_ref_schema,
            O,
        );
        let f1 = b.op(
            e,
            OpKind::Field {
                base: tup,
                variant: None,
                field: 1,
            },
            t_ref_obj,
            O,
        );
        let _r1 = b.op(e, OpKind::Deref(f1), t_obj, O);
        let raw0 = b.op(
            e,
            OpKind::Cast {
                kind: CastKind::PointerCoercion,
                v: f0,
                from: t_ref_schema,
                to: t_raw_schema,
            },
            t_raw_schema,
            O,
        );
        let addr = b.op(
            e,
            OpKind::Cast {
                kind: CastKind::PointerExposeProvenance,
                v: raw0,
                from: t_raw_schema,
                to: t_usize,
            },
            t_usize,
            O,
        );
        b.terminate(e, RTerm::Return(Some(addr)));
        b.finish()
    };

    // 3. Heap-boundary cut inside `&Ctx` (`RefToWrappedAgg` -> `&ctx.rc_node` -> `RcDeref`,
    //    `&ctx.vec_nodes` -> `VecLen`): `ctx_read(&Ctx)` must prove `DEEP_PARAM0_SLOT` `NoAddrNoRet`!
    let f_ctx_read = {
        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: USER_CRATE,
                    local_hash: 911,
                },
                instantiation: 0,
            },
            Signature {
                arguments: vec![t_ref_ctx],
                result: t_usize,
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
            },
        );
        let e = FuncBuilder::ENTRY;
        let p_ctx = b.param(t_ref_ctx, O);
        let r_rc = b.op(
            e,
            OpKind::BorrowView {
                root: Root::Value(p_ctx),
                path: vec![
                    Proj::Deref,
                    Proj::Field {
                        field: 1,
                        ty: t_rc_node,
                    },
                ],
                mutable: false,
            },
            t_ref_rc_node,
            O,
        );
        let _node_ref = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: CORE_CRATE,
                            local_hash: 501,
                        },
                        instantiation: 0,
                    },
                    link_name: s_rc_deref,
                },
                args: vec![r_rc],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::RcDeref),
            },
            t_ref_node,
            O,
        );
        let r_vec = b.op(
            e,
            OpKind::BorrowView {
                root: Root::Value(p_ctx),
                path: vec![
                    Proj::Deref,
                    Proj::Field {
                        field: 2,
                        ty: t_vec_rc_node,
                    },
                ],
                mutable: false,
            },
            t_ref_vec_rc_node,
            O,
        );
        let len = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: CORE_CRATE,
                            local_hash: 502,
                        },
                        instantiation: 0,
                    },
                    link_name: s_vec_len,
                },
                args: vec![r_vec],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::VecLen),
            },
            t_usize,
            O,
        );
        b.terminate(e, RTerm::Return(Some(len)));
        b.finish()
    };

    // 4. `Display::fmt` / `FormatArgumentNewDisplay`:
    //    - `frag_fmt(&Fragment)` reads `self.content.len()` -> `NoAddrNoRet`.
    //    - `bad_fmt(&BadFragment)` exposes `self` address -> fails closed!
    //    - `arg_new_display_ok(&Fragment)` & `arg_new_display_bad(&BadFragment)` tagged
    //      `BodySemantic::Standard(FormatArgumentNewDisplay)`.
    let f_frag_fmt = {
        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: USER_CRATE,
                    local_hash: 30,
                },
                instantiation: 0,
            },
            Signature {
                arguments: vec![t_ref_frag],
                result: t_unit,
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
            },
        );
        let e = FuncBuilder::ENTRY;
        let p_frag = b.param(t_ref_frag, O);
        let r_vec = b.op(
            e,
            OpKind::BorrowView {
                root: Root::Value(p_frag),
                path: vec![
                    Proj::Deref,
                    Proj::Field {
                        field: 0,
                        ty: t_vec_rc_node,
                    },
                ],
                mutable: false,
            },
            t_ref_vec_rc_node,
            O,
        );
        let _ = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: CORE_CRATE,
                            local_hash: 502,
                        },
                        instantiation: 0,
                    },
                    link_name: s_vec_len,
                },
                args: vec![r_vec],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::VecLen),
            },
            t_usize,
            O,
        );
        b.terminate(e, RTerm::Return(None));
        b.finish()
    };
    let f_bad_fmt = {
        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: USER_CRATE,
                    local_hash: 31,
                },
                instantiation: 0,
            },
            Signature {
                arguments: vec![t_ref_bad_frag],
                result: t_unit,
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
            },
        );
        let e = FuncBuilder::ENTRY;
        let p_bad = b.param(t_ref_bad_frag, O);
        let raw = b.op(
            e,
            OpKind::Cast {
                kind: CastKind::PointerCoercion,
                v: p_bad,
                from: t_ref_bad_frag,
                to: t_raw_bad_frag,
            },
            t_raw_bad_frag,
            O,
        );
        let _addr = b.op(
            e,
            OpKind::Cast {
                kind: CastKind::PointerExposeProvenance,
                v: raw,
                from: t_raw_bad_frag,
                to: t_usize,
            },
            t_usize,
            O,
        );
        b.terminate(e, RTerm::Return(None));
        b.finish()
    };
    let mk_arg_new = |hash: u64, ref_ty: TypeId, raw_ty: TypeId, fndef_ty: TypeId| {
        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: CORE_CRATE,
                    local_hash: hash,
                },
                instantiation: 0,
            },
            Signature {
                arguments: vec![ref_ty],
                result: t_core_arg_type,
                abi: AbiSignature {
                    parameters: 1,
                    ..AbiSignature::default()
                },
            },
        );
        let e = FuncBuilder::ENTRY;
        let p = b.param(ref_ty, O);
        let r1 = b.op(
            e,
            OpKind::Cast {
                kind: CastKind::PointerCoercion,
                v: p,
                from: ref_ty,
                to: raw_ty,
            },
            raw_ty,
            O,
        );
        let r2 = b.op(
            e,
            OpKind::Cast {
                kind: CastKind::PtrToPtr,
                v: r1,
                from: raw_ty,
                to: t_raw_unit,
            },
            t_raw_unit,
            O,
        );
        let f_cell = b.cell(t_fn_ptr, false, O);
        let fd = b.op(e, OpKind::Const(ConstTree::Unit), fndef_ty, O);
        let fp = b.op(
            e,
            OpKind::Cast {
                kind: CastKind::PointerCoercion,
                v: fd,
                from: fndef_ty,
                to: t_fn_ptr,
            },
            t_fn_ptr,
            O,
        );
        b.effect(
            e,
            OpKind::CellStore {
                cell: f_cell,
                v: fp,
            },
            O,
        );
        let fp_loaded = b.op(e, OpKind::CellLoad(f_cell), t_fn_ptr, O);
        let ph = b.op(
            e,
            OpKind::Aggregate {
                ty: t_core_arg_type,
                variant: 0,
                active_field: None,
                fields: vec![r2, fp_loaded],
            },
            t_core_arg_type,
            O,
        );
        b.terminate(e, RTerm::Return(Some(ph)));
        b.finish()
    };
    let f_arg_new_ok = mk_arg_new(912, t_ref_frag, t_raw_frag, t_fndef_ok);
    let f_arg_new_bad = mk_arg_new(913, t_ref_bad_frag, t_raw_bad_frag, t_fndef_bad);

    let mk_fmt_caller = |hash: u64, ref_ty: TypeId, arg_new_hash: u64, arg_new_sym: StrId| {
        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: USER_CRATE,
                    local_hash: hash,
                },
                instantiation: 0,
            },
            Signature {
                arguments: vec![t_mut_string, ref_ty],
                result: t_unit,
                abi: AbiSignature {
                    parameters: 2,
                    ..AbiSignature::default()
                },
            },
        );
        let e = FuncBuilder::ENTRY;
        let p_buf = b.param(t_mut_string, O);
        let p_val = b.param(ref_ty, O);
        let arg = b.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: CORE_CRATE,
                            local_hash: arg_new_hash,
                        },
                        instantiation: 0,
                    },
                    link_name: arg_new_sym,
                },
                args: vec![p_val],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::FormatArgumentNewDisplay),
            },
            t_core_arg_type,
            O,
        );
        b.effect(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: CORE_CRATE,
                            local_hash: 503,
                        },
                        instantiation: 0,
                    },
                    link_name: s_write_fmt,
                },
                args: vec![p_buf, arg],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::StringFmtWriteFmt),
            },
            O,
        );
        b.terminate(e, RTerm::Return(None));
        b.finish()
    };
    let f_caller_ok = mk_fmt_caller(914, t_ref_frag, 912, s_arg_new_ok);
    let f_caller_bad = mk_fmt_caller(915, t_ref_bad_frag, 913, s_arg_new_bad);

    // 5. `DebugStruct::field` closure shape: `debug_field(schema: &Schema, value: &dyn Debug)`
    //    captures `(&Schema, &&dyn Debug)` in a closure, escapes field 0 (`&Schema`), and calls
    //    virtual `value.fmt(...)` on `*closure.1` -> `param 1` (`value`) MUST be `NoAddrNoRet`!
    let f_debug_field = {
        let mut b = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: CORE_CRATE,
                    local_hash: 916,
                },
                instantiation: 0,
            },
            Signature {
                arguments: vec![t_ref_schema, t_ref_dyn_debug],
                result: t_unit,
                abi: AbiSignature {
                    parameters: 2,
                    ..AbiSignature::default()
                },
            },
        );
        let e = FuncBuilder::ENTRY;
        let p_schema = b.param(t_ref_schema, O);
        let p_dyn = b.param(t_ref_dyn_debug, O);
        let c_dyn = b.cell(t_ref_dyn_debug, false, O);
        b.effect(
            e,
            OpKind::CellStore {
                cell: c_dyn,
                v: p_dyn,
            },
            O,
        );
        let r_dyn = b.op(
            e,
            OpKind::BorrowView {
                root: Root::Cell(c_dyn),
                path: vec![],
                mutable: false,
            },
            t_ref_ref_dyn_debug,
            O,
        );
        let cl = b.op(
            e,
            OpKind::Aggregate {
                ty: t_closure_dbg,
                variant: 0,
                active_field: None,
                fields: vec![p_schema, r_dyn],
            },
            t_closure_dbg,
            O,
        );
        let f0 = b.op(
            e,
            OpKind::Field {
                base: cl,
                variant: None,
                field: 0,
            },
            t_ref_schema,
            O,
        );
        b.effect(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: USER_CRATE,
                            local_hash: 999,
                        },
                        instantiation: 0,
                    },
                    link_name: s_ext,
                },
                args: vec![f0],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            O,
        );
        let f1 = b.op(
            e,
            OpKind::Field {
                base: cl,
                variant: None,
                field: 1,
            },
            t_ref_ref_dyn_debug,
            O,
        );
        let loaded_dyn = b.op(e, OpKind::Deref(f1), t_ref_dyn_debug, O);
        b.effect(
            e,
            OpKind::Call {
                callee: RCallee::Virtual {
                    slot: 3,
                    receiver: t_ref_dyn_debug,
                },
                args: vec![loaded_dyn],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            O,
        );
        b.terminate(e, RTerm::Return(None));
        b.finish()
    };

    let entries = [
        (
            JsName::from("pair_fn"),
            mk_item("pair_fn", interns.clone(), 910),
            f_pair,
        ),
        (
            JsName::from("ctx_read"),
            mk_item("ctx_read", interns.clone(), 911),
            f_ctx_read,
        ),
        (
            JsName::from("frag_fmt"),
            mk_item("frag_fmt", interns.clone(), 30),
            f_frag_fmt,
        ),
        (
            JsName::from("bad_fmt"),
            mk_item("bad_fmt", interns.clone(), 31),
            f_bad_fmt,
        ),
        (
            JsName::from("arg_new_display_ok"),
            mk_std_item(
                "arg_new_display_ok",
                912,
                BodySemantic::Standard(StandardOperation::FormatArgumentNewDisplay),
            ),
            f_arg_new_ok,
        ),
        (
            JsName::from("arg_new_display_bad"),
            mk_std_item(
                "arg_new_display_bad",
                913,
                BodySemantic::Standard(StandardOperation::FormatArgumentNewDisplay),
            ),
            f_arg_new_bad,
        ),
        (
            JsName::from("fmt_caller_ok"),
            mk_item("fmt_caller_ok", interns.clone(), 914),
            f_caller_ok,
        ),
        (
            JsName::from("fmt_caller_bad"),
            mk_item("fmt_caller_bad", interns.clone(), 915),
            f_caller_bad,
        ),
        (
            JsName::from("debug_field"),
            mk_item("debug_field", interns.clone(), 916),
            f_debug_field,
        ),
    ];
    let refs: Vec<(&JsName, &LinkItem, &Func, &Interns)> = entries
        .iter()
        .map(|(n, it, f)| (n, it, f, interns.as_ref()))
        .collect();
    let solved = compute_addr_free_ref_params_with_vtables(&refs, &[], &std_crate_ids).params;

    assert_eq!(
        solved.lookup("pair_fn", 0),
        StdOpArgAddrMode::MayObserveOrEscape,
        "addr-observed tuple capture 0 (&Schema) MUST fail closed"
    );
    assert_eq!(
        solved.lookup("pair_fn", 1),
        StdOpArgAddrMode::NoAddrNoRet,
        "read-only sibling tuple capture 1 (&ObjectDef) must prove NoAddrNoRet"
    );
    assert_eq!(
        solved.lookup("ctx_read", DEEP_PARAM0_SLOT),
        StdOpArgAddrMode::NoAddrNoRet,
        "Rc<OwnedNode> and Vec<Rc<OwnedNode>> fields inside &Ctx must stop DEEP_PARAM0_SLOT propagation"
    );
    assert_eq!(
        solved.lookup("arg_new_display_ok", 0),
        StdOpArgAddrMode::NoAddrNoRet,
        "FormatArgumentNewDisplay with safe Display::fmt must prove NoAddrNoRet"
    );
    assert_eq!(
        solved.lookup("fmt_caller_ok", 0),
        StdOpArgAddrMode::NoAddrNoRet,
        "StringFmtWriteFmt receiver arg 0 (&mut String) must prove NoAddrNoRet"
    );
    assert_eq!(
        solved.lookup("fmt_caller_ok", 1),
        StdOpArgAddrMode::NoAddrNoRet,
        "caller formatting &Fragment via safe Display::fmt must prove NoAddrNoRet"
    );
    assert_eq!(
        solved.lookup("arg_new_display_bad", 0),
        StdOpArgAddrMode::MayObserveOrEscape,
        "FormatArgumentNewDisplay with address-observing Display::fmt MUST fail closed"
    );
    assert_eq!(
        solved.lookup("fmt_caller_bad", 1),
        StdOpArgAddrMode::MayObserveOrEscape,
        "caller formatting &BadFragment with address-observing Display::fmt MUST fail closed"
    );
    assert_eq!(
        solved.lookup("debug_field", 0),
        StdOpArgAddrMode::MayObserveOrEscape,
        "escaping sibling closure capture 0 (&Schema) MUST fail closed"
    );
    assert_eq!(
        solved.lookup("debug_field", 1),
        StdOpArgAddrMode::NoAddrNoRet,
        "DebugStruct::field closure capturing &&dyn Debug must prove param 1 NoAddrNoRet"
    );
}

#[test]
fn opkind_host_subtype_wrapped_agg_and_boxref_closure_oracle() {
    use mires_jir_ssa::repr::FuncBuilder;
    use mires_object::jir::semantic::HostPayload;

    let mut interns = Interns::new();
    let u32_ty = TypeId(1);
    let unit_ty = TypeId(2);
    let ref_u32_ty = TypeId(3);
    let ref_u32_short_ty = TypeId(4);
    let tup_ty = TypeId(5);
    let tup_short_ty = TypeId(6);
    let box_ty = TypeId(7);
    let clos_ok_ty = TypeId(8);
    let clos_bad_ty = TypeId(9);
    let clos_drop_ty = TypeId(10);
    let raw_map_ty = TypeId(11);

    let s_try_get = interns.intern_str("try_get");
    let s_set = interns.intern_str("set");
    let s_u8from = interns.intern_str("mires.host.u8arrayfrombytes");
    let s_rawtojs = interns.intern_str("mires.host.rawtojs");
    let s_boxref = interns.intern_str("mires.host.boxref");

    let mk_t =
        |id: TypeId, kind: TypeKind, size: u64, needs_drop: bool, pf: Option<PointerForm>| {
            let mut layout = if size == 0 {
                LayoutFacts::zst()
            } else {
                LayoutFacts::sized(size, NonZeroU64::new(size).unwrap())
            };
            if needs_drop {
                layout.drop = mires_object::jir::types::DropKind::Own;
            }
            TypeDescriptor {
                id,
                name: None,
                kind,
                layout,
                js: JsFacts {
                    shape: pf.map(JsShape::Pointer).unwrap_or(JsShape::Plain),
                    ..JsFacts::plain(id)
                },
            }
        };

    interns.types.insert(mk_t(
        u32_ty,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        4,
        false,
        None,
    ));
    interns
        .types
        .insert(mk_t(unit_ty, TypeKind::Tuple(Vec::new()), 0, false, None));
    interns.types.insert(mk_t(
        ref_u32_ty,
        TypeKind::Reference {
            mutable: false,
            pointee: u32_ty,
        },
        4,
        false,
        Some(PointerForm::Slot),
    ));
    interns.types.insert(mk_t(
        ref_u32_short_ty,
        TypeKind::Reference {
            mutable: false,
            pointee: u32_ty,
        },
        4,
        false,
        Some(PointerForm::Slot),
    ));
    interns.types.insert(mk_t(
        tup_ty,
        TypeKind::Tuple(vec![ref_u32_ty, u32_ty]),
        8,
        false,
        None,
    ));
    interns.types.insert(mk_t(
        tup_short_ty,
        TypeKind::Tuple(vec![ref_u32_short_ty, u32_ty]),
        8,
        false,
        None,
    ));
    interns
        .types
        .insert(mk_t(box_ty, TypeKind::Opaque, 4, false, None));
    interns
        .types
        .insert(mk_t(raw_map_ty, TypeKind::Opaque, 4, false, None));
    for (tid, hash, needs_drop) in [
        (clos_ok_ty, 101u64, false),
        (clos_bad_ty, 102u64, false),
        (clos_drop_ty, 103u64, true),
    ] {
        interns.types.insert(mk_t(
            tid,
            TypeKind::Closure {
                def: DefinitionId {
                    crate_id: 7,
                    local_hash: hash,
                },
                upvars: vec![ref_u32_ty],
                fn_pointer_shim: None,
            },
            4,
            needs_drop,
            None,
        ));
    }

    // 1. Whole-program summary check: `OpKind::Host` (`try_get` + `u8arrayfrombytes` + fail-closed
    //    `set` value + `rawtojs`) and `CastKind::Subtype` on `WrappedInAgg` tuple `(&'a u32, u32)`.
    let mk_op_host_fn =
        |hash: u64, payload: HostPayload, params: Vec<TypeId>, arg_idxs: &[usize]| {
            let mut fb = FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: 7,
                        local_hash: hash,
                    },
                    instantiation: 0,
                },
                Signature {
                    arguments: params.clone(),
                    result: unit_ty,
                    abi: AbiSignature::default(),
                },
            );
            let pvals: Vec<ValueId> = params.iter().map(|&t| fb.param(t, O)).collect();
            let args: Vec<ValueId> = arg_idxs.iter().map(|&i| pvals[i]).collect();
            let _ = fb.op(
                FuncBuilder::ENTRY,
                OpKind::Host { payload, args },
                unit_ty,
                O,
            );
            fb.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
            fb.finish()
        };

    let f_host_try_get = mk_op_host_fn(
        901,
        HostPayload::Map { marker: s_try_get },
        vec![raw_map_ty, ref_u32_ty],
        &[0, 1],
    );
    let f_host_set = mk_op_host_fn(
        902,
        HostPayload::Map { marker: s_set },
        vec![raw_map_ty, ref_u32_ty, ref_u32_ty],
        &[0, 1, 2],
    );
    let f_host_u8 = mk_op_host_fn(
        903,
        HostPayload::Marker {
            section: s_u8from,
            def: DefinitionId {
                crate_id: 7,
                local_hash: 990,
            },
            helpers: Vec::new(),
        },
        vec![ref_u32_ty],
        &[0],
    );
    let f_host_raw = mk_op_host_fn(
        904,
        HostPayload::Marker {
            section: s_rawtojs,
            def: DefinitionId {
                crate_id: 7,
                local_hash: 991,
            },
            helpers: Vec::new(),
        },
        vec![ref_u32_ty],
        &[0],
    );

    // Function wrapping `param 0: &u32` into `(&u32, u32)`, shortening lifetime via
    // `CastKind::Subtype`, then projecting field 0 and dereferencing.
    let f_subtype_tup = {
        let mut fb = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 7,
                    local_hash: 905,
                },
                instantiation: 0,
            },
            Signature {
                arguments: vec![ref_u32_ty, u32_ty],
                result: u32_ty,
                abi: AbiSignature::default(),
            },
        );
        let p_ref = fb.param(ref_u32_ty, O);
        let p_val = fb.param(u32_ty, O);
        let tup = fb.op(
            FuncBuilder::ENTRY,
            OpKind::Aggregate {
                ty: tup_ty,
                variant: 0,
                active_field: None,
                fields: vec![p_ref, p_val],
            },
            tup_ty,
            O,
        );
        let tup_short = fb.op(
            FuncBuilder::ENTRY,
            OpKind::Cast {
                kind: CastKind::Subtype,
                v: tup,
                from: tup_ty,
                to: tup_short_ty,
            },
            tup_short_ty,
            O,
        );
        let f0 = fb.op(
            FuncBuilder::ENTRY,
            OpKind::Field {
                base: tup_short,
                variant: None,
                field: 0,
            },
            ref_u32_short_ty,
            O,
        );
        let loaded = fb.op(FuncBuilder::ENTRY, OpKind::Deref(f0), u32_ty, O);
        fb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(loaded)));
        fb.finish()
    };

    let interns_arc = Arc::new(interns);
    let entries = [
        (
            JsName::from("op_host_try_get"),
            mk_item("op_host_try_get", interns_arc.clone(), 901),
            f_host_try_get,
        ),
        (
            JsName::from("op_host_set"),
            mk_item("op_host_set", interns_arc.clone(), 902),
            f_host_set,
        ),
        (
            JsName::from("op_host_u8"),
            mk_item("op_host_u8", interns_arc.clone(), 903),
            f_host_u8,
        ),
        (
            JsName::from("op_host_raw"),
            mk_item("op_host_raw", interns_arc.clone(), 904),
            f_host_raw,
        ),
        (
            JsName::from("subtype_tup"),
            mk_item("subtype_tup", interns_arc.clone(), 905),
            f_subtype_tup,
        ),
    ];
    let refs: Vec<(&JsName, &LinkItem, &Func, &Interns)> = entries
        .iter()
        .map(|(n, it, f)| (n, it, f, interns_arc.as_ref()))
        .collect();
    let solved = compute_addr_free_ref_params(&refs);

    assert_eq!(
        solved.lookup("op_host_try_get", 1),
        StdOpArgAddrMode::NoAddrNoRet,
        "OpKind::Host mires.map.try_get key arg 1 must be NoAddrNoRet"
    );
    assert_eq!(
        solved.lookup("op_host_set", 1),
        StdOpArgAddrMode::NoAddrNoRet,
        "OpKind::Host mires.map.set key arg 1 must be NoAddrNoRet"
    );
    assert_eq!(
        solved.lookup("op_host_set", 2),
        StdOpArgAddrMode::MayObserveOrEscape,
        "OpKind::Host mires.map.set value arg 2 MUST fail closed"
    );
    assert_eq!(
        solved.lookup("op_host_u8", 0),
        StdOpArgAddrMode::NoAddrNoRet,
        "OpKind::Host mires.host.u8arrayfrombytes arg 0 must be NoAddrNoRet"
    );
    assert_eq!(
        solved.lookup("op_host_raw", 0),
        StdOpArgAddrMode::MayObserveOrEscape,
        "OpKind::Host mires.host.rawtojs MUST fail closed"
    );
    assert_eq!(
        solved.lookup("subtype_tup", 0),
        StdOpArgAddrMode::NoAddrNoRet,
        "CastKind::Subtype on WrappedInAgg tuple (&'a u32, u32) must preserve addr-free"
    );

    // 2. Local oracle check for `HostBox::with_ref` closure (`HostIntrinsic::BoxRef`).
    struct BoxRefTestOracle {
        ok_ty: TypeId,
    }
    impl LocalAddrFreeOracle for BoxRefTestOracle {
        fn pre_abi_arg_index(&self, _item: ItemId, arg_idx: usize) -> Option<usize> {
            Some(arg_idx)
        }
        fn lookup_direct(&self, _: ItemId, _: StrId, _: usize) -> StdOpArgAddrMode {
            StdOpArgAddrMode::MayObserveOrEscape
        }
        fn lookup_name(&self, _: &str, _: usize) -> StdOpArgAddrMode {
            StdOpArgAddrMode::MayObserveOrEscape
        }
        fn lookup_unsize(&self, _: TypeId, _: TypeId, _: DefinitionId, _: bool) -> bool {
            false
        }
        fn is_committed_fmt_kernel_arg_call(&self, _: &Op, _: ValueId) -> bool {
            false
        }
        fn lookup_box_borrow_closure(&self, closure_ty: TypeId) -> StdOpArgAddrMode {
            if closure_ty == self.ok_ty {
                StdOpArgAddrMode::NoAddrNoRet
            } else {
                StdOpArgAddrMode::MayObserveOrEscape
            }
        }
    }

    let run_box_ref = |clos_ty: TypeId| {
        let mut fb = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 7,
                    local_hash: 950,
                },
                instantiation: 0,
            },
            Signature {
                arguments: vec![box_ty, ref_u32_ty],
                result: unit_ty,
                abi: AbiSignature::default(),
            },
        );
        let p_box = fb.param(box_ty, O);
        let p_ref = fb.param(ref_u32_ty, O);
        let clos = fb.op(
            FuncBuilder::ENTRY,
            OpKind::Aggregate {
                ty: clos_ty,
                variant: 0,
                active_field: None,
                fields: vec![p_ref],
            },
            clos_ty,
            O,
        );
        let _ = fb.op(
            FuncBuilder::ENTRY,
            OpKind::Host {
                payload: HostPayload::Marker {
                    section: s_boxref,
                    def: DefinitionId {
                        crate_id: 7,
                        local_hash: 992,
                    },
                    helpers: Vec::new(),
                },
                args: vec![p_box, clos],
            },
            unit_ty,
            O,
        );
        fb.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
        let func = fb.finish();
        let oracle = BoxRefTestOracle { ok_ty: clos_ok_ty };
        local_view_is_addr_free(
            &func,
            &interns_arc.types,
            &interns_arc,
            &BTreeSet::new(),
            &oracle,
            p_ref,
        )
    };

    assert!(
        run_box_ref(clos_ok_ty),
        "non-dropping NoAddrNoRet HostBox::with_ref closure must prove local_view_is_addr_free"
    );
    assert!(
        !run_box_ref(clos_bad_ty),
        "address-observing HostBox::with_ref closure MUST fail closed"
    );
    assert!(
        !run_box_ref(clos_drop_ty),
        "needs_drop() HostBox::with_ref closure MUST fail closed"
    );
}

#[test]
fn host_erase_and_value_copied_host_args_addr_free_for_primitives_and_str() {
    use mires_jir_ssa::repr::FuncBuilder;
    use mires_marker_abi::descriptor::{BindingRoot, Descriptor, JsOp, ReturnKind};
    use mires_marker_abi::host::HostIntrinsic as H;
    use mires_object::jir::semantic::{AbiSignature, HostPayload, ItemId, Signature};
    use mires_object::jir::types::{
        FloatWidth, IntWidth, JsFacts, JsShape, LayoutFacts, PointerForm, TypeDescriptor, TypeKind,
    };
    use std::num::NonZeroU64;

    struct FailClosedOracle;
    impl LocalAddrFreeOracle for FailClosedOracle {
        fn pre_abi_arg_index(&self, _item: ItemId, arg_idx: usize) -> Option<usize> {
            Some(arg_idx)
        }
        fn lookup_direct(&self, _: ItemId, _: StrId, _: usize) -> StdOpArgAddrMode {
            StdOpArgAddrMode::MayObserveOrEscape
        }
        fn lookup_name(&self, _: &str, _: usize) -> StdOpArgAddrMode {
            StdOpArgAddrMode::MayObserveOrEscape
        }
        fn lookup_unsize(&self, _: TypeId, _: TypeId, _: DefinitionId, _: bool) -> bool {
            false
        }
        fn is_committed_fmt_kernel_arg_call(&self, _: &Op, _: ValueId) -> bool {
            false
        }
    }

    let mut interns = Interns::new();
    let o0 = OriginId(0);
    let nz1 = NonZeroU64::new(1).unwrap();
    let nz4 = NonZeroU64::new(4).unwrap();
    let nz8 = NonZeroU64::new(8).unwrap();

    let s_erase = interns.intern_str(H::Erase.section_name());
    let s_raw_to_js = interns.intern_str(H::RawToJs.section_name());
    let extern_desc = Descriptor {
        op: JsOp::Call {
            root: BindingRoot::Global,
            return_kind: ReturnKind::Plain,
            variadic: false,
        },
        name: "console.log".to_owned(),
        slots: BTreeMap::new(),
    }
    .encode();
    let extern_body = extern_desc
        .strip_prefix(mires_marker_abi::descriptor::PREFIX)
        .expect("descriptor prefix");
    let b_extern = interns.intern_bytes(extern_body.as_bytes());

    let t_unit = TypeId(1);
    let t_bool = TypeId(2);
    let t_char = TypeId(3);
    let t_u32 = TypeId(4);
    let t_f64 = TypeId(5);
    let t_str = TypeId(6);
    let t_ref_str = TypeId(7);
    let t_mut_ref_str = TypeId(8);
    let t_ref_u32 = TypeId(9);
    let t_jsval = TypeId(10);

    interns.intern_type(TypeDescriptor {
        id: t_unit,
        name: None,
        kind: TypeKind::Tuple(Vec::new()),
        layout: LayoutFacts::zst(),
        js: JsFacts::plain(t_unit),
    });
    interns.intern_type(TypeDescriptor {
        id: t_bool,
        name: None,
        kind: TypeKind::Bool,
        layout: LayoutFacts::sized(1, nz1),
        js: JsFacts::plain(t_bool),
    });
    interns.intern_type(TypeDescriptor {
        id: t_char,
        name: None,
        kind: TypeKind::Char,
        layout: LayoutFacts::sized(4, nz4),
        js: JsFacts::plain(t_char),
    });
    interns.intern_type(TypeDescriptor {
        id: t_u32,
        name: None,
        kind: TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        layout: LayoutFacts::sized(4, nz4),
        js: JsFacts::plain(t_u32),
    });
    interns.intern_type(TypeDescriptor {
        id: t_f64,
        name: None,
        kind: TypeKind::Float(FloatWidth::F64),
        layout: LayoutFacts::sized(8, nz8),
        js: JsFacts::plain(t_f64),
    });
    interns.intern_type(TypeDescriptor {
        id: t_str,
        name: None,
        kind: TypeKind::Str,
        layout: LayoutFacts::unsized_layout(0, nz1),
        js: JsFacts::plain(t_str),
    });
    interns.intern_type(TypeDescriptor {
        id: t_ref_str,
        name: None,
        kind: TypeKind::Reference {
            pointee: t_str,
            mutable: false,
        },
        layout: LayoutFacts::sized(8, nz4),
        js: JsFacts {
            shape: JsShape::Pointer(PointerForm::FatSlice),
            ..JsFacts::plain(t_ref_str)
        },
    });
    interns.intern_type(TypeDescriptor {
        id: t_mut_ref_str,
        name: None,
        kind: TypeKind::Reference {
            pointee: t_str,
            mutable: true,
        },
        layout: LayoutFacts::sized(8, nz4),
        js: JsFacts {
            shape: JsShape::Pointer(PointerForm::FatSlice),
            ..JsFacts::plain(t_mut_ref_str)
        },
    });
    interns.intern_type(TypeDescriptor {
        id: t_ref_u32,
        name: None,
        kind: TypeKind::Reference {
            pointee: t_u32,
            mutable: false,
        },
        layout: LayoutFacts::sized(4, nz4),
        js: JsFacts {
            shape: JsShape::Pointer(PointerForm::Slot),
            ..JsFacts::plain(t_ref_u32)
        },
    });
    interns.intern_type(TypeDescriptor {
        id: t_jsval,
        name: None,
        kind: TypeKind::Opaque,
        layout: LayoutFacts::sized(4, nz4),
        js: JsFacts::plain(t_jsval),
    });

    // 1. Direct classifier unit checks: type-aware `Erase` / `ObjLit` / `PropSet` pass on
    //    `bool | char | Integer | Float | &str`, fail closed on `&u32`, `&mut str`, and `RawToJs`/`OpaqueToJs`.
    for ty in [t_bool, t_char, t_u32, t_f64, t_ref_str] {
        assert_eq!(
            host_intrinsic_addr_free_arg_mode_for_ty(&interns.types, H::Erase, 0, Some(ty)),
            StdOpArgAddrMode::NoAddrNoRet,
            "HostIntrinsic::Erase on value-copied type {ty:?} must be NoAddrNoRet"
        );
        assert_eq!(
            host_intrinsic_addr_free_arg_mode_for_ty(&interns.types, H::ObjLit, 0, Some(ty)),
            StdOpArgAddrMode::NoAddrNoRet,
            "HostIntrinsic::ObjLit on value-copied type {ty:?} must be NoAddrNoRet"
        );
    }
    for ty in [t_ref_u32, t_mut_ref_str] {
        assert_eq!(
            host_intrinsic_addr_free_arg_mode_for_ty(&interns.types, H::Erase, 0, Some(ty)),
            StdOpArgAddrMode::MayObserveOrEscape,
            "HostIntrinsic::Erase on pointer/mut-ref type {ty:?} MUST fail closed"
        );
    }
    for raw_intr in [H::RawToJs, H::OpaqueToJs, H::BoxNew] {
        assert_eq!(
            host_intrinsic_addr_free_arg_mode_for_ty(&interns.types, raw_intr, 0, Some(t_ref_str),),
            StdOpArgAddrMode::MayObserveOrEscape,
            "{raw_intr:?} MUST fail closed even on &str"
        );
    }
    assert_eq!(
        host_intrinsic_addr_free_arg_mode_for_ty(&interns.types, H::Erase, 0, None),
        StdOpArgAddrMode::MayObserveOrEscape,
        "HostIntrinsic::Erase with unknown arg type MUST fail closed"
    );

    // 2. End-to-end `local_view_is_addr_free` through `OpKind::Host` (`Erase`, `Extern`, `RawToJs`).
    let run_host = |arg_ty: TypeId, payload: HostPayload| {
        let mut fb = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 7,
                    local_hash: 960,
                },
                instantiation: 0,
            },
            Signature {
                arguments: vec![arg_ty],
                result: t_unit,
                abi: AbiSignature::default(),
            },
        );
        let p = fb.param(arg_ty, o0);
        let _ = fb.op(
            FuncBuilder::ENTRY,
            OpKind::Host {
                payload,
                args: vec![p],
            },
            t_jsval,
            o0,
        );
        fb.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
        let func = fb.finish();
        local_view_is_addr_free(
            &func,
            &interns.types,
            &interns,
            &BTreeSet::new(),
            &FailClosedOracle,
            p,
        )
    };

    let erase_payload = HostPayload::Marker {
        section: s_erase,
        def: DefinitionId {
            crate_id: 7,
            local_hash: 961,
        },
        helpers: Vec::new(),
    };
    let raw_to_js_payload = HostPayload::Marker {
        section: s_raw_to_js,
        def: DefinitionId {
            crate_id: 7,
            local_hash: 962,
        },
        helpers: Vec::new(),
    };
    let extern_payload = HostPayload::Extern(b_extern);

    assert!(
        run_host(t_ref_str, erase_payload.clone()),
        "HostIntrinsic::Erase(&str) must prove local_view_is_addr_free"
    );
    assert!(
        run_host(t_ref_str, extern_payload.clone()),
        "HostPayload::Extern(&str) must prove local_view_is_addr_free"
    );
    assert!(
        !run_host(t_ref_u32, erase_payload),
        "HostIntrinsic::Erase(&u32) MUST fail closed"
    );
    assert!(
        !run_host(t_mut_ref_str, extern_payload.clone()),
        "HostPayload::Extern(&mut str) MUST fail closed"
    );
    assert!(
        !run_host(t_ref_u32, extern_payload),
        "HostPayload::Extern(&u32) MUST fail closed"
    );
    assert!(
        !run_host(t_ref_str, raw_to_js_payload),
        "HostIntrinsic::RawToJs(&str) MUST fail closed"
    );
}
