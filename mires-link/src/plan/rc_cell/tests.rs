use super::audit::*;
use super::discover::*;
use super::*;
use crate::analysis::heap::HeapPlan;
use crate::item::Linkage as ItemLinkage;
use crate::lower::js::host::DropGlueIndex;
use crate::opts::Opts;
use mires_jir_ssa::repr::{BlockTarget, FuncBuilder, OpKind, RCallee, RTerm, Root};
use mires_object::index_vec::IndexVec;
use mires_object::item::AllocatorProvider;
use mires_object::jir::interns::Interns;
use mires_object::jir::origin::{CallerLocation, OriginId};
use mires_object::jir::semantic::{
    AbiSignature, CallSemantic, CastKind, ConstTree, DefinitionId, DirectItemRef, DropGlue,
    DropGlueLoop, FnBody, InlineHint, ItemId, Signature,
};
use mires_object::jir::types::{
    AdtKind, DropKind, EnumMeta, FieldDescriptor, FieldIdx, FieldKey, HeapAllocator, IntFacts,
    IntWidth, JsFacts, JsShape, LayoutFacts, NominalAbi, PinnedBoundary, PointerForm,
    StructBoundaryKind, StructCandidate, StructMeta, TypeDescriptor, TypeKind, VariantIdx,
};
use mires_object::object::ItemKind;

const O: OriginId = OriginId(0);

fn mk_desc(
    id: u128,
    kind: TypeKind,
    size: u64,
    is_indirect: bool,
    drop: DropKind,
) -> TypeDescriptor {
    let tid = TypeId(id);
    let shape = if let TypeKind::Integer { signed, width } = kind {
        JsShape::Int(IntFacts { signed, width })
    } else {
        JsShape::Plain
    };
    let align = std::num::NonZeroU64::new(size.clamp(1, 8)).unwrap();
    TypeDescriptor {
        id: tid,
        name: None,
        kind,
        layout: LayoutFacts::sized(size, align).with_drop(drop),
        js: JsFacts {
            is_indirect,
            needs_clone: is_indirect,
            shape,
            ..JsFacts::plain(tid)
        },
    }
}

fn mk_ref(interns: &mut Interns, id: u128, pointee: TypeId, mutable: bool) -> TypeId {
    let mut r = mk_desc(
        id,
        TypeKind::Reference { pointee, mutable },
        4,
        false,
        DropKind::None,
    );
    r.js.shape = JsShape::Pointer(PointerForm::Slot);
    interns.types.insert(r);
    TypeId(id)
}

fn mk_sig(arguments: Vec<TypeId>, result: TypeId, caller_location: bool) -> Signature {
    Signature {
        abi: AbiSignature {
            parameters: u16::try_from(arguments.len() + usize::from(caller_location)).unwrap(),
            spread: None,
            caller_location,
            inline: InlineHint::None,
        },
        arguments,
        result,
    }
}

fn mk_item_id(h: u64) -> ItemId {
    ItemId {
        definition: DefinitionId {
            crate_id: 1,
            local_hash: h,
        },
        instantiation: u128::from(h),
    }
}

fn mk_direct_ref(interns: &mut Interns, name: &str, h: u64) -> DirectItemRef {
    DirectItemRef {
        item: mk_item_id(h),
        link_name: interns.intern_str(name),
    }
}

fn mk_item(
    name: &str,
    id_hash: u64,
    interns: &Interns,
    semantic: BodySemantic,
    sig: Signature,
    refs: Vec<&str>,
    root: bool,
) -> LinkItem {
    LinkItem {
        name: JsName::new(name.to_owned()),
        kind: ItemKind::Fn,
        js: String::new(),
        refs: refs
            .into_iter()
            .map(|r| JsName::new(r.to_owned()))
            .collect(),
        zombies: Vec::new(),
        linkage: if root {
            ItemLinkage::rooted(name.into())
        } else {
            ItemLinkage::internal()
        },
        debug_path: name.to_owned(),
        crate_name: "test".to_owned(),
        synthesized: None,
        map: Default::default(),
        dts: None,
        optimization: Default::default(),
        allocator_provider: AllocatorProvider::Default,
        jir: crate::item::LinkJir::from_decoded(
            crate::jir::summary::ItemSummary::synthetic_available(
                JsName::from(name),
                Some(mk_item_id(id_hash)),
            ),
            Body::Function(FnBody {
                item: mk_item_id(id_hash),
                locals: IndexVec::new(),
                blocks: IndexVec::new(),
                semantic,
                signature: sig,
            }),
            crate::jir::origin::OriginTable::empty(mires_object::jir::StrId(0)),
            std::sync::Arc::new(interns.clone()),
        ),
    }
}

fn mk_rc_ty(interns: &mut Interns, id: u128, payload: TypeId) -> TypeId {
    let d = mk_desc(
        id,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: id as u64,
            },
            args: vec![payload],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: mires_object::jir::StrId(0),
                fields: IndexVec::new(),
                meta: StructMeta {
                    candidate: StructCandidate::Rc(HeapAllocator::Global),
                    ..StructMeta::default()
                },
            },
        },
        4,
        true,
        DropKind::Own,
    );
    interns.types.insert(d);
    TypeId(id)
}

fn mk_refcell_bundle(
    interns: &mut Interns,
    base: u128,
    payload: TypeId,
) -> (TypeId, TypeId, TypeId) {
    let cell_drop = if interns
        .types
        .get(payload)
        .is_some_and(|d| d.layout.needs_drop())
    {
        DropKind::Structural
    } else {
        DropKind::None
    };
    let cell_ty = TypeId(base);
    let cell = mk_desc(
        base,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: base as u64,
            },
            args: vec![payload],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: mires_object::jir::StrId(0),
                fields: IndexVec::new(),
                meta: StructMeta {
                    candidate: StructCandidate::RefCell,
                    ..StructMeta::default()
                },
            },
        },
        8,
        true,
        cell_drop,
    );
    interns.types.insert(cell);

    let guard_ty = TypeId(base + 1);
    let guard = mk_desc(
        base + 1,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: (base + 1) as u64,
            },
            args: vec![payload],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: mires_object::jir::StrId(0),
                fields: IndexVec::new(),
                meta: StructMeta {
                    candidate: StructCandidate::RefCellRef,
                    ..StructMeta::default()
                },
            },
        },
        8,
        true,
        DropKind::Structural,
    );
    interns.types.insert(guard);

    let guard_mut_ty = TypeId(base + 2);
    let guard_mut = mk_desc(
        base + 2,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: (base + 2) as u64,
            },
            args: vec![payload],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: mires_object::jir::StrId(0),
                fields: IndexVec::new(),
                meta: StructMeta {
                    candidate: StructCandidate::RefCellRefMut,
                    ..StructMeta::default()
                },
            },
        },
        8,
        true,
        DropKind::Structural,
    );
    interns.types.insert(guard_mut);

    (cell_ty, guard_ty, guard_mut_ty)
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "synthetic JIR fixture covering drop-free, observable-drop, and field-observed Rc cases"
)]
fn rcfree_commits_drop_free_payload_and_declines_observable_drop_or_field_obs() {
    let mut interns = Interns::new();
    let unit = TypeId(1);
    let i32_ty = TypeId(2);
    let drop_ty = TypeId(3);
    interns.types.insert(mk_desc(
        1,
        TypeKind::Tuple(vec![]),
        0,
        false,
        DropKind::None,
    ));
    interns.types.insert(mk_desc(
        2,
        TypeKind::Integer {
            signed: true,
            width: IntWidth::W32,
        },
        4,
        false,
        DropKind::None,
    ));
    interns.types.insert(mk_desc(
        3,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 3,
                local_hash: 3,
            },
            args: vec![],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: mires_object::jir::StrId(0),
                fields: IndexVec::new(),
                meta: StructMeta::default(),
            },
        },
        4,
        true,
        DropKind::Own,
    ));

    let rc_ok = mk_rc_ty(&mut interns, 10, i32_ty);
    let rc_ok_ref = mk_ref(&mut interns, 11, rc_ok, false);
    let rc_ok_mut = mk_ref(&mut interns, 12, rc_ok, true);
    let i32_ref = mk_ref(&mut interns, 13, i32_ty, false);

    let rc_drop = mk_rc_ty(&mut interns, 20, drop_ty);
    let rc_drop_mut = mk_ref(&mut interns, 21, rc_drop, true);

    let rc_obs = mk_rc_ty(&mut interns, 30, i32_ty);
    let rc_obs_ref = mk_ref(&mut interns, 31, rc_obs, false);
    let rc_obs_mut = mk_ref(&mut interns, 32, rc_obs, true);

    let d_new = mk_direct_ref(&mut interns, "rc_ok_new", 101);
    let d_clone = mk_direct_ref(&mut interns, "rc_ok_clone", 102);
    let d_deref = mk_direct_ref(&mut interns, "rc_ok_deref", 103);
    let d_dg = mk_direct_ref(&mut interns, "rc_ok_dg", 104);
    let d_drop_new = mk_direct_ref(&mut interns, "rc_drop_new", 201);
    let d_obs_new = mk_direct_ref(&mut interns, "rc_obs_new", 301);
    let d_obs_sc = mk_direct_ref(&mut interns, "rc_obs_strong_count", 302);

    let entry_sig = mk_sig(vec![], unit, false);
    let mut eb = FuncBuilder::new(mk_item_id(1), entry_sig.clone());
    let b0 = FuncBuilder::ENTRY;
    let c42 = eb.op(
        b0,
        OpKind::Const(ConstTree::Scalar {
            bits: 42,
            width: IntWidth::W32,
        }),
        i32_ty,
        O,
    );
    let r1 = eb.op(
        b0,
        OpKind::Call {
            callee: RCallee::Direct {
                item: d_new.item,
                link_name: d_new.link_name,
            },
            args: vec![c42],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Standard(StandardOperation::RcNew),
        },
        rc_ok,
        O,
    );
    let r1_ref = eb.op(
        b0,
        OpKind::BorrowView {
            root: Root::Value(r1),
            path: vec![],
            mutable: false,
        },
        rc_ok_ref,
        O,
    );
    let r2 = eb.op(
        b0,
        OpKind::Call {
            callee: RCallee::Direct {
                item: d_clone.item,
                link_name: d_clone.link_name,
            },
            args: vec![r1_ref],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Standard(StandardOperation::RcClone),
        },
        rc_ok,
        O,
    );
    let _ = eb.op(
        b0,
        OpKind::Call {
            callee: RCallee::Direct {
                item: d_deref.item,
                link_name: d_deref.link_name,
            },
            args: vec![r1_ref],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Standard(StandardOperation::RcDeref),
        },
        i32_ref,
        O,
    );
    eb.effect(
        b0,
        OpKind::Drop {
            root: Root::Value(r2),
            path: vec![],
            glue: DropGlue::Direct(d_dg),
        },
        O,
    );
    let _ = eb.op(
        b0,
        OpKind::Call {
            callee: RCallee::Direct {
                item: d_drop_new.item,
                link_name: d_drop_new.link_name,
            },
            args: vec![],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        },
        rc_drop,
        O,
    );
    let obs_v = eb.op(
        b0,
        OpKind::Call {
            callee: RCallee::Direct {
                item: d_obs_new.item,
                link_name: d_obs_new.link_name,
            },
            args: vec![c42],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Standard(StandardOperation::RcNew),
        },
        rc_obs,
        O,
    );
    let obs_ref = eb.op(
        b0,
        OpKind::BorrowView {
            root: Root::Value(obs_v),
            path: vec![],
            mutable: false,
        },
        rc_obs_ref,
        O,
    );
    let _ = eb.op(
        b0,
        OpKind::Call {
            callee: RCallee::Direct {
                item: d_obs_sc.item,
                link_name: d_obs_sc.link_name,
            },
            args: vec![obs_ref],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        },
        i32_ty,
        O,
    );
    eb.terminate(b0, RTerm::Return(None));

    let sc_sig = mk_sig(vec![rc_obs_ref], i32_ty, false);
    let mut scb = FuncBuilder::new(d_obs_sc.item, sc_sig.clone());
    let sb0 = FuncBuilder::ENTRY;
    let sc_arg = scb.param(rc_obs_ref, O);
    let deref_rc = scb.op(sb0, OpKind::Deref(sc_arg), rc_obs, O);
    let f0 = scb.op(
        sb0,
        OpKind::Field {
            base: deref_rc,
            variant: None,
            field: 0,
        },
        i32_ty,
        O,
    );
    scb.terminate(sb0, RTerm::Return(Some(f0)));

    let items = vec![
        mk_item(
            "entry",
            1,
            &interns,
            BodySemantic::Ordinary,
            entry_sig,
            vec![
                "rc_ok_new",
                "rc_ok_clone",
                "rc_ok_deref",
                "rc_ok_dg",
                "rc_drop_new",
                "rc_obs_new",
                "rc_obs_strong_count",
            ],
            true,
        ),
        mk_item(
            "rc_ok_new",
            101,
            &interns,
            BodySemantic::Standard(StandardOperation::RcNew),
            mk_sig(vec![i32_ty], rc_ok, false),
            vec![],
            false,
        ),
        mk_item(
            "rc_ok_clone",
            102,
            &interns,
            BodySemantic::Standard(StandardOperation::RcClone),
            mk_sig(vec![rc_ok_ref], rc_ok, false),
            vec![],
            false,
        ),
        mk_item(
            "rc_ok_deref",
            103,
            &interns,
            BodySemantic::Standard(StandardOperation::RcDeref),
            mk_sig(vec![rc_ok_ref], i32_ref, false),
            vec![],
            false,
        ),
        mk_item(
            "rc_ok_dg",
            104,
            &interns,
            BodySemantic::DropGlue {
                ty: rc_ok,
                loop_bound: DropGlueLoop::General,
            },
            mk_sig(vec![rc_ok_mut], unit, false),
            vec![],
            false,
        ),
        mk_item(
            "rc_drop_new",
            201,
            &interns,
            BodySemantic::Standard(StandardOperation::RcNew),
            mk_sig(vec![drop_ty], rc_drop, false),
            vec![],
            false,
        ),
        mk_item(
            "rc_drop_dg",
            202,
            &interns,
            BodySemantic::DropGlue {
                ty: rc_drop,
                loop_bound: DropGlueLoop::General,
            },
            mk_sig(vec![rc_drop_mut], unit, false),
            vec![],
            false,
        ),
        mk_item(
            "rc_obs_new",
            301,
            &interns,
            BodySemantic::Standard(StandardOperation::RcNew),
            mk_sig(vec![i32_ty], rc_obs, false),
            vec![],
            false,
        ),
        mk_item(
            "rc_obs_strong_count",
            302,
            &interns,
            BodySemantic::Ordinary,
            sc_sig,
            vec![],
            false,
        ),
        mk_item(
            "rc_obs_dg",
            303,
            &interns,
            BodySemantic::DropGlue {
                ty: rc_obs,
                loop_bound: DropGlueLoop::General,
            },
            mk_sig(vec![rc_obs_mut], unit, false),
            vec![],
            false,
        ),
    ];

    let mut table = BTreeMap::new();
    let mut live = BTreeSet::new();
    for item in items {
        live.insert(item.name.clone());
        table.insert(item.name.clone(), item);
    }
    let mut funcs: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::new();
    funcs.insert(JsName::new("entry".to_owned()), Ok(eb.finish()));
    funcs.insert(
        JsName::new("rc_obs_strong_count".to_owned()),
        Ok(scb.finish()),
    );

    let opts = Opts::for_profile(mires_object::opts::Profile::ReleaseSpeed);
    let drop_glue = DropGlueIndex::default();
    let heap = HeapPlan::default();
    let cx = ReprCx {
        opts: &opts,
        drop_glue: &drop_glue,
        heap: &heap,
    };
    let mut outcome = ReprOutcome::default();
    plan_and_commit(&table, &funcs, &live, &cx, true, &mut outcome);

    assert!(
        outcome.committed_rc_cell_types.contains(&rc_ok),
        "drop-free non-observed Rc<i32> must commit to rcfree"
    );
    assert!(
        outcome.noop_drop_glues.contains("rc_ok_dg"),
        "committed rcfree DropGlue must be seeded into noop_drop_glues"
    );
    assert!(
        outcome.rc_cell_ops.contains_key("rc_ok_new")
            && outcome.rc_cell_ops.contains_key("rc_ok_clone")
            && outcome.rc_cell_ops.contains_key("rc_ok_deref"),
        "committed rcfree ops must populate inline call-site table"
    );
    assert!(
        !outcome.committed_rc_cell_types.contains(&rc_drop),
        "Rc<DropType> with observable Drop must stay on baseline"
    );
    assert!(
        !outcome.committed_rc_cell_types.contains(&rc_obs),
        "Rc observed via field read (strong_count) must stay on baseline"
    );
}

#[expect(
    clippy::too_many_lines,
    reason = "synthetic JIR fixture covering sequential, overlapping, escaping, and reentrant RefCell scenarios"
)]
fn run_refcell_scenario(overlapping: bool, escaping: bool, reentrant_helper: bool) -> bool {
    let mut interns = Interns::new();
    let unit = TypeId(1);
    let i32_ty = TypeId(2);
    let pair_ty = TypeId(3);
    interns.types.insert(mk_desc(
        1,
        TypeKind::Tuple(vec![]),
        0,
        false,
        DropKind::None,
    ));
    interns.types.insert(mk_desc(
        2,
        TypeKind::Integer {
            signed: true,
            width: IntWidth::W32,
        },
        4,
        false,
        DropKind::None,
    ));
    let (cell_ty, _guard_ty, guard_mut_ty) = mk_refcell_bundle(&mut interns, 10, i32_ty);
    let cell_ref = mk_ref(&mut interns, 14, cell_ty, false);
    let cell_mut = mk_ref(&mut interns, 15, cell_ty, true);
    let guard_mut_ref = mk_ref(&mut interns, 16, guard_mut_ty, true);
    let i32_mut_ref = mk_ref(&mut interns, 17, i32_ty, true);
    interns.types.insert(mk_desc(
        3,
        TypeKind::Tuple(vec![guard_mut_ty, i32_ty]),
        12,
        true,
        DropKind::Structural,
    ));

    let d_new = mk_direct_ref(&mut interns, "cell_new", 101);
    let d_bm = mk_direct_ref(&mut interns, "cell_borrow_mut", 102);
    let d_dm = mk_direct_ref(&mut interns, "guard_deref_mut", 103);
    let d_gdg = mk_direct_ref(&mut interns, "guard_dg", 104);
    let d_helper = mk_direct_ref(&mut interns, "helper", 105);

    let entry_sig = mk_sig(vec![], unit, false);
    let mut eb = FuncBuilder::new(mk_item_id(1), entry_sig.clone());
    let b0 = FuncBuilder::ENTRY;
    let c1 = eb.op(
        b0,
        OpKind::Const(ConstTree::Scalar {
            bits: 1,
            width: IntWidth::W32,
        }),
        i32_ty,
        O,
    );
    let cell = eb.op(
        b0,
        OpKind::Call {
            callee: RCallee::Direct {
                item: d_new.item,
                link_name: d_new.link_name,
            },
            args: vec![c1],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Standard(StandardOperation::RefCellNew),
        },
        cell_ty,
        O,
    );
    let cref = eb.op(
        b0,
        OpKind::BorrowView {
            root: Root::Value(cell),
            path: vec![],
            mutable: false,
        },
        cell_ref,
        O,
    );
    let g1 = eb.op(
        b0,
        OpKind::Call {
            callee: RCallee::Direct {
                item: d_bm.item,
                link_name: d_bm.link_name,
            },
            args: vec![cref],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Standard(StandardOperation::RefCellBorrowMut),
        },
        guard_mut_ty,
        O,
    );
    if escaping {
        let _ = eb.op(
            b0,
            OpKind::Aggregate {
                ty: pair_ty,
                variant: 0,
                active_field: None,
                fields: vec![g1, c1],
            },
            pair_ty,
            O,
        );
    }
    if reentrant_helper {
        eb.effect(
            b0,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: d_helper.item,
                    link_name: d_helper.link_name,
                },
                args: vec![cref],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            O,
        );
    }
    if !overlapping {
        eb.effect(
            b0,
            OpKind::Drop {
                root: Root::Value(g1),
                path: vec![],
                glue: DropGlue::Direct(d_gdg),
            },
            O,
        );
    }
    let g2 = eb.op(
        b0,
        OpKind::Call {
            callee: RCallee::Direct {
                item: d_bm.item,
                link_name: d_bm.link_name,
            },
            args: vec![cref],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Standard(StandardOperation::RefCellBorrowMut),
        },
        guard_mut_ty,
        O,
    );
    let g2_ref = eb.op(
        b0,
        OpKind::BorrowView {
            root: Root::Value(g2),
            path: vec![],
            mutable: true,
        },
        guard_mut_ref,
        O,
    );
    let _ = eb.op(
        b0,
        OpKind::Call {
            callee: RCallee::Direct {
                item: d_dm.item,
                link_name: d_dm.link_name,
            },
            args: vec![g2_ref],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Standard(StandardOperation::RefCellRefMutDerefMut),
        },
        i32_mut_ref,
        O,
    );
    eb.effect(
        b0,
        OpKind::Drop {
            root: Root::Value(g2),
            path: vec![],
            glue: DropGlue::Direct(d_gdg),
        },
        O,
    );
    if overlapping {
        eb.effect(
            b0,
            OpKind::Drop {
                root: Root::Value(g1),
                path: vec![],
                glue: DropGlue::Direct(d_gdg),
            },
            O,
        );
    }
    eb.terminate(b0, RTerm::Return(None));

    let helper_sig = mk_sig(vec![cell_ref], unit, false);
    let mut hb = FuncBuilder::new(d_helper.item, helper_sig.clone());
    let hb0 = FuncBuilder::ENTRY;
    let h_arg = hb.param(cell_ref, O);
    let hg = hb.op(
        hb0,
        OpKind::Call {
            callee: RCallee::Direct {
                item: d_bm.item,
                link_name: d_bm.link_name,
            },
            args: vec![h_arg],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Standard(StandardOperation::RefCellBorrowMut),
        },
        guard_mut_ty,
        O,
    );
    hb.effect(
        hb0,
        OpKind::Drop {
            root: Root::Value(hg),
            path: vec![],
            glue: DropGlue::Direct(d_gdg),
        },
        O,
    );
    hb.terminate(hb0, RTerm::Return(None));

    let mut root_refs = vec!["cell_new", "cell_borrow_mut", "guard_deref_mut", "guard_dg"];
    if reentrant_helper {
        root_refs.push("helper");
    }
    let items = vec![
        mk_item(
            "entry",
            1,
            &interns,
            BodySemantic::Ordinary,
            entry_sig,
            root_refs,
            true,
        ),
        mk_item(
            "cell_new",
            101,
            &interns,
            BodySemantic::Standard(StandardOperation::RefCellNew),
            mk_sig(vec![i32_ty], cell_ty, false),
            vec![],
            false,
        ),
        mk_item(
            "cell_borrow_mut",
            102,
            &interns,
            BodySemantic::Standard(StandardOperation::RefCellBorrowMut),
            mk_sig(vec![cell_ref], guard_mut_ty, true),
            vec![],
            false,
        ),
        mk_item(
            "guard_deref_mut",
            103,
            &interns,
            BodySemantic::Standard(StandardOperation::RefCellRefMutDerefMut),
            mk_sig(vec![guard_mut_ref], i32_mut_ref, false),
            vec![],
            false,
        ),
        mk_item(
            "guard_dg",
            104,
            &interns,
            BodySemantic::DropGlue {
                ty: guard_mut_ty,
                loop_bound: DropGlueLoop::General,
            },
            mk_sig(vec![guard_mut_ref], unit, false),
            vec![],
            false,
        ),
        mk_item(
            "cell_dg",
            106,
            &interns,
            BodySemantic::DropGlue {
                ty: cell_ty,
                loop_bound: DropGlueLoop::General,
            },
            mk_sig(vec![cell_mut], unit, false),
            vec![],
            false,
        ),
        mk_item(
            "helper",
            105,
            &interns,
            BodySemantic::Ordinary,
            helper_sig,
            vec!["cell_borrow_mut", "guard_dg"],
            false,
        ),
    ];

    let mut table = BTreeMap::new();
    let mut live = BTreeSet::new();
    for item in items {
        live.insert(item.name.clone());
        table.insert(item.name.clone(), item);
    }
    let mut funcs: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::new();
    funcs.insert(JsName::new("entry".to_owned()), Ok(eb.finish()));
    funcs.insert(JsName::new("helper".to_owned()), Ok(hb.finish()));

    let opts = Opts::for_profile(mires_object::opts::Profile::ReleaseSpeed);
    let drop_glue = DropGlueIndex::default();
    let heap = HeapPlan::default();
    let cx = ReprCx {
        opts: &opts,
        drop_glue: &drop_glue,
        heap: &heap,
    };
    let mut outcome = ReprOutcome::default();
    plan_and_commit(&table, &funcs, &live, &cx, true, &mut outcome);
    outcome.committed_rc_cell_types.contains(&cell_ty)
}

#[test]
fn cell_form_commits_sequential_and_declines_overlap_escape_and_reentry() {
    assert!(
        run_refcell_scenario(false, false, false),
        "sequential non-overlapping borrow_mut must commit to cell_form"
    );
    assert!(
        !run_refcell_scenario(true, false, false),
        "overlapping borrow_mut must fail closed to baseline"
    );
    assert!(
        !run_refcell_scenario(false, true, false),
        "escaping RefMut in aggregate must fail closed to baseline"
    );
    assert!(
        !run_refcell_scenario(false, false, true),
        "re-entrant helper calling borrow_mut while guard is live must fail closed to baseline"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "synthetic JIR fixture for joint Rc<RefCell<Node>> fixpoint verification"
)]
fn joint_fixpoint_commits_cyclic_rc_refcell_node() {
    let mut interns = Interns::new();
    let unit = TypeId(1);
    let i32_ty = TypeId(2);
    let node_ty = TypeId(50);
    let cell_ty = TypeId(60);
    let rc_ty = TypeId(70);

    interns.types.insert(mk_desc(
        1,
        TypeKind::Tuple(vec![]),
        0,
        false,
        DropKind::None,
    ));
    interns.types.insert(mk_desc(
        2,
        TypeKind::Integer {
            signed: true,
            width: IntWidth::W32,
        },
        4,
        false,
        DropKind::None,
    ));
    let f_val = interns.intern_str("val");
    let f_next = interns.intern_str("next");
    interns.types.insert(mk_desc(
        50,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 3,
                local_hash: 50,
            },
            args: vec![],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: mires_object::jir::StrId(0),
                fields: IndexVec::from(vec![
                    FieldDescriptor {
                        key: FieldKey::Name(f_val),
                        ty: i32_ty,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: FieldKey::Name(f_next),
                        ty: rc_ty,
                        offset: 4,
                    },
                ]),
                meta: StructMeta::default(),
            },
        },
        8,
        true,
        DropKind::Structural,
    ));
    let (built_cell, guard_ty, _) = mk_refcell_bundle(&mut interns, 60, node_ty);
    assert_eq!(built_cell, cell_ty);
    let built_rc = mk_rc_ty(&mut interns, 70, cell_ty);
    assert_eq!(built_rc, rc_ty);

    let rc_ref = mk_ref(&mut interns, 71, rc_ty, false);
    let rc_mut = mk_ref(&mut interns, 72, rc_ty, true);
    let cell_ref = mk_ref(&mut interns, 64, cell_ty, false);
    let cell_mut = mk_ref(&mut interns, 65, cell_ty, true);
    let guard_ref = mk_ref(&mut interns, 66, guard_ty, false);
    let node_ref = mk_ref(&mut interns, 67, node_ty, false);

    let d_rc_deref = mk_direct_ref(&mut interns, "rc_deref", 101);
    let d_borrow = mk_direct_ref(&mut interns, "cell_borrow", 103);
    let d_gderef = mk_direct_ref(&mut interns, "guard_deref", 104);
    let d_gdg = mk_direct_ref(&mut interns, "guard_dg", 105);
    let d_walk = mk_direct_ref(&mut interns, "walk", 106);

    let walk_sig = mk_sig(vec![rc_ref], unit, false);
    let mut wb = FuncBuilder::new(d_walk.item, walk_sig.clone());
    let b0 = FuncBuilder::ENTRY;
    let arg = wb.param(rc_ref, O);
    let cref = wb.op(
        b0,
        OpKind::Call {
            callee: RCallee::Direct {
                item: d_rc_deref.item,
                link_name: d_rc_deref.link_name,
            },
            args: vec![arg],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Standard(StandardOperation::RcDeref),
        },
        cell_ref,
        O,
    );
    let g = wb.op(
        b0,
        OpKind::Call {
            callee: RCallee::Direct {
                item: d_borrow.item,
                link_name: d_borrow.link_name,
            },
            args: vec![cref],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Standard(StandardOperation::RefCellBorrow),
        },
        guard_ty,
        O,
    );
    let gref = wb.op(
        b0,
        OpKind::BorrowView {
            root: Root::Value(g),
            path: vec![],
            mutable: false,
        },
        guard_ref,
        O,
    );
    let _ = wb.op(
        b0,
        OpKind::Call {
            callee: RCallee::Direct {
                item: d_gderef.item,
                link_name: d_gderef.link_name,
            },
            args: vec![gref],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Standard(StandardOperation::RefCellRefDeref),
        },
        node_ref,
        O,
    );
    wb.effect(
        b0,
        OpKind::Call {
            callee: RCallee::Direct {
                item: d_walk.item,
                link_name: d_walk.link_name,
            },
            args: vec![arg],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        },
        O,
    );
    wb.effect(
        b0,
        OpKind::Drop {
            root: Root::Value(g),
            path: vec![],
            glue: DropGlue::Direct(d_gdg),
        },
        O,
    );
    wb.terminate(b0, RTerm::Return(None));

    let entry_sig = mk_sig(vec![], unit, false);
    let mut eb = FuncBuilder::new(mk_item_id(1), entry_sig.clone());
    eb.terminate(FuncBuilder::ENTRY, RTerm::Return(None));

    let items = vec![
        mk_item(
            "entry",
            1,
            &interns,
            BodySemantic::Ordinary,
            entry_sig,
            vec!["walk"],
            true,
        ),
        mk_item(
            "walk",
            106,
            &interns,
            BodySemantic::Ordinary,
            walk_sig,
            vec![
                "rc_deref",
                "rc_dg",
                "cell_borrow",
                "guard_deref",
                "guard_dg",
                "cell_dg",
                "walk",
            ],
            false,
        ),
        mk_item(
            "rc_deref",
            101,
            &interns,
            BodySemantic::Standard(StandardOperation::RcDeref),
            mk_sig(vec![rc_ref], cell_ref, false),
            vec![],
            false,
        ),
        mk_item(
            "rc_dg",
            102,
            &interns,
            BodySemantic::DropGlue {
                ty: rc_ty,
                loop_bound: DropGlueLoop::General,
            },
            mk_sig(vec![rc_mut], unit, false),
            vec![],
            false,
        ),
        mk_item(
            "cell_borrow",
            103,
            &interns,
            BodySemantic::Standard(StandardOperation::RefCellBorrow),
            mk_sig(vec![cell_ref], guard_ty, true),
            vec![],
            false,
        ),
        mk_item(
            "guard_deref",
            104,
            &interns,
            BodySemantic::Standard(StandardOperation::RefCellRefDeref),
            mk_sig(vec![guard_ref], node_ref, false),
            vec![],
            false,
        ),
        mk_item(
            "guard_dg",
            105,
            &interns,
            BodySemantic::DropGlue {
                ty: guard_ty,
                loop_bound: DropGlueLoop::General,
            },
            mk_sig(vec![guard_ref], unit, false),
            vec![],
            false,
        ),
        mk_item(
            "cell_dg",
            107,
            &interns,
            BodySemantic::DropGlue {
                ty: cell_ty,
                loop_bound: DropGlueLoop::General,
            },
            mk_sig(vec![cell_mut], unit, false),
            vec![],
            false,
        ),
    ];

    let mut table = BTreeMap::new();
    let mut live = BTreeSet::new();
    for item in items {
        live.insert(item.name.clone());
        table.insert(item.name.clone(), item);
    }
    let mut funcs: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::new();
    funcs.insert(JsName::new("entry".to_owned()), Ok(eb.finish()));
    funcs.insert(JsName::new("walk".to_owned()), Ok(wb.finish()));

    let opts = Opts::for_profile(mires_object::opts::Profile::ReleaseSpeed);
    let drop_glue = DropGlueIndex::default();
    let heap = HeapPlan::default();
    let cx = ReprCx {
        opts: &opts,
        drop_glue: &drop_glue,
        heap: &heap,
    };
    let mut outcome = ReprOutcome::default();
    plan_and_commit(&table, &funcs, &live, &cx, true, &mut outcome);

    assert!(
        outcome.committed_rc_cell_types.contains(&rc_ty),
        "cyclic Rc<RefCell<Node>> must coinductively commit to rcfree"
    );
    assert!(
        outcome.committed_rc_cell_types.contains(&cell_ty),
        "recursive shared-borrow RefCell<Node> must commit to cell_form"
    );
    assert!(
        outcome.noop_drop_glues.contains("rc_dg")
            && outcome.noop_drop_glues.contains("guard_dg")
            && outcome.noop_drop_glues.contains("cell_dg"),
        "all three drop glues (Rc, Ref, RefCell) must become no-ops"
    );
}

#[derive(Clone, Copy)]
enum RwLockCase {
    AbortClean,
    AbortWithAllocAndCasts,
    CustomAllocConflict,
    BadZstRoundtrip,
    UnsizedCellCoercion,
    VirtualConflict,
    OverlappingWrite,
    PoisonAssert,
    PoisonInvoke,
}

#[expect(
    clippy::too_many_lines,
    reason = "synthetic JIR fixture covering RwLock ErrBox, direct guard, virtual dispatch, and unwind poisoning"
)]
fn run_rwlock_scenario(case: RwLockCase) -> ReprOutcome {
    let can_poison = matches!(case, RwLockCase::PoisonAssert | RwLockCase::PoisonInvoke);
    let virtual_conflicts = matches!(case, RwLockCase::VirtualConflict);
    let with_invoke = matches!(case, RwLockCase::PoisonInvoke);
    let with_overlap = matches!(case, RwLockCase::OverlappingWrite);
    let default_allocator = !matches!(case, RwLockCase::CustomAllocConflict);
    let with_alloc_and_casts = matches!(
        case,
        RwLockCase::AbortWithAllocAndCasts
            | RwLockCase::CustomAllocConflict
            | RwLockCase::BadZstRoundtrip
    );
    let bad_zst_roundtrip = matches!(case, RwLockCase::BadZstRoundtrip);
    let with_unsized_coercion = matches!(case, RwLockCase::UnsizedCellCoercion);
    use mires_jir_ssa::repr::{RAssertMessage, SwitchCase, ThrowingOpKind};
    use mires_object::jir::semantic::VtableBody;
    use mires_object::jir::types::{
        EnumTagLayout, SpecializedEnumRepr, TransparentField, VariantDescriptor, WireEnumRepr,
    };

    let mut interns = Interns::new();
    let unit = TypeId(1);
    let i32_ty = TypeId(2);
    let bool_ty = TypeId(3);
    let discr_ty = TypeId(4);
    interns.types.insert(mk_desc(
        1,
        TypeKind::Tuple(vec![]),
        0,
        false,
        DropKind::None,
    ));
    interns.types.insert(mk_desc(
        2,
        TypeKind::Integer {
            signed: true,
            width: IntWidth::W32,
        },
        4,
        false,
        DropKind::None,
    ));
    interns
        .types
        .insert(mk_desc(3, TypeKind::Bool, 1, false, DropKind::None));
    interns.types.insert(mk_desc(
        4,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W8,
        },
        1,
        false,
        DropKind::None,
    ));

    let cell_ty = TypeId(10);
    let f_state = interns.intern_str("state");
    let f_poisoned = interns.intern_str("poisoned");
    let f_data = interns.intern_str("data");
    let mut cell_fields = vec![FieldDescriptor {
        key: FieldKey::Name(f_state),
        ty: i32_ty,
        offset: 0,
    }];
    if can_poison {
        cell_fields.push(FieldDescriptor {
            key: FieldKey::Name(f_poisoned),
            ty: bool_ty,
            offset: 4,
        });
    }
    cell_fields.push(FieldDescriptor {
        key: FieldKey::Name(f_data),
        ty: i32_ty,
        offset: 8,
    });
    let cell_desc = mk_desc(
        10,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 10,
            },
            args: vec![i32_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: mires_object::jir::StrId(0),
                fields: IndexVec::from(cell_fields),
                meta: StructMeta {
                    candidate: StructCandidate::RwLock,
                    ..StructMeta::default()
                },
            },
        },
        12,
        true,
        DropKind::None,
    );
    interns.types.insert(cell_desc);

    let cell_ref = mk_ref(&mut interns, 11, cell_ty, false);
    let i32_mut_ref = mk_ref(&mut interns, 12, i32_ty, true);

    // Write guard: under `panic=abort` (`!can_poison`), single non-ZST field `lock: &RwLock<i32>`
    // peels to `cell_ref` (`is_indirect = false`, `guard_direct = true`)!
    let guard_ty = TypeId(13);
    let mut guard_desc = mk_desc(
        13,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 13,
            },
            args: vec![i32_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: mires_object::jir::StrId(0),
                fields: IndexVec::new(),
                meta: StructMeta {
                    candidate: StructCandidate::RwLockWriteGuard,
                    ..StructMeta::default()
                },
            },
        },
        if can_poison { 8 } else { 4 },
        can_poison,
        DropKind::Own,
    );
    if !can_poison {
        guard_desc.js.peeled = cell_ref;
        guard_desc.js.transparent = Some(TransparentField {
            field: FieldIdx(0),
            ty: cell_ref,
        });
    }
    interns.types.insert(guard_desc);
    let guard_mut_ref = mk_ref(&mut interns, 14, guard_ty, true);

    // `PoisonError<RwLockWriteGuard<i32>>`
    let poison_ty = TypeId(15);
    let mut poison_desc = mk_desc(
        15,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 15,
            },
            args: vec![guard_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: mires_object::jir::StrId(0),
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Index(0),
                    ty: guard_ty,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
        },
        4,
        can_poison,
        DropKind::Structural,
    );
    poison_desc.js.peeled = if can_poison { guard_ty } else { cell_ref };
    poison_desc.js.transparent = Some(TransparentField {
        field: FieldIdx(0),
        ty: guard_ty,
    });
    interns.types.insert(poison_desc);

    // `LockResult<RwLockWriteGuard<i32>>` with `ErrBox` specialized repr.
    let lock_res_ty = TypeId(16);
    let ok_name = interns.intern_str("Ok");
    let err_name = interns.intern_str("Err");
    let f0_name = interns.intern_str("_0");
    let mut res_desc = mk_desc(
        16,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 16,
            },
            args: vec![guard_ty, poison_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Enum {
                variants: IndexVec::from(vec![
                    VariantDescriptor {
                        name: ok_name,
                        logical_discr: 0,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Name(f0_name),
                            ty: guard_ty,
                            offset: 0,
                        }]),
                    },
                    VariantDescriptor {
                        name: err_name,
                        logical_discr: 1,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Name(f0_name),
                            ty: poison_ty,
                            offset: 0,
                        }]),
                    },
                ]),
                tag_layout: EnumTagLayout::None,
                result_ok_variant: Some(VariantIdx(0)),
                tag_key: None,
                meta: EnumMeta::default(),
            },
        },
        8,
        false,
        DropKind::Structural,
    );
    res_desc.js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
    interns.types.insert(res_desc);
    interns.types.set_specialized_enum_repr(
        lock_res_ty,
        SpecializedEnumRepr::ErrBox {
            ok_variant: VariantIdx(0),
            ok_field: FieldIdx(0),
            err_variant: VariantIdx(1),
            err_field: FieldIdx(0),
        },
    );

    let trait_def = DefinitionId {
        crate_id: 9,
        local_hash: 777,
    };
    let dyn_ty = TypeId(20);
    interns.types.insert(mk_desc(
        20,
        TypeKind::Dynamic {
            principal: Some(trait_def),
            auto: vec![],
        },
        0,
        true,
        DropKind::None,
    ));
    let ref_dyn_ty = mk_ref(&mut interns, 21, dyn_ty, false);
    let u32_ty = TypeId(22);
    interns.types.insert(mk_desc(
        22,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        4,
        false,
        DropKind::None,
    ));
    let container_ty = TypeId(23);
    let f_lock = interns.intern_str("lock");
    interns.types.insert(mk_desc(
        23,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 9,
                local_hash: 23,
            },
            args: vec![],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: mires_object::jir::StrId(0),
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Name(f_lock),
                    ty: cell_ty,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
        },
        12,
        true,
        DropKind::None,
    ));
    let ptr_container_ty = TypeId(24);
    interns.types.insert(mk_desc(
        24,
        TypeKind::RawPointer {
            pointee: container_ty,
            mutable: true,
        },
        4,
        false,
        DropKind::None,
    ));
    let ptr_unit_ty = TypeId(25);
    interns.types.insert(mk_desc(
        25,
        TypeKind::RawPointer {
            pointee: unit,
            mutable: false,
        },
        4,
        false,
        DropKind::None,
    ));
    let s_rust_alloc = interns.intern_str("__rust_alloc");

    let d_new = mk_direct_ref(&mut interns, "rw_new", 101);
    let d_write = mk_direct_ref(&mut interns, "rw_write", 102);
    let d_deref_mut = mk_direct_ref(&mut interns, "rw_wguard_deref_mut", 103);
    let d_gdg = mk_direct_ref(&mut interns, "rw_wguard_dg", 104);
    let d_res_dg = mk_direct_ref(&mut interns, "rw_res_dg", 105);
    let d_vmethod = mk_direct_ref(&mut interns, "trait_method", 106);
    let d_may_throw = mk_direct_ref(&mut interns, "may_throw", 107);
    let d_unwrap_fail = mk_direct_ref(&mut interns, "unwrap_failed", 108);

    let entry_sig = mk_sig(vec![ref_dyn_ty], unit, false);
    let mut eb = FuncBuilder::new(mk_item_id(1), entry_sig.clone());
    let b0 = FuncBuilder::ENTRY;
    let b_ok = eb.block();
    let b_err = eb.block();
    let b_after_inv = eb.block();
    let b_unwind = eb.block();
    let dyn_arg = eb.param(ref_dyn_ty, O);
    let c1 = eb.op(
        b0,
        OpKind::Const(ConstTree::Scalar {
            bits: 7,
            width: IntWidth::W32,
        }),
        i32_ty,
        O,
    );
    let lock = eb.op(
        b0,
        OpKind::Call {
            callee: RCallee::Direct {
                item: d_new.item,
                link_name: d_new.link_name,
            },
            args: vec![c1],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Standard(StandardOperation::RwLockNew),
        },
        cell_ty,
        O,
    );
    let lref = eb.op(
        b0,
        OpKind::BorrowView {
            root: Root::Value(lock),
            path: vec![],
            mutable: false,
        },
        cell_ref,
        O,
    );
    let res = eb.op(
        b0,
        OpKind::Call {
            callee: RCallee::Direct {
                item: d_write.item,
                link_name: d_write.link_name,
            },
            args: vec![lref],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Standard(StandardOperation::RwLockWrite),
        },
        lock_res_ty,
        O,
    );
    let discr = eb.op(b0, OpKind::Discriminant(res), discr_ty, O);
    eb.terminate(
        b0,
        RTerm::Switch {
            scrut: discr,
            scrut_ty: discr_ty,
            cases: vec![SwitchCase {
                value: 0,
                target: BlockTarget {
                    block: b_ok,
                    args: vec![],
                },
            }],
            default: BlockTarget {
                block: b_err,
                args: vec![],
            },
        },
    );

    // Dead `Err` arm passes `PoisonError<Guard>` by value to `unwrap_failed` and terminates unreachable.
    let err_val = eb.op(
        b_err,
        OpKind::Field {
            base: res,
            variant: Some(1),
            field: 0,
        },
        poison_ty,
        O,
    );
    eb.effect(
        b_err,
        OpKind::Call {
            callee: RCallee::Direct {
                item: d_unwrap_fail.item,
                link_name: d_unwrap_fail.link_name,
            },
            args: vec![err_val],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        },
        O,
    );
    eb.terminate(b_err, RTerm::Unreachable);

    // Live `Ok` arm unwraps guard, derefs it, makes a virtual call while guard is live,
    // optionally invokes or overlaps, then drops guard.
    let g = eb.op(
        b_ok,
        OpKind::Field {
            base: res,
            variant: Some(0),
            field: 0,
        },
        guard_ty,
        O,
    );
    let gref = eb.op(
        b_ok,
        OpKind::BorrowView {
            root: Root::Value(g),
            path: vec![],
            mutable: true,
        },
        guard_mut_ref,
        O,
    );
    let _ = eb.op(
        b_ok,
        OpKind::Call {
            callee: RCallee::Direct {
                item: d_deref_mut.item,
                link_name: d_deref_mut.link_name,
            },
            args: vec![gref],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Standard(StandardOperation::RwLockWriteGuardDerefMut),
        },
        i32_mut_ref,
        O,
    );
    let _ = eb.op(
        b_ok,
        OpKind::Call {
            callee: RCallee::Virtual {
                slot: 3,
                receiver: dyn_ty,
            },
            args: vec![dyn_arg],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        },
        i32_ty,
        O,
    );
    if with_alloc_and_casts {
        // Foreign `__rust_alloc` while write guard is live (safe only when default_allocator=true).
        eb.effect(
            b_ok,
            OpKind::Call {
                callee: RCallee::Foreign {
                    definition: DefinitionId {
                        crate_id: 2,
                        local_hash: 999,
                    },
                    symbol: s_rust_alloc,
                },
                args: vec![],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            O,
        );
        // `NonNull::dangling::<Container>()` (`u32 -> *mut Container`), null check
        // (`*mut Container -> u32`), and `Weak::is_dangling` (`*mut Container -> *const ()`).
        let align_c = eb.op(
            b_ok,
            OpKind::Const(ConstTree::Scalar {
                bits: 4,
                width: IntWidth::W32,
            }),
            u32_ty,
            O,
        );
        let dang = eb.op(
            b_ok,
            OpKind::Cast {
                kind: CastKind::Transmute,
                v: align_c,
                from: u32_ty,
                to: ptr_container_ty,
            },
            ptr_container_ty,
            O,
        );
        let _addr = eb.op(
            b_ok,
            OpKind::Cast {
                kind: CastKind::Transmute,
                v: dang,
                from: ptr_container_ty,
                to: u32_ty,
            },
            u32_ty,
            O,
        );
        let zst_p = eb.op(
            b_ok,
            OpKind::Cast {
                kind: CastKind::PtrToPtr,
                v: dang,
                from: ptr_container_ty,
                to: ptr_unit_ty,
            },
            ptr_unit_ty,
            O,
        );
        if bad_zst_roundtrip {
            let _bad = eb.op(
                b_ok,
                OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: zst_p,
                    from: ptr_unit_ty,
                    to: ptr_container_ty,
                },
                ptr_container_ty,
                O,
            );
        }
    }
    if with_unsized_coercion {
        // Structural `CoerceUnsized` on a wrapper holding the cell must disqualify the
        // nested cell so sized `cell_form` cannot mismatch an unsized cell.
        let _coerced = eb.op(
            b_ok,
            OpKind::Cast {
                kind: CastKind::PointerCoercion,
                v: lock,
                from: container_ty,
                to: dyn_ty,
            },
            dyn_ty,
            O,
        );
    }
    if with_overlap {
        let res2 = eb.op(
            b_ok,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: d_write.item,
                    link_name: d_write.link_name,
                },
                args: vec![lref],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::RwLockWrite),
            },
            lock_res_ty,
            O,
        );
        eb.effect(
            b_ok,
            OpKind::Drop {
                root: Root::Value(res2),
                path: vec![],
                glue: DropGlue::Direct(d_res_dg),
            },
            O,
        );
    }
    if with_invoke {
        eb.invoke_effect(
            b_ok,
            ThrowingOpKind::Call {
                callee: RCallee::Direct {
                    item: d_may_throw.item,
                    link_name: d_may_throw.link_name,
                },
                args: vec![],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            O,
            BlockTarget {
                block: b_after_inv,
                args: vec![],
            },
            BlockTarget {
                block: b_unwind,
                args: vec![],
            },
        );
        eb.effect(
            b_unwind,
            OpKind::Drop {
                root: Root::Value(g),
                path: vec![],
                glue: DropGlue::Direct(d_gdg),
            },
            O,
        );
        eb.terminate(b_unwind, RTerm::Throw(None));
        eb.effect(
            b_after_inv,
            OpKind::Drop {
                root: Root::Value(g),
                path: vec![],
                glue: DropGlue::Direct(d_gdg),
            },
            O,
        );
        eb.terminate(b_after_inv, RTerm::Return(None));
    } else {
        // Assert false condition is irrelevant to abort-mode, only poisons when `can_poison`.
        let ctrue = eb.op(
            b_ok,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W8,
            }),
            bool_ty,
            O,
        );
        eb.effect(
            b_ok,
            OpKind::Assert {
                cond: ctrue,
                expected: true,
                msg: RAssertMessage::DivisionByZero(c1),
                track_caller: CallerLocation::None,
            },
            O,
        );
        eb.effect(
            b_ok,
            OpKind::Drop {
                root: Root::Value(g),
                path: vec![],
                glue: DropGlue::Direct(d_gdg),
            },
            O,
        );
        eb.terminate(b_ok, RTerm::Return(None));
    }

    // Virtual method body: pure by default, or re-enters `rw_write` when `virtual_conflicts`.
    let vm_sig = mk_sig(vec![cell_ref], i32_ty, false);
    let mut vmb = FuncBuilder::new(d_vmethod.item, vm_sig.clone());
    let vb0 = FuncBuilder::ENTRY;
    let vm_arg = vmb.param(cell_ref, O);
    if virtual_conflicts {
        let r2 = vmb.op(
            vb0,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: d_write.item,
                    link_name: d_write.link_name,
                },
                args: vec![vm_arg],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::RwLockWrite),
            },
            lock_res_ty,
            O,
        );
        vmb.effect(
            vb0,
            OpKind::Drop {
                root: Root::Value(r2),
                path: vec![],
                glue: DropGlue::Direct(d_res_dg),
            },
            O,
        );
    }
    let c0 = vmb.op(
        vb0,
        OpKind::Const(ConstTree::Scalar {
            bits: 0,
            width: IntWidth::W32,
        }),
        i32_ty,
        O,
    );
    vmb.terminate(vb0, RTerm::Return(Some(c0)));

    let mt_sig = mk_sig(vec![], unit, false);
    let mut mtb = FuncBuilder::new(d_may_throw.item, mt_sig.clone());
    mtb.terminate(FuncBuilder::ENTRY, RTerm::Return(None));

    let uf_sig = mk_sig(vec![poison_ty], unit, false);
    let mut ufb = FuncBuilder::new(d_unwrap_fail.item, uf_sig.clone());
    let _uf_arg = ufb.param(poison_ty, O);
    ufb.terminate(FuncBuilder::ENTRY, RTerm::Unreachable);

    let vtable_item = LinkItem {
        name: JsName::new("vt_dyn".to_owned()),
        kind: ItemKind::Vtable,
        js: String::new(),
        refs: BTreeSet::from([JsName::new("trait_method".to_owned())]),
        zombies: Vec::new(),
        linkage: ItemLinkage::internal(),
        debug_path: "vt_dyn".to_owned(),
        crate_name: "test".to_owned(),
        synthesized: None,
        map: Default::default(),
        dts: None,
        optimization: Default::default(),
        allocator_provider: AllocatorProvider::Default,
        jir: crate::item::LinkJir::from_decoded(
            crate::jir::summary::ItemSummary::synthetic_available(
                JsName::from("vt_dyn"),
                Some(mk_item_id(109)),
            ),
            Body::Vtable(VtableBody {
                item: mk_item_id(109),
                concrete: i32_ty,
                trait_ref: Some(trait_def),
                drop_in_place: None,
                size: 4,
                align: std::num::NonZeroU64::new(4).unwrap(),
                methods: vec![VtableMethod::Method(d_vmethod)],
            }),
            crate::jir::origin::OriginTable::empty(mires_object::jir::StrId(0)),
            std::sync::Arc::new(interns.clone()),
        ),
    };

    let items = vec![
        mk_item(
            "entry",
            1,
            &interns,
            BodySemantic::Ordinary,
            entry_sig,
            vec![
                "rw_new",
                "rw_write",
                "rw_wguard_deref_mut",
                "rw_wguard_dg",
                "rw_res_dg",
                "vt_dyn",
                "may_throw",
                "unwrap_failed",
            ],
            true,
        ),
        mk_item(
            "rw_new",
            101,
            &interns,
            BodySemantic::Standard(StandardOperation::RwLockNew),
            mk_sig(vec![i32_ty], cell_ty, false),
            vec![],
            false,
        ),
        mk_item(
            "rw_write",
            102,
            &interns,
            BodySemantic::Standard(StandardOperation::RwLockWrite),
            mk_sig(vec![cell_ref], lock_res_ty, false),
            vec![],
            false,
        ),
        mk_item(
            "rw_wguard_deref_mut",
            103,
            &interns,
            BodySemantic::Standard(StandardOperation::RwLockWriteGuardDerefMut),
            mk_sig(vec![guard_mut_ref], i32_mut_ref, false),
            vec![],
            false,
        ),
        mk_item(
            "rw_wguard_dg",
            104,
            &interns,
            BodySemantic::DropGlue {
                ty: guard_ty,
                loop_bound: DropGlueLoop::General,
            },
            mk_sig(vec![guard_mut_ref], unit, false),
            vec![],
            false,
        ),
        mk_item(
            "rw_res_dg",
            105,
            &interns,
            BodySemantic::DropGlue {
                ty: lock_res_ty,
                loop_bound: DropGlueLoop::General,
            },
            mk_sig(vec![lock_res_ty], unit, false),
            vec![],
            false,
        ),
        mk_item(
            "trait_method",
            106,
            &interns,
            BodySemantic::Ordinary,
            vm_sig,
            if virtual_conflicts {
                vec!["rw_write", "rw_res_dg"]
            } else {
                vec![]
            },
            false,
        ),
        mk_item(
            "may_throw",
            107,
            &interns,
            BodySemantic::Ordinary,
            mt_sig,
            vec![],
            false,
        ),
        mk_item(
            "unwrap_failed",
            108,
            &interns,
            BodySemantic::Ordinary,
            uf_sig,
            vec![],
            false,
        ),
        vtable_item,
    ];

    let mut table = BTreeMap::new();
    let mut live = BTreeSet::new();
    for item in items {
        live.insert(item.name.clone());
        table.insert(item.name.clone(), item);
    }
    let mut funcs: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::new();
    funcs.insert(JsName::new("entry".to_owned()), Ok(eb.finish()));
    funcs.insert(JsName::new("trait_method".to_owned()), Ok(vmb.finish()));
    funcs.insert(JsName::new("may_throw".to_owned()), Ok(mtb.finish()));
    funcs.insert(JsName::new("unwrap_failed".to_owned()), Ok(ufb.finish()));

    let opts = Opts::for_profile(mires_object::opts::Profile::ReleaseSpeed);
    let drop_glue = DropGlueIndex::default();
    let heap = HeapPlan::default();
    let cx = ReprCx {
        opts: &opts,
        drop_glue: &drop_glue,
        heap: &heap,
    };
    let mut outcome = ReprOutcome::default();
    plan_and_commit(&table, &funcs, &live, &cx, default_allocator, &mut outcome);
    outcome
}

#[test]
fn rwlock_cell_form_handles_errbox_direct_guard_virtual_dispatch_and_poisoning() {
    // 1. panic=abort (`can_poison = false`), pure virtual call, dead `Err` arm -> COMMITS!
    let ok = run_rwlock_scenario(RwLockCase::AbortClean);
    assert!(
        ok.committed_rc_cell_types.contains(&TypeId(10)),
        "non-overlapping panic=abort RwLock with pure virtual call must commit to cell_form"
    );
    assert_eq!(
        ok.rc_cell_ops
            .get("rw_write")
            .and_then(|op| op.lock_ok_repr),
        Some(LockOkRepr::Bare),
        "ErrBox LockResult must lower with LockOkRepr::Bare"
    );
    assert_eq!(
        ok.rc_cell_ops
            .get("rw_wguard_deref_mut")
            .map(|op| op.guard_direct),
        Some(true),
        "peeled panic=abort RwLockWriteGuard must record guard_direct = true"
    );
    assert!(
        ok.noop_drop_glues.contains("rw_wguard_dg") && ok.noop_drop_glues.contains("rw_res_dg"),
        "both guard and LockResult drop glues must be marked no-op"
    );

    // 1b. Default-allocator `__rust_alloc` while write guard is live + dangling/null/ZST casts
    //     + dead-arm by-value `PoisonError` to `unwrap_failed` -> COMMITS!
    let alloc_ok = run_rwlock_scenario(RwLockCase::AbortWithAllocAndCasts);
    assert!(
        alloc_ok.committed_rc_cell_types.contains(&TypeId(10)),
        "default_allocator __rust_alloc and harmless container pointer casts must commit"
    );

    // 1c. Custom global allocator (`default_allocator = false`) calling `__rust_alloc` while
    //     write guard is live -> FAILS CLOSED!
    let custom_alloc = run_rwlock_scenario(RwLockCase::CustomAllocConflict);
    assert!(
        !custom_alloc.committed_rc_cell_types.contains(&TypeId(10)),
        "custom global allocator call while guard is live must fail closed"
    );

    // 1d. Casting `*const ()` back to `*mut Container` -> FAILS CLOSED!
    let bad_zst = run_rwlock_scenario(RwLockCase::BadZstRoundtrip);
    assert!(
        !bad_zst.committed_rc_cell_types.contains(&TypeId(10)),
        "casting *const () back to concrete pointer must fail closed"
    );

    // 1e. Structural `CoerceUnsized` on a container holding the cell -> FAILS CLOSED!
    let unsized_res = run_rwlock_scenario(RwLockCase::UnsizedCellCoercion);
    assert!(
        !unsized_res.committed_rc_cell_types.contains(&TypeId(10)),
        "structural PointerCoercion mentioning a cell must fail closed"
    );

    // 2. Virtual call whose live vtable re-enters `rw_write` -> FAILS CLOSED!
    let vconf = run_rwlock_scenario(RwLockCase::VirtualConflict);
    assert!(
        !vconf.committed_rc_cell_types.contains(&TypeId(10)),
        "virtual dispatch reaching rw_write while guard is live must fail closed"
    );

    // 3. Overlapping write lock -> FAILS CLOSED!
    let ovl = run_rwlock_scenario(RwLockCase::OverlappingWrite);
    assert!(
        !ovl.committed_rc_cell_types.contains(&TypeId(10)),
        "overlapping RwLock::write must fail closed"
    );

    // 4. panic=unwind (`can_poison = true`) with Assert while write guard is live -> FAILS CLOSED!
    let poison_assert = run_rwlock_scenario(RwLockCase::PoisonAssert);
    assert!(
        !poison_assert.committed_rc_cell_types.contains(&TypeId(10)),
        "poison-tracking RwLock with Assert while write guard is live must fail closed"
    );

    // 5. panic=unwind (`can_poison = true`) with Invoke while write guard is live -> FAILS CLOSED!
    let poison_invoke = run_rwlock_scenario(RwLockCase::PoisonInvoke);
    assert!(
        !poison_invoke.committed_rc_cell_types.contains(&TypeId(10)),
        "poison-tracking RwLock with Invoke while write guard is live must fail closed"
    );
}

fn mk_unsized_desc(id: u128, kind: TypeKind, drop: DropKind) -> TypeDescriptor {
    let tid = TypeId(id);
    TypeDescriptor {
        id: tid,
        name: None,
        kind,
        layout: LayoutFacts::unknown(false).with_drop(drop),
        js: JsFacts {
            is_indirect: true,
            ..JsFacts::plain(tid)
        },
    }
}

fn mk_vec_ty(interns: &mut Interns, id: u128, elem: TypeId) -> TypeId {
    let d = mk_desc(
        id,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: id as u64,
            },
            args: vec![elem],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: mires_object::jir::StrId(0),
                fields: IndexVec::new(),
                meta: StructMeta {
                    candidate: StructCandidate::Vec(HeapAllocator::Global),
                    ..StructMeta::default()
                },
            },
        },
        12,
        true,
        DropKind::Own,
    );
    interns.types.insert(d);
    TypeId(id)
}

fn mk_box_ty(interns: &mut Interns, id: u128, payload: TypeId) -> TypeId {
    let d = mk_desc(
        id,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: id as u64,
            },
            args: vec![payload],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: mires_object::jir::StrId(0),
                fields: IndexVec::new(),
                meta: StructMeta {
                    candidate: StructCandidate::Box(HeapAllocator::Global),
                    ..StructMeta::default()
                },
            },
        },
        8,
        false,
        DropKind::Own,
    );
    interns.types.insert(d);
    TypeId(id)
}

fn mk_string_ty(interns: &mut Interns, id: u128) -> TypeId {
    let d = mk_desc(
        id,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: id as u64,
            },
            args: vec![],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: mires_object::jir::StrId(0),
                fields: IndexVec::new(),
                meta: StructMeta {
                    candidate: StructCandidate::String,
                    ..StructMeta::default()
                },
            },
        },
        12,
        true,
        DropKind::Own,
    );
    interns.types.insert(d);
    TypeId(id)
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "covers unsized Rc<[u16]> and Rc<str> ops, fat_str/native_vec gating, and indirect slice rejection"
)]
fn rcfree_unsized_slice_and_str_ops_and_indirect_slice_rejection() {
    let mut interns = Interns::new();
    let unit = TypeId(1);
    let bool_ty = TypeId(2);
    let u16_ty = TypeId(3);
    let slice_u16 = TypeId(4);
    let slice_u16_ref = TypeId(5);
    let str_ty = TypeId(6);
    let str_ref = TypeId(7);
    let indirect_ty = TypeId(8);
    let slice_ind = TypeId(9);
    let slice_ind_ref = TypeId(10);

    interns.types.insert(mk_desc(
        1,
        TypeKind::Tuple(vec![]),
        0,
        false,
        DropKind::None,
    ));
    interns
        .types
        .insert(mk_desc(2, TypeKind::Bool, 1, false, DropKind::None));
    interns.types.insert(mk_desc(
        3,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W16,
        },
        2,
        false,
        DropKind::None,
    ));
    interns
        .types
        .insert(mk_unsized_desc(4, TypeKind::Slice(u16_ty), DropKind::None));
    let mut s_ref = mk_desc(
        5,
        TypeKind::Reference {
            pointee: slice_u16,
            mutable: false,
        },
        8,
        false,
        DropKind::None,
    );
    s_ref.js.shape = JsShape::Pointer(PointerForm::FatSlice);
    interns.types.insert(s_ref);

    interns
        .types
        .insert(mk_unsized_desc(6, TypeKind::Str, DropKind::None));
    interns.types.insert(mk_desc(
        7,
        TypeKind::Reference {
            pointee: str_ty,
            mutable: false,
        },
        8,
        false,
        DropKind::None,
    ));

    interns.types.insert(mk_desc(
        8,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 3,
                local_hash: 8,
            },
            args: vec![],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: mires_object::jir::StrId(0),
                fields: IndexVec::new(),
                meta: StructMeta::default(),
            },
        },
        8,
        true,
        DropKind::None,
    ));
    interns.types.insert(mk_unsized_desc(
        9,
        TypeKind::Slice(indirect_ty),
        DropKind::None,
    ));
    let mut ind_ref = mk_desc(
        10,
        TypeKind::Reference {
            pointee: slice_ind,
            mutable: false,
        },
        8,
        false,
        DropKind::None,
    );
    ind_ref.js.shape = JsShape::Pointer(PointerForm::FatSlice);
    interns.types.insert(ind_ref);

    let vec_u16 = mk_vec_ty(&mut interns, 11, u16_ty);
    let string_ty = mk_string_ty(&mut interns, 12);
    let box_str = mk_box_ty(&mut interns, 13, str_ty);

    let rc_u16 = mk_rc_ty(&mut interns, 20, slice_u16);
    let rc_u16_ref = mk_ref(&mut interns, 21, rc_u16, false);
    let rc_u16_mut = mk_ref(&mut interns, 22, rc_u16, true);

    let rc_str = mk_rc_ty(&mut interns, 30, str_ty);
    let rc_str_ref = mk_ref(&mut interns, 31, rc_str, false);
    let rc_str_mut = mk_ref(&mut interns, 32, rc_str, true);

    let rc_ind = mk_rc_ty(&mut interns, 40, slice_ind);
    let rc_ind_ref = mk_ref(&mut interns, 41, rc_ind, false);
    let rc_ind_mut = mk_ref(&mut interns, 42, rc_ind, true);

    // Build `entry` calling all ops on `Rc<[u16]>`, `Rc<str>`, and `Rc<[Indirect]>`.
    let r_from_vec = mk_direct_ref(&mut interns, "rc_u16_from_vec", 101);
    let r_from_slice = mk_direct_ref(&mut interns, "rc_u16_from_slice", 102);
    let r_u16_clone = mk_direct_ref(&mut interns, "rc_u16_clone", 103);
    let r_u16_deref = mk_direct_ref(&mut interns, "rc_u16_deref", 104);
    let r_u16_same = mk_direct_ref(&mut interns, "rc_u16_same_alloc", 105);
    let r_u16_drop = mk_direct_ref(&mut interns, "rc_u16_drop", 106);
    let r_u16_dg = mk_direct_ref(&mut interns, "rc_u16_dg", 107);

    let r_from_str = mk_direct_ref(&mut interns, "rc_str_from_str", 201);
    let r_from_string = mk_direct_ref(&mut interns, "rc_str_from_string", 202);
    let r_from_box = mk_direct_ref(&mut interns, "rc_str_from_box", 203);
    let r_str_same = mk_direct_ref(&mut interns, "rc_str_same_alloc", 204);
    let r_str_dg = mk_direct_ref(&mut interns, "rc_str_dg", 205);

    let r_ind_clone = mk_direct_ref(&mut interns, "rc_ind_clone", 301);
    let r_ind_copy = mk_direct_ref(&mut interns, "rc_ind_from_slice", 302);
    let r_ind_dg = mk_direct_ref(&mut interns, "rc_ind_dg", 303);

    let entry_sig = mk_sig(
        vec![
            vec_u16,
            slice_u16_ref,
            str_ref,
            string_ty,
            box_str,
            slice_ind_ref,
        ],
        bool_ty,
        false,
    );
    let mut eb = FuncBuilder::new(mk_item_id(1), entry_sig.clone());
    let p_vec = eb.param(vec_u16, O);
    let p_sl = eb.param(slice_u16_ref, O);
    let p_str = eb.param(str_ref, O);
    let p_string = eb.param(string_ty, O);
    let p_box = eb.param(box_str, O);
    let p_ind_sl = eb.param(slice_ind_ref, O);

    let a = eb.op(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: r_from_vec.item,
                link_name: r_from_vec.link_name,
            },
            args: vec![p_vec],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Standard(StandardOperation::RcFromVec),
        },
        rc_u16,
        O,
    );
    let b = eb.op(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: r_from_slice.item,
                link_name: r_from_slice.link_name,
            },
            args: vec![p_sl],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Standard(StandardOperation::RcFromSliceCopy),
        },
        rc_u16,
        O,
    );
    let ra = eb.op(
        FuncBuilder::ENTRY,
        OpKind::BorrowView {
            root: Root::Value(a),
            path: vec![],
            mutable: false,
        },
        rc_u16_ref,
        O,
    );
    let rb = eb.op(
        FuncBuilder::ENTRY,
        OpKind::BorrowView {
            root: Root::Value(b),
            path: vec![],
            mutable: false,
        },
        rc_u16_ref,
        O,
    );
    let _c = eb.op(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: r_u16_clone.item,
                link_name: r_u16_clone.link_name,
            },
            args: vec![ra],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Standard(StandardOperation::RcClone),
        },
        rc_u16,
        O,
    );
    let _d = eb.op(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: r_u16_deref.item,
                link_name: r_u16_deref.link_name,
            },
            args: vec![ra],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Standard(StandardOperation::RcDeref),
        },
        slice_u16_ref,
        O,
    );
    let same_u16 = eb.op(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: r_u16_same.item,
                link_name: r_u16_same.link_name,
            },
            args: vec![ra, rb],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Standard(StandardOperation::RcSameAlloc),
        },
        bool_ty,
        O,
    );
    let ma = eb.op(
        FuncBuilder::ENTRY,
        OpKind::BorrowView {
            root: Root::Value(a),
            path: vec![],
            mutable: true,
        },
        rc_u16_mut,
        O,
    );
    eb.effect(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: r_u16_drop.item,
                link_name: r_u16_drop.link_name,
            },
            args: vec![ma],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Standard(StandardOperation::RcDrop),
        },
        O,
    );
    eb.effect(
        FuncBuilder::ENTRY,
        OpKind::Drop {
            root: Root::Value(b),
            path: vec![],
            glue: DropGlue::Direct(r_u16_dg),
        },
        O,
    );

    let s1 = eb.op(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: r_from_str.item,
                link_name: r_from_str.link_name,
            },
            args: vec![p_str],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Standard(StandardOperation::RcFromStr),
        },
        rc_str,
        O,
    );
    let s2 = eb.op(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: r_from_string.item,
                link_name: r_from_string.link_name,
            },
            args: vec![p_string],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Standard(StandardOperation::RcFromString),
        },
        rc_str,
        O,
    );
    let _s3 = eb.op(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: r_from_box.item,
                link_name: r_from_box.link_name,
            },
            args: vec![p_box],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Standard(StandardOperation::RcFromBox),
        },
        rc_str,
        O,
    );
    let rs1 = eb.op(
        FuncBuilder::ENTRY,
        OpKind::BorrowView {
            root: Root::Value(s1),
            path: vec![],
            mutable: false,
        },
        rc_str_ref,
        O,
    );
    let rs2 = eb.op(
        FuncBuilder::ENTRY,
        OpKind::BorrowView {
            root: Root::Value(s2),
            path: vec![],
            mutable: false,
        },
        rc_str_ref,
        O,
    );
    let _same_str = eb.op(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: r_str_same.item,
                link_name: r_str_same.link_name,
            },
            args: vec![rs1, rs2],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Standard(StandardOperation::RcSameAlloc),
        },
        bool_ty,
        O,
    );
    eb.effect(
        FuncBuilder::ENTRY,
        OpKind::Drop {
            root: Root::Value(s1),
            path: vec![],
            glue: DropGlue::Direct(r_str_dg),
        },
        O,
    );

    let ind_v = eb.op(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: r_ind_copy.item,
                link_name: r_ind_copy.link_name,
            },
            args: vec![p_ind_sl],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Standard(StandardOperation::RcFromSliceCopy),
        },
        rc_ind,
        O,
    );
    let ind_r = eb.op(
        FuncBuilder::ENTRY,
        OpKind::BorrowView {
            root: Root::Value(ind_v),
            path: vec![],
            mutable: false,
        },
        rc_ind_ref,
        O,
    );
    let _ind_c = eb.op(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: r_ind_clone.item,
                link_name: r_ind_clone.link_name,
            },
            args: vec![ind_r],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Standard(StandardOperation::RcClone),
        },
        rc_ind,
        O,
    );
    eb.effect(
        FuncBuilder::ENTRY,
        OpKind::Drop {
            root: Root::Value(ind_v),
            path: vec![],
            glue: DropGlue::Direct(r_ind_dg),
        },
        O,
    );
    eb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(same_u16)));

    let items = vec![
        mk_item(
            "entry",
            1,
            &interns,
            BodySemantic::Ordinary,
            entry_sig,
            vec![
                "rc_u16_from_vec",
                "rc_u16_from_slice",
                "rc_u16_clone",
                "rc_u16_deref",
                "rc_u16_same_alloc",
                "rc_u16_drop",
                "rc_u16_dg",
                "rc_str_from_str",
                "rc_str_from_string",
                "rc_str_from_box",
                "rc_str_same_alloc",
                "rc_str_dg",
                "rc_ind_clone",
                "rc_ind_from_slice",
                "rc_ind_dg",
            ],
            true,
        ),
        mk_item(
            "rc_u16_from_vec",
            101,
            &interns,
            BodySemantic::Standard(StandardOperation::RcFromVec),
            mk_sig(vec![vec_u16], rc_u16, false),
            vec![],
            false,
        ),
        mk_item(
            "rc_u16_from_slice",
            102,
            &interns,
            BodySemantic::Standard(StandardOperation::RcFromSliceCopy),
            mk_sig(vec![slice_u16_ref], rc_u16, false),
            vec![],
            false,
        ),
        mk_item(
            "rc_u16_clone",
            103,
            &interns,
            BodySemantic::Standard(StandardOperation::RcClone),
            mk_sig(vec![rc_u16_ref], rc_u16, false),
            vec![],
            false,
        ),
        mk_item(
            "rc_u16_deref",
            104,
            &interns,
            BodySemantic::Standard(StandardOperation::RcDeref),
            mk_sig(vec![rc_u16_ref], slice_u16_ref, false),
            vec![],
            false,
        ),
        mk_item(
            "rc_u16_same_alloc",
            105,
            &interns,
            BodySemantic::Standard(StandardOperation::RcSameAlloc),
            mk_sig(vec![rc_u16_ref, rc_u16_ref], bool_ty, false),
            vec![],
            false,
        ),
        mk_item(
            "rc_u16_drop",
            106,
            &interns,
            BodySemantic::Standard(StandardOperation::RcDrop),
            mk_sig(vec![rc_u16_mut], unit, false),
            vec![],
            false,
        ),
        mk_item(
            "rc_u16_dg",
            107,
            &interns,
            BodySemantic::DropGlue {
                ty: rc_u16,
                loop_bound: DropGlueLoop::General,
            },
            mk_sig(vec![rc_u16_mut], unit, false),
            vec![],
            false,
        ),
        mk_item(
            "rc_str_from_str",
            201,
            &interns,
            BodySemantic::Standard(StandardOperation::RcFromStr),
            mk_sig(vec![str_ref], rc_str, false),
            vec![],
            false,
        ),
        mk_item(
            "rc_str_from_string",
            202,
            &interns,
            BodySemantic::Standard(StandardOperation::RcFromString),
            mk_sig(vec![string_ty], rc_str, false),
            vec![],
            false,
        ),
        mk_item(
            "rc_str_from_box",
            203,
            &interns,
            BodySemantic::Standard(StandardOperation::RcFromBox),
            mk_sig(vec![box_str], rc_str, false),
            vec![],
            false,
        ),
        mk_item(
            "rc_str_same_alloc",
            204,
            &interns,
            BodySemantic::Standard(StandardOperation::RcSameAlloc),
            mk_sig(vec![rc_str_ref, rc_str_ref], bool_ty, false),
            vec![],
            false,
        ),
        mk_item(
            "rc_str_dg",
            205,
            &interns,
            BodySemantic::DropGlue {
                ty: rc_str,
                loop_bound: DropGlueLoop::General,
            },
            mk_sig(vec![rc_str_mut], unit, false),
            vec![],
            false,
        ),
        // Notice `rc_ind_clone` appears BEFORE `rc_ind_from_slice` in discovery order:
        // `RcFromSliceCopy` must still decline `rc_ind` cleanly without overwriting.
        mk_item(
            "rc_ind_clone",
            301,
            &interns,
            BodySemantic::Standard(StandardOperation::RcClone),
            mk_sig(vec![rc_ind_ref], rc_ind, false),
            vec![],
            false,
        ),
        mk_item(
            "rc_ind_from_slice",
            302,
            &interns,
            BodySemantic::Standard(StandardOperation::RcFromSliceCopy),
            mk_sig(vec![slice_ind_ref], rc_ind, false),
            vec![],
            false,
        ),
        mk_item(
            "rc_ind_dg",
            303,
            &interns,
            BodySemantic::DropGlue {
                ty: rc_ind,
                loop_bound: DropGlueLoop::General,
            },
            mk_sig(vec![rc_ind_mut], unit, false),
            vec![],
            false,
        ),
    ];

    let mut table = BTreeMap::new();
    let mut live = BTreeSet::new();
    for item in items {
        live.insert(item.name.clone());
        table.insert(item.name.clone(), item);
    }
    let mut funcs: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::new();
    funcs.insert(JsName::new("entry".to_owned()), Ok(eb.finish()));

    let opts = Opts::for_profile(mires_object::opts::Profile::ReleaseSpeed);
    let drop_glue = DropGlueIndex::default();

    // 1. With native_vec + native_string + !fat_str: Rc<[u16]> and Rc<str> commit; Rc<[Indirect]> declines!
    let heap_ok = HeapPlan::default()
        .with_native_vec(true)
        .with_native_string(true)
        .with_fat_str(false);
    let cx_ok = ReprCx {
        opts: &opts,
        drop_glue: &drop_glue,
        heap: &heap_ok,
    };
    let mut out_ok = ReprOutcome::default();
    plan_and_commit(&table, &funcs, &live, &cx_ok, true, &mut out_ok);
    assert!(
        out_ok.committed_rcfree_types.contains(&rc_u16),
        "Rc<[u16]> with FromVec/FromSliceCopy/SameAlloc must commit to rcfree"
    );
    assert!(
        out_ok.committed_rcfree_types.contains(&rc_str),
        "Rc<str> with FromStr/FromString/FromBox/SameAlloc must commit to rcfree"
    );
    assert!(
        !out_ok.committed_rcfree_types.contains(&rc_ind),
        "Rc<[Indirect]> with RcFromSliceCopy must decline rcfree"
    );
    assert!(out_ok.noop_drop_glues.contains("rc_u16_drop"));
    assert!(out_ok.noop_drop_glues.contains("rc_u16_dg"));
    assert!(out_ok.noop_drop_glues.contains("rc_str_dg"));
    assert_eq!(
        out_ok
            .rc_cell_ops
            .get("rc_u16_from_slice")
            .and_then(|op| op.rc_payload),
        Some(RcPayloadKind::Slice {
            elem_ty: u16_ty,
            elem_zst: false,
            elem_align: 2,
            elem_indirect: false,
            elem_ta: Some(TypedArrayKind::U16),
            elem_utf16_str: false,
        })
    );
    let copy_js: String = out_ok.bodies["rc_u16_from_slice"]
        .statements
        .iter()
        .map(jsast::stmt_to_string)
        .collect();
    assert!(
        copy_js.contains("Uint16Array") && copy_js.contains("=== 0"),
        "RcFromSliceCopy for u16 must check empty slice and copy into Uint16Array: {copy_js}"
    );
    let box_str_js: String = out_ok.bodies["rc_str_from_box"]
        .statements
        .iter()
        .map(jsast::stmt_to_string)
        .collect();
    assert!(
        box_str_js.contains("bstr_of"),
        "RcFromBox(Box<str>) must use __rt.bstr_of: {box_str_js}"
    );

    // 2. Under fat_str = true: Rc<str> declines cleanly while Rc<[u16]> still commits.
    let heap_fat = HeapPlan::default()
        .with_native_vec(true)
        .with_native_string(true)
        .with_fat_str(true);
    let cx_fat = ReprCx {
        opts: &opts,
        drop_glue: &drop_glue,
        heap: &heap_fat,
    };
    let mut out_fat = ReprOutcome::default();
    plan_and_commit(&table, &funcs, &live, &cx_fat, true, &mut out_fat);
    assert!(out_fat.committed_rcfree_types.contains(&rc_u16));
    assert!(!out_fat.committed_rcfree_types.contains(&rc_str));

    // 3. Under native_vec_enabled = false: Rc<[u16]> (using RcFromVec) declines cleanly.
    let heap_no_vec = HeapPlan::default()
        .with_native_vec(false)
        .with_native_string(true)
        .with_fat_str(false);
    let cx_no_vec = ReprCx {
        opts: &opts,
        drop_glue: &drop_glue,
        heap: &heap_no_vec,
    };
    let mut out_no_vec = ReprOutcome::default();
    plan_and_commit(&table, &funcs, &live, &cx_no_vec, true, &mut out_no_vec);
    assert!(!out_no_vec.committed_rcfree_types.contains(&rc_u16));
    assert!(out_no_vec.committed_rcfree_types.contains(&rc_str));
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "covers HashMap/HashSet/BTreeMap/BTreeSet drop-free positive, fail-closed, and end-to-end rcfree commit cases"
)]
fn payload_is_drop_free_and_rcfree_map_collections() {
    let mut interns = Interns::default();
    let unit = TypeId(1);
    let u32_ty = TypeId(2);
    let str_ty = TypeId(3);
    let rs_ty = TypeId(4);
    let custom_drop = TypeId(5);
    let drop_hasher = TypeId(6);
    let hm_ok = TypeId(7); // StdHashMap<u32, String, RandomState> (has_own_drop=true)
    let hm_mires_std = TypeId(8); // StdHashMap<u32, String, RandomState> (has_own_drop=false, Vec-backed)
    let hm_custom_val = TypeId(9); // StdHashMap<u32, CustomDrop, RandomState>
    let hm_custom_hash = TypeId(10); // StdHashMap<u32, u32, DropHasher>
    let hs_ok = TypeId(11); // StdHashSet<String, RandomState>
    let hs_custom = TypeId(12); // StdHashSet<CustomDrop, RandomState>
    let bt_ok = TypeId(13); // BTreeMap<u32, String, Global>
    let bt_custom_val = TypeId(14); // BTreeMap<u32, CustomDrop, Global>
    let bt_custom_alloc = TypeId(15); // BTreeMap<u32, u32, CustomAlloc>
    let bts_ok = TypeId(16); // BTreeSet<String, Global> wrapping BTreeMap<String, (), Global>
    let bt_set_inner = TypeId(17); // BTreeMap<String, (), Global>
    let bts_custom = TypeId(18); // BTreeSet<CustomDrop, Global> (own drop)
    let host_hm_ok = TypeId(19); // HostHashMap<u32, String>
    let host_hs_ok = TypeId(20); // HostHashSet<String>
    let drop_wrap_hm = TypeId(21); // #[repr(transparent)] struct DropWrap(HashMap<u32, String>) with Drop
    let vec_u8 = TypeId(22);
    let rc_hm_ok = TypeId(23);
    let rc_hm_ok_mut = TypeId(24);
    let rc_hm_ok_ref = TypeId(25);
    let rc_hm_bad = TypeId(26);
    let rc_hm_bad_mut = TypeId(27);
    let rc_hm_bad_ref = TypeId(28);
    let hm_ok_ref = TypeId(29);
    let hm_bad_ref = TypeId(30);

    let n_str = interns.intern_str("String");
    let n_rs = interns.intern_str("RandomState");
    let n_cd = interns.intern_str("CustomDrop");
    let n_dh = interns.intern_str("DropHasher");
    let n_hm = interns.intern_str("HashMap");
    let n_hs = interns.intern_str("HashSet");
    let n_bt = interns.intern_str("BTreeMap");
    let n_bts = interns.intern_str("BTreeSet");
    let n_wrap = interns.intern_str("DropWrap");
    let n_vec = interns.intern_str("Vec");
    let n_rc = interns.intern_str("Rc");
    let f_map = interns.intern_str("map");
    let f_ctrl = interns.intern_str("ctrl");

    interns.types.insert(mk_desc(
        1,
        TypeKind::Tuple(vec![]),
        0,
        false,
        DropKind::None,
    ));
    interns.types.insert(mk_desc(
        2,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        4,
        false,
        DropKind::None,
    ));
    let d_str = mk_desc(
        3,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 3,
            },
            args: vec![],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: n_str,
                fields: IndexVec::new(),
                meta: StructMeta {
                    candidate: StructCandidate::String,
                    ..StructMeta::default()
                },
            },
        },
        12,
        true,
        DropKind::Own,
    );
    interns.types.insert(d_str);
    interns.types.insert(mk_desc(
        4,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 3,
                local_hash: 4,
            },
            args: vec![],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: n_rs,
                fields: IndexVec::new(),
                meta: StructMeta::default(),
            },
        },
        16,
        false,
        DropKind::None,
    ));
    interns.types.insert(mk_desc(
        5,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 5,
            },
            args: vec![],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: n_cd,
                fields: IndexVec::new(),
                meta: StructMeta::default(),
            },
        },
        4,
        true,
        DropKind::Own,
    ));
    interns.types.insert(mk_desc(
        6,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 6,
            },
            args: vec![],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: n_dh,
                fields: IndexVec::new(),
                meta: StructMeta::default(),
            },
        },
        4,
        true,
        DropKind::Own,
    ));
    let d_vec = mk_desc(
        22,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 22,
            },
            args: vec![u32_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: n_vec,
                fields: IndexVec::new(),
                meta: StructMeta {
                    candidate: StructCandidate::Vec(HeapAllocator::Global),
                    ..StructMeta::default()
                },
            },
        },
        12,
        true,
        DropKind::Own,
    );
    interns.types.insert(d_vec);

    let insert_map = |interns: &mut Interns,
                      id: u128,
                      name: mires_object::jir::StrId,
                      args: Vec<TypeId>,
                      fields: Vec<FieldDescriptor>,
                      drop: DropKind,
                      bk: StructBoundaryKind,
                      cand: StructCandidate| {
        let d = mk_desc(
            id,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 3,
                    local_hash: id as u64,
                },
                args,
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name,
                    fields: IndexVec::from(fields),
                    meta: StructMeta {
                        boundary_kind: bk,
                        candidate: cand,
                        ..StructMeta::default()
                    },
                },
            },
            24,
            true,
            drop,
        );
        interns.types.insert(d);
    };

    insert_map(
        &mut interns,
        7,
        n_hm,
        vec![u32_ty, str_ty, rs_ty],
        vec![],
        DropKind::Own,
        StructBoundaryKind::StdHashMap,
        StructCandidate::None,
    );
    insert_map(
        &mut interns,
        8,
        n_hm,
        vec![u32_ty, str_ty, rs_ty],
        vec![FieldDescriptor {
            key: FieldKey::Name(f_ctrl),
            ty: vec_u8,
            offset: 0,
        }],
        DropKind::Structural,
        StructBoundaryKind::StdHashMap,
        StructCandidate::None,
    );
    insert_map(
        &mut interns,
        9,
        n_hm,
        vec![u32_ty, custom_drop, rs_ty],
        vec![],
        DropKind::Own,
        StructBoundaryKind::StdHashMap,
        StructCandidate::None,
    );
    insert_map(
        &mut interns,
        10,
        n_hm,
        vec![u32_ty, u32_ty, drop_hasher],
        vec![],
        DropKind::Own,
        StructBoundaryKind::StdHashMap,
        StructCandidate::None,
    );
    insert_map(
        &mut interns,
        11,
        n_hs,
        vec![str_ty, rs_ty],
        vec![],
        DropKind::Own,
        StructBoundaryKind::StdHashSet,
        StructCandidate::None,
    );
    insert_map(
        &mut interns,
        12,
        n_hs,
        vec![custom_drop, rs_ty],
        vec![],
        DropKind::Own,
        StructBoundaryKind::StdHashSet,
        StructCandidate::None,
    );
    insert_map(
        &mut interns,
        13,
        n_bt,
        vec![u32_ty, str_ty],
        vec![],
        DropKind::Own,
        StructBoundaryKind::BTreeMap(HeapAllocator::Global),
        StructCandidate::BTreeMap(HeapAllocator::Global),
    );
    insert_map(
        &mut interns,
        14,
        n_bt,
        vec![u32_ty, custom_drop],
        vec![],
        DropKind::Own,
        StructBoundaryKind::BTreeMap(HeapAllocator::Global),
        StructCandidate::BTreeMap(HeapAllocator::Global),
    );
    insert_map(
        &mut interns,
        15,
        n_bt,
        vec![u32_ty, u32_ty],
        vec![],
        DropKind::Own,
        StructBoundaryKind::BTreeMap(HeapAllocator::Custom),
        StructCandidate::BTreeMap(HeapAllocator::Custom),
    );
    insert_map(
        &mut interns,
        17,
        n_bt,
        vec![str_ty, unit],
        vec![],
        DropKind::Own,
        StructBoundaryKind::BTreeMap(HeapAllocator::Global),
        StructCandidate::BTreeMap(HeapAllocator::Global),
    );
    insert_map(
        &mut interns,
        16,
        n_bts,
        vec![str_ty],
        vec![FieldDescriptor {
            key: FieldKey::Name(f_map),
            ty: bt_set_inner,
            offset: 0,
        }],
        DropKind::Structural,
        StructBoundaryKind::BTreeSet,
        StructCandidate::None,
    );
    insert_map(
        &mut interns,
        18,
        n_bts,
        vec![custom_drop],
        vec![],
        DropKind::Own,
        StructBoundaryKind::BTreeSet,
        StructCandidate::None,
    );
    insert_map(
        &mut interns,
        19,
        n_hm,
        vec![u32_ty, str_ty],
        vec![],
        DropKind::Own,
        StructBoundaryKind::HostHashMap,
        StructCandidate::None,
    );
    insert_map(
        &mut interns,
        20,
        n_hs,
        vec![str_ty],
        vec![],
        DropKind::Own,
        StructBoundaryKind::HostHashSet,
        StructCandidate::None,
    );
    // Transparent user wrapper with its own `impl Drop` around `HashMap<u32, String>`.
    let mut d_wrap = mk_desc(
        21,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 21,
            },
            args: vec![],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: n_wrap,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Index(0),
                    ty: hm_ok,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
        },
        24,
        true,
        DropKind::Own,
    );
    d_wrap.js.peeled = hm_ok;
    d_wrap.js.transparent = Some(mires_object::jir::types::TransparentField {
        field: FieldIdx(0),
        ty: hm_ok,
    });
    interns.types.insert(d_wrap);

    let empty_rc = BTreeSet::new();
    let empty_native = BTreeSet::new();
    let heap_clean =
        HeapPlan::default().with_raw_alloc_reach(crate::analysis::heap::RawAllocReach::None);

    // Direct drop-free unit checks under default allocator + clean heap.
    for (ty, label) in [
        (hm_ok, "StdHashMap<u32, String> (own drop)"),
        (
            hm_mires_std,
            "StdHashMap<u32, String> (mires-std Vec-backed)",
        ),
        (hs_ok, "StdHashSet<String>"),
        (bt_ok, "BTreeMap<u32, String, Global>"),
        (bts_ok, "BTreeSet<String, Global>"),
        (host_hm_ok, "HostHashMap<u32, String>"),
        (host_hs_ok, "HostHashSet<String>"),
    ] {
        assert!(
            payload_is_drop_free(
                &interns.types,
                ty,
                &empty_rc,
                &empty_native,
                true,
                &heap_clean
            ),
            "{label} must be drop-free"
        );
    }
    for (ty, label) in [
        (hm_custom_val, "StdHashMap<u32, CustomDrop>"),
        (hm_custom_hash, "StdHashMap<u32, u32, DropHasher>"),
        (hs_custom, "StdHashSet<CustomDrop>"),
        (bt_custom_val, "BTreeMap<u32, CustomDrop, Global>"),
        (bt_custom_alloc, "BTreeMap<u32, u32, CustomAlloc>"),
        (bts_custom, "BTreeSet<CustomDrop, Global>"),
        (drop_wrap_hm, "transparent DropWrap(HashMap)"),
    ] {
        assert!(
            !payload_is_drop_free(
                &interns.types,
                ty,
                &empty_rc,
                &empty_native,
                true,
                &heap_clean
            ),
            "{label} must fail closed (not drop-free)"
        );
    }

    // Under `non_rc_raw_alloc_reachable == true`, uncommitted maps fail closed while committed
    // native maps + native String pass.
    let heap_raw = HeapPlan::default()
        .with_raw_alloc_reach(crate::analysis::heap::RawAllocReach::General)
        .with_native_string(true);
    assert!(!payload_is_drop_free(
        &interns.types,
        hm_ok,
        &empty_rc,
        &empty_native,
        true,
        &heap_raw
    ));
    assert!(!payload_is_drop_free(
        &interns.types,
        hm_mires_std,
        &empty_rc,
        &empty_native,
        true,
        &heap_raw
    ));
    let committed = BTreeSet::from([hm_ok, hm_mires_std, bt_ok]);
    assert!(payload_is_drop_free(
        &interns.types,
        hm_ok,
        &empty_rc,
        &committed,
        true,
        &heap_raw
    ));
    assert!(payload_is_drop_free(
        &interns.types,
        hm_mires_std,
        &empty_rc,
        &committed,
        true,
        &heap_raw
    ));
    assert!(payload_is_drop_free(
        &interns.types,
        bt_ok,
        &empty_rc,
        &committed,
        true,
        &heap_raw
    ));

    // End-to-end `plan_and_commit`: `Rc<HashMap<u32, String>>` commits to `rcfree` while
    // `Rc<HashMap<u32, CustomDrop>>` declines fail-closed.
    let insert_rc = |interns: &mut Interns, id: u128, payload: TypeId| {
        let d = mk_desc(
            id,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: id as u64,
                },
                args: vec![payload],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: n_rc,
                    fields: IndexVec::new(),
                    meta: StructMeta {
                        candidate: StructCandidate::Rc(HeapAllocator::Global),
                        ..StructMeta::default()
                    },
                },
            },
            4,
            true,
            DropKind::Own,
        );
        interns.types.insert(d);
    };
    insert_rc(&mut interns, 23, hm_ok);
    let _ = mk_ref(&mut interns, 24, rc_hm_ok, true);
    let _ = mk_ref(&mut interns, 25, rc_hm_ok, false);
    insert_rc(&mut interns, 26, hm_custom_val);
    let _ = mk_ref(&mut interns, 27, rc_hm_bad, true);
    let _ = mk_ref(&mut interns, 28, rc_hm_bad, false);
    let _ = mk_ref(&mut interns, 29, hm_ok, false);
    let _ = mk_ref(&mut interns, 30, hm_custom_val, false);

    let entry_sig = mk_sig(vec![], unit, false);
    let mut eb = FuncBuilder::new(mk_item_id(1), entry_sig.clone());
    eb.terminate(FuncBuilder::ENTRY, RTerm::Return(None));

    let items = vec![
        mk_item(
            "entry",
            1,
            &interns,
            BodySemantic::Ordinary,
            entry_sig,
            vec![
                "rc_ok_new",
                "rc_ok_deref",
                "rc_ok_dg",
                "rc_bad_new",
                "rc_bad_deref",
                "rc_bad_dg",
            ],
            true,
        ),
        mk_item(
            "rc_ok_new",
            101,
            &interns,
            BodySemantic::Standard(StandardOperation::RcNew),
            mk_sig(vec![hm_ok], rc_hm_ok, false),
            vec![],
            false,
        ),
        mk_item(
            "rc_ok_deref",
            102,
            &interns,
            BodySemantic::Standard(StandardOperation::RcDeref),
            mk_sig(vec![rc_hm_ok_ref], hm_ok_ref, false),
            vec![],
            false,
        ),
        mk_item(
            "rc_ok_dg",
            103,
            &interns,
            BodySemantic::DropGlue {
                ty: rc_hm_ok,
                loop_bound: DropGlueLoop::General,
            },
            mk_sig(vec![rc_hm_ok_mut], unit, false),
            vec![],
            false,
        ),
        mk_item(
            "rc_bad_new",
            201,
            &interns,
            BodySemantic::Standard(StandardOperation::RcNew),
            mk_sig(vec![hm_custom_val], rc_hm_bad, false),
            vec![],
            false,
        ),
        mk_item(
            "rc_bad_deref",
            202,
            &interns,
            BodySemantic::Standard(StandardOperation::RcDeref),
            mk_sig(vec![rc_hm_bad_ref], hm_bad_ref, false),
            vec![],
            false,
        ),
        mk_item(
            "rc_bad_dg",
            203,
            &interns,
            BodySemantic::DropGlue {
                ty: rc_hm_bad,
                loop_bound: DropGlueLoop::General,
            },
            mk_sig(vec![rc_hm_bad_mut], unit, false),
            vec![],
            false,
        ),
    ];

    let mut table = BTreeMap::new();
    let mut live = BTreeSet::new();
    for item in items {
        live.insert(item.name.clone());
        table.insert(item.name.clone(), item);
    }
    let mut funcs: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::new();
    funcs.insert(JsName::new("entry".to_owned()), Ok(eb.finish()));

    let opts = Opts::for_profile(mires_object::opts::Profile::ReleaseSpeed);
    let drop_glue = DropGlueIndex::default();
    let cx = ReprCx {
        opts: &opts,
        drop_glue: &drop_glue,
        heap: &heap_clean,
    };
    let mut outcome = ReprOutcome::default();
    plan_and_commit(&table, &funcs, &live, &cx, true, &mut outcome);
    assert!(
        outcome.committed_rcfree_types.contains(&rc_hm_ok),
        "Rc<HashMap<u32, String>> must commit to rcfree"
    );
    assert!(
        outcome.noop_drop_glues.contains("rc_ok_dg"),
        "Rc<HashMap<u32, String>> drop glue must become a no-op"
    );
    assert!(
        !outcome.committed_rcfree_types.contains(&rc_hm_bad),
        "Rc<HashMap<u32, CustomDrop>> must fail closed and decline rcfree"
    );
}

#[test]
fn sig_guard_escape_disqualifies_closure_coroutine_and_pattern_captures() {
    let mut interns = Interns::new();
    let cell_ty = TypeId(10);
    let guard_ty = TypeId(11);
    let closure_ty = TypeId(20);
    let coro_closure_ty = TypeId(21);
    let coro_upvar_ty = TypeId(22);
    let coro_saved_ty = TypeId(23);
    let pattern_ty = TypeId(24);
    let s_key = interns.intern_str("$s0");

    let mk_def = |h: u64| DefinitionId {
        crate_id: 1,
        local_hash: h,
    };
    interns.types.insert(mk_desc(
        10,
        TypeKind::Adt {
            def: mk_def(10),
            args: vec![],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_key,
                fields: IndexVec::new(),
                meta: StructMeta::default(),
            },
        },
        4,
        true,
        DropKind::None,
    ));
    interns.types.insert(mk_desc(
        11,
        TypeKind::Adt {
            def: mk_def(11),
            args: vec![],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_key,
                fields: IndexVec::new(),
                meta: StructMeta::default(),
            },
        },
        4,
        true,
        DropKind::Own,
    ));
    interns.types.insert(mk_desc(
        20,
        TypeKind::Closure {
            def: mk_def(20),
            upvars: vec![guard_ty],
            fn_pointer_shim: None,
        },
        8,
        true,
        DropKind::Structural,
    ));
    interns.types.insert(mk_desc(
        21,
        TypeKind::CoroutineClosure {
            def: mk_def(21),
            upvars: vec![guard_ty],
        },
        8,
        true,
        DropKind::Structural,
    ));
    interns.types.insert(mk_desc(
        22,
        TypeKind::Coroutine(mires_object::jir::types::CoroutineDesc {
            def: mk_def(22),
            upvars: vec![guard_ty],
            saved_locals: IndexVec::new(),
            states: Vec::new(),
        }),
        8,
        true,
        DropKind::Structural,
    ));
    let mut saved_locals = IndexVec::new();
    saved_locals.push(mires_object::jir::types::SavedLocal {
        key: s_key,
        ty: guard_ty,
    });
    interns.types.insert(mk_desc(
        23,
        TypeKind::Coroutine(mires_object::jir::types::CoroutineDesc {
            def: mk_def(23),
            upvars: Vec::new(),
            saved_locals,
            states: Vec::new(),
        }),
        8,
        true,
        DropKind::Structural,
    ));
    interns.types.insert(mk_desc(
        24,
        TypeKind::Pattern(guard_ty),
        4,
        true,
        DropKind::Own,
    ));

    let discovery = Discovery {
        rc_candidates: BTreeMap::new(),
        cell_candidates: BTreeMap::new(),
        supported_rc_items: BTreeMap::new(),
        supported_cell_items: BTreeMap::new(),
        guard_to_cell: BTreeMap::from([(guard_ty, cell_ty)]),
        guard_result_to_cell: BTreeMap::new(),
        guard_err_to_cell: BTreeMap::new(),
    };
    let active_rc = BTreeSet::new();
    let active_cell = BTreeSet::from([cell_ty]);
    let view = ActivePlanView {
        discovery: &discovery,
        active_rc: &active_rc,
        active_cell: &active_cell,
    };

    for (label, root_ty) in [
        ("Closure upvar", closure_ty),
        ("CoroutineClosure upvar", coro_closure_ty),
        ("Coroutine upvar", coro_upvar_ty),
        ("Coroutine saved local", coro_saved_ty),
        ("Pattern base", pattern_ty),
    ] {
        let mut memo = RcCellTypeMemo::default();
        let mut disq_cell = BTreeSet::new();
        memo.collect_sig_guards(&interns.types, root_ty, view, false, &mut disq_cell);
        assert!(
            disq_cell.contains(&cell_ty),
            "{label} capturing a cell guard must disqualify cell_ty fail-closed"
        );
    }
}

#[test]
fn u8_ptr_only_flows_to_dealloc_rejects_set_field_escape() {
    let mut interns = Interns::new();
    let unit = TypeId(1);
    let u8_ty = TypeId(2);
    let ptr_u8 = TypeId(3);
    let holder_ty = TypeId(4);
    let s_f0 = interns.intern_str("p");
    interns.types.insert(mk_desc(
        1,
        TypeKind::Tuple(Vec::new()),
        0,
        false,
        DropKind::None,
    ));
    let mut u8_d = mk_desc(
        2,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W8,
        },
        1,
        false,
        DropKind::None,
    );
    u8_d.js.byte_element = true;
    interns.types.insert(u8_d);
    let mut ptr_d = mk_desc(
        3,
        TypeKind::RawPointer {
            pointee: u8_ty,
            mutable: true,
        },
        4,
        false,
        DropKind::None,
    );
    ptr_d.js.shape = JsShape::Pointer(PointerForm::Slot);
    interns.types.insert(ptr_d);
    interns.types.insert(mk_desc(
        4,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 4,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_f0,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Name(s_f0),
                    ty: ptr_u8,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
        },
        4,
        true,
        DropKind::None,
    ));

    let sig = mk_sig(vec![holder_ty, ptr_u8], unit, false);
    let mut b = FuncBuilder::new(mk_item_id(901), sig);
    let holder = b.param(holder_ty, O);
    let raw_ptr = b.param(ptr_u8, O);
    b.effect(
        FuncBuilder::ENTRY,
        OpKind::SetField {
            base: holder,
            variant: None,
            field: 0,
            v: raw_ptr,
        },
        O,
    );
    b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
    let func = b.finish();

    assert!(
        !u8_ptr_only_flows_to_dealloc(&func, &interns, Some(raw_ptr)),
        "storing tracked *mut u8 into a struct field via SetField must NOT count as dealloc-only"
    );
}
