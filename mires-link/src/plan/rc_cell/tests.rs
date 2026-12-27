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
            .and_then(|op| op.rc_payload.clone()),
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
    interns
        .types
        .insert(mk_desc(2, TypeKind::Bool, 1, false, DropKind::None));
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
        rc_str_ptr_eq_items: BTreeSet::new(),
        rc_as_ptr_items: BTreeSet::new(),
        guard_to_cell: BTreeMap::from([(guard_ty, cell_ty)]),
        guard_result_to_cell: BTreeMap::new(),
        guard_option_to_cell: BTreeMap::new(),
        guard_ref_option_to_cell: BTreeMap::new(),
        guard_both_result_to_cell: BTreeMap::new(),
        guard_mixed_result_to_cell: BTreeMap::new(),
        mixed_guard_result_drop_glues: BTreeMap::new(),
        guard_err_to_cell: BTreeMap::new(),
        authenticated_any_principals: BTreeSet::new(),
        local_noop_drop_dyn_graph: super::discover::LocalNoopDropDynGraph::default(),
        local_noop_drop_dyn: super::discover::LocalNoopDropDyn::default(),
        local_count_observed_rc: super::discover::LocalCountObservedRc::default(),
    };
    let active_rc = BTreeSet::new();
    let active_rc_counted = BTreeSet::new();
    let active_cell = BTreeSet::from([cell_ty]);
    let view = ActivePlanView {
        discovery: &discovery,
        active_rc: &active_rc,
        active_rc_counted: &active_rc_counted,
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

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "covers unique-identity Rc::ptr_eq commits and fail-closed declines across payload shapes"
)]
fn rc_ptr_eq_commits_unique_identity_sized_payloads_and_declines_shared_ones() {
    let mut interns = Interns::new();
    let unit = TypeId(1);
    let bool_ty = TypeId(2);
    let u32_ty = TypeId(3);
    let str_ty = TypeId(4);
    let slice_u32 = TypeId(5);
    let pair_ty = TypeId(6);
    let immut_enum_ty = TypeId(7);
    let mut_enum_ty = TypeId(8);
    let s_pair = interns.intern_str("Pair");
    let s_v0 = interns.intern_str("A");
    let s_v1 = interns.intern_str("B");
    let s_f0 = interns.intern_str("_0");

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
            width: IntWidth::W32,
        },
        4,
        false,
        DropKind::None,
    ));
    interns
        .types
        .insert(mk_unsized_desc(4, TypeKind::Str, DropKind::None));
    interns
        .types
        .insert(mk_unsized_desc(5, TypeKind::Slice(u32_ty), DropKind::None));
    interns.types.insert(mk_desc(
        6,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 600,
            },
            args: vec![],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_pair,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Name(s_f0),
                    ty: u32_ty,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
        },
        4,
        true,
        DropKind::None,
    ));

    let mk_enum = |id: u128, hash: u64, needs_clone: bool| {
        let mut d = mk_desc(
            id,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: hash,
                },
                args: vec![],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Enum {
                    variants: IndexVec::from(vec![
                        mires_object::jir::types::VariantDescriptor {
                            name: s_v0,
                            logical_discr: 0,
                            fields: IndexVec::new(),
                        },
                        mires_object::jir::types::VariantDescriptor {
                            name: s_v1,
                            logical_discr: 1,
                            fields: IndexVec::from(vec![FieldDescriptor {
                                key: FieldKey::Name(s_f0),
                                ty: u32_ty,
                                offset: 4,
                            }]),
                        },
                    ]),
                    tag_layout: mires_object::jir::types::EnumTagLayout::None,
                    result_ok_variant: None,
                    tag_key: None,
                    meta: EnumMeta::default(),
                },
            },
            8,
            true,
            DropKind::None,
        );
        d.js.needs_clone = needs_clone;
        d
    };
    interns.types.insert(mk_enum(7, 700, false));
    interns.types.insert(mk_enum(8, 800, true));

    let rc_u32 = mk_rc_ty(&mut interns, 10, u32_ty);
    let rc_u32_ref = mk_ref(&mut interns, 11, rc_u32, false);
    let rc_zst = mk_rc_ty(&mut interns, 12, unit);
    let rc_zst_ref = mk_ref(&mut interns, 13, rc_zst, false);
    let rc_pair = mk_rc_ty(&mut interns, 14, pair_ty);
    let rc_pair_ref = mk_ref(&mut interns, 15, rc_pair, false);
    let rc_mut_enum = mk_rc_ty(&mut interns, 16, mut_enum_ty);
    let rc_mut_enum_ref = mk_ref(&mut interns, 17, rc_mut_enum, false);
    let rc_immut_enum = mk_rc_ty(&mut interns, 18, immut_enum_ty);
    let rc_immut_enum_ref = mk_ref(&mut interns, 19, rc_immut_enum, false);
    let rc_str = mk_rc_ty(&mut interns, 20, str_ty);
    let rc_str_ref = mk_ref(&mut interns, 21, rc_str, false);
    let rc_slice = mk_rc_ty(&mut interns, 22, slice_u32);
    let rc_slice_ref = mk_ref(&mut interns, 23, rc_slice, false);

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
                "rc_u32_new",
                "rc_u32_ptr_eq",
                "rc_zst_new",
                "rc_zst_ptr_eq",
                "rc_pair_new",
                "rc_pair_ptr_eq",
                "rc_mut_enum_new",
                "rc_mut_enum_ptr_eq",
                "rc_immut_enum_new",
                "rc_immut_enum_ptr_eq",
                "rc_str_clone",
                "rc_str_ptr_eq",
                "rc_slice_clone",
                "rc_slice_ptr_eq",
            ],
            true,
        ),
        mk_item(
            "rc_u32_new",
            101,
            &interns,
            BodySemantic::Standard(StandardOperation::RcNew),
            mk_sig(vec![u32_ty], rc_u32, false),
            vec![],
            false,
        ),
        mk_item(
            "rc_u32_ptr_eq",
            102,
            &interns,
            BodySemantic::Standard(StandardOperation::RcPtrEq),
            mk_sig(vec![rc_u32_ref, rc_u32_ref], bool_ty, false),
            vec![],
            false,
        ),
        mk_item(
            "rc_zst_new",
            103,
            &interns,
            BodySemantic::Standard(StandardOperation::RcNew),
            mk_sig(vec![unit], rc_zst, false),
            vec![],
            false,
        ),
        mk_item(
            "rc_zst_ptr_eq",
            104,
            &interns,
            BodySemantic::Standard(StandardOperation::RcPtrEq),
            mk_sig(vec![rc_zst_ref, rc_zst_ref], bool_ty, false),
            vec![],
            false,
        ),
        mk_item(
            "rc_pair_new",
            105,
            &interns,
            BodySemantic::Standard(StandardOperation::RcNew),
            mk_sig(vec![pair_ty], rc_pair, false),
            vec![],
            false,
        ),
        mk_item(
            "rc_pair_ptr_eq",
            106,
            &interns,
            BodySemantic::Standard(StandardOperation::RcPtrEq),
            mk_sig(vec![rc_pair_ref, rc_pair_ref], bool_ty, false),
            vec![],
            false,
        ),
        mk_item(
            "rc_mut_enum_new",
            107,
            &interns,
            BodySemantic::Standard(StandardOperation::RcNew),
            mk_sig(vec![mut_enum_ty], rc_mut_enum, false),
            vec![],
            false,
        ),
        mk_item(
            "rc_mut_enum_ptr_eq",
            108,
            &interns,
            BodySemantic::Standard(StandardOperation::RcPtrEq),
            mk_sig(vec![rc_mut_enum_ref, rc_mut_enum_ref], bool_ty, false),
            vec![],
            false,
        ),
        mk_item(
            "rc_immut_enum_new",
            109,
            &interns,
            BodySemantic::Standard(StandardOperation::RcNew),
            mk_sig(vec![immut_enum_ty], rc_immut_enum, false),
            vec![],
            false,
        ),
        mk_item(
            "rc_immut_enum_ptr_eq",
            110,
            &interns,
            BodySemantic::Standard(StandardOperation::RcPtrEq),
            mk_sig(vec![rc_immut_enum_ref, rc_immut_enum_ref], bool_ty, false),
            vec![],
            false,
        ),
        mk_item(
            "rc_str_clone",
            111,
            &interns,
            BodySemantic::Standard(StandardOperation::RcClone),
            mk_sig(vec![rc_str_ref], rc_str, false),
            vec![],
            false,
        ),
        mk_item(
            "rc_str_ptr_eq",
            112,
            &interns,
            BodySemantic::Standard(StandardOperation::RcPtrEq),
            mk_sig(vec![rc_str_ref, rc_str_ref], bool_ty, false),
            vec![],
            false,
        ),
        mk_item(
            "rc_slice_clone",
            113,
            &interns,
            BodySemantic::Standard(StandardOperation::RcClone),
            mk_sig(vec![rc_slice_ref], rc_slice, false),
            vec![],
            false,
        ),
        mk_item(
            "rc_slice_ptr_eq",
            114,
            &interns,
            BodySemantic::Standard(StandardOperation::RcPtrEq),
            mk_sig(vec![rc_slice_ref, rc_slice_ref], bool_ty, false),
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
    let heap = HeapPlan::default();
    let cx = ReprCx {
        opts: &opts,
        drop_glue: &drop_glue,
        heap: &heap,
    };
    let mut outcome = ReprOutcome::default();
    plan_and_commit(&table, &funcs, &live, &cx, true, &mut outcome);

    assert!(
        outcome.committed_rcfree_types.contains(&rc_u32),
        "Rc<u32> with Rc::ptr_eq must commit to rcfree"
    );
    assert!(
        outcome.committed_rcfree_types.contains(&rc_zst),
        "Rc<()> with Rc::ptr_eq must commit to rcfree (fresh 1-elem array per Rc::new)"
    );
    assert!(
        outcome.committed_rcfree_types.contains(&rc_pair),
        "Rc<Pair> (needs_clone indirect struct) with Rc::ptr_eq must commit to rcfree"
    );
    assert!(
        outcome.committed_rcfree_types.contains(&rc_mut_enum),
        "Rc<State> (needs_clone indirect enum) with Rc::ptr_eq must commit to rcfree"
    );
    assert_eq!(
        outcome
            .rc_cell_ops
            .get("rc_pair_ptr_eq")
            .map(|inline| inline.op),
        Some(StandardOperation::RcPtrEq)
    );
    assert!(
        !outcome.committed_rcfree_types.contains(&rc_immut_enum),
        "Rc<ImmutableIntTagEnum> (!needs_clone) with Rc::ptr_eq must fail closed"
    );
    assert!(
        !outcome.committed_rcfree_types.contains(&rc_str),
        "Rc<str> with Rc::ptr_eq must fail closed (JS strings compare by value)"
    );
    assert!(
        outcome.committed_rcfree_types.contains(&rc_slice),
        "Rc<[u32]> with Rc::ptr_eq (non-ZST, non-UTF16, no FromBox) must commit to rcfree"
    );
    let slice_peq_js: String = outcome.bodies["rc_slice_ptr_eq"]
        .statements
        .iter()
        .map(jsast::stmt_to_string)
        .collect();
    assert!(
        slice_peq_js.contains("===") && !slice_peq_js.contains(".$b"),
        "Rc<[u32]>::ptr_eq must compare fat-slice JS object identity with strict `===` (not `.$b`): {slice_peq_js}"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end GcBox1 rc_counted planning, NativeBody JS codegen, and Node execution test"
)]
fn rc_counted_full_lifecycle_and_node_execution() {
    use mires_object::jir::types::{
        EnumTagLayout, SpecializedEnumRepr, VariantDescriptor, WireEnumRepr,
    };

    let mut interns = Interns::new();
    let unit = TypeId(1);
    let bool_ty = TypeId(2);
    let usize_ty = TypeId(3);
    let u32_ty = TypeId(4);
    let node_ty = TypeId(5);
    let rc_node = TypeId(6);
    let rc_u32 = TypeId(7);

    let s_none = interns.intern_str("None");
    let s_some = interns.intern_str("Some");
    let s_ok = interns.intern_str("Ok");
    let s_err = interns.intern_str("Err");
    let s_f0 = interns.intern_str("_0");
    let s_val = interns.intern_str("val");
    let s_node = interns.intern_str("Node");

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
            width: IntWidth::W32,
        },
        4,
        false,
        DropKind::None,
    ));
    interns.types.insert(mk_desc(
        4,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        4,
        false,
        DropKind::None,
    ));
    // `struct Node { val: u32 }` with custom `Drop` (`DropKind::Own`) and indirect representation.
    interns.types.insert(mk_desc(
        5,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 500,
            },
            args: vec![],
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
        4,
        true,
        DropKind::Own,
    ));

    // `Rc<Node, Global>` with wrapper (`is_indirect = true` -> `rc_direct = false`).
    let _ = mk_rc_ty(&mut interns, 6, node_ty);
    // `Rc<u32, Global>` with direct newtype erasure (`is_indirect = false` -> `rc_direct = true`).
    let mut rc_u32_desc = mk_desc(
        7,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 7,
            },
            args: vec![u32_ty],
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
        false,
        DropKind::Own,
    );
    rc_u32_desc.js.is_indirect = false;
    rc_u32_desc.js.needs_clone = false;
    interns.types.insert(rc_u32_desc);

    let node_ref = mk_ref(&mut interns, 10, node_ty, false);
    let node_mut = mk_ref(&mut interns, 11, node_ty, true);
    let rc_node_ref = mk_ref(&mut interns, 12, rc_node, false);
    let rc_node_mut = mk_ref(&mut interns, 13, rc_node, true);
    let u32_ref = mk_ref(&mut interns, 14, u32_ty, false);
    let u32_mut = mk_ref(&mut interns, 15, u32_ty, true);
    let rc_u32_ref = mk_ref(&mut interns, 16, rc_u32, false);
    let rc_u32_mut = mk_ref(&mut interns, 17, rc_u32, true);

    // `Option<&mut Node>` with `NullNiche`.
    let opt_node_mut = TypeId(20);
    let mut opt_node_desc = mk_desc(
        20,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 3,
                local_hash: 20,
            },
            args: vec![node_mut],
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
                            ty: node_mut,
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
        4,
        false,
        DropKind::None,
    );
    opt_node_desc.js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
    interns.types.insert(opt_node_desc);
    interns.types.set_specialized_enum_repr(
        opt_node_mut,
        SpecializedEnumRepr::NullNiche {
            none_variant: VariantIdx(0),
            some_variant: VariantIdx(1),
        },
    );

    // `Result<Node, Rc<Node>>` with `IntTag`.
    let res_node = TypeId(21);
    let mut res_node_desc = mk_desc(
        21,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 3,
                local_hash: 21,
            },
            args: vec![node_ty, rc_node],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Enum {
                variants: IndexVec::from(vec![
                    VariantDescriptor {
                        name: s_ok,
                        logical_discr: 0,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Name(s_f0),
                            ty: node_ty,
                            offset: 0,
                        }]),
                    },
                    VariantDescriptor {
                        name: s_err,
                        logical_discr: 1,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Name(s_f0),
                            ty: rc_node,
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
        true,
        DropKind::Structural,
    );
    res_node_desc.js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
    interns.types.insert(res_node_desc);
    interns
        .types
        .set_specialized_enum_repr(res_node, SpecializedEnumRepr::IntTag { fieldless: false });

    // `Option<&mut u32>` with `Tag`.
    let opt_u32_mut = TypeId(22);
    let mut opt_u32_desc = mk_desc(
        22,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 3,
                local_hash: 22,
            },
            args: vec![u32_mut],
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
                            ty: u32_mut,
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
        8,
        true,
        DropKind::None,
    );
    opt_u32_desc.js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
    interns.types.insert(opt_u32_desc);

    // `Result<u32, Rc<u32>>` with `ErrBox`.
    let res_u32 = TypeId(23);
    let mut res_u32_desc = mk_desc(
        23,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 3,
                local_hash: 23,
            },
            args: vec![u32_ty, rc_u32],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Enum {
                variants: IndexVec::from(vec![
                    VariantDescriptor {
                        name: s_ok,
                        logical_discr: 0,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Name(s_f0),
                            ty: u32_ty,
                            offset: 0,
                        }]),
                    },
                    VariantDescriptor {
                        name: s_err,
                        logical_discr: 1,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Name(s_f0),
                            ty: rc_u32,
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
    res_u32_desc.js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
    interns.types.insert(res_u32_desc);
    interns.types.set_err_box_ctor(Some("$er".to_owned()));
    interns.types.set_specialized_enum_repr(
        res_u32,
        SpecializedEnumRepr::ErrBox {
            ok_variant: VariantIdx(0),
            ok_field: FieldIdx(0),
            err_variant: VariantIdx(1),
            err_field: FieldIdx(0),
        },
    );

    let d_node_clone = mk_direct_ref(&mut interns, "node_clone", 200);
    let d_node_dg = mk_direct_ref(&mut interns, "node_dg", 201);
    let d_rn_make_mut = mk_direct_ref(&mut interns, "rn_make_mut", 207);

    // Original body of `rn_make_mut`: invokes `node_clone(&Node) -> Node` once so `discover.rs`
    // extracts `RcMakeMutClone::Call("node_clone")` fail-closed.
    let mut mm_b = FuncBuilder::new(
        d_rn_make_mut.item,
        mk_sig(vec![rc_node_mut], node_mut, false),
    );
    let _mm_p = mm_b.param(rc_node_mut, O);
    let mm_ref_arg = mm_b.op(
        FuncBuilder::ENTRY,
        OpKind::Const(ConstTree::Unit),
        node_ref,
        O,
    );
    let _cloned = mm_b.op(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: d_node_clone.item,
                link_name: d_node_clone.link_name,
            },
            args: vec![mm_ref_arg],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        },
        node_ty,
        O,
    );
    let mm_ret = mm_b.op(
        FuncBuilder::ENTRY,
        OpKind::Const(ConstTree::Unit),
        node_mut,
        O,
    );
    mm_b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(mm_ret)));

    // Minimal `node_clone` and `node_dg` bodies (must be in `funcs` so audit accepts them).
    let mut nc_b = FuncBuilder::new(d_node_clone.item, mk_sig(vec![node_ref], node_ty, false));
    let nc_p = nc_b.param(node_ref, O);
    let nc_v = nc_b.op(FuncBuilder::ENTRY, OpKind::Deref(nc_p), node_ty, O);
    nc_b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(nc_v)));

    let mut ndg_b = FuncBuilder::new(d_node_dg.item, mk_sig(vec![node_mut], unit, false));
    let _ndg_p = ndg_b.param(node_mut, O);
    ndg_b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));

    // Entry root referencing all ops on both `Rc<Node>` and `Rc<u32>`.
    let entry_refs = vec![
        "rn_new",
        "rn_clone",
        "rn_deref",
        "rn_sc",
        "rn_get_mut",
        "rn_make_mut",
        "rn_try_unwrap",
        "rn_ptr_eq",
        "rn_drop",
        "rn_dg",
        "ru_new",
        "ru_clone",
        "ru_deref",
        "ru_sc",
        "ru_get_mut",
        "ru_make_mut",
        "ru_try_unwrap",
        "ru_ptr_eq",
        "ru_dg",
    ];
    let mut eb = FuncBuilder::new(mk_item_id(1), mk_sig(vec![], unit, false));
    eb.terminate(FuncBuilder::ENTRY, RTerm::Return(None));

    let items = vec![
        mk_item(
            "entry",
            1,
            &interns,
            BodySemantic::Ordinary,
            mk_sig(vec![], unit, false),
            entry_refs,
            true,
        ),
        mk_item(
            "node_clone",
            200,
            &interns,
            BodySemantic::Ordinary,
            mk_sig(vec![node_ref], node_ty, false),
            vec![],
            false,
        ),
        mk_item(
            "node_dg",
            201,
            &interns,
            BodySemantic::DropGlue {
                ty: node_ty,
                loop_bound: DropGlueLoop::General,
            },
            mk_sig(vec![node_mut], unit, false),
            vec![],
            false,
        ),
        mk_item(
            "rn_new",
            202,
            &interns,
            BodySemantic::Standard(StandardOperation::RcNew),
            mk_sig(vec![node_ty], rc_node, false),
            vec![],
            false,
        ),
        mk_item(
            "rn_clone",
            203,
            &interns,
            BodySemantic::Standard(StandardOperation::RcClone),
            mk_sig(vec![rc_node_ref], rc_node, false),
            vec![],
            false,
        ),
        mk_item(
            "rn_deref",
            204,
            &interns,
            BodySemantic::Standard(StandardOperation::RcDeref),
            mk_sig(vec![rc_node_ref], node_ref, false),
            vec![],
            false,
        ),
        mk_item(
            "rn_sc",
            205,
            &interns,
            BodySemantic::Standard(StandardOperation::RcStrongCount),
            mk_sig(vec![rc_node_ref], usize_ty, false),
            vec![],
            false,
        ),
        mk_item(
            "rn_get_mut",
            206,
            &interns,
            BodySemantic::Standard(StandardOperation::RcGetMut),
            mk_sig(vec![rc_node_mut], opt_node_mut, false),
            vec![],
            false,
        ),
        mk_item(
            "rn_make_mut",
            207,
            &interns,
            BodySemantic::Standard(StandardOperation::RcMakeMut),
            mk_sig(vec![rc_node_mut], node_mut, false),
            vec!["node_clone"],
            false,
        ),
        mk_item(
            "rn_try_unwrap",
            208,
            &interns,
            BodySemantic::Standard(StandardOperation::RcTryUnwrap),
            mk_sig(vec![rc_node], res_node, false),
            vec![],
            false,
        ),
        mk_item(
            "rn_ptr_eq",
            209,
            &interns,
            BodySemantic::Standard(StandardOperation::RcPtrEq),
            mk_sig(vec![rc_node_ref, rc_node_ref], bool_ty, false),
            vec![],
            false,
        ),
        mk_item(
            "rn_drop",
            210,
            &interns,
            BodySemantic::Standard(StandardOperation::RcDrop),
            mk_sig(vec![rc_node_mut], unit, false),
            vec!["node_dg"],
            false,
        ),
        mk_item(
            "rn_dg",
            211,
            &interns,
            BodySemantic::DropGlue {
                ty: rc_node,
                loop_bound: DropGlueLoop::General,
            },
            mk_sig(vec![rc_node_mut], unit, false),
            vec!["rn_drop"],
            false,
        ),
        mk_item(
            "ru_new",
            220,
            &interns,
            BodySemantic::Standard(StandardOperation::RcNew),
            mk_sig(vec![u32_ty], rc_u32, false),
            vec![],
            false,
        ),
        mk_item(
            "ru_clone",
            221,
            &interns,
            BodySemantic::Standard(StandardOperation::RcClone),
            mk_sig(vec![rc_u32_ref], rc_u32, false),
            vec![],
            false,
        ),
        mk_item(
            "ru_deref",
            222,
            &interns,
            BodySemantic::Standard(StandardOperation::RcDeref),
            mk_sig(vec![rc_u32_ref], u32_ref, false),
            vec![],
            false,
        ),
        mk_item(
            "ru_sc",
            223,
            &interns,
            BodySemantic::Standard(StandardOperation::RcStrongCount),
            mk_sig(vec![rc_u32_ref], usize_ty, false),
            vec![],
            false,
        ),
        mk_item(
            "ru_get_mut",
            224,
            &interns,
            BodySemantic::Standard(StandardOperation::RcGetMut),
            mk_sig(vec![rc_u32_mut], opt_u32_mut, false),
            vec![],
            false,
        ),
        mk_item(
            "ru_make_mut",
            225,
            &interns,
            BodySemantic::Standard(StandardOperation::RcMakeMut),
            mk_sig(vec![rc_u32_mut], u32_mut, false),
            vec![],
            false,
        ),
        mk_item(
            "ru_try_unwrap",
            226,
            &interns,
            BodySemantic::Standard(StandardOperation::RcTryUnwrap),
            mk_sig(vec![rc_u32], res_u32, false),
            vec![],
            false,
        ),
        mk_item(
            "ru_ptr_eq",
            227,
            &interns,
            BodySemantic::Standard(StandardOperation::RcPtrEq),
            mk_sig(vec![rc_u32_ref, rc_u32_ref], bool_ty, false),
            vec![],
            false,
        ),
        mk_item(
            "ru_dg",
            228,
            &interns,
            BodySemantic::DropGlue {
                ty: rc_u32,
                loop_bound: DropGlueLoop::General,
            },
            mk_sig(vec![rc_u32_mut], unit, false),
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
    funcs.insert(JsName::new("rn_make_mut".to_owned()), Ok(mm_b.finish()));
    funcs.insert(JsName::new("node_clone".to_owned()), Ok(nc_b.finish()));
    funcs.insert(JsName::new("node_dg".to_owned()), Ok(ndg_b.finish()));

    let opts = Opts::for_profile(mires_object::opts::Profile::ReleaseSpeed);
    let mut drop_glue = DropGlueIndex::default();
    drop_glue.insert(node_ty, "node_dg".to_owned());
    let heap = HeapPlan::default();
    let cx = ReprCx {
        opts: &opts,
        drop_glue: &drop_glue,
        heap: &heap,
    };
    let mut outcome = ReprOutcome::default();
    plan_and_commit(&table, &funcs, &live, &cx, true, &mut outcome);

    assert!(
        outcome.committed_rc_counted_types.contains(&rc_node),
        "Rc<Node> (needs_drop + strong_count/get_mut/make_mut/try_unwrap) must commit to rc_counted"
    );
    assert!(
        outcome.committed_rc_counted_types.contains(&rc_u32),
        "Rc<u32> (rc_direct + strong_count/get_mut/make_mut/try_unwrap) must commit to rc_counted"
    );
    assert!(
        !outcome.committed_rcfree_types.contains(&rc_node)
            && !outcome.committed_rcfree_types.contains(&rc_u32),
        "rc_counted types must NEVER enter committed_rcfree_types"
    );
    assert!(
        !outcome.noop_drop_glues.contains("rn_drop")
            && !outcome.noop_drop_glues.contains("rn_dg")
            && !outcome.noop_drop_glues.contains("ru_dg"),
        "rc_counted drop glues must NEVER enter noop_drop_glues"
    );
    assert!(
        outcome.committed_rc_cell_types.contains(&rc_node)
            && outcome.committed_rc_cell_types.contains(&rc_u32)
            && outcome.committed_native_types.contains(&rc_node)
            && outcome.committed_native_types.contains(&rc_u32),
        "rc_counted types must be recorded in committed_rc_cell_types and committed_native_types"
    );

    // Print every generated NativeBody and execute end-to-end semantics in Node.js!
    let emit_fn = |name: &str| -> String {
        let b = &outcome.bodies[name];
        let params = b.parameters.join(", ");
        let body: String = b.statements.iter().map(jsast::stmt_to_string).collect();
        format!("function {name}({params}) {{ {body} }}\n")
    };
    let mut js_defs = String::new();
    for name in [
        "rn_new",
        "rn_clone",
        "rn_deref",
        "rn_sc",
        "rn_get_mut",
        "rn_make_mut",
        "rn_try_unwrap",
        "rn_ptr_eq",
        "rn_drop",
        "rn_dg",
        "ru_new",
        "ru_clone",
        "ru_deref",
        "ru_sc",
        "ru_get_mut",
        "ru_make_mut",
        "ru_try_unwrap",
        "ru_ptr_eq",
        "ru_dg",
    ] {
        js_defs.push_str(&emit_fn(name));
    }
    let script = format!(
        r#"'use strict';
const assert = require('node:assert/strict');
class $er {{ constructor(v) {{ this._0 = v; }} }}
const drops = [];
let cloneMode = 'normal';
let dropDuringClone = null;
function node_dg(n) {{ drops.push(n.val); }}
function node_clone(n) {{
  if (cloneMode === 'throw') throw new Error('clone panic');
  if (cloneMode === 'reentrant_drop' && dropDuringClone) {{
    const target = dropDuringClone;
    dropDuringClone = null;
    rn_drop(target);
  }}
  return {{ val: n.val + 100 }};
}}
{js_defs}

// 1. Rc<Node> (!rc_direct, indirect payload with Drop)
const r1 = rn_new({{ val: 10 }});
assert.equal(rn_sc(r1), 1);
assert.equal(rn_deref(r1).val, 10);
assert.equal(rn_get_mut(r1).val, 10);
const r2 = rn_clone(r1);
assert.equal(rn_sc(r1), 2);
assert.equal(rn_sc(r2), 2);
assert.equal(rn_ptr_eq(r1, r2), true);
assert.equal(rn_get_mut(r1), null);
// try_unwrap on rc=2 returns Err(r) WITHOUT decrementing $rc!
const tuErr = rn_try_unwrap(r2);
assert.equal(tuErr.TAG, 1);
assert.equal(rn_sc(r1), 2);
assert.equal(rn_sc(tuErr._0), 2);
// make_mut unwind safety: clone throws -> r1 and $rc remain completely intact!
cloneMode = 'throw';
assert.throws(() => rn_make_mut(r1), /clone panic/);
assert.equal(rn_sc(r1), 2);
assert.equal(rn_ptr_eq(r1, tuErr._0), true);
assert.deepEqual(drops, []);
// make_mut re-entrant clone dropping other handle -> old payload drop runs!
cloneMode = 'reentrant_drop';
dropDuringClone = tuErr._0;
const mref = rn_make_mut(r1);
assert.equal(mref.val, 110);
assert.equal(rn_sc(r1), 1);
assert.deepEqual(drops, [10]);
// make_mut when unique ($rc === 1) mutates in place without cloning!
cloneMode = 'throw';
const mref2 = rn_make_mut(r1);
mref2.val = 222;
assert.equal(rn_deref(r1).val, 222);
// try_unwrap when unique returns Ok(payload) and sets $rc = 0 without dropping!
const tuOk = rn_try_unwrap(r1);
assert.equal(tuOk.TAG, 0);
assert.equal(tuOk._0.val, 222);
assert.deepEqual(drops, [10]);
// drop on unique Rc<Node> fires node_dg exactly once when $rc hits 0
const r3 = rn_new({{ val: 77 }});
const r4 = rn_clone(r3);
rn_dg(r3);
assert.deepEqual(drops, [10]);
rn_dg(r4);
assert.deepEqual(drops, [10, 77]);

// 2. Rc<u32> (rc_direct, direct scalar CopyScalar make_mut, Tag get_mut, ErrBox try_unwrap)
const slot = (v) => ({{ $b: [v], $o: 0 }});
const s1 = slot(ru_new(42));
assert.equal(ru_sc(s1), 1);
const d1 = ru_deref(s1);
assert.equal(d1.$b[d1.$o], 42);
const gm1 = ru_get_mut(s1);
assert.equal(gm1.TAG, 'Some');
assert.equal(gm1._0.$b[gm1._0.$o], 42);
const s2 = slot(ru_clone(s1));
assert.equal(ru_sc(s1), 2);
assert.equal(ru_ptr_eq(s1, s2), true);
assert.equal(ru_get_mut(s1).TAG, 'None');
// make_mut copies scalar cleanly and separates allocations
const uref = ru_make_mut(s1);
uref.$b[uref.$o] = 99;
assert.equal(ru_sc(s1), 1);
assert.equal(ru_sc(s2), 1);
assert.equal(ru_ptr_eq(s1, s2), false);
assert.equal(ru_deref(s1).$b[ru_deref(s1).$o], 99);
assert.equal(ru_deref(s2).$b[ru_deref(s2).$o], 42);
// ErrBox try_unwrap on unique returns bare scalar 99; on shared returns instanceof $er with untouched $rc
const s3 = slot(ru_clone(s2));
const ebErr = ru_try_unwrap(s3.$b[s3.$o]);
assert.equal(ebErr instanceof $er, true);
assert.equal(ru_sc(s2), 2);
ru_dg(slot(ebErr._0));
assert.equal(ru_sc(s2), 1);
assert.equal(ru_try_unwrap(s2.$b[s2.$o]), 42);
assert.equal(ru_try_unwrap(s1.$b[s1.$o]), 99);
"#
    );
    let out = test_node::run(test_node::Node::Stdin(&script)).expect("node failed");
    assert!(
        out.status.success(),
        "GcBox1 Node execution failed:\nstdout: {}\nstderr: {}\nJS:\n{js_defs}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr),
    );
}

#[test]
fn rc_counted_fail_closed_on_weak_raw_ptr_missing_drop_and_unresolved_make_mut() {
    let mut interns = Interns::new();
    let unit = TypeId(1);
    let usize_ty = TypeId(2);
    let u32_ty = TypeId(3);
    let drop_struct = TypeId(4);
    let plain_struct = TypeId(5);
    let slice_u32 = TypeId(6);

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
            width: IntWidth::W32,
        },
        4,
        false,
        DropKind::None,
    ));
    let s_st = interns.intern_str("St");
    let s_f = interns.intern_str("f");
    for (id, drop) in [(4u128, DropKind::Own), (5u128, DropKind::None)] {
        interns.types.insert(mk_desc(
            id,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: id as u64,
                },
                args: vec![],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_st,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_f),
                        ty: u32_ty,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            4,
            true,
            drop,
        ));
    }
    interns.types.insert(TypeDescriptor {
        id: slice_u32,
        name: None,
        kind: TypeKind::Slice(u32_ty),
        layout: LayoutFacts::unsized_layout(0, std::num::NonZeroU64::new(4).unwrap()),
        js: JsFacts {
            is_indirect: true,
            ..JsFacts::plain(slice_u32)
        },
    });

    // 1. `rc_obs`: field-observed (models Weak::downgrade / into_raw / as_ptr).
    let rc_obs = mk_rc_ty(&mut interns, 10, u32_ty);
    // 2. `rc_missing_dg`: needs_drop payload without registered `elem_drop_glue`.
    let rc_missing_dg = mk_rc_ty(&mut interns, 11, drop_struct);
    // 3. `rc_bad_mm`: uses `RcMakeMut` on indirect struct with NO clone callee in make_mut body.
    let rc_bad_mm = mk_rc_ty(&mut interns, 12, plain_struct);
    // 4. `rc_unsized`: unsized `Rc<[u32]>` using `RcStrongCount`.
    let rc_unsized = mk_rc_ty(&mut interns, 13, slice_u32);

    let rc_obs_ref = mk_ref(&mut interns, 20, rc_obs, false);
    let rc_missing_ref = mk_ref(&mut interns, 21, rc_missing_dg, false);
    let rc_bad_mm_mut = mk_ref(&mut interns, 22, rc_bad_mm, true);
    let plain_mut = mk_ref(&mut interns, 23, plain_struct, true);
    let rc_unsized_ref = mk_ref(&mut interns, 24, rc_unsized, false);

    let d_obs_new = mk_direct_ref(&mut interns, "obs_new", 300);
    let d_bmm_mm = mk_direct_ref(&mut interns, "bmm_mm", 303);

    // Entry observes field 0 of `rc_obs` (simulating unsupported `into_raw`/`as_ptr`/`Weak`).
    let mut eb = FuncBuilder::new(mk_item_id(1), mk_sig(vec![], unit, false));
    let c0 = eb.op(
        FuncBuilder::ENTRY,
        OpKind::Const(ConstTree::Scalar {
            bits: 1,
            width: IntWidth::W32,
        }),
        u32_ty,
        O,
    );
    let r = eb.op(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: d_obs_new.item,
                link_name: d_obs_new.link_name,
            },
            args: vec![c0],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Standard(StandardOperation::RcNew),
        },
        rc_obs,
        O,
    );
    let _leaked = eb.op(
        FuncBuilder::ENTRY,
        OpKind::Field {
            base: r,
            variant: None,
            field: 0,
        },
        u32_ty,
        O,
    );
    eb.terminate(FuncBuilder::ENTRY, RTerm::Return(None));

    // Empty `bmm_mm` body (no T::clone call -> unresolved make_mut clone!).
    let mut bmm_b = FuncBuilder::new(d_bmm_mm.item, mk_sig(vec![rc_bad_mm_mut], plain_mut, false));
    let _p = bmm_b.param(rc_bad_mm_mut, O);
    let ret = bmm_b.op(
        FuncBuilder::ENTRY,
        OpKind::Const(ConstTree::Unit),
        plain_mut,
        O,
    );
    bmm_b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(ret)));

    let items = vec![
        mk_item(
            "entry",
            1,
            &interns,
            BodySemantic::Ordinary,
            mk_sig(vec![], unit, false),
            vec!["obs_new", "obs_sc", "mdg_sc", "bmm_mm", "uns_sc"],
            true,
        ),
        mk_item(
            "obs_new",
            300,
            &interns,
            BodySemantic::Standard(StandardOperation::RcNew),
            mk_sig(vec![u32_ty], rc_obs, false),
            vec![],
            false,
        ),
        mk_item(
            "obs_sc",
            301,
            &interns,
            BodySemantic::Standard(StandardOperation::RcStrongCount),
            mk_sig(vec![rc_obs_ref], usize_ty, false),
            vec![],
            false,
        ),
        mk_item(
            "mdg_sc",
            302,
            &interns,
            BodySemantic::Standard(StandardOperation::RcStrongCount),
            mk_sig(vec![rc_missing_ref], usize_ty, false),
            vec![],
            false,
        ),
        mk_item(
            "bmm_mm",
            303,
            &interns,
            BodySemantic::Standard(StandardOperation::RcMakeMut),
            mk_sig(vec![rc_bad_mm_mut], plain_mut, false),
            vec![],
            false,
        ),
        mk_item(
            "uns_sc",
            304,
            &interns,
            BodySemantic::Standard(StandardOperation::RcStrongCount),
            mk_sig(vec![rc_unsized_ref], usize_ty, false),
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
    funcs.insert(JsName::new("bmm_mm".to_owned()), Ok(bmm_b.finish()));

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

    for (ty, label) in [
        (rc_obs, "field-observed/raw-ptr Rc"),
        (rc_missing_dg, "needs_drop Rc without elem_drop_glue"),
        (rc_bad_mm, "Rc::make_mut with unresolved T::clone"),
        (rc_unsized, "unsized Rc<[u32]> with strong_count"),
    ] {
        assert!(
            !outcome.committed_rc_counted_types.contains(&ty)
                && !outcome.committed_rcfree_types.contains(&ty),
            "{label} must fail closed"
        );
    }
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "tests RefCell/Mutex cell_form across pure host/map ops, diverging panics, custom hooks, and opaque host ops"
)]
fn refcell_allows_non_reentrant_host_map_and_diverging_panic_while_failing_closed_on_opaque() {
    use mires_jir_ssa::repr::SwitchCase;
    use mires_object::jir::semantic::HostPayload;
    use mires_object::jir::types::{
        EnumTagLayout, SpecializedEnumRepr, VariantDescriptor, WireEnumRepr,
    };

    #[derive(Clone, Copy)]
    enum Scenario {
        MapAndPureHostOps,
        MayThrowPropGet,
        DivergingPanicNoHook,
        DivergingPanicWithCustomHook,
        OpaqueHostInvoke,
        OpaqueHostAdd,
        OpaqueHostExtern,
    }

    let run = |scenario: Scenario, use_mutex: bool| -> bool {
        let mut interns = Interns::new();
        let unit = TypeId(1);
        let bool_ty = TypeId(2);
        let i32_ty = TypeId(3);
        let never_ty = TypeId(4);
        let fn_ptr_ty = TypeId(5);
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
                signed: true,
                width: IntWidth::W32,
            },
            4,
            false,
            DropKind::None,
        ));
        interns
            .types
            .insert(mk_desc(4, TypeKind::Never, 0, false, DropKind::None));
        let unit_sig_id = interns.intern_sig(mires_object::jir::types::SigDescriptor {
            inputs: vec![],
            output: unit,
            abi: mires_object::jir::types::SigAbi::Rust,
            track_caller: false,
            unwind: false,
        });
        interns.types.insert(mk_desc(
            5,
            TypeKind::FnPtr { sig: unit_sig_id },
            4,
            false,
            DropKind::None,
        ));

        let (cell_ty, guard_mut_ty, lock_ret_ty) = if use_mutex {
            let s_ok = interns.intern_str("Ok");
            let s_err = interns.intern_str("Err");
            let s_f0 = interns.intern_str("_0");
            let s_pe = interns.intern_str("PoisonError");
            let cell = TypeId(10);
            interns.types.insert(mk_desc(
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
                        fields: IndexVec::new(),
                        meta: StructMeta {
                            candidate: StructCandidate::Mutex,
                            ..StructMeta::default()
                        },
                    },
                },
                8,
                true,
                DropKind::None,
            ));
            let guard = TypeId(12);
            interns.types.insert(mk_desc(
                12,
                TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 2,
                        local_hash: 12,
                    },
                    args: vec![i32_ty],
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name: mires_object::jir::StrId(0),
                        fields: IndexVec::new(),
                        meta: StructMeta {
                            candidate: StructCandidate::MutexGuard,
                            ..StructMeta::default()
                        },
                    },
                },
                8,
                true,
                DropKind::Structural,
            ));
            let poison = TypeId(13);
            interns.types.insert(mk_desc(
                13,
                TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 2,
                        local_hash: 13,
                    },
                    args: vec![guard],
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name: s_pe,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Name(s_f0),
                            ty: guard,
                            offset: 0,
                        }]),
                        meta: StructMeta::default(),
                    },
                },
                8,
                true,
                DropKind::Structural,
            ));
            let lock_res = TypeId(14);
            let mut res_desc = mk_desc(
                14,
                TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 2,
                        local_hash: 14,
                    },
                    args: vec![guard, poison],
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Enum {
                        variants: IndexVec::from(vec![
                            VariantDescriptor {
                                name: s_ok,
                                logical_discr: 0,
                                fields: IndexVec::from(vec![FieldDescriptor {
                                    key: FieldKey::Name(s_f0),
                                    ty: guard,
                                    offset: 0,
                                }]),
                            },
                            VariantDescriptor {
                                name: s_err,
                                logical_discr: 1,
                                fields: IndexVec::from(vec![FieldDescriptor {
                                    key: FieldKey::Name(s_f0),
                                    ty: poison,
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
                lock_res,
                SpecializedEnumRepr::ErrBox {
                    ok_variant: VariantIdx(0),
                    ok_field: FieldIdx(0),
                    err_variant: VariantIdx(1),
                    err_field: FieldIdx(0),
                },
            );
            (cell, guard, lock_res)
        } else {
            let (cell, _g_ref, g_mut) = mk_refcell_bundle(&mut interns, 10, i32_ty);
            (cell, g_mut, g_mut)
        };

        let cell_ref = mk_ref(&mut interns, 20, cell_ty, false);
        let guard_mut_ref = mk_ref(&mut interns, 21, guard_mut_ty, true);

        let d_new = mk_direct_ref(&mut interns, "cell_new", 400);
        let d_bmut = mk_direct_ref(&mut interns, "cell_bmut", 401);
        let d_gdg = mk_direct_ref(&mut interns, "guard_dg", 402);
        let d_stub = mk_direct_ref(&mut interns, "host_stub", 403);
        let d_panic_bc = mk_direct_ref(&mut interns, "panic_bounds_check", 404);
        let d_has_hook = mk_direct_ref(&mut interns, "has_custom_hook", 405);
        let d_install_hook = mk_direct_ref(&mut interns, "install_hook", 406);
        let s_unwind = interns.intern_str("rust_begin_unwind");
        let s_js_abort = interns.intern_str("js_abort");
        let s_map_set = interns.intern_str("set");
        let s_map_get = interns.intern_str("try_get");
        let s_isnull = interns.intern_str("mires.host.isnull");
        let s_propget = interns.intern_str("mires.host.propget");
        let s_invoke = interns.intern_str("mires.host.invoke");
        let s_add = interns.intern_str("mires.host.add");
        let ext_bytes = interns.intern_bytes(b"globalThis.foo");

        let mut eb = FuncBuilder::new(mk_item_id(1), mk_sig(vec![], unit, false));
        let b0 = FuncBuilder::ENTRY;
        let c0 = eb.op(
            b0,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            i32_ty,
            O,
        );
        let cell_v = eb.op(
            b0,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: d_new.item,
                    link_name: d_new.link_name,
                },
                args: vec![c0],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(if use_mutex {
                    StandardOperation::MutexNew
                } else {
                    StandardOperation::RefCellNew
                }),
            },
            cell_ty,
            O,
        );
        let cell_slot = eb.cell(cell_ty, false, O);
        eb.effect(b0, OpKind::CellAlloc(cell_slot), O);
        eb.effect(
            b0,
            OpKind::CellStore {
                cell: cell_slot,
                v: cell_v,
            },
            O,
        );
        let r_cell = eb.op(
            b0,
            OpKind::BorrowView {
                root: Root::Cell(cell_slot),
                path: vec![],
                mutable: false,
            },
            cell_ref,
            O,
        );
        let lock_res_v = eb.op(
            b0,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: d_bmut.item,
                    link_name: d_bmut.link_name,
                },
                args: vec![r_cell],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(if use_mutex {
                    StandardOperation::MutexLock
                } else {
                    StandardOperation::RefCellBorrowMut
                }),
            },
            lock_ret_ty,
            O,
        );
        let (work_bb, g) = if use_mutex {
            let discr = eb.op(b0, OpKind::Discriminant(lock_res_v), bool_ty, O);
            let b_ok = eb.block();
            let b_err = eb.block();
            eb.terminate(
                b0,
                RTerm::Switch {
                    scrut: discr,
                    scrut_ty: bool_ty,
                    cases: vec![SwitchCase {
                        value: 0,
                        target: BlockTarget::bare(b_ok),
                    }],
                    default: BlockTarget::bare(b_err),
                },
            );
            eb.terminate(b_err, RTerm::Unreachable);
            let g_unwrapped = eb.op(
                b_ok,
                OpKind::Field {
                    base: lock_res_v,
                    variant: Some(0),
                    field: 0,
                },
                guard_mut_ty,
                O,
            );
            (b_ok, g_unwrapped)
        } else {
            (b0, lock_res_v)
        };

        let mut entry_refs = vec!["cell_new", "cell_bmut", "guard_dg"];
        let mut terminate_work_bb = true;

        match scenario {
            Scenario::MapAndPureHostOps => {
                // `OpKind::Call` with `CallSemantic::Host(HostPayload::Map { marker: "set" })`
                eb.effect(
                    work_bb,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: d_stub.item,
                            link_name: d_stub.link_name,
                        },
                        args: vec![],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Host(HostPayload::Map { marker: s_map_set }),
                    },
                    O,
                );
                // `OpKind::Host` with `HostPayload::Map { marker: "try_get" }`
                eb.effect(
                    work_bb,
                    OpKind::Host {
                        payload: HostPayload::Map { marker: s_map_get },
                        args: vec![],
                    },
                    O,
                );
                // `OpKind::Host` with `mires.host.isnull` (PureNonReentrant)
                eb.effect(
                    work_bb,
                    OpKind::Host {
                        payload: HostPayload::Marker {
                            section: s_isnull,
                            def: DefinitionId {
                                crate_id: 9,
                                local_hash: 1,
                            },
                            helpers: vec![],
                        },
                        args: vec![],
                    },
                    O,
                );
            }
            Scenario::MayThrowPropGet => {
                // `mires.host.propget` (`NonReentrantMayThrow`): allowed for RefCell, must fail
                // closed for Mutex due to unwind-poisoning!
                eb.effect(
                    work_bb,
                    OpKind::Host {
                        payload: HostPayload::Marker {
                            section: s_propget,
                            def: DefinitionId {
                                crate_id: 9,
                                local_hash: 2,
                            },
                            helpers: vec![],
                        },
                        args: vec![],
                    },
                    O,
                );
            }
            Scenario::DivergingPanicNoHook | Scenario::DivergingPanicWithCustomHook => {
                entry_refs.push("panic_bounds_check");
                entry_refs.push("rust_begin_unwind");
                if matches!(scenario, Scenario::DivergingPanicWithCustomHook) {
                    entry_refs.push("install_hook");
                }
                // Branch on `cond`: false -> diverging `panic_bounds_check`, true -> drop(g).
                let cond = eb.op(
                    work_bb,
                    OpKind::Const(ConstTree::Scalar {
                        bits: 1,
                        width: IntWidth::W8,
                    }),
                    bool_ty,
                    O,
                );
                let b_panic = eb.block();
                let b_ok = eb.block();
                eb.terminate(
                    work_bb,
                    RTerm::Switch {
                        scrut: cond,
                        scrut_ty: bool_ty,
                        cases: vec![SwitchCase {
                            value: 0,
                            target: BlockTarget::bare(b_panic),
                        }],
                        default: BlockTarget::bare(b_ok),
                    },
                );
                eb.effect(
                    b_panic,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: d_panic_bc.item,
                            link_name: d_panic_bc.link_name,
                        },
                        args: vec![],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                    O,
                );
                eb.terminate(b_panic, RTerm::Unreachable);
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
                terminate_work_bb = false;
            }
            Scenario::OpaqueHostInvoke => {
                eb.effect(
                    work_bb,
                    OpKind::Host {
                        payload: HostPayload::Marker {
                            section: s_invoke,
                            def: DefinitionId {
                                crate_id: 9,
                                local_hash: 3,
                            },
                            helpers: vec![],
                        },
                        args: vec![],
                    },
                    O,
                );
            }
            Scenario::OpaqueHostAdd => {
                eb.effect(
                    work_bb,
                    OpKind::Host {
                        payload: HostPayload::Marker {
                            section: s_add,
                            def: DefinitionId {
                                crate_id: 9,
                                local_hash: 4,
                            },
                            helpers: vec![],
                        },
                        args: vec![],
                    },
                    O,
                );
            }
            Scenario::OpaqueHostExtern => {
                eb.effect(
                    work_bb,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: d_stub.item,
                            link_name: d_stub.link_name,
                        },
                        args: vec![],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Host(HostPayload::Extern(ext_bytes)),
                    },
                    O,
                );
            }
        }
        if terminate_work_bb {
            eb.effect(
                work_bb,
                OpKind::Drop {
                    root: Root::Value(g),
                    path: vec![],
                    glue: DropGlue::Direct(d_gdg),
                },
                O,
            );
            eb.terminate(work_bb, RTerm::Return(None));
        }

        // `panic_bounds_check` calls `RCallee::Foreign { symbol: "rust_begin_unwind" }`.
        let mut pbc_b = FuncBuilder::new(d_panic_bc.item, mk_sig(vec![], never_ty, false));
        pbc_b.effect(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Foreign {
                    definition: DefinitionId {
                        crate_id: 4,
                        local_hash: 99,
                    },
                    symbol: s_unwind,
                },
                args: vec![],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            O,
        );
        pbc_b.terminate(FuncBuilder::ENTRY, RTerm::Unreachable);

        // `rust_begin_unwind` (`BodySemantic::PanicImpl`): branches on `PanicHasCustomHook`.
        // `true` arm performs an opaque `RCallee::Indirect` (custom hook invocation); `false` arm
        // calls `RCallee::Runtime { member: "js_abort" }`.
        let mut rbu_b = FuncBuilder::new(mk_item_id(407), mk_sig(vec![], never_ty, false));
        let rbu_e = FuncBuilder::ENTRY;
        let has_hook = rbu_b.op(
            rbu_e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: d_has_hook.item,
                    link_name: d_has_hook.link_name,
                },
                args: vec![],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::PanicHasCustomHook),
            },
            bool_ty,
            O,
        );
        let b_no_hook = rbu_b.block();
        let b_with_hook = rbu_b.block();
        rbu_b.terminate(
            rbu_e,
            RTerm::Switch {
                scrut: has_hook,
                scrut_ty: bool_ty,
                cases: vec![SwitchCase {
                    value: 0,
                    target: BlockTarget::bare(b_no_hook),
                }],
                default: BlockTarget::bare(b_with_hook),
            },
        );
        rbu_b.effect(
            b_no_hook,
            OpKind::Call {
                callee: RCallee::Runtime {
                    member: s_js_abort,
                    sysroot: true,
                },
                args: vec![],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            O,
        );
        rbu_b.terminate(b_no_hook, RTerm::Unreachable);
        let fp = rbu_b.op(b_with_hook, OpKind::Const(ConstTree::Unit), fn_ptr_ty, O);
        rbu_b.effect(
            b_with_hook,
            OpKind::Call {
                callee: RCallee::Indirect {
                    function: fp,
                    signature: fn_ptr_ty,
                },
                args: vec![],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            O,
        );
        rbu_b.terminate(b_with_hook, RTerm::Unreachable);

        let mut hh_b = FuncBuilder::new(d_has_hook.item, mk_sig(vec![], bool_ty, false));
        let cfalse = hh_b.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W8,
            }),
            bool_ty,
            O,
        );
        hh_b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(cfalse)));

        let mut ih_b = FuncBuilder::new(d_install_hook.item, mk_sig(vec![], unit, false));
        ih_b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));

        let items = vec![
            mk_item(
                "entry",
                1,
                &interns,
                BodySemantic::Ordinary,
                mk_sig(vec![], unit, false),
                entry_refs,
                true,
            ),
            mk_item(
                "cell_new",
                400,
                &interns,
                BodySemantic::Standard(if use_mutex {
                    StandardOperation::MutexNew
                } else {
                    StandardOperation::RefCellNew
                }),
                mk_sig(vec![i32_ty], cell_ty, false),
                vec![],
                false,
            ),
            mk_item(
                "cell_bmut",
                401,
                &interns,
                BodySemantic::Standard(if use_mutex {
                    StandardOperation::MutexLock
                } else {
                    StandardOperation::RefCellBorrowMut
                }),
                mk_sig(vec![cell_ref], lock_ret_ty, false),
                vec![],
                false,
            ),
            mk_item(
                "guard_dg",
                402,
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
                "panic_bounds_check",
                404,
                &interns,
                BodySemantic::Ordinary,
                mk_sig(vec![], never_ty, false),
                vec!["rust_begin_unwind"],
                false,
            ),
            mk_item(
                "has_custom_hook",
                405,
                &interns,
                BodySemantic::Standard(StandardOperation::PanicHasCustomHook),
                mk_sig(vec![], bool_ty, false),
                vec![],
                false,
            ),
            mk_item(
                "install_hook",
                406,
                &interns,
                BodySemantic::Standard(StandardOperation::PanicHookInstall),
                mk_sig(vec![], unit, false),
                vec![],
                false,
            ),
            mk_item(
                "rust_begin_unwind",
                407,
                &interns,
                BodySemantic::PanicImpl,
                mk_sig(vec![], never_ty, false),
                vec!["has_custom_hook"],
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
            JsName::new("panic_bounds_check".to_owned()),
            Ok(pbc_b.finish()),
        );
        funcs.insert(
            JsName::new("rust_begin_unwind".to_owned()),
            Ok(rbu_b.finish()),
        );
        funcs.insert(JsName::new("has_custom_hook".to_owned()), Ok(hh_b.finish()));
        funcs.insert(JsName::new("install_hook".to_owned()), Ok(ih_b.finish()));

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
    };

    assert!(
        run(Scenario::MapAndPureHostOps, false),
        "RefCell cell_form must commit across mires.map.* and pure host ops"
    );
    assert!(
        run(Scenario::MayThrowPropGet, false),
        "RefCell cell_form must commit across NonReentrantMayThrow mires.host.propget"
    );
    assert!(
        run(Scenario::MapAndPureHostOps, true),
        "Mutex cell_form must commit across PureNonReentrant mires.map.* and isnull"
    );
    assert!(
        !run(Scenario::MayThrowPropGet, true),
        "Mutex cell_form must fail closed on NonReentrantMayThrow mires.host.propget (unwind poison)"
    );
    assert!(
        run(Scenario::DivergingPanicNoHook, false),
        "RefCell cell_form must commit across diverging panic with dead PanicHasCustomHook branch"
    );
    assert!(
        !run(Scenario::DivergingPanicWithCustomHook, false),
        "RefCell cell_form must fail closed when PanicHookInstall is reachable"
    );
    assert!(
        !run(Scenario::OpaqueHostInvoke, false),
        "RefCell cell_form must fail closed on HostIntrinsic::Invoke"
    );
    assert!(
        !run(Scenario::OpaqueHostAdd, false),
        "RefCell cell_form must fail closed on HostIntrinsic::Add (valueOf/toString reentrancy)"
    );
    assert!(
        !run(Scenario::OpaqueHostExtern, false),
        "RefCell cell_form must fail closed on HostPayload::Extern"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "tests repr-opaque vs non-opaque HostPayload auditing for Rc, RefCell, and escaping guards"
)]
fn host_payload_repr_opaque_unlocks_rc_and_cell_while_failing_closed_on_raw_and_guards() {
    use mires_object::jir::semantic::HostPayload;

    #[derive(Clone, Copy)]
    enum HostCase {
        OpaqueToFromJsHostOp,
        OpaqueToFromJsCallOp,
        BoxNewAndCallbackAndMap,
        RawToJsHostOp,
        RawToJsCallOp,
        RawFromJsHostOp,
        InvokeHostOp,
        PropGetHostOp,
        ObjLitHostOp,
        OpaqueToJsEscapingGuard,
        OpaqueToJsEscapingNestedGuard,
    }

    let run = |case: HostCase| -> (bool, bool) {
        let mut interns = Interns::new();
        let unit = TypeId(1);
        let i32_ty = TypeId(2);
        let js_val = TypeId(3);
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
                    crate_id: 9,
                    local_hash: 3,
                },
                args: vec![],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::Host,
                kind: AdtKind::Struct {
                    name: mires_object::jir::StrId(0),
                    fields: IndexVec::new(),
                    meta: StructMeta {
                        boundary_kind: StructBoundaryKind::HostAny,
                        ..StructMeta::default()
                    },
                },
            },
            4,
            false,
            DropKind::None,
        ));

        let rc_ty = mk_rc_ty(&mut interns, 10, i32_ty);
        let rc_ref = mk_ref(&mut interns, 11, rc_ty, false);
        let rc_mut = mk_ref(&mut interns, 12, rc_ty, true);
        let (cell_ty, guard_ty, _guard_mut_ty) = mk_refcell_bundle(&mut interns, 20, i32_ty);
        let cell_ref = mk_ref(&mut interns, 25, cell_ty, false);
        let guard_ref = mk_ref(&mut interns, 26, guard_ty, true);
        let guard_wrap = TypeId(27);
        let f_g = interns.intern_str("g");
        interns.types.insert(mk_desc(
            27,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 9,
                    local_hash: 27,
                },
                args: vec![guard_ty],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: mires_object::jir::StrId(0),
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(f_g),
                        ty: guard_ty,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            8,
            true,
            DropKind::Structural,
        ));

        let d_rc_new = mk_direct_ref(&mut interns, "rc_new", 500);
        let d_rc_clone = mk_direct_ref(&mut interns, "rc_clone", 501);
        let d_rc_dg = mk_direct_ref(&mut interns, "rc_dg", 502);
        let d_cell_new = mk_direct_ref(&mut interns, "cell_new", 503);
        let d_cell_borrow = mk_direct_ref(&mut interns, "cell_borrow", 504);
        let d_guard_dg = mk_direct_ref(&mut interns, "guard_dg", 505);
        let d_host_stub = mk_direct_ref(&mut interns, "host_stub", 506);

        let s_opaque_to = interns.intern_str("mires.host.opaquetojs");
        let s_opaque_from = interns.intern_str("mires.host.opaquefromjs");
        let s_raw_to = interns.intern_str("mires.host.rawtojs");
        let s_raw_from = interns.intern_str("mires.host.rawfromjs");
        let s_boxnew = interns.intern_str("mires.host.boxnew");
        let s_cb0 = interns.intern_str("mires.host.callback0");
        let s_invoke = interns.intern_str("mires.host.invoke");
        let s_propget = interns.intern_str("mires.host.propget");
        let s_objlit = interns.intern_str("mires.host.objlit");
        let s_map_set = interns.intern_str("set");

        let mk_marker = |section| HostPayload::Marker {
            section,
            def: DefinitionId {
                crate_id: 9,
                local_hash: 99,
            },
            helpers: vec![],
        };

        let mut eb = FuncBuilder::new(mk_item_id(1), mk_sig(vec![], unit, false));
        let b0 = FuncBuilder::ENTRY;
        let c7 = eb.op(
            b0,
            OpKind::Const(ConstTree::Scalar {
                bits: 7,
                width: IntWidth::W32,
            }),
            i32_ty,
            O,
        );
        let rc_v = eb.op(
            b0,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: d_rc_new.item,
                    link_name: d_rc_new.link_name,
                },
                args: vec![c7],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::RcNew),
            },
            rc_ty,
            O,
        );
        let rc_r = eb.op(
            b0,
            OpKind::BorrowView {
                root: Root::Value(rc_v),
                path: vec![],
                mutable: false,
            },
            rc_ref,
            O,
        );
        let rc_v2 = eb.op(
            b0,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: d_rc_clone.item,
                    link_name: d_rc_clone.link_name,
                },
                args: vec![rc_r],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::RcClone),
            },
            rc_ty,
            O,
        );
        let cell_slot = eb.cell(cell_ty, false, O);
        let cell_v = eb.op(
            b0,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: d_cell_new.item,
                    link_name: d_cell_new.link_name,
                },
                args: vec![c7],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::RefCellNew),
            },
            cell_ty,
            O,
        );
        eb.effect(
            b0,
            OpKind::CellStore {
                cell: cell_slot,
                v: cell_v,
            },
            O,
        );
        let c_ref = eb.op(
            b0,
            OpKind::BorrowView {
                root: Root::Cell(cell_slot),
                path: vec![],
                mutable: false,
            },
            cell_ref,
            O,
        );

        match case {
            HostCase::OpaqueToFromJsHostOp => {
                let raw = eb.op(
                    b0,
                    OpKind::Host {
                        payload: mk_marker(s_opaque_to),
                        args: vec![rc_v2],
                    },
                    js_val,
                    O,
                );
                let _recovered = eb.op(
                    b0,
                    OpKind::Host {
                        payload: mk_marker(s_opaque_from),
                        args: vec![raw],
                    },
                    rc_ty,
                    O,
                );
            }
            HostCase::OpaqueToFromJsCallOp => {
                let raw = eb.op(
                    b0,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: d_host_stub.item,
                            link_name: d_host_stub.link_name,
                        },
                        args: vec![rc_v2],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Host(mk_marker(s_opaque_to)),
                    },
                    js_val,
                    O,
                );
                let _recovered = eb.op(
                    b0,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: d_host_stub.item,
                            link_name: d_host_stub.link_name,
                        },
                        args: vec![raw],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Host(mk_marker(s_opaque_from)),
                    },
                    rc_ty,
                    O,
                );
            }
            HostCase::BoxNewAndCallbackAndMap => {
                let bx = eb.op(
                    b0,
                    OpKind::Host {
                        payload: mk_marker(s_boxnew),
                        args: vec![rc_v2],
                    },
                    js_val,
                    O,
                );
                let _cb = eb.op(
                    b0,
                    OpKind::Host {
                        payload: mk_marker(s_cb0),
                        args: vec![c_ref],
                    },
                    js_val,
                    O,
                );
                eb.effect(
                    b0,
                    OpKind::Host {
                        payload: HostPayload::Map { marker: s_map_set },
                        args: vec![bx, c7, rc_v],
                    },
                    O,
                );
            }
            HostCase::RawToJsHostOp => {
                let _raw = eb.op(
                    b0,
                    OpKind::Host {
                        payload: mk_marker(s_raw_to),
                        args: vec![rc_v2],
                    },
                    js_val,
                    O,
                );
            }
            HostCase::RawToJsCallOp => {
                let _raw = eb.op(
                    b0,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: d_host_stub.item,
                            link_name: d_host_stub.link_name,
                        },
                        args: vec![rc_v2],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Host(mk_marker(s_raw_to)),
                    },
                    js_val,
                    O,
                );
            }
            HostCase::RawFromJsHostOp => {
                let j = eb.op(b0, OpKind::Const(ConstTree::Unit), js_val, O);
                let _recovered = eb.op(
                    b0,
                    OpKind::Host {
                        payload: mk_marker(s_raw_from),
                        args: vec![j],
                    },
                    rc_ty,
                    O,
                );
            }
            HostCase::InvokeHostOp => {
                eb.effect(
                    b0,
                    OpKind::Host {
                        payload: mk_marker(s_invoke),
                        args: vec![rc_v2],
                    },
                    O,
                );
            }
            HostCase::PropGetHostOp => {
                eb.effect(
                    b0,
                    OpKind::Host {
                        payload: mk_marker(s_propget),
                        args: vec![rc_v2],
                    },
                    O,
                );
            }
            HostCase::ObjLitHostOp => {
                eb.effect(
                    b0,
                    OpKind::Host {
                        payload: mk_marker(s_objlit),
                        args: vec![rc_v2],
                    },
                    O,
                );
            }
            HostCase::OpaqueToJsEscapingGuard => {
                let g = eb.op(
                    b0,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: d_cell_borrow.item,
                            link_name: d_cell_borrow.link_name,
                        },
                        args: vec![c_ref],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Standard(StandardOperation::RefCellBorrow),
                    },
                    guard_ty,
                    O,
                );
                let _escaped = eb.op(
                    b0,
                    OpKind::Host {
                        payload: mk_marker(s_opaque_to),
                        args: vec![g],
                    },
                    js_val,
                    O,
                );
                eb.effect(
                    b0,
                    OpKind::Drop {
                        root: Root::Value(g),
                        path: vec![],
                        glue: DropGlue::Direct(d_guard_dg),
                    },
                    O,
                );
            }
            HostCase::OpaqueToJsEscapingNestedGuard => {
                let g = eb.op(
                    b0,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: d_cell_borrow.item,
                            link_name: d_cell_borrow.link_name,
                        },
                        args: vec![c_ref],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Standard(StandardOperation::RefCellBorrow),
                    },
                    guard_ty,
                    O,
                );
                let gw = eb.op(b0, OpKind::Const(ConstTree::Unit), guard_wrap, O);
                let _escaped = eb.op(
                    b0,
                    OpKind::Host {
                        payload: mk_marker(s_opaque_to),
                        args: vec![gw],
                    },
                    js_val,
                    O,
                );
                eb.effect(
                    b0,
                    OpKind::Drop {
                        root: Root::Value(g),
                        path: vec![],
                        glue: DropGlue::Direct(d_guard_dg),
                    },
                    O,
                );
            }
        }

        if !matches!(
            case,
            HostCase::OpaqueToJsEscapingGuard | HostCase::OpaqueToJsEscapingNestedGuard
        ) {
            let g = eb.op(
                b0,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: d_cell_borrow.item,
                        link_name: d_cell_borrow.link_name,
                    },
                    args: vec![c_ref],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::RefCellBorrow),
                },
                guard_ty,
                O,
            );
            eb.effect(
                b0,
                OpKind::Drop {
                    root: Root::Value(g),
                    path: vec![],
                    glue: DropGlue::Direct(d_guard_dg),
                },
                O,
            );
        }

        eb.effect(
            b0,
            OpKind::Drop {
                root: Root::Value(rc_v),
                path: vec![],
                glue: DropGlue::Direct(d_rc_dg),
            },
            O,
        );
        eb.terminate(b0, RTerm::Return(None));

        let items = vec![
            mk_item(
                "entry",
                1,
                &interns,
                BodySemantic::Ordinary,
                mk_sig(vec![], unit, false),
                vec![
                    "rc_new",
                    "rc_clone",
                    "rc_dg",
                    "cell_new",
                    "cell_borrow",
                    "guard_dg",
                ],
                true,
            ),
            mk_item(
                "rc_new",
                500,
                &interns,
                BodySemantic::Standard(StandardOperation::RcNew),
                mk_sig(vec![i32_ty], rc_ty, false),
                vec![],
                false,
            ),
            mk_item(
                "rc_clone",
                501,
                &interns,
                BodySemantic::Standard(StandardOperation::RcClone),
                mk_sig(vec![rc_ref], rc_ty, false),
                vec![],
                false,
            ),
            mk_item(
                "rc_dg",
                502,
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
                "cell_new",
                503,
                &interns,
                BodySemantic::Standard(StandardOperation::RefCellNew),
                mk_sig(vec![i32_ty], cell_ty, false),
                vec![],
                false,
            ),
            mk_item(
                "cell_borrow",
                504,
                &interns,
                BodySemantic::Standard(StandardOperation::RefCellBorrow),
                mk_sig(vec![cell_ref], guard_ty, false),
                vec![],
                false,
            ),
            mk_item(
                "guard_dg",
                505,
                &interns,
                BodySemantic::DropGlue {
                    ty: guard_ty,
                    loop_bound: DropGlueLoop::General,
                },
                mk_sig(vec![guard_ref], unit, false),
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
        let heap = HeapPlan::default();
        let cx = ReprCx {
            opts: &opts,
            drop_glue: &drop_glue,
            heap: &heap,
        };
        let mut outcome = ReprOutcome::default();
        plan_and_commit(&table, &funcs, &live, &cx, true, &mut outcome);
        (
            outcome.committed_rc_cell_types.contains(&rc_ty),
            outcome.committed_rc_cell_types.contains(&cell_ty),
        )
    };

    assert_eq!(
        run(HostCase::OpaqueToFromJsHostOp),
        (true, true),
        "OpKind::Host opaquetojs/opaquefromjs must preserve Rc and RefCell"
    );
    assert_eq!(
        run(HostCase::OpaqueToFromJsCallOp),
        (true, true),
        "CallSemantic::Host opaquetojs/opaquefromjs must preserve Rc and RefCell"
    );
    assert_eq!(
        run(HostCase::BoxNewAndCallbackAndMap),
        (true, true),
        "repr-opaque boxnew/callback0/map host ops must preserve Rc and RefCell"
    );
    assert!(
        !run(HostCase::RawToJsHostOp).0,
        "OpKind::Host mires.host.rawtojs must fail closed and disqualify Rc"
    );
    assert!(
        !run(HostCase::RawToJsCallOp).0,
        "CallSemantic::Host mires.host.rawtojs must fail closed and disqualify Rc"
    );
    assert!(
        !run(HostCase::RawFromJsHostOp).0,
        "OpKind::Host mires.host.rawfromjs must fail closed and disqualify Rc"
    );
    assert!(
        !run(HostCase::InvokeHostOp).0,
        "mires.host.invoke must fail closed and disqualify Rc"
    );
    assert!(
        !run(HostCase::PropGetHostOp).0,
        "mires.host.propget must fail closed and disqualify Rc"
    );
    assert!(
        !run(HostCase::ObjLitHostOp).0,
        "mires.host.objlit must fail closed and disqualify Rc"
    );
    assert!(
        !run(HostCase::OpaqueToJsEscapingGuard).1,
        "direct RefCell guard crossing even opaquetojs must fail closed"
    );
    assert!(
        !run(HostCase::OpaqueToJsEscapingNestedGuard).1,
        "nested RefCell guard inside ADT crossing opaquetojs must fail closed"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "tests Box<[T; N]> -> Box<[T]> and outer Box/Rc -> dyn Trait coercions plus nested structural fail-closed cases"
)]
fn box_array_to_slice_and_outer_smart_ptr_dyn_coercions() {
    #[derive(Clone, Copy)]
    enum CoerceCase {
        BoxArrayToSliceGlobal,
        BoxArrayToSliceCustomAlloc,
        BoxClosureCapturingRcAndCellToDynFn,
        RcHolderCapturingRcAndCellToDynTrait,
        BoxDirectCellToDynTrait,
        BoxDirectRcToDynTrait,
        BoxNestedRefCellUnsize,
    }

    let run = |case: CoerceCase| -> (bool, bool, bool) {
        let mut interns = Interns::new();
        let unit = TypeId(1);
        let i32_ty = TypeId(2);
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

        let rc_ty = mk_rc_ty(&mut interns, 10, i32_ty);
        let rc_ref = mk_ref(&mut interns, 11, rc_ty, false);
        let rc_mut = mk_ref(&mut interns, 12, rc_ty, true);
        let (cell_ty, guard_ty, _guard_mut_ty) = mk_refcell_bundle(&mut interns, 20, i32_ty);
        let cell_ref = mk_ref(&mut interns, 25, cell_ty, false);
        let guard_ref = mk_ref(&mut interns, 26, guard_ty, true);

        let dyn_trait = TypeId(30);
        interns.types.insert(mk_desc(
            30,
            TypeKind::Dynamic {
                principal: Some(DefinitionId {
                    crate_id: 9,
                    local_hash: 30,
                }),
                auto: vec![],
            },
            0,
            true,
            DropKind::None,
        ));

        let mk_box = |interns: &mut Interns, id: u128, pointee: TypeId, alloc: HeapAllocator| {
            interns.types.insert(mk_desc(
                id,
                TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 2,
                        local_hash: id as u64,
                    },
                    args: vec![pointee],
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name: mires_object::jir::StrId(0),
                        fields: IndexVec::new(),
                        meta: StructMeta {
                            candidate: StructCandidate::Box(alloc),
                            ..StructMeta::default()
                        },
                    },
                },
                4,
                false,
                DropKind::Own,
            ));
            TypeId(id)
        };

        // Arrays & slices for `Box<[Rc<i32>; 2]> -> Box<[Rc<i32>]>` and `RefCell`
        let arr_rc = TypeId(40);
        let slice_rc = TypeId(41);
        interns.types.insert(mk_desc(
            40,
            TypeKind::Array {
                element: rc_ty,
                length: 2,
            },
            8,
            true,
            DropKind::Structural,
        ));
        interns.types.insert(mk_desc(
            41,
            TypeKind::Slice(rc_ty),
            0,
            true,
            DropKind::Structural,
        ));
        let arr_cell = TypeId(42);
        let slice_cell = TypeId(43);
        interns.types.insert(mk_desc(
            42,
            TypeKind::Array {
                element: cell_ty,
                length: 2,
            },
            16,
            true,
            DropKind::None,
        ));
        interns.types.insert(mk_desc(
            43,
            TypeKind::Slice(cell_ty),
            0,
            true,
            DropKind::None,
        ));

        let box_arr_rc_global = mk_box(&mut interns, 44, arr_rc, HeapAllocator::Global);
        let box_slice_rc_global = mk_box(&mut interns, 45, slice_rc, HeapAllocator::Global);
        let box_arr_cell_global = mk_box(&mut interns, 46, arr_cell, HeapAllocator::Global);
        let box_slice_cell_global = mk_box(&mut interns, 47, slice_cell, HeapAllocator::Global);
        let box_arr_rc_custom = mk_box(&mut interns, 48, arr_rc, HeapAllocator::Custom);
        let box_slice_rc_custom = mk_box(&mut interns, 49, slice_rc, HeapAllocator::Custom);

        // Closure capturing `Rc<i32>` and `RefCell<i32>` -> `Box<dyn Fn>`
        let closure_ty = TypeId(50);
        interns.types.insert(mk_desc(
            50,
            TypeKind::Closure {
                def: DefinitionId {
                    crate_id: 9,
                    local_hash: 50,
                },
                upvars: vec![rc_ty, cell_ty],
                fn_pointer_shim: None,
            },
            12,
            true,
            DropKind::Structural,
        ));
        let box_closure = mk_box(&mut interns, 51, closure_ty, HeapAllocator::Global);
        let box_dyn = mk_box(&mut interns, 52, dyn_trait, HeapAllocator::Global);

        // Outer `Rc<Holder { Rc<i32>, RefCell<i32> }> -> Rc<dyn Trait>`
        let holder_ty = TypeId(53);
        let f_rc = interns.intern_str("r");
        let f_c = interns.intern_str("c");
        interns.types.insert(mk_desc(
            53,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 9,
                    local_hash: 53,
                },
                args: vec![],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: mires_object::jir::StrId(0),
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(f_rc),
                            ty: rc_ty,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(f_c),
                            ty: cell_ty,
                            offset: 4,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            12,
            true,
            DropKind::None,
        ));
        let outer_rc_holder = mk_rc_ty(&mut interns, 54, holder_ty);
        let outer_rc_holder_mut = mk_ref(&mut interns, 55, outer_rc_holder, true);
        let outer_rc_dyn = mk_rc_ty(&mut interns, 56, dyn_trait);

        // Direct `Box<RefCell<i32>> -> Box<dyn Trait>` and `Box<Rc<i32>> -> Box<dyn Trait>`
        let box_cell = mk_box(&mut interns, 57, cell_ty, HeapAllocator::Global);
        let box_rc = mk_box(&mut interns, 58, rc_ty, HeapAllocator::Global);

        // Nested structural unsizing `Box<RefCell<i32>> -> Box<RefCell<dyn Trait>>`
        let refcell_dyn = TypeId(59);
        interns.types.insert(mk_desc(
            59,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 59,
                },
                args: vec![dyn_trait],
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
            0,
            true,
            DropKind::None,
        ));
        let box_refcell_dyn = mk_box(&mut interns, 60, refcell_dyn, HeapAllocator::Global);

        let d_rc_new = mk_direct_ref(&mut interns, "rc_new", 600);
        let d_rc_clone = mk_direct_ref(&mut interns, "rc_clone", 601);
        let d_rc_dg = mk_direct_ref(&mut interns, "rc_dg", 602);
        let d_cell_new = mk_direct_ref(&mut interns, "cell_new", 603);
        let d_cell_borrow = mk_direct_ref(&mut interns, "cell_borrow", 604);
        let d_guard_dg = mk_direct_ref(&mut interns, "guard_dg", 605);
        let d_outer_rc_new = mk_direct_ref(&mut interns, "outer_rc_new", 606);
        let d_outer_rc_dg = mk_direct_ref(&mut interns, "outer_rc_dg", 607);

        let mut eb = FuncBuilder::new(mk_item_id(1), mk_sig(vec![], unit, false));
        let b0 = FuncBuilder::ENTRY;
        let c7 = eb.op(
            b0,
            OpKind::Const(ConstTree::Scalar {
                bits: 7,
                width: IntWidth::W32,
            }),
            i32_ty,
            O,
        );
        let rc_v = eb.op(
            b0,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: d_rc_new.item,
                    link_name: d_rc_new.link_name,
                },
                args: vec![c7],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::RcNew),
            },
            rc_ty,
            O,
        );
        let rc_r = eb.op(
            b0,
            OpKind::BorrowView {
                root: Root::Value(rc_v),
                path: vec![],
                mutable: false,
            },
            rc_ref,
            O,
        );
        let _rc_v2 = eb.op(
            b0,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: d_rc_clone.item,
                    link_name: d_rc_clone.link_name,
                },
                args: vec![rc_r],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::RcClone),
            },
            rc_ty,
            O,
        );
        let cell_v = eb.op(
            b0,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: d_cell_new.item,
                    link_name: d_cell_new.link_name,
                },
                args: vec![c7],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::RefCellNew),
            },
            cell_ty,
            O,
        );
        let c_ref = eb.op(
            b0,
            OpKind::BorrowView {
                root: Root::Value(cell_v),
                path: vec![],
                mutable: false,
            },
            cell_ref,
            O,
        );
        let g = eb.op(
            b0,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: d_cell_borrow.item,
                    link_name: d_cell_borrow.link_name,
                },
                args: vec![c_ref],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::RefCellBorrow),
            },
            guard_ty,
            O,
        );
        eb.effect(
            b0,
            OpKind::Drop {
                root: Root::Value(g),
                path: vec![],
                glue: DropGlue::Direct(d_guard_dg),
            },
            O,
        );
        let holder = eb.op(
            b0,
            OpKind::Aggregate {
                ty: holder_ty,
                variant: 0,
                active_field: None,
                fields: vec![rc_v, cell_v],
            },
            holder_ty,
            O,
        );
        let outer_rc_v = eb.op(
            b0,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: d_outer_rc_new.item,
                    link_name: d_outer_rc_new.link_name,
                },
                args: vec![holder],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::RcNew),
            },
            outer_rc_holder,
            O,
        );

        let mut emit_cast = |from_ty: TypeId, to_ty: TypeId| {
            let src = eb.op(b0, OpKind::Const(ConstTree::Unit), from_ty, O);
            let _dst = eb.op(
                b0,
                OpKind::Cast {
                    kind: CastKind::PointerCoercion,
                    v: src,
                    from: from_ty,
                    to: to_ty,
                },
                to_ty,
                O,
            );
        };

        match case {
            CoerceCase::BoxArrayToSliceGlobal => {
                emit_cast(box_arr_rc_global, box_slice_rc_global);
                emit_cast(box_arr_cell_global, box_slice_cell_global);
            }
            CoerceCase::BoxArrayToSliceCustomAlloc => {
                emit_cast(box_arr_rc_custom, box_slice_rc_custom);
            }
            CoerceCase::BoxClosureCapturingRcAndCellToDynFn => {
                emit_cast(box_closure, box_dyn);
            }
            CoerceCase::RcHolderCapturingRcAndCellToDynTrait => {
                let _dst = eb.op(
                    b0,
                    OpKind::Cast {
                        kind: CastKind::PointerCoercion,
                        v: outer_rc_v,
                        from: outer_rc_holder,
                        to: outer_rc_dyn,
                    },
                    outer_rc_dyn,
                    O,
                );
            }
            CoerceCase::BoxDirectCellToDynTrait => {
                emit_cast(box_cell, box_dyn);
            }
            CoerceCase::BoxDirectRcToDynTrait => {
                emit_cast(box_rc, box_dyn);
            }
            CoerceCase::BoxNestedRefCellUnsize => {
                emit_cast(box_cell, box_refcell_dyn);
            }
        }

        eb.effect(
            b0,
            OpKind::Drop {
                root: Root::Value(outer_rc_v),
                path: vec![],
                glue: DropGlue::Direct(d_outer_rc_dg),
            },
            O,
        );
        eb.effect(
            b0,
            OpKind::Drop {
                root: Root::Value(rc_v),
                path: vec![],
                glue: DropGlue::Direct(d_rc_dg),
            },
            O,
        );
        eb.terminate(b0, RTerm::Return(None));

        let items = vec![
            mk_item(
                "entry",
                1,
                &interns,
                BodySemantic::Ordinary,
                mk_sig(vec![], unit, false),
                vec![
                    "rc_new",
                    "rc_clone",
                    "rc_dg",
                    "cell_new",
                    "cell_borrow",
                    "guard_dg",
                    "outer_rc_new",
                    "outer_rc_dg",
                ],
                true,
            ),
            mk_item(
                "rc_new",
                600,
                &interns,
                BodySemantic::Standard(StandardOperation::RcNew),
                mk_sig(vec![i32_ty], rc_ty, false),
                vec![],
                false,
            ),
            mk_item(
                "rc_clone",
                601,
                &interns,
                BodySemantic::Standard(StandardOperation::RcClone),
                mk_sig(vec![rc_ref], rc_ty, false),
                vec![],
                false,
            ),
            mk_item(
                "rc_dg",
                602,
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
                "cell_new",
                603,
                &interns,
                BodySemantic::Standard(StandardOperation::RefCellNew),
                mk_sig(vec![i32_ty], cell_ty, false),
                vec![],
                false,
            ),
            mk_item(
                "cell_borrow",
                604,
                &interns,
                BodySemantic::Standard(StandardOperation::RefCellBorrow),
                mk_sig(vec![cell_ref], guard_ty, false),
                vec![],
                false,
            ),
            mk_item(
                "guard_dg",
                605,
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
                "outer_rc_new",
                606,
                &interns,
                BodySemantic::Standard(StandardOperation::RcNew),
                mk_sig(vec![holder_ty], outer_rc_holder, false),
                vec![],
                false,
            ),
            mk_item(
                "outer_rc_dg",
                607,
                &interns,
                BodySemantic::DropGlue {
                    ty: outer_rc_holder,
                    loop_bound: DropGlueLoop::General,
                },
                mk_sig(vec![outer_rc_holder_mut], unit, false),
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
        let mut outer_new_b = FuncBuilder::new(
            d_outer_rc_new.item,
            mk_sig(vec![holder_ty], outer_rc_holder, false),
        );
        let _h_param = outer_new_b.param(holder_ty, O);
        let outer_ret = outer_new_b.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Unit),
            outer_rc_holder,
            O,
        );
        outer_new_b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(outer_ret)));

        let mut outer_dg_b = FuncBuilder::new(
            d_outer_rc_dg.item,
            mk_sig(vec![outer_rc_holder_mut], unit, false),
        );
        let _dg_param = outer_dg_b.param(outer_rc_holder_mut, O);
        outer_dg_b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));

        let mut funcs: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::new();
        funcs.insert(JsName::new("entry".to_owned()), Ok(eb.finish()));
        funcs.insert(
            JsName::new("outer_rc_new".to_owned()),
            Ok(outer_new_b.finish()),
        );
        funcs.insert(
            JsName::new("outer_rc_dg".to_owned()),
            Ok(outer_dg_b.finish()),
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
        (
            outcome.committed_rc_cell_types.contains(&rc_ty),
            outcome.committed_rc_cell_types.contains(&cell_ty),
            outcome.committed_rc_cell_types.contains(&outer_rc_holder),
        )
    };

    assert_eq!(
        run(CoerceCase::BoxArrayToSliceGlobal),
        (true, true, true),
        "Box<[T; N], Global> -> Box<[T], Global> must preserve Rc and RefCell element types"
    );
    assert!(
        !run(CoerceCase::BoxArrayToSliceCustomAlloc).0,
        "Box<[T; N], Custom> -> Box<[T], Custom> must fail closed"
    );
    assert_eq!(
        run(CoerceCase::BoxClosureCapturingRcAndCellToDynFn),
        (true, true, true),
        "Box<Closure {{ Rc, RefCell }}, Global> -> Box<dyn Fn, Global> must preserve captured Rc and RefCell"
    );
    assert_eq!(
        run(CoerceCase::RcHolderCapturingRcAndCellToDynTrait),
        (true, true, false),
        "Rc<Holder, Global> -> Rc<dyn Trait, Global> must disqualify outer Rc<Holder> while preserving captured inner Rc and RefCell"
    );
    assert!(
        !run(CoerceCase::BoxDirectCellToDynTrait).1,
        "Box<RefCell<i32>, Global> -> Box<dyn Trait, Global> must disqualify direct pointee RefCell"
    );
    assert!(
        !run(CoerceCase::BoxDirectRcToDynTrait).0,
        "Box<Rc<i32>, Global> -> Box<dyn Trait, Global> must disqualify direct pointee Rc"
    );
    assert!(
        !run(CoerceCase::BoxNestedRefCellUnsize).1,
        "nested structural unsizing Box<RefCell<i32>> -> Box<RefCell<dyn Trait>> must fail closed"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "tests transitive diverging panic fixpoint across multi-hop chains, cycles, Mutex poisoning, and opaque callees"
)]
fn transitive_diverging_panic_fixpoint_commits_refcell_and_fails_closed_on_mutex_or_opaque() {
    use mires_jir_ssa::repr::SwitchCase;
    use mires_object::jir::types::{
        EnumTagLayout, SpecializedEnumRepr, VariantDescriptor, WireEnumRepr,
    };

    #[derive(Clone, Copy)]
    enum PanicChainCase {
        MultiHopAbortChain,
        CyclicDivergingChain,
        WithCustomPanicHook,
        TransitiveIndirectCall,
        TransitiveNonNoopDrop,
        TransitiveCellBorrow,
        TransitiveExternalForeign,
    }

    let run = |case: PanicChainCase, use_mutex: bool| -> bool {
        let mut interns = Interns::new();
        let unit = TypeId(1);
        let bool_ty = TypeId(2);
        let i32_ty = TypeId(3);
        let never_ty = TypeId(4);
        let fn_ptr_ty = TypeId(5);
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
                signed: true,
                width: IntWidth::W32,
            },
            4,
            false,
            DropKind::None,
        ));
        interns
            .types
            .insert(mk_desc(4, TypeKind::Never, 0, false, DropKind::None));
        let unit_sig_id = interns.intern_sig(mires_object::jir::types::SigDescriptor {
            inputs: vec![],
            output: unit,
            abi: mires_object::jir::types::SigAbi::Rust,
            track_caller: false,
            unwind: false,
        });
        interns.types.insert(mk_desc(
            5,
            TypeKind::FnPtr { sig: unit_sig_id },
            4,
            false,
            DropKind::None,
        ));

        let (cell_ty, guard_mut_ty, lock_ret_ty) = if use_mutex {
            let s_ok = interns.intern_str("Ok");
            let s_err = interns.intern_str("Err");
            let s_f0 = interns.intern_str("_0");
            let s_pe = interns.intern_str("PoisonError");
            let cell = TypeId(10);
            interns.types.insert(mk_desc(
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
                        fields: IndexVec::new(),
                        meta: StructMeta {
                            candidate: StructCandidate::Mutex,
                            ..StructMeta::default()
                        },
                    },
                },
                8,
                true,
                DropKind::None,
            ));
            let guard = TypeId(12);
            interns.types.insert(mk_desc(
                12,
                TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 2,
                        local_hash: 12,
                    },
                    args: vec![i32_ty],
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name: mires_object::jir::StrId(0),
                        fields: IndexVec::new(),
                        meta: StructMeta {
                            candidate: StructCandidate::MutexGuard,
                            ..StructMeta::default()
                        },
                    },
                },
                8,
                true,
                DropKind::Structural,
            ));
            let poison = TypeId(13);
            interns.types.insert(mk_desc(
                13,
                TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 2,
                        local_hash: 13,
                    },
                    args: vec![guard],
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name: s_pe,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Name(s_f0),
                            ty: guard,
                            offset: 0,
                        }]),
                        meta: StructMeta::default(),
                    },
                },
                8,
                true,
                DropKind::Structural,
            ));
            let lock_res = TypeId(14);
            let mut res_desc = mk_desc(
                14,
                TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 2,
                        local_hash: 14,
                    },
                    args: vec![guard, poison],
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Enum {
                        variants: IndexVec::from(vec![
                            VariantDescriptor {
                                name: s_ok,
                                logical_discr: 0,
                                fields: IndexVec::from(vec![FieldDescriptor {
                                    key: FieldKey::Name(s_f0),
                                    ty: guard,
                                    offset: 0,
                                }]),
                            },
                            VariantDescriptor {
                                name: s_err,
                                logical_discr: 1,
                                fields: IndexVec::from(vec![FieldDescriptor {
                                    key: FieldKey::Name(s_f0),
                                    ty: poison,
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
                lock_res,
                SpecializedEnumRepr::ErrBox {
                    ok_variant: VariantIdx(0),
                    ok_field: FieldIdx(0),
                    err_variant: VariantIdx(1),
                    err_field: FieldIdx(0),
                },
            );
            (cell, guard, lock_res)
        } else {
            let (cell, _g_ref, g_mut) = mk_refcell_bundle(&mut interns, 10, i32_ty);
            (cell, g_mut, g_mut)
        };

        let cell_ref = mk_ref(&mut interns, 20, cell_ty, false);
        let guard_mut_ref = mk_ref(&mut interns, 21, guard_mut_ty, true);

        let d_new = mk_direct_ref(&mut interns, "cell_new", 700);
        let d_bmut = mk_direct_ref(&mut interns, "cell_bmut", 701);
        let d_gdg = mk_direct_ref(&mut interns, "guard_dg", 702);
        let d_slice_fail = mk_direct_ref(&mut interns, "slice_index_fail", 703);
        let d_panic_bc = mk_direct_ref(&mut interns, "panic_bounds_check", 704);
        let d_panic_nounwind = mk_direct_ref(&mut interns, "panic_nounwind", 705);
        let d_abort_impl = mk_direct_ref(&mut interns, "abort_impl", 706);
        let d_pure_helper = mk_direct_ref(&mut interns, "pure_helper", 707);
        let d_has_hook = mk_direct_ref(&mut interns, "has_custom_hook", 708);
        let d_install_hook = mk_direct_ref(&mut interns, "install_hook", 709);
        let d_some_dg = mk_direct_ref(&mut interns, "some_drop_glue", 710);
        let s_unwind = interns.intern_str("rust_begin_unwind");
        let s_js_abort = interns.intern_str(ShimHelper::JsAbort.js_name());
        let s_ext_foreign = interns.intern_str("external_c_abort");

        let mut eb = FuncBuilder::new(mk_item_id(1), mk_sig(vec![], unit, false));
        let b0 = FuncBuilder::ENTRY;
        let c7 = eb.op(
            b0,
            OpKind::Const(ConstTree::Scalar {
                bits: 7,
                width: IntWidth::W32,
            }),
            i32_ty,
            O,
        );
        let cell_slot = eb.cell(cell_ty, false, O);
        let cell_v = eb.op(
            b0,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: d_new.item,
                    link_name: d_new.link_name,
                },
                args: vec![c7],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(if use_mutex {
                    StandardOperation::MutexNew
                } else {
                    StandardOperation::RefCellNew
                }),
            },
            cell_ty,
            O,
        );
        eb.effect(
            b0,
            OpKind::CellStore {
                cell: cell_slot,
                v: cell_v,
            },
            O,
        );
        let r_cell = eb.op(
            b0,
            OpKind::BorrowView {
                root: Root::Cell(cell_slot),
                path: vec![],
                mutable: false,
            },
            cell_ref,
            O,
        );
        let lock_res_v = eb.op(
            b0,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: d_bmut.item,
                    link_name: d_bmut.link_name,
                },
                args: vec![r_cell],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(if use_mutex {
                    StandardOperation::MutexLock
                } else {
                    StandardOperation::RefCellBorrowMut
                }),
            },
            lock_ret_ty,
            O,
        );
        let (work_bb, g) = if use_mutex {
            let discr = eb.op(b0, OpKind::Discriminant(lock_res_v), bool_ty, O);
            let b_ok = eb.block();
            let b_err = eb.block();
            eb.terminate(
                b0,
                RTerm::Switch {
                    scrut: discr,
                    scrut_ty: bool_ty,
                    cases: vec![SwitchCase {
                        value: 0,
                        target: BlockTarget::bare(b_ok),
                    }],
                    default: BlockTarget::bare(b_err),
                },
            );
            eb.terminate(b_err, RTerm::Unreachable);
            let g_unwrapped = eb.op(
                b_ok,
                OpKind::Field {
                    base: lock_res_v,
                    variant: Some(0),
                    field: 0,
                },
                guard_mut_ty,
                O,
            );
            (b_ok, g_unwrapped)
        } else {
            (b0, lock_res_v)
        };

        let cond = eb.op(
            work_bb,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W8,
            }),
            bool_ty,
            O,
        );
        let b_panic = eb.block();
        let b_ok = eb.block();
        eb.terminate(
            work_bb,
            RTerm::Switch {
                scrut: cond,
                scrut_ty: bool_ty,
                cases: vec![SwitchCase {
                    value: 0,
                    target: BlockTarget::bare(b_panic),
                }],
                default: BlockTarget::bare(b_ok),
            },
        );
        // `slice_index_fail` is deliberately NOT in `live` so `scan_func_ops` MUST verify the
        // entire transitive diverging chain through `is_non_opaque_diverging_panic_callee`!
        eb.effect(
            b_panic,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: d_slice_fail.item,
                    link_name: d_slice_fail.link_name,
                },
                args: vec![],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            O,
        );
        eb.terminate(b_panic, RTerm::Unreachable);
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

        // 1. `slice_index_fail` -> direct call `panic_bounds_check`
        let mut sif_b = FuncBuilder::new(d_slice_fail.item, mk_sig(vec![], never_ty, false));
        sif_b.effect(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: d_panic_bc.item,
                    link_name: d_panic_bc.link_name,
                },
                args: vec![],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            O,
        );
        sif_b.terminate(FuncBuilder::ENTRY, RTerm::Unreachable);

        // 2. `panic_bounds_check` -> direct call `panic_nounwind` (or back to `slice_index_fail` in cycle test)
        let mut pbc_b = FuncBuilder::new(d_panic_bc.item, mk_sig(vec![], never_ty, false));
        let pbc_target = if matches!(case, PanicChainCase::CyclicDivergingChain) {
            d_slice_fail
        } else {
            d_panic_nounwind
        };
        pbc_b.effect(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: pbc_target.item,
                    link_name: pbc_target.link_name,
                },
                args: vec![],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            O,
        );
        pbc_b.terminate(FuncBuilder::ENTRY, RTerm::Unreachable);

        // 3. `panic_nounwind` -> calls pure helper + `RCallee::Foreign { symbol: "rust_begin_unwind" }`
        let mut pnw_b = FuncBuilder::new(d_panic_nounwind.item, mk_sig(vec![], never_ty, false));
        let _ph = pnw_b.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: d_pure_helper.item,
                    link_name: d_pure_helper.link_name,
                },
                args: vec![],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            bool_ty,
            O,
        );
        pnw_b.effect(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Foreign {
                    definition: DefinitionId {
                        crate_id: 4,
                        local_hash: 99,
                    },
                    symbol: s_unwind,
                },
                args: vec![],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            O,
        );
        pnw_b.terminate(FuncBuilder::ENTRY, RTerm::Unreachable);

        // 4. `rust_begin_unwind` (`PanicImpl`) -> branches on `PanicHasCustomHook`; dead true arm
        //    has an indirect call, live false arm calls `abort_impl` via `RCallee::Direct`!
        let mut rbu_b = FuncBuilder::new(mk_item_id(711), mk_sig(vec![], never_ty, false));
        let rbu_e = FuncBuilder::ENTRY;
        let has_hook = rbu_b.op(
            rbu_e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: d_has_hook.item,
                    link_name: d_has_hook.link_name,
                },
                args: vec![],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::PanicHasCustomHook),
            },
            bool_ty,
            O,
        );
        let b_no_hook = rbu_b.block();
        let b_with_hook = rbu_b.block();
        rbu_b.terminate(
            rbu_e,
            RTerm::Switch {
                scrut: has_hook,
                scrut_ty: bool_ty,
                cases: vec![SwitchCase {
                    value: 0,
                    target: BlockTarget::bare(b_no_hook),
                }],
                default: BlockTarget::bare(b_with_hook),
            },
        );
        rbu_b.effect(
            b_no_hook,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: d_abort_impl.item,
                    link_name: d_abort_impl.link_name,
                },
                args: vec![],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            O,
        );
        rbu_b.terminate(b_no_hook, RTerm::Unreachable);
        let fp = rbu_b.op(b_with_hook, OpKind::Const(ConstTree::Unit), fn_ptr_ty, O);
        rbu_b.effect(
            b_with_hook,
            OpKind::Call {
                callee: RCallee::Indirect {
                    function: fp,
                    signature: fn_ptr_ty,
                },
                args: vec![],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            O,
        );
        rbu_b.terminate(b_with_hook, RTerm::Unreachable);

        // 5. `abort_impl` -> `js_abort` (or an adversarial opaque/borrowing op in negative cases!)
        let mut ab_b = FuncBuilder::new(d_abort_impl.item, mk_sig(vec![], never_ty, false));
        match case {
            PanicChainCase::MultiHopAbortChain
            | PanicChainCase::CyclicDivergingChain
            | PanicChainCase::WithCustomPanicHook => {
                ab_b.effect(
                    FuncBuilder::ENTRY,
                    OpKind::Call {
                        callee: RCallee::Runtime {
                            member: s_js_abort,
                            sysroot: true,
                        },
                        args: vec![],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                    O,
                );
            }
            PanicChainCase::TransitiveIndirectCall => {
                let fp2 = ab_b.op(
                    FuncBuilder::ENTRY,
                    OpKind::Const(ConstTree::Unit),
                    fn_ptr_ty,
                    O,
                );
                ab_b.effect(
                    FuncBuilder::ENTRY,
                    OpKind::Call {
                        callee: RCallee::Indirect {
                            function: fp2,
                            signature: fn_ptr_ty,
                        },
                        args: vec![],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                    O,
                );
            }
            PanicChainCase::TransitiveNonNoopDrop => {
                let dummy = ab_b.op(FuncBuilder::ENTRY, OpKind::Const(ConstTree::Unit), unit, O);
                ab_b.effect(
                    FuncBuilder::ENTRY,
                    OpKind::Drop {
                        root: Root::Value(dummy),
                        path: vec![],
                        glue: DropGlue::Direct(d_some_dg),
                    },
                    O,
                );
            }
            PanicChainCase::TransitiveCellBorrow => {
                let dummy_ref = ab_b.op(
                    FuncBuilder::ENTRY,
                    OpKind::Const(ConstTree::Unit),
                    cell_ref,
                    O,
                );
                let _ = ab_b.op(
                    FuncBuilder::ENTRY,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: d_bmut.item,
                            link_name: d_bmut.link_name,
                        },
                        args: vec![dummy_ref],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Standard(StandardOperation::RefCellBorrowMut),
                    },
                    lock_ret_ty,
                    O,
                );
            }
            PanicChainCase::TransitiveExternalForeign => {
                ab_b.effect(
                    FuncBuilder::ENTRY,
                    OpKind::Call {
                        callee: RCallee::Foreign {
                            definition: DefinitionId {
                                crate_id: 9,
                                local_hash: 88,
                            },
                            symbol: s_ext_foreign,
                        },
                        args: vec![],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                    O,
                );
            }
        }
        ab_b.terminate(FuncBuilder::ENTRY, RTerm::Unreachable);

        let mut ph_b = FuncBuilder::new(d_pure_helper.item, mk_sig(vec![], bool_ty, false));
        let cfalse = ph_b.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W8,
            }),
            bool_ty,
            O,
        );
        ph_b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(cfalse)));

        let mut hh_b = FuncBuilder::new(d_has_hook.item, mk_sig(vec![], bool_ty, false));
        let hfalse = hh_b.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W8,
            }),
            bool_ty,
            O,
        );
        hh_b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(hfalse)));

        let mut ih_b = FuncBuilder::new(d_install_hook.item, mk_sig(vec![], unit, false));
        ih_b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));

        let mut entry_refs = vec!["cell_new", "cell_bmut", "guard_dg"];
        if matches!(case, PanicChainCase::WithCustomPanicHook) {
            entry_refs.push("install_hook");
        }

        let live_items = vec![
            mk_item(
                "entry",
                1,
                &interns,
                BodySemantic::Ordinary,
                mk_sig(vec![], unit, false),
                entry_refs,
                true,
            ),
            mk_item(
                "cell_new",
                700,
                &interns,
                BodySemantic::Standard(if use_mutex {
                    StandardOperation::MutexNew
                } else {
                    StandardOperation::RefCellNew
                }),
                mk_sig(vec![i32_ty], cell_ty, false),
                vec![],
                false,
            ),
            mk_item(
                "cell_bmut",
                701,
                &interns,
                BodySemantic::Standard(if use_mutex {
                    StandardOperation::MutexLock
                } else {
                    StandardOperation::RefCellBorrowMut
                }),
                mk_sig(vec![cell_ref], lock_ret_ty, false),
                vec![],
                false,
            ),
            mk_item(
                "guard_dg",
                702,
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
                "install_hook",
                709,
                &interns,
                BodySemantic::Standard(StandardOperation::PanicHookInstall),
                mk_sig(vec![], unit, false),
                vec![],
                false,
            ),
        ];
        // Panic chain items live in `table` + `funcs`, NOT in `live` (so `reachable` excludes
        // them and exercises `is_non_opaque_diverging_panic_callee`'s transitive fixpoint!).
        let panic_chain_items = vec![
            mk_item(
                "slice_index_fail",
                703,
                &interns,
                BodySemantic::Ordinary,
                mk_sig(vec![], never_ty, false),
                vec!["panic_bounds_check"],
                false,
            ),
            mk_item(
                "panic_bounds_check",
                704,
                &interns,
                BodySemantic::Ordinary,
                mk_sig(vec![], never_ty, false),
                vec!["panic_nounwind"],
                false,
            ),
            mk_item(
                "panic_nounwind",
                705,
                &interns,
                BodySemantic::Ordinary,
                mk_sig(vec![], never_ty, false),
                vec!["pure_helper", "rust_begin_unwind"],
                false,
            ),
            mk_item(
                "abort_impl",
                706,
                &interns,
                BodySemantic::Ordinary,
                mk_sig(vec![], never_ty, false),
                vec![],
                false,
            ),
            mk_item(
                "pure_helper",
                707,
                &interns,
                BodySemantic::Ordinary,
                mk_sig(vec![], bool_ty, false),
                vec![],
                false,
            ),
            mk_item(
                "has_custom_hook",
                708,
                &interns,
                BodySemantic::Standard(StandardOperation::PanicHasCustomHook),
                mk_sig(vec![], bool_ty, false),
                vec![],
                false,
            ),
            mk_item(
                "rust_begin_unwind",
                711,
                &interns,
                BodySemantic::PanicImpl,
                mk_sig(vec![], never_ty, false),
                vec!["has_custom_hook", "abort_impl"],
                false,
            ),
        ];

        let mut table = BTreeMap::new();
        let mut live = BTreeSet::new();
        for item in live_items {
            live.insert(item.name.clone());
            table.insert(item.name.clone(), item);
        }
        for item in panic_chain_items {
            table.insert(item.name.clone(), item);
        }
        let mut funcs: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::new();
        funcs.insert(JsName::new("entry".to_owned()), Ok(eb.finish()));
        funcs.insert(
            JsName::new("slice_index_fail".to_owned()),
            Ok(sif_b.finish()),
        );
        funcs.insert(
            JsName::new("panic_bounds_check".to_owned()),
            Ok(pbc_b.finish()),
        );
        funcs.insert(JsName::new("panic_nounwind".to_owned()), Ok(pnw_b.finish()));
        funcs.insert(JsName::new("abort_impl".to_owned()), Ok(ab_b.finish()));
        funcs.insert(JsName::new("pure_helper".to_owned()), Ok(ph_b.finish()));
        funcs.insert(JsName::new("has_custom_hook".to_owned()), Ok(hh_b.finish()));
        funcs.insert(JsName::new("install_hook".to_owned()), Ok(ih_b.finish()));
        funcs.insert(
            JsName::new("rust_begin_unwind".to_owned()),
            Ok(rbu_b.finish()),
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
        outcome.committed_rc_cell_types.contains(&cell_ty)
    };

    assert!(
        run(PanicChainCase::MultiHopAbortChain, false),
        "RefCell cell_form must commit across multi-hop slice_index_fail -> panic_bounds_check -> panic_nounwind -> rust_begin_unwind -> abort"
    );
    assert!(
        run(PanicChainCase::CyclicDivergingChain, false),
        "RefCell cell_form must coinductively commit across cyclic diverging panic functions"
    );
    assert!(
        !run(PanicChainCase::MultiHopAbortChain, true),
        "Mutex cell_form must fail closed on multi-hop diverging panic because may_throw=true triggers unwind-poisoning"
    );
    assert!(
        !run(PanicChainCase::WithCustomPanicHook, false),
        "RefCell cell_form must fail closed when PanicHookInstall is reachable"
    );
    assert!(
        !run(PanicChainCase::TransitiveIndirectCall, false),
        "RefCell cell_form must fail closed when a transitive diverging callee makes an indirect call"
    );
    assert!(
        !run(PanicChainCase::TransitiveNonNoopDrop, false),
        "RefCell cell_form must fail closed when a transitive diverging callee runs a non-noop drop"
    );
    assert!(
        !run(PanicChainCase::TransitiveCellBorrow, false),
        "RefCell cell_form must fail closed when a transitive diverging callee borrows an active cell"
    );
    assert!(
        !run(PanicChainCase::TransitiveExternalForeign, false),
        "RefCell cell_form must fail closed when a transitive diverging callee calls an external non-alloc foreign fn"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "tests RefCell guard_overlap across const_eval_select, intercepted Vec methods, skipped no-op drops, and fail-closed re-entrancy"
)]
fn refcell_cell_form_const_eval_select_intercepted_vec_and_skipped_drops() {
    use mires_object::jir::types::{HeapAllocator, StructCandidate};

    #[derive(Clone, Copy)]
    enum OverlapCase {
        ConstEvalSelectDivergingAbort,
        ConstEvalSelectReentersCell,
        ConstEvalSelectUnresolvable,
        InterceptedVecRemoveAndNoopDrops,
        InterceptedVecClearReentersCellDrop,
    }

    let run = |case: OverlapCase| -> bool {
        let mut interns = Interns::new();
        let unit = TypeId(1);
        let u32_ty = TypeId(2);
        let never_ty = TypeId(3);
        let cell_ty = TypeId(4);
        let ref_cell = TypeId(5);
        let guard_ty = TypeId(6);
        let ref_mut_guard = TypeId(7);
        let fn_const_ty = TypeId(8);
        let fn_rt_ty = TypeId(9);
        let vec_u32 = TypeId(10);
        let ref_mut_vec_u32 = TypeId(11);
        let str_ty = TypeId(12);
        let reenter_elem = TypeId(13);
        let vec_reenter = TypeId(14);
        let ref_mut_vec_reenter = TypeId(15);
        let ref_mut_reenter = TypeId(16);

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
        interns
            .types
            .insert(mk_desc(3, TypeKind::Never, 0, false, DropKind::None));

        let cell_sym = interns.intern_str("RefCell");
        let guard_sym = interns.intern_str("Ref");
        let vec_sym = interns.intern_str("Vec");
        let str_sym = interns.intern_str("String");
        let elem_sym = interns.intern_str("ReenterDrop");
        let ces_sym = interns.intern_str("const_eval_select");
        let s_js_abort =
            interns.intern_str(mires_runtime::rt_helper::ShimHelper::JsAbort.js_name());

        interns.types.insert(mk_desc(
            4,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 4,
                },
                args: vec![u32_ty],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: cell_sym,
                    fields: IndexVec::new(),
                    meta: StructMeta {
                        candidate: StructCandidate::RefCell,
                        ..StructMeta::default()
                    },
                },
            },
            8,
            true,
            DropKind::None,
        ));
        interns.types.insert(mk_desc(
            6,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 6,
                },
                args: vec![u32_ty],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: guard_sym,
                    fields: IndexVec::new(),
                    meta: StructMeta {
                        candidate: StructCandidate::RefCellRef,
                        ..StructMeta::default()
                    },
                },
            },
            8,
            true,
            DropKind::Own,
        ));
        interns.types.insert(mk_desc(
            10,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 10,
                },
                args: vec![u32_ty],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: vec_sym,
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
        ));
        interns.types.insert(mk_desc(
            12,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 12,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: str_sym,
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
        ));
        interns.types.insert(mk_desc(
            13,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 9,
                    local_hash: 13,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: elem_sym,
                    fields: IndexVec::new(),
                    meta: StructMeta::default(),
                },
            },
            4,
            true,
            DropKind::Own,
        ));
        interns.types.insert(mk_desc(
            14,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 14,
                },
                args: vec![reenter_elem],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: vec_sym,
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
        ));

        let _ = mk_ref(&mut interns, 5, cell_ty, false);
        let _ = mk_ref(&mut interns, 7, guard_ty, true);
        let _ = mk_ref(&mut interns, 11, vec_u32, true);
        let _ = mk_ref(&mut interns, 15, vec_reenter, true);
        let _ = mk_ref(&mut interns, 16, reenter_elem, true);

        let d_cell_new = mk_direct_ref(&mut interns, "cell_new", 100);
        let d_borrow = mk_direct_ref(&mut interns, "cell_borrow", 101);
        let d_borrow_mut = mk_direct_ref(&mut interns, "cell_borrow_mut", 102);
        let d_guard_drop = mk_direct_ref(&mut interns, "guard_drop", 103);
        let d_helper = mk_direct_ref(&mut interns, "helper_fn", 104);
        let d_rt_abort = mk_direct_ref(&mut interns, "rt_panic_abort", 105);
        let d_rt_reenter = mk_direct_ref(&mut interns, "rt_reenter_cell", 106);
        let d_const_stub = mk_direct_ref(&mut interns, "const_stub", 107);
        let d_vec_remove = mk_direct_ref(&mut interns, "vec_u32_remove_skipped", 108);
        let d_vec_clear = mk_direct_ref(&mut interns, "vec_u32_clear_skipped", 109);
        let d_vec_insert = mk_direct_ref(&mut interns, "vec_u32_insert_skipped", 110);
        let d_str_drop = mk_direct_ref(&mut interns, "string_drop_skipped", 111);
        let d_vec_reenter_clear = mk_direct_ref(&mut interns, "vec_reenter_clear_skipped", 112);
        let d_reenter_dg = mk_direct_ref(&mut interns, "reenter_elem_drop_glue", 113);

        interns.types.insert(mk_desc(
            8,
            TypeKind::FnDef {
                def: d_const_stub.item.definition,
                sig: mires_object::jir::interns::SigId(0),
                instance: Some(d_const_stub),
            },
            0,
            false,
            DropKind::None,
        ));
        let rt_target = match case {
            OverlapCase::ConstEvalSelectReentersCell => d_rt_reenter,
            OverlapCase::ConstEvalSelectDivergingAbort
            | OverlapCase::ConstEvalSelectUnresolvable
            | OverlapCase::InterceptedVecRemoveAndNoopDrops
            | OverlapCase::InterceptedVecClearReentersCellDrop => d_rt_abort,
        };
        interns.types.insert(mk_desc(
            9,
            TypeKind::FnDef {
                def: rt_target.item.definition,
                sig: mires_object::jir::interns::SigId(0),
                instance: Some(rt_target),
            },
            0,
            false,
            DropKind::None,
        ));

        // `rt_panic_abort`: diverging abort fn.
        let mut rt_ab = FuncBuilder::new(d_rt_abort.item, mk_sig(vec![], never_ty, false));
        rt_ab.effect(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Runtime {
                    member: s_js_abort,
                    sysroot: true,
                },
                args: Vec::new(),
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            O,
        );
        rt_ab.terminate(FuncBuilder::ENTRY, RTerm::Unreachable);

        // `rt_reenter_cell`: borrows `cell_ty` mutably!
        let mut rt_re = FuncBuilder::new(d_rt_reenter.item, mk_sig(vec![ref_cell], unit, false));
        let p_rc = rt_re.param(ref_cell, O);
        let g2 = rt_re.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: d_borrow_mut.item,
                    link_name: d_borrow_mut.link_name,
                },
                args: vec![p_rc],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::RefCellBorrowMut),
            },
            guard_ty,
            O,
        );
        rt_re.op(
            FuncBuilder::ENTRY,
            OpKind::Drop {
                root: Root::Value(g2),
                path: Vec::new(),
                glue: DropGlue::Direct(d_guard_drop),
            },
            unit,
            O,
        );
        rt_re.terminate(FuncBuilder::ENTRY, RTerm::Return(None));

        // `reenter_elem_drop_glue`: borrows `cell_ty` mutably during drop!
        let mut dg_b = FuncBuilder::new(
            d_reenter_dg.item,
            mk_sig(vec![ref_mut_reenter, ref_cell], unit, false),
        );
        let _p_el = dg_b.param(ref_mut_reenter, O);
        let p_c2 = dg_b.param(ref_cell, O);
        let g3 = dg_b.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: d_borrow_mut.item,
                    link_name: d_borrow_mut.link_name,
                },
                args: vec![p_c2],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::RefCellBorrowMut),
            },
            guard_ty,
            O,
        );
        dg_b.op(
            FuncBuilder::ENTRY,
            OpKind::Drop {
                root: Root::Value(g3),
                path: Vec::new(),
                glue: DropGlue::Direct(d_guard_drop),
            },
            unit,
            O,
        );
        dg_b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));

        // `helper_fn`: exercises the operation under test while caller holds live `Ref` guard.
        let mut hb = FuncBuilder::new(
            d_helper.item,
            mk_sig(
                vec![ref_cell, ref_mut_vec_u32, str_ty, ref_mut_vec_reenter],
                unit,
                false,
            ),
        );
        let h_cell = hb.param(ref_cell, O);
        let h_vu32 = hb.param(ref_mut_vec_u32, O);
        let h_str = hb.param(str_ty, O);
        let h_vre = hb.param(ref_mut_vec_reenter, O);
        match case {
            OverlapCase::ConstEvalSelectDivergingAbort
            | OverlapCase::ConstEvalSelectReentersCell
            | OverlapCase::ConstEvalSelectUnresolvable => {
                let tup = hb.op(FuncBuilder::ENTRY, OpKind::Const(ConstTree::Unit), unit, O);
                let cf = hb.op(
                    FuncBuilder::ENTRY,
                    OpKind::Const(ConstTree::Unit),
                    fn_const_ty,
                    O,
                );
                let rf_ty = if matches!(case, OverlapCase::ConstEvalSelectUnresolvable) {
                    u32_ty
                } else {
                    fn_rt_ty
                };
                let rf = hb.op(FuncBuilder::ENTRY, OpKind::Const(ConstTree::Unit), rf_ty, O);
                hb.op(
                    FuncBuilder::ENTRY,
                    OpKind::Intrinsic {
                        name: ces_sym,
                        args: vec![tup, cf, rf],
                        types: Vec::new(),
                        fallback: None,
                        track_caller: CallerLocation::None,
                    },
                    unit,
                    O,
                );
            }
            OverlapCase::InterceptedVecRemoveAndNoopDrops => {
                let idx0 = hb.op(
                    FuncBuilder::ENTRY,
                    OpKind::Const(ConstTree::Scalar {
                        bits: 0,
                        width: IntWidth::W32,
                    }),
                    u32_ty,
                    O,
                );
                hb.op(
                    FuncBuilder::ENTRY,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: d_vec_remove.item,
                            link_name: d_vec_remove.link_name,
                        },
                        args: vec![h_vu32, idx0],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Standard(StandardOperation::VecRemove),
                    },
                    u32_ty,
                    O,
                );
                hb.op(
                    FuncBuilder::ENTRY,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: d_vec_clear.item,
                            link_name: d_vec_clear.link_name,
                        },
                        args: vec![h_vu32],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Standard(StandardOperation::VecClear),
                    },
                    unit,
                    O,
                );
                hb.op(
                    FuncBuilder::ENTRY,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: d_vec_insert.item,
                            link_name: d_vec_insert.link_name,
                        },
                        args: vec![h_vu32, idx0, idx0],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Standard(StandardOperation::VecInsert),
                    },
                    unit,
                    O,
                );
                hb.op(
                    FuncBuilder::ENTRY,
                    OpKind::Drop {
                        root: Root::Value(h_str),
                        path: Vec::new(),
                        glue: DropGlue::Direct(d_str_drop),
                    },
                    unit,
                    O,
                );
            }
            OverlapCase::InterceptedVecClearReentersCellDrop => {
                hb.op(
                    FuncBuilder::ENTRY,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: d_vec_reenter_clear.item,
                            link_name: d_vec_reenter_clear.link_name,
                        },
                        args: vec![h_vre],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Standard(StandardOperation::VecClear),
                    },
                    unit,
                    O,
                );
            }
        }
        let _ = h_cell;
        hb.terminate(FuncBuilder::ENTRY, RTerm::Return(None));

        // `entry`: constructs `RefCell` locally (never in exported signature), borrows `RefCell`,
        // calls `helper_fn`, drops guard.
        let mut eb = FuncBuilder::new(mk_item_id(1), mk_sig(vec![], unit, false));
        let e_zero = eb.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            u32_ty,
            O,
        );
        let e_cell_val = eb.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: d_cell_new.item,
                    link_name: d_cell_new.link_name,
                },
                args: vec![e_zero],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::RefCellNew),
            },
            cell_ty,
            O,
        );
        let e_cell = eb.op(
            FuncBuilder::ENTRY,
            OpKind::BorrowView {
                root: Root::Value(e_cell_val),
                path: Vec::new(),
                mutable: false,
            },
            ref_cell,
            O,
        );
        let e_vu32_val = eb.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Unit),
            vec_u32,
            O,
        );
        let e_vu32 = eb.op(
            FuncBuilder::ENTRY,
            OpKind::BorrowView {
                root: Root::Value(e_vu32_val),
                path: Vec::new(),
                mutable: true,
            },
            ref_mut_vec_u32,
            O,
        );
        let e_str = eb.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Unit),
            str_ty,
            O,
        );
        let e_vre_val = eb.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Unit),
            vec_reenter,
            O,
        );
        let e_vre = eb.op(
            FuncBuilder::ENTRY,
            OpKind::BorrowView {
                root: Root::Value(e_vre_val),
                path: Vec::new(),
                mutable: true,
            },
            ref_mut_vec_reenter,
            O,
        );
        let g = eb.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: d_borrow.item,
                    link_name: d_borrow.link_name,
                },
                args: vec![e_cell],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::RefCellBorrow),
            },
            guard_ty,
            O,
        );
        eb.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: d_helper.item,
                    link_name: d_helper.link_name,
                },
                args: vec![e_cell, e_vu32, e_str, e_vre],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            unit,
            O,
        );
        eb.op(
            FuncBuilder::ENTRY,
            OpKind::Drop {
                root: Root::Value(g),
                path: Vec::new(),
                glue: DropGlue::Direct(d_guard_drop),
            },
            unit,
            O,
        );
        eb.terminate(FuncBuilder::ENTRY, RTerm::Return(None));

        let live_items = vec![
            mk_item(
                "entry",
                1,
                &interns,
                BodySemantic::Ordinary,
                mk_sig(vec![], unit, false),
                vec!["cell_new", "cell_borrow", "helper_fn", "guard_drop"],
                true,
            ),
            mk_item(
                "cell_new",
                100,
                &interns,
                BodySemantic::Standard(StandardOperation::RefCellNew),
                mk_sig(vec![u32_ty], cell_ty, false),
                vec![],
                false,
            ),
            mk_item(
                "cell_borrow",
                101,
                &interns,
                BodySemantic::Standard(StandardOperation::RefCellBorrow),
                mk_sig(vec![ref_cell], guard_ty, false),
                vec![],
                false,
            ),
            mk_item(
                "cell_borrow_mut",
                102,
                &interns,
                BodySemantic::Standard(StandardOperation::RefCellBorrowMut),
                mk_sig(vec![ref_cell], guard_ty, false),
                vec![],
                false,
            ),
            mk_item(
                "guard_drop",
                103,
                &interns,
                BodySemantic::DropGlue {
                    ty: guard_ty,
                    loop_bound: DropGlueLoop::General,
                },
                mk_sig(vec![ref_mut_guard], unit, false),
                vec![],
                false,
            ),
            mk_item(
                "helper_fn",
                104,
                &interns,
                BodySemantic::Ordinary,
                mk_sig(
                    vec![ref_cell, ref_mut_vec_u32, str_ty, ref_mut_vec_reenter],
                    unit,
                    false,
                ),
                vec![],
                false,
            ),
            mk_item(
                "rt_reenter_cell",
                106,
                &interns,
                BodySemantic::Ordinary,
                mk_sig(vec![ref_cell], unit, false),
                vec!["cell_borrow_mut", "guard_drop"],
                false,
            ),
            mk_item(
                "reenter_elem_drop_glue",
                113,
                &interns,
                BodySemantic::DropGlue {
                    ty: reenter_elem,
                    loop_bound: DropGlueLoop::General,
                },
                mk_sig(vec![ref_mut_reenter, ref_cell], unit, false),
                vec!["cell_borrow_mut", "guard_drop"],
                false,
            ),
        ];

        let mut table = BTreeMap::new();
        let mut live = BTreeSet::new();
        for item in live_items {
            live.insert(item.name.clone());
            table.insert(item.name.clone(), item);
        }
        // `rt_panic_abort` is in `table` (not `live`, modeling cold diverging panic path).
        table.insert(
            JsName::new("rt_panic_abort".to_owned()),
            mk_item(
                "rt_panic_abort",
                105,
                &interns,
                BodySemantic::Ordinary,
                mk_sig(vec![], never_ty, false),
                vec![],
                false,
            ),
        );

        let mut funcs: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::new();
        funcs.insert(JsName::new("entry".to_owned()), Ok(eb.finish()));
        funcs.insert(JsName::new("helper_fn".to_owned()), Ok(hb.finish()));
        funcs.insert(JsName::new("rt_panic_abort".to_owned()), Ok(rt_ab.finish()));
        funcs.insert(
            JsName::new("rt_reenter_cell".to_owned()),
            Ok(rt_re.finish()),
        );
        funcs.insert(
            JsName::new("reenter_elem_drop_glue".to_owned()),
            Ok(dg_b.finish()),
        );

        let opts = Opts::for_profile(mires_object::opts::Profile::ReleaseSpeed);
        let mut drop_glue = DropGlueIndex::default();
        drop_glue.insert(reenter_elem, "reenter_elem_drop_glue".to_owned());
        let heap = HeapPlan::test_unregistered();
        let cx = ReprCx {
            opts: &opts,
            drop_glue: &drop_glue,
            heap: &heap,
        };
        let mut outcome = ReprOutcome::default();
        plan_and_commit(&table, &funcs, &live, &cx, true, &mut outcome);
        outcome.committed_rc_cell_types.contains(&cell_ty)
    };

    assert!(
        run(OverlapCase::ConstEvalSelectDivergingAbort),
        "RefCell cell_form must commit across const_eval_select -> diverging abort panic callee"
    );
    assert!(
        !run(OverlapCase::ConstEvalSelectReentersCell),
        "RefCell cell_form must fail closed when const_eval_select runtime callee re-enters the same RefCell"
    );
    assert!(
        !run(OverlapCase::ConstEvalSelectUnresolvable),
        "RefCell cell_form must fail closed when const_eval_select runtime arm is not a FnDef"
    );
    assert!(
        run(OverlapCase::InterceptedVecRemoveAndNoopDrops),
        "RefCell cell_form must commit across intercepted Vec::remove/clear/insert (drop-free) and skipped String drop"
    );
    assert!(
        !run(OverlapCase::InterceptedVecClearReentersCellDrop),
        "RefCell cell_form must fail closed when intercepted Vec::clear drops elements whose drop_glue re-enters the same RefCell"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end intrusive Rc<T> planning matrix (struct/enum positives, fail-closed negatives) and Node execution"
)]
fn rc_counted_intrusive_struct_enum_and_fail_closed_matrix() {
    use std::sync::Arc;

    use mires_object::jir::types::{
        EnumMeta, EnumTagLayout, FieldDescriptor, FieldKey, HeapAllocator, IntWidth, JsShape,
        SpecializedEnumRepr, StructCandidate, StructMeta, VariantDescriptor, VariantIdx,
        WireEnumRepr,
    };

    let mut interns = Interns::new();
    let s_entry = interns.intern_str("Entry");
    let s_key = interns.intern_str("key");
    let s_val = interns.intern_str("val");
    let s_rc_field = interns.intern_str("$rc");
    let s_branch = interns.intern_str("Branch");
    let s_leaf = interns.intern_str("Leaf");
    let s_f0 = interns.intern_str("_0");
    let s_none = interns.intern_str("None");
    let s_some = interns.intern_str("Some");
    let s_ok = interns.intern_str("Ok");
    let s_err = interns.intern_str("Err");

    let unit = TypeId(1);
    let bool_ty = TypeId(2);
    let u32_ty = TypeId(3);
    let usize_ty = TypeId(4);
    let u8_ty = TypeId(5);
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
            width: IntWidth::W32,
        },
        4,
        false,
        DropKind::None,
    ));
    interns.types.insert(mk_desc(
        4,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        4,
        false,
        DropKind::None,
    ));
    interns.types.insert(mk_desc(
        5,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W8,
        },
        1,
        false,
        DropKind::None,
    ));

    let mk_struct = |interns: &mut Interns,
                     id: u128,
                     def_hash: u64,
                     fields: Vec<(mires_object::jir::StrId, TypeId)>,
                     size: u64,
                     drop: DropKind|
     -> TypeId {
        let mut d = mk_desc(
            id,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: def_hash,
                },
                args: vec![],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_entry,
                    fields: IndexVec::from(
                        fields
                            .into_iter()
                            .enumerate()
                            .map(|(i, (k, ty))| FieldDescriptor {
                                key: FieldKey::Name(k),
                                ty,
                                offset: i as u64,
                            })
                            .collect::<Vec<_>>(),
                    ),
                    meta: StructMeta::default(),
                },
            },
            size,
            true,
            drop,
        );
        d.js.needs_clone = true;
        interns.types.insert(d);
        TypeId(id)
    };

    let mk_direct_rc = |interns: &mut Interns, id: u128, payload: TypeId| -> TypeId {
        let mut d = mk_desc(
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
            false,
            DropKind::Own,
        );
        d.js.is_indirect = false;
        d.js.needs_clone = false;
        interns.types.insert(d);
        TypeId(id)
    };

    let mk_opt_mut = |interns: &mut Interns, id: u128, payload_mut: TypeId| -> TypeId {
        let mut d = mk_desc(
            id,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 3,
                    local_hash: id as u64,
                },
                args: vec![payload_mut],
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
                                ty: payload_mut,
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
            4,
            false,
            DropKind::None,
        );
        d.js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
        interns.types.insert(d);
        interns.types.set_specialized_enum_repr(
            TypeId(id),
            SpecializedEnumRepr::NullNiche {
                none_variant: VariantIdx(0),
                some_variant: VariantIdx(1),
            },
        );
        TypeId(id)
    };

    // Positive 1: plain indirect struct `Entry { key: u32, val: u32 }`.
    let entry_ty = mk_struct(
        &mut interns,
        10,
        10,
        vec![(s_key, u32_ty), (s_val, u32_ty)],
        8,
        DropKind::Own,
    );
    let rc_entry = mk_direct_rc(&mut interns, 11, entry_ty);
    let entry_ref = mk_ref(&mut interns, 12, entry_ty, false);
    let entry_mut = mk_ref(&mut interns, 13, entry_ty, true);
    let rc_entry_ref = mk_ref(&mut interns, 14, rc_entry, false);
    let rc_entry_mut = mk_ref(&mut interns, 15, rc_entry, true);
    let opt_entry_mut = mk_opt_mut(&mut interns, 16, entry_mut);

    // Positive 2: uniform IntTag enum `VNode { Branch(_0: u32), Leaf(_0: u32) }`.
    let vnode_ty = TypeId(20);
    let mut vnode_desc = mk_desc(
        20,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 20,
            },
            args: vec![],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Enum {
                variants: IndexVec::from(vec![
                    VariantDescriptor {
                        name: s_branch,
                        logical_discr: 0,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Name(s_f0),
                            ty: u32_ty,
                            offset: 4,
                        }]),
                    },
                    VariantDescriptor {
                        name: s_leaf,
                        logical_discr: 1,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Name(s_f0),
                            ty: u32_ty,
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
        8,
        true,
        DropKind::Own,
    );
    vnode_desc.js.needs_clone = true;
    vnode_desc.js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
    interns.types.insert(vnode_desc);
    interns
        .types
        .set_specialized_enum_repr(vnode_ty, SpecializedEnumRepr::IntTag { fieldless: false });
    let rc_vnode = mk_direct_rc(&mut interns, 21, vnode_ty);
    let vnode_ref = mk_ref(&mut interns, 22, vnode_ty, false);
    let vnode_mut = mk_ref(&mut interns, 23, vnode_ty, true);
    let rc_vnode_ref = mk_ref(&mut interns, 24, rc_vnode, false);
    let rc_vnode_mut = mk_ref(&mut interns, 25, rc_vnode, true);
    let opt_vnode_mut = mk_opt_mut(&mut interns, 26, vnode_mut);

    // Negative 1: `Rc<TryEntry>` with `Rc::try_unwrap` -> non-intrusive `Counted`.
    let try_entry_ty = mk_struct(
        &mut interns,
        30,
        30,
        vec![(s_val, u32_ty)],
        4,
        DropKind::Own,
    );
    let rc_try = mk_direct_rc(&mut interns, 31, try_entry_ty);
    let rc_try_mut = mk_ref(&mut interns, 32, rc_try, true);
    let res_try = TypeId(33);
    let mut res_try_desc = mk_desc(
        33,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 3,
                local_hash: 33,
            },
            args: vec![try_entry_ty, rc_try],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Enum {
                variants: IndexVec::from(vec![
                    VariantDescriptor {
                        name: s_ok,
                        logical_discr: 0,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Name(s_f0),
                            ty: try_entry_ty,
                            offset: 4,
                        }]),
                    },
                    VariantDescriptor {
                        name: s_err,
                        logical_discr: 1,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Name(s_f0),
                            ty: rc_try,
                            offset: 4,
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
        true,
        DropKind::None,
    );
    res_try_desc.js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
    interns.types.insert(res_try_desc);
    interns
        .types
        .set_specialized_enum_repr(res_try, SpecializedEnumRepr::IntTag { fieldless: false });

    // Negative 2: `Rc<FromBoxEntry>` with `Rc::from(Box<T>)` -> non-intrusive `Counted`.
    let fbox_entry_ty = mk_struct(
        &mut interns,
        40,
        40,
        vec![(s_val, u32_ty)],
        4,
        DropKind::Own,
    );
    let rc_fbox = mk_direct_rc(&mut interns, 41, fbox_entry_ty);
    let rc_fbox_mut = mk_ref(&mut interns, 42, rc_fbox, true);
    let box_fbox = TypeId(43);
    let mut box_fbox_desc = mk_desc(
        43,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 43,
            },
            args: vec![fbox_entry_ty],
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
        4,
        false,
        DropKind::Own,
    );
    box_fbox_desc.js.is_indirect = false;
    interns.types.insert(box_fbox_desc);

    // Negative 3: struct with a field literally named `$rc` -> non-intrusive `Counted`.
    let dollar_rc_ty = mk_struct(
        &mut interns,
        50,
        50,
        vec![(s_rc_field, u32_ty), (s_val, u32_ty)],
        8,
        DropKind::Own,
    );
    let rc_dollar = mk_direct_rc(&mut interns, 51, dollar_rc_ty);
    let rc_dollar_mut = mk_ref(&mut interns, 52, rc_dollar, true);

    // Negative 4: struct with 13 fields (> 12 inline overwrite cap) -> non-intrusive `Counted`.
    let many_fields: Vec<_> = (0..13)
        .map(|i| (interns.intern_str(&format!("f{i}")), u32_ty))
        .collect();
    let big_ty = mk_struct(&mut interns, 60, 60, many_fields, 52, DropKind::Own);
    let rc_big = mk_direct_rc(&mut interns, 61, big_ty);
    let rc_big_mut = mk_ref(&mut interns, 62, rc_big, true);

    // Negative 5: indirect tuple `(u32, u32)` -> non-intrusive `Counted`.
    let tup_ty = TypeId(70);
    let mut tup_desc = mk_desc(
        70,
        TypeKind::Tuple(vec![u32_ty, u32_ty]),
        8,
        true,
        DropKind::Own,
    );
    tup_desc.js.needs_clone = true;
    interns.types.insert(tup_desc);
    let rc_tup = mk_direct_rc(&mut interns, 71, tup_ty);
    let rc_tup_mut = mk_ref(&mut interns, 72, rc_tup, true);

    // Negative 6: 4-byte `PodFlat` candidate struct `{ b0..b3: u8 }` -> non-intrusive `Counted`.
    let byte_fields: Vec<_> = (0..4)
        .map(|i| (interns.intern_str(&format!("b{i}")), u8_ty))
        .collect();
    let pod_ty = mk_struct(&mut interns, 80, 80, byte_fields, 4, DropKind::None);
    let rc_pod = mk_direct_rc(&mut interns, 81, pod_ty);
    let rc_pod_ref = mk_ref(&mut interns, 82, rc_pod, false);
    let rc_pod_mut = mk_ref(&mut interns, 83, rc_pod, true);

    // Negative 7: box-tracked struct (`heap.needs_box_tracking == true`) -> non-intrusive `Counted`.
    let tracked_def = DefinitionId {
        crate_id: 1,
        local_hash: 90,
    };
    let tracked_ty = mk_struct(
        &mut interns,
        90,
        90,
        vec![(s_val, u32_ty)],
        4,
        DropKind::Own,
    );
    let rc_tracked = mk_direct_rc(&mut interns, 91, tracked_ty);
    let rc_tracked_mut = mk_ref(&mut interns, 92, rc_tracked, true);

    let interns = Arc::new(interns);
    let sym_e_clone = interns
        .str_id("entry_clone")
        .unwrap_or(mires_object::jir::StrId(0));

    // Helper: empty dummy body for `entry` calling all supported items so all stay reachable.
    let mut eb = FuncBuilder::new(
        ItemId {
            definition: DefinitionId {
                crate_id: 9,
                local_hash: 1,
            },
            instantiation: 0,
        },
        mk_sig(vec![], unit, false),
    );
    eb.terminate(FuncBuilder::ENTRY, RTerm::Return(None));

    // `entry_make_mut` body referencing `entry_clone` so `resolve_rc_make_mut_clone` succeeds.
    let mut mm_interns = (*interns).clone();
    let s_e_clone = mm_interns.intern_str("entry_clone");
    let mm_interns = Arc::new(mm_interns);
    let _ = sym_e_clone;
    let mut mm_b = FuncBuilder::new(
        ItemId {
            definition: DefinitionId {
                crate_id: 2,
                local_hash: 118,
            },
            instantiation: 0,
        },
        mk_sig(vec![rc_entry_mut], entry_mut, false),
    );
    let mm_p0 = mm_b.param(rc_entry_mut, O);
    let mm_r = mm_b.op(FuncBuilder::ENTRY, OpKind::Deref(mm_p0), entry_ref, O);
    let _mm_cl = mm_b.op(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id: 1,
                        local_hash: 119,
                    },
                    instantiation: 0,
                },
                link_name: s_e_clone,
            },
            args: vec![mm_r],
            track_caller: mires_object::jir::origin::CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        },
        entry_ty,
        O,
    );
    mm_b.terminate(FuncBuilder::ENTRY, RTerm::Unreachable);

    let items = vec![
        mk_item(
            "entry",
            1,
            &mm_interns,
            BodySemantic::Ordinary,
            mk_sig(vec![], unit, false),
            vec![
                "e_new",
                "e_clone",
                "e_deref",
                "e_sc",
                "e_peq",
                "e_get_mut",
                "e_make_mut",
                "e_drop",
                "e_dg",
                "entry_clone",
                "entry_dg",
                "v_new",
                "v_deref",
                "v_get_mut",
                "v_drop",
                "v_dg",
                "vnode_dg",
                "try_new",
                "try_unwrap",
                "try_dg",
                "try_elem_dg",
                "fb_from_box",
                "fb_dg",
                "fb_elem_dg",
                "dr_new",
                "dr_dg",
                "dr_elem_dg",
                "big_new",
                "big_dg",
                "big_elem_dg",
                "tup_new",
                "tup_dg",
                "tup_elem_dg",
                "pod_new",
                "pod_sc",
                "pod_dg",
                "tr_new",
                "tr_dg",
                "tr_elem_dg",
            ],
            true,
        ),
        // Positive 1: intrusive `Rc<Entry>`
        mk_item(
            "e_new",
            110,
            &mm_interns,
            BodySemantic::Standard(StandardOperation::RcNew),
            mk_sig(vec![entry_ty], rc_entry, false),
            vec![],
            false,
        ),
        mk_item(
            "e_clone",
            111,
            &mm_interns,
            BodySemantic::Standard(StandardOperation::RcClone),
            mk_sig(vec![rc_entry_ref], rc_entry, false),
            vec![],
            false,
        ),
        mk_item(
            "e_deref",
            112,
            &mm_interns,
            BodySemantic::Standard(StandardOperation::RcDeref),
            mk_sig(vec![rc_entry_ref], entry_ref, false),
            vec![],
            false,
        ),
        mk_item(
            "e_sc",
            113,
            &mm_interns,
            BodySemantic::Standard(StandardOperation::RcStrongCount),
            mk_sig(vec![rc_entry_ref], usize_ty, false),
            vec![],
            false,
        ),
        mk_item(
            "e_peq",
            114,
            &mm_interns,
            BodySemantic::Standard(StandardOperation::RcPtrEq),
            mk_sig(vec![rc_entry_ref, rc_entry_ref], bool_ty, false),
            vec![],
            false,
        ),
        mk_item(
            "e_get_mut",
            115,
            &mm_interns,
            BodySemantic::Standard(StandardOperation::RcGetMut),
            mk_sig(vec![rc_entry_mut], opt_entry_mut, false),
            vec![],
            false,
        ),
        mk_item(
            "e_make_mut",
            118,
            &mm_interns,
            BodySemantic::Standard(StandardOperation::RcMakeMut),
            mk_sig(vec![rc_entry_mut], entry_mut, false),
            vec!["entry_clone"],
            false,
        ),
        mk_item(
            "e_drop",
            116,
            &mm_interns,
            BodySemantic::Standard(StandardOperation::RcDrop),
            mk_sig(vec![rc_entry_mut], unit, false),
            vec!["entry_dg"],
            false,
        ),
        mk_item(
            "e_dg",
            117,
            &mm_interns,
            BodySemantic::drop_glue(rc_entry),
            mk_sig(vec![rc_entry_mut], unit, false),
            vec!["e_drop"],
            false,
        ),
        mk_item(
            "entry_clone",
            119,
            &mm_interns,
            BodySemantic::Ordinary,
            mk_sig(vec![entry_ref], entry_ty, false),
            vec![],
            false,
        ),
        mk_item(
            "entry_dg",
            120,
            &mm_interns,
            BodySemantic::drop_glue(entry_ty),
            mk_sig(vec![entry_mut], unit, false),
            vec![],
            false,
        ),
        // Positive 2: intrusive `Rc<VNode>`
        mk_item(
            "v_new",
            121,
            &mm_interns,
            BodySemantic::Standard(StandardOperation::RcNew),
            mk_sig(vec![vnode_ty], rc_vnode, false),
            vec![],
            false,
        ),
        mk_item(
            "v_deref",
            122,
            &mm_interns,
            BodySemantic::Standard(StandardOperation::RcDeref),
            mk_sig(vec![rc_vnode_ref], vnode_ref, false),
            vec![],
            false,
        ),
        mk_item(
            "v_get_mut",
            123,
            &mm_interns,
            BodySemantic::Standard(StandardOperation::RcGetMut),
            mk_sig(vec![rc_vnode_mut], opt_vnode_mut, false),
            vec![],
            false,
        ),
        mk_item(
            "v_drop",
            124,
            &mm_interns,
            BodySemantic::Standard(StandardOperation::RcDrop),
            mk_sig(vec![rc_vnode_mut], unit, false),
            vec!["vnode_dg"],
            false,
        ),
        mk_item(
            "v_dg",
            125,
            &mm_interns,
            BodySemantic::drop_glue(rc_vnode),
            mk_sig(vec![rc_vnode_mut], unit, false),
            vec!["v_drop"],
            false,
        ),
        mk_item(
            "vnode_dg",
            126,
            &mm_interns,
            BodySemantic::drop_glue(vnode_ty),
            mk_sig(vec![vnode_mut], unit, false),
            vec![],
            false,
        ),
        // Negative 1: TryUnwrap
        mk_item(
            "try_new",
            130,
            &mm_interns,
            BodySemantic::Standard(StandardOperation::RcNew),
            mk_sig(vec![try_entry_ty], rc_try, false),
            vec![],
            false,
        ),
        mk_item(
            "try_unwrap",
            131,
            &mm_interns,
            BodySemantic::Standard(StandardOperation::RcTryUnwrap),
            mk_sig(vec![rc_try], res_try, false),
            vec![],
            false,
        ),
        mk_item(
            "try_dg",
            132,
            &mm_interns,
            BodySemantic::drop_glue(rc_try),
            mk_sig(vec![rc_try_mut], unit, false),
            vec!["try_elem_dg"],
            false,
        ),
        mk_item(
            "try_elem_dg",
            133,
            &mm_interns,
            BodySemantic::drop_glue(try_entry_ty),
            mk_sig(vec![], unit, false),
            vec![],
            false,
        ),
        // Negative 2: FromBox
        mk_item(
            "fb_from_box",
            140,
            &mm_interns,
            BodySemantic::Standard(StandardOperation::RcFromBox),
            mk_sig(vec![box_fbox], rc_fbox, false),
            vec![],
            false,
        ),
        mk_item(
            "fb_dg",
            141,
            &mm_interns,
            BodySemantic::drop_glue(rc_fbox),
            mk_sig(vec![rc_fbox_mut], unit, false),
            vec!["fb_elem_dg"],
            false,
        ),
        mk_item(
            "fb_elem_dg",
            142,
            &mm_interns,
            BodySemantic::drop_glue(fbox_entry_ty),
            mk_sig(vec![], unit, false),
            vec![],
            false,
        ),
        // Negative 3: field named `$rc`
        mk_item(
            "dr_new",
            150,
            &mm_interns,
            BodySemantic::Standard(StandardOperation::RcNew),
            mk_sig(vec![dollar_rc_ty], rc_dollar, false),
            vec![],
            false,
        ),
        mk_item(
            "dr_dg",
            151,
            &mm_interns,
            BodySemantic::drop_glue(rc_dollar),
            mk_sig(vec![rc_dollar_mut], unit, false),
            vec!["dr_elem_dg"],
            false,
        ),
        mk_item(
            "dr_elem_dg",
            152,
            &mm_interns,
            BodySemantic::drop_glue(dollar_rc_ty),
            mk_sig(vec![], unit, false),
            vec![],
            false,
        ),
        // Negative 4: > 12 struct fields
        mk_item(
            "big_new",
            160,
            &mm_interns,
            BodySemantic::Standard(StandardOperation::RcNew),
            mk_sig(vec![big_ty], rc_big, false),
            vec![],
            false,
        ),
        mk_item(
            "big_dg",
            161,
            &mm_interns,
            BodySemantic::drop_glue(rc_big),
            mk_sig(vec![rc_big_mut], unit, false),
            vec!["big_elem_dg"],
            false,
        ),
        mk_item(
            "big_elem_dg",
            162,
            &mm_interns,
            BodySemantic::drop_glue(big_ty),
            mk_sig(vec![], unit, false),
            vec![],
            false,
        ),
        // Negative 5: Tuple payload
        mk_item(
            "tup_new",
            170,
            &mm_interns,
            BodySemantic::Standard(StandardOperation::RcNew),
            mk_sig(vec![tup_ty], rc_tup, false),
            vec![],
            false,
        ),
        mk_item(
            "tup_dg",
            171,
            &mm_interns,
            BodySemantic::drop_glue(rc_tup),
            mk_sig(vec![rc_tup_mut], unit, false),
            vec!["tup_elem_dg"],
            false,
        ),
        mk_item(
            "tup_elem_dg",
            172,
            &mm_interns,
            BodySemantic::drop_glue(tup_ty),
            mk_sig(vec![], unit, false),
            vec![],
            false,
        ),
        // Negative 6: PodFlat candidate struct (`[u8; 4]`-like)
        mk_item(
            "pod_new",
            180,
            &mm_interns,
            BodySemantic::Standard(StandardOperation::RcNew),
            mk_sig(vec![pod_ty], rc_pod, false),
            vec![],
            false,
        ),
        mk_item(
            "pod_sc",
            181,
            &mm_interns,
            BodySemantic::Standard(StandardOperation::RcStrongCount),
            mk_sig(vec![rc_pod_ref], usize_ty, false),
            vec![],
            false,
        ),
        mk_item(
            "pod_dg",
            182,
            &mm_interns,
            BodySemantic::drop_glue(rc_pod),
            mk_sig(vec![rc_pod_mut], unit, false),
            vec![],
            false,
        ),
        // Negative 7: box-tracked struct
        mk_item(
            "tr_new",
            190,
            &mm_interns,
            BodySemantic::Standard(StandardOperation::RcNew),
            mk_sig(vec![tracked_ty], rc_tracked, false),
            vec![],
            false,
        ),
        mk_item(
            "tr_dg",
            191,
            &mm_interns,
            BodySemantic::drop_glue(rc_tracked),
            mk_sig(vec![rc_tracked_mut], unit, false),
            vec!["tr_elem_dg"],
            false,
        ),
        mk_item(
            "tr_elem_dg",
            192,
            &mm_interns,
            BodySemantic::drop_glue(tracked_ty),
            mk_sig(vec![], unit, false),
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
    funcs.insert(JsName::new("e_make_mut".to_owned()), Ok(mm_b.finish()));

    let opts = Opts::for_profile(mires_object::opts::Profile::ReleaseSpeed);
    let mut drop_glue = DropGlueIndex::default();
    drop_glue.insert(entry_ty, "entry_dg".to_owned());
    drop_glue.insert(vnode_ty, "vnode_dg".to_owned());
    drop_glue.insert(try_entry_ty, "try_elem_dg".to_owned());
    drop_glue.insert(fbox_entry_ty, "fb_elem_dg".to_owned());
    drop_glue.insert(dollar_rc_ty, "dr_elem_dg".to_owned());
    drop_glue.insert(big_ty, "big_elem_dg".to_owned());
    drop_glue.insert(tup_ty, "tup_elem_dg".to_owned());
    drop_glue.insert(tracked_ty, "tr_elem_dg".to_owned());
    let heap = HeapPlan::test_unregistered().with_boxed_defs(
        crate::analysis::heap::TrackedSet::Exact(BTreeSet::from([tracked_def])),
    );
    let cx = ReprCx {
        opts: &opts,
        drop_glue: &drop_glue,
        heap: &heap,
    };
    let mut outcome = ReprOutcome::default();
    plan_and_commit(&table, &funcs, &live, &cx, true, &mut outcome);

    let is_intrusive_op = |name: &str| -> Option<bool> {
        match outcome.rc_cell_ops.get(name)?.rc_payload.as_ref()? {
            RcPayloadKind::Counted { intrusive, .. } => Some(*intrusive),
            RcPayloadKind::Sized { .. } | RcPayloadKind::Slice { .. } | RcPayloadKind::Str => None,
        }
    };

    assert_eq!(
        is_intrusive_op("e_new"),
        Some(true),
        "plain indirect struct Rc<Entry> must commit to intrusive Counted"
    );
    assert_eq!(
        is_intrusive_op("v_new"),
        Some(true),
        "uniform IntTag enum Rc<VNode> must commit to intrusive Counted"
    );
    assert_eq!(
        is_intrusive_op("big_new"),
        Some(true),
        "read-only struct with > 12 fields must commit to ReadOnly intrusive Counted"
    );
    for (op_name, label) in [
        ("try_new", "Rc::try_unwrap"),
        ("fb_from_box", "Rc::from(Box)"),
        ("dr_new", "field literally named $rc"),
        ("tup_new", "Tuple payload"),
        ("pod_new", "PodFlat byte struct"),
        ("tr_new", "box-tracked struct"),
    ] {
        assert_eq!(
            is_intrusive_op(op_name),
            Some(false),
            "{label} must fail closed to non-intrusive Counted (GcBox1)"
        );
    }

    let render_fn = |name: &str| -> String {
        let body = outcome
            .bodies
            .get(name)
            .unwrap_or_else(|| panic!("missing NativeBody for {name}"));
        let decl = jsast::Stmt::FunctionDecl {
            name: name.to_owned(),
            params: body.parameters.clone(),
            body: body.statements.clone(),
        };
        jsast::stmt_to_string(&decl)
    };
    let js_e_new = render_fn("e_new");
    let js_e_deref = render_fn("e_deref");
    let js_e_get_mut = render_fn("e_get_mut");
    let js_e_make_mut = render_fn("e_make_mut");
    let js_e_drop = render_fn("e_drop");
    assert!(
        !js_e_new.contains("v:")
            && !js_e_deref.contains(".v")
            && !js_e_get_mut.contains(".v")
            && !js_e_make_mut.contains(".v")
            && !js_e_drop.contains(".v"),
        "intrusive Rc<Entry> NativeBody must have zero .v wrapper indirection:\n{js_e_new}\n{js_e_deref}\n{js_e_get_mut}\n{js_e_make_mut}\n{js_e_drop}"
    );

    let script = format!(
        "'use strict';\n\
         const assert = require('node:assert/strict');\n\
         const droppedEntries = [];\n\
         const droppedVNodes = [];\n\
         function entry_clone(e) {{ return {{ key: e.key, val: e.val }}; }}\n\
         function entry_dg(e) {{ droppedEntries.push([e.key, e.val]); }}\n\
         function vnode_dg(v) {{ droppedVNodes.push([v.TAG, v._0]); }}\n\
         {}\n{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}\n\
         const slot = [e_new({{ key: 7, val: 10 }})];\n\
         const ref = {{ $b: slot, $o: 0 }};\n\
         assert.equal(slot[0].$rc, 1);\n\
         assert.equal(e_deref(ref), slot[0]);\n\
         assert.equal(e_deref(ref).key, 7);\n\
         assert.equal(e_sc(ref), 1);\n\
         const gm1 = e_get_mut(ref);\n\
         assert.equal(gm1, slot[0]);\n\
         gm1.key = 8; gm1.val = 20;\n\
         assert.equal(slot[0].$rc, 1);\n\
         const slot2 = [e_clone(ref)];\n\
         const ref2 = {{ $b: slot2, $o: 0 }};\n\
         assert.equal(e_sc(ref), 2);\n\
         assert.equal(e_peq(ref, ref2), true);\n\
         assert.equal(e_get_mut(ref), null);\n\
         // Shared make_mut clones Entry, sets $rc=1 on clone, decrements old $rc to 1.\n\
         const mm = e_make_mut(ref);\n\
         assert.equal(mm, slot[0]);\n\
         assert.notEqual(slot[0], slot2[0]);\n\
         assert.equal(slot[0].$rc, 1);\n\
         assert.equal(slot2[0].$rc, 1);\n\
         mm.val = 99;\n\
         assert.equal(e_deref(ref).val, 99);\n\
         assert.equal(e_deref(ref2).val, 20);\n\
         e_drop(ref);\n\
         e_drop(ref2);\n\
         assert.deepEqual(droppedEntries, [[8, 99], [8, 20]]);\n\
         // Intrusive uniform IntTag enum Rc<VNode>.\n\
         const vs = [v_new({{ TAG: 1, _0: 55 }})];\n\
         const vr = {{ $b: vs, $o: 0 }};\n\
         assert.equal(vs[0].$rc, 1);\n\
         assert.equal(v_deref(vr), vs[0]);\n\
         const vm = v_get_mut(vr);\n\
         vm.TAG = 0; vm._0 = 77;\n\
         assert.equal(vs[0].$rc, 1);\n\
         v_drop(vr);\n\
         assert.deepEqual(droppedVNodes, [[0, 77]]);\n",
        js_e_new,
        render_fn("e_clone"),
        js_e_deref,
        render_fn("e_sc"),
        render_fn("e_peq"),
        js_e_get_mut,
        js_e_make_mut,
        js_e_drop,
        render_fn("v_new"),
        render_fn("v_deref"),
        render_fn("v_get_mut"),
        render_fn("v_drop"),
    );
    let out = test_node::run(test_node::Node::Stdin(&script)).expect("node failed");
    assert!(
        out.status.success(),
        "intrusive Rc<T> NativeBody Node execution failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr),
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "synthetic fixture verifying element-wise [T; N] <-> [MaybeUninit<T>; N] transmutes and guard fail-closed"
)]
fn cell_form_permits_array_maybe_uninit_transmute_and_rejects_guard_transmute() {
    let run = |bad_guard_transmute: bool| -> bool {
        let mut interns = Interns::new();
        let unit = TypeId(1);
        let u32_ty = TypeId(2);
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
        let (cell_ty, guard_ty, guard_mut_ty) = mk_refcell_bundle(&mut interns, 10, u32_ty);
        let cell_ref = mk_ref(&mut interns, 20, cell_ty, false);
        let cell_mut = mk_ref(&mut interns, 21, cell_ty, true);
        let guard_mut_ref = mk_ref(&mut interns, 22, guard_mut_ty, true);
        let u32_mut_ref = mk_ref(&mut interns, 23, u32_ty, true);

        let s_mu = interns.intern_str("MaybeUninit");
        let s_val = interns.intern_str("value");
        let mk_mu = |interns: &mut Interns, id: u128, inner: TypeId, sz: u64, ind: bool| {
            let mut d = mk_desc(
                id,
                TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 1,
                        local_hash: id as u64,
                    },
                    args: vec![inner],
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name: s_mu,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Name(s_val),
                            ty: inner,
                            offset: 0,
                        }]),
                        meta: StructMeta::default(),
                    },
                },
                sz,
                ind,
                DropKind::None,
            );
            d.js.peeled = inner;
            d.js.transparent = Some(mires_object::jir::types::TransparentField {
                field: FieldIdx(0),
                ty: inner,
            });
            interns.types.insert(d);
            TypeId(id)
        };

        let mu_u32 = mk_mu(&mut interns, 30, u32_ty, 4, false);
        let arr_u32 = TypeId(31);
        interns.types.insert(mk_desc(
            31,
            TypeKind::Array {
                element: u32_ty,
                length: 4,
            },
            16,
            true,
            DropKind::None,
        ));
        let arr_mu_u32 = TypeId(32);
        interns.types.insert(mk_desc(
            32,
            TypeKind::Array {
                element: mu_u32,
                length: 4,
            },
            16,
            true,
            DropKind::None,
        ));
        let mu_arr_u32 = mk_mu(&mut interns, 33, arr_u32, 16, true);

        let mu_guard = mk_mu(&mut interns, 34, guard_ty, 8, true);
        let arr_guard = TypeId(35);
        interns.types.insert(mk_desc(
            35,
            TypeKind::Array {
                element: guard_ty,
                length: 2,
            },
            16,
            true,
            DropKind::Structural,
        ));
        let arr_mu_guard = TypeId(36);
        interns.types.insert(mk_desc(
            36,
            TypeKind::Array {
                element: mu_guard,
                length: 2,
            },
            16,
            true,
            DropKind::None,
        ));

        let d_new = mk_direct_ref(&mut interns, "cell_new", 100);
        let d_bm = mk_direct_ref(&mut interns, "cell_borrow_mut", 101);
        let d_dm = mk_direct_ref(&mut interns, "guard_deref_mut", 102);
        let d_gdg = mk_direct_ref(&mut interns, "guard_dg", 103);
        let d_b = mk_direct_ref(&mut interns, "cell_borrow", 105);

        let entry_sig = mk_sig(vec![arr_u32], unit, false);
        let mut eb = FuncBuilder::new(mk_item_id(1), entry_sig.clone());
        let b0 = FuncBuilder::ENTRY;
        let p_arr = eb.param(arr_u32, O);
        let c1 = eb.op(
            b0,
            OpKind::Const(ConstTree::Scalar {
                bits: 7,
                width: IntWidth::W32,
            }),
            u32_ty,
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
        let g = eb.op(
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
        let gref = eb.op(
            b0,
            OpKind::BorrowView {
                root: Root::Value(g),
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
                args: vec![gref],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::RefCellRefMutDerefMut),
            },
            u32_mut_ref,
            O,
        );
        eb.effect(
            b0,
            OpKind::Drop {
                root: Root::Value(g),
                path: vec![],
                glue: DropGlue::Direct(d_gdg),
            },
            O,
        );
        // `core::array::IntoIter::new`-style `[u32; 4] -> [MaybeUninit<u32>; 4]` and
        // `[MaybeUninit<u32>; 4] -> MaybeUninit<[u32; 4]>` transmutes.
        let t1 = eb.op(
            b0,
            OpKind::Cast {
                kind: CastKind::Transmute,
                v: p_arr,
                from: arr_u32,
                to: arr_mu_u32,
            },
            arr_mu_u32,
            O,
        );
        let _t2 = eb.op(
            b0,
            OpKind::Cast {
                kind: CastKind::Transmute,
                v: t1,
                from: arr_mu_u32,
                to: mu_arr_u32,
            },
            mu_arr_u32,
            O,
        );
        if bad_guard_transmute {
            let gi1 = eb.op(
                b0,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: d_b.item,
                        link_name: d_b.link_name,
                    },
                    args: vec![cref],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::RefCellBorrow),
                },
                guard_ty,
                O,
            );
            let gi2 = eb.op(
                b0,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: d_b.item,
                        link_name: d_b.link_name,
                    },
                    args: vec![cref],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::RefCellBorrow),
                },
                guard_ty,
                O,
            );
            let g_arr = eb.op(
                b0,
                OpKind::Aggregate {
                    ty: arr_guard,
                    variant: 0,
                    active_field: None,
                    fields: vec![gi1, gi2],
                },
                arr_guard,
                O,
            );
            let _bad = eb.op(
                b0,
                OpKind::Cast {
                    kind: CastKind::Transmute,
                    v: g_arr,
                    from: arr_guard,
                    to: arr_mu_guard,
                },
                arr_mu_guard,
                O,
            );
        }
        eb.terminate(b0, RTerm::Return(None));

        let items = vec![
            mk_item(
                "entry",
                1,
                &interns,
                BodySemantic::Ordinary,
                entry_sig,
                vec![
                    "cell_new",
                    "cell_borrow_mut",
                    "cell_borrow",
                    "guard_deref_mut",
                    "guard_dg",
                    "cell_dg",
                ],
                true,
            ),
            mk_item(
                "cell_borrow",
                105,
                &interns,
                BodySemantic::Standard(StandardOperation::RefCellBorrow),
                mk_sig(vec![cell_ref], guard_ty, false),
                vec![],
                false,
            ),
            mk_item(
                "cell_new",
                100,
                &interns,
                BodySemantic::Standard(StandardOperation::RefCellNew),
                mk_sig(vec![u32_ty], cell_ty, false),
                vec![],
                false,
            ),
            mk_item(
                "cell_borrow_mut",
                101,
                &interns,
                BodySemantic::Standard(StandardOperation::RefCellBorrowMut),
                mk_sig(vec![cell_ref], guard_mut_ty, false),
                vec![],
                false,
            ),
            mk_item(
                "guard_deref_mut",
                102,
                &interns,
                BodySemantic::Standard(StandardOperation::RefCellRefMutDerefMut),
                mk_sig(vec![guard_mut_ref], u32_mut_ref, false),
                vec![],
                false,
            ),
            mk_item(
                "guard_dg",
                103,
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
                104,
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
    };

    assert!(
        run(false),
        "element-wise [T; N] <-> [MaybeUninit<T>; N] transmute must not disqualify cell_form"
    );
    assert!(
        !run(true),
        "transmuting an array of active RefCell guards into MaybeUninit must fail closed"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "synthetic fixture verifying multi-hop stdlib make_mut clone resolution and TrivialClone copy_nonoverlapping"
)]
fn rc_make_mut_resolves_clone_through_std_chain_and_trivial_copy_spec() {
    let mut interns = Interns::new();
    let unit = TypeId(1);
    let u32_ty = TypeId(2);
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

    let s_val = interns.intern_str("val");
    let s_entry = interns.intern_str("Entry");
    let s_handle = interns.intern_str("Handle");
    let s_bad = interns.intern_str("BadInd");
    let mk_struct = |interns: &mut Interns, id: u128, name: mires_object::jir::StrId, ind: bool| {
        interns.types.insert(mk_desc(
            id,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 10,
                    local_hash: id as u64,
                },
                args: vec![],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_val),
                        ty: u32_ty,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            4,
            ind,
            DropKind::None,
        ));
        TypeId(id)
    };

    let entry_ty = mk_struct(&mut interns, 10, s_entry, true);
    let handle_ty = mk_struct(&mut interns, 11, s_handle, false);
    let bad_ty = mk_struct(&mut interns, 12, s_bad, true);

    let rc_e = mk_rc_ty(&mut interns, 20, entry_ty);
    let rc_e_mut = mk_ref(&mut interns, 21, rc_e, true);
    let e_ref = mk_ref(&mut interns, 22, entry_ty, false);
    let e_mut = mk_ref(&mut interns, 23, entry_ty, true);

    let rc_h = mk_rc_ty(&mut interns, 30, handle_ty);
    let rc_h_mut = mk_ref(&mut interns, 31, rc_h, true);
    let h_ref = mk_ref(&mut interns, 32, handle_ty, false);
    let h_mut = mk_ref(&mut interns, 33, handle_ty, true);
    let h_raw_mut = TypeId(34);
    interns.types.insert(mk_desc(
        34,
        TypeKind::RawPointer {
            pointee: handle_ty,
            mutable: true,
        },
        4,
        false,
        DropKind::None,
    ));

    let rc_b = mk_rc_ty(&mut interns, 40, bad_ty);
    let rc_b_mut = mk_ref(&mut interns, 41, rc_b, true);
    let b_ref = mk_ref(&mut interns, 42, bad_ty, false);
    let b_mut = mk_ref(&mut interns, 43, bad_ty, true);
    let b_raw_mut = TypeId(44);
    interns.types.insert(mk_desc(
        44,
        TypeKind::RawPointer {
            pointee: bad_ty,
            mutable: true,
        },
        4,
        false,
        DropKind::None,
    ));

    let d_clone_to_rc = mk_direct_ref(&mut interns, "alloc_clone_to_rc_global", 201);
    let d_clone_uninit = mk_direct_ref(&mut interns, "core_clone_to_uninit", 202);
    let d_entry_clone = mk_direct_ref(&mut interns, "entry_clone", 203);
    let d_copy_spec_h = mk_direct_ref(&mut interns, "core_copy_spec_handle", 211);
    let d_copy_spec_b = mk_direct_ref(&mut interns, "core_copy_spec_bad", 221);
    let s_copy_nonov = interns.intern_str("copy_nonoverlapping");

    // Case 1: `e_make_mut` -> `alloc_clone_to_rc_global` -> `core_clone_to_uninit` -> `entry_clone`.
    let e_mm_sig = mk_sig(vec![rc_e_mut], e_mut, false);
    let mut e_mm = FuncBuilder::new(mk_item_id(200), e_mm_sig.clone());
    let p0 = e_mm.param(rc_e_mut, O);
    let er = e_mm.op(FuncBuilder::ENTRY, OpKind::Deref(p0), e_ref, O);
    let _ = e_mm.op(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: d_clone_to_rc.item,
                link_name: d_clone_to_rc.link_name,
            },
            args: vec![er],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        },
        rc_e,
        O,
    );
    e_mm.terminate(FuncBuilder::ENTRY, RTerm::Unreachable);

    let hop1_sig = mk_sig(vec![e_ref], rc_e, false);
    let mut hop1 = FuncBuilder::new(d_clone_to_rc.item, hop1_sig.clone());
    let hp0 = hop1.param(e_ref, O);
    hop1.effect(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: d_clone_uninit.item,
                link_name: d_clone_uninit.link_name,
            },
            args: vec![hp0],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        },
        O,
    );
    hop1.terminate(FuncBuilder::ENTRY, RTerm::Unreachable);

    let hop2_sig = mk_sig(vec![e_ref], unit, false);
    let mut hop2 = FuncBuilder::new(d_clone_uninit.item, hop2_sig.clone());
    let h2p0 = hop2.param(e_ref, O);
    let _ = hop2.op(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: d_entry_clone.item,
                link_name: d_entry_clone.link_name,
            },
            args: vec![h2p0],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        },
        entry_ty,
        O,
    );
    hop2.terminate(FuncBuilder::ENTRY, RTerm::Return(None));

    // Case 2: `h_make_mut` -> `core_copy_spec_handle(&Handle, *mut Handle)` (`copy_nonoverlapping`).
    let h_mm_sig = mk_sig(vec![rc_h_mut], h_mut, false);
    let mut h_mm = FuncBuilder::new(mk_item_id(210), h_mm_sig.clone());
    let hp = h_mm.param(rc_h_mut, O);
    let hr = h_mm.op(FuncBuilder::ENTRY, OpKind::Deref(hp), h_ref, O);
    let hraw = h_mm.op(
        FuncBuilder::ENTRY,
        OpKind::Cast {
            kind: CastKind::PointerCoercion,
            v: hr,
            from: h_ref,
            to: h_raw_mut,
        },
        h_raw_mut,
        O,
    );
    h_mm.effect(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: d_copy_spec_h.item,
                link_name: d_copy_spec_h.link_name,
            },
            args: vec![hr, hraw],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        },
        O,
    );
    h_mm.terminate(FuncBuilder::ENTRY, RTerm::Unreachable);

    let csh_sig = mk_sig(vec![h_ref, h_raw_mut], unit, false);
    let mut csh = FuncBuilder::new(d_copy_spec_h.item, csh_sig.clone());
    let cs_src = csh.param(h_ref, O);
    let cs_dst = csh.param(h_raw_mut, O);
    csh.effect(
        FuncBuilder::ENTRY,
        OpKind::Intrinsic {
            name: s_copy_nonov,
            types: vec![handle_ty],
            fallback: None,
            args: vec![cs_src, cs_dst],
            track_caller: CallerLocation::None,
        },
        O,
    );
    csh.terminate(FuncBuilder::ENTRY, RTerm::Return(None));

    // Case 3 (negative): `b_make_mut` -> `core_copy_spec_bad(&BadInd, *mut BadInd)` on indirect struct
    // must NOT treat `copy_nonoverlapping` as `CopyScalar` (must decline `Rc<BadInd>`).
    let b_mm_sig = mk_sig(vec![rc_b_mut], b_mut, false);
    let mut b_mm = FuncBuilder::new(mk_item_id(220), b_mm_sig.clone());
    let bp = b_mm.param(rc_b_mut, O);
    let br = b_mm.op(FuncBuilder::ENTRY, OpKind::Deref(bp), b_ref, O);
    let braw = b_mm.op(
        FuncBuilder::ENTRY,
        OpKind::Cast {
            kind: CastKind::PointerCoercion,
            v: br,
            from: b_ref,
            to: b_raw_mut,
        },
        b_raw_mut,
        O,
    );
    b_mm.effect(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: d_copy_spec_b.item,
                link_name: d_copy_spec_b.link_name,
            },
            args: vec![br, braw],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        },
        O,
    );
    b_mm.terminate(FuncBuilder::ENTRY, RTerm::Unreachable);

    let csb_sig = mk_sig(vec![b_ref, b_raw_mut], unit, false);
    let mut csb = FuncBuilder::new(d_copy_spec_b.item, csb_sig.clone());
    let cb_src = csb.param(b_ref, O);
    let cb_dst = csb.param(b_raw_mut, O);
    csb.effect(
        FuncBuilder::ENTRY,
        OpKind::Intrinsic {
            name: s_copy_nonov,
            types: vec![bad_ty],
            fallback: None,
            args: vec![cb_src, cb_dst],
            track_caller: CallerLocation::None,
        },
        O,
    );
    csb.terminate(FuncBuilder::ENTRY, RTerm::Return(None));

    let mk_std = |name: &str, h: u64, krate: &str, sig: Signature, refs: Vec<&str>| {
        let mut item = mk_item(name, h, &interns, BodySemantic::Ordinary, sig, refs, false);
        item.crate_name = krate.to_owned();
        item
    };

    let items = vec![
        mk_item(
            "entry",
            1,
            &interns,
            BodySemantic::Ordinary,
            mk_sig(vec![], unit, false),
            vec![
                "e_new",
                "e_make_mut",
                "e_dg",
                "h_new",
                "h_make_mut",
                "h_dg",
                "b_new",
                "b_make_mut",
                "b_dg",
            ],
            true,
        ),
        mk_item(
            "e_new",
            199,
            &interns,
            BodySemantic::Standard(StandardOperation::RcNew),
            mk_sig(vec![entry_ty], rc_e, false),
            vec![],
            false,
        ),
        mk_item(
            "e_make_mut",
            200,
            &interns,
            BodySemantic::Standard(StandardOperation::RcMakeMut),
            e_mm_sig,
            vec!["alloc_clone_to_rc_global"],
            false,
        ),
        mk_std(
            "alloc_clone_to_rc_global",
            201,
            "alloc",
            hop1_sig,
            vec!["core_clone_to_uninit"],
        ),
        mk_std(
            "core_clone_to_uninit",
            202,
            "core",
            hop2_sig,
            vec!["entry_clone"],
        ),
        mk_item(
            "entry_clone",
            203,
            &interns,
            BodySemantic::Ordinary,
            mk_sig(vec![e_ref], entry_ty, false),
            vec![],
            false,
        ),
        mk_item(
            "e_dg",
            204,
            &interns,
            BodySemantic::drop_glue(rc_e),
            mk_sig(vec![rc_e_mut], unit, false),
            vec![],
            false,
        ),
        mk_item(
            "h_new",
            209,
            &interns,
            BodySemantic::Standard(StandardOperation::RcNew),
            mk_sig(vec![handle_ty], rc_h, false),
            vec![],
            false,
        ),
        mk_item(
            "h_make_mut",
            210,
            &interns,
            BodySemantic::Standard(StandardOperation::RcMakeMut),
            h_mm_sig,
            vec!["core_copy_spec_handle"],
            false,
        ),
        mk_std("core_copy_spec_handle", 211, "core", csh_sig, vec![]),
        mk_item(
            "h_dg",
            212,
            &interns,
            BodySemantic::drop_glue(rc_h),
            mk_sig(vec![rc_h_mut], unit, false),
            vec![],
            false,
        ),
        mk_item(
            "b_new",
            219,
            &interns,
            BodySemantic::Standard(StandardOperation::RcNew),
            mk_sig(vec![bad_ty], rc_b, false),
            vec![],
            false,
        ),
        mk_item(
            "b_make_mut",
            220,
            &interns,
            BodySemantic::Standard(StandardOperation::RcMakeMut),
            b_mm_sig,
            vec!["core_copy_spec_bad"],
            false,
        ),
        mk_std("core_copy_spec_bad", 221, "core", csb_sig, vec![]),
        mk_item(
            "b_dg",
            222,
            &interns,
            BodySemantic::drop_glue(rc_b),
            mk_sig(vec![rc_b_mut], unit, false),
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
    funcs.insert(JsName::new("e_make_mut".to_owned()), Ok(e_mm.finish()));
    funcs.insert(
        JsName::new("alloc_clone_to_rc_global".to_owned()),
        Ok(hop1.finish()),
    );
    funcs.insert(
        JsName::new("core_clone_to_uninit".to_owned()),
        Ok(hop2.finish()),
    );
    funcs.insert(JsName::new("h_make_mut".to_owned()), Ok(h_mm.finish()));
    funcs.insert(
        JsName::new("core_copy_spec_handle".to_owned()),
        Ok(csh.finish()),
    );
    funcs.insert(JsName::new("b_make_mut".to_owned()), Ok(b_mm.finish()));
    funcs.insert(
        JsName::new("core_copy_spec_bad".to_owned()),
        Ok(csb.finish()),
    );

    let opts = Opts::for_profile(mires_object::opts::Profile::ReleaseSpeed);
    let drop_glue = DropGlueIndex::default();
    let heap = HeapPlan::test_unregistered();
    let cx = ReprCx {
        opts: &opts,
        drop_glue: &drop_glue,
        heap: &heap,
    };
    let mut outcome = ReprOutcome::default();
    plan_and_commit(&table, &funcs, &live, &cx, true, &mut outcome);

    assert!(
        matches!(
            outcome.rc_cell_ops.get("e_make_mut").and_then(|o| o.rc_payload.as_ref()),
            Some(RcPayloadKind::Counted {
                detail: RcCountedDetail::MakeMut {
                    clone_mode: RcMakeMutClone::Call(callee),
                    ..
                },
                ..
            }) if callee.as_str() == "entry_clone"
        ),
        "multi-hop stdlib chain must resolve T::clone = entry_clone: {:?}",
        outcome.rc_cell_ops.get("e_make_mut")
    );
    assert!(
        matches!(
            outcome
                .rc_cell_ops
                .get("h_make_mut")
                .and_then(|o| o.rc_payload.as_ref()),
            Some(RcPayloadKind::Counted {
                detail: RcCountedDetail::MakeMut {
                    clone_mode: RcMakeMutClone::CopyScalar,
                    ..
                },
                ..
            })
        ),
        "TrivialClone scalar copy_nonoverlapping must resolve CopyScalar: {:?}",
        outcome.rc_cell_ops.get("h_make_mut")
    );
    assert!(
        !outcome.committed_rc_cell_types.contains(&rc_b),
        "indirect struct with copy_nonoverlapping-only body must fail closed"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "synthetic fixture verifying 1-hop and 2-hop pure Rc forwarding wrapper registration"
)]
fn rc_forwarding_wrappers_inline_one_and_two_hop_chains() {
    let mut interns = Interns::new();
    let unit = TypeId(1);
    let u32_ty = TypeId(2);
    let bool_ty = TypeId(3);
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
    interns
        .types
        .insert(mk_desc(3, TypeKind::Bool, 1, false, DropKind::None));

    let rc_u32 = mk_rc_ty(&mut interns, 10, u32_ty);
    let rc_ref = mk_ref(&mut interns, 11, rc_u32, false);
    let rc_mut = mk_ref(&mut interns, 12, rc_u32, true);
    let u32_ref = mk_ref(&mut interns, 13, u32_ty, false);

    let d_deref = mk_direct_ref(&mut interns, "mires_rc_deref", 301);
    let d_ptr_eq = mk_direct_ref(&mut interns, "mires_rc_ptr_eq", 302);
    let d_global_peq = mk_direct_ref(&mut interns, "global_rc_ptr_eq", 304);
    let d_side = mk_direct_ref(&mut interns, "side_effect", 307);

    // 1-hop wrapper: `global_rc_deref(&Rc<u32>) -> &u32` calls `mires_rc_deref(arg0)`.
    let deref_sig = mk_sig(vec![rc_ref], u32_ref, false);
    let mut w_deref = FuncBuilder::new(mk_item_id(303), deref_sig.clone());
    let wp0 = w_deref.param(rc_ref, O);
    let w_copy = w_deref.op(FuncBuilder::ENTRY, OpKind::Copy(wp0), rc_ref, O);
    let w_res = w_deref.op(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: d_deref.item,
                link_name: d_deref.link_name,
            },
            args: vec![w_copy],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        },
        u32_ref,
        O,
    );
    w_deref.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(w_res)));

    // 2-hop chain: `ops_rc_ptr_eq` -> `global_rc_ptr_eq` -> `mires_rc_ptr_eq`.
    let peq_sig = mk_sig(vec![rc_ref, rc_ref], bool_ty, false);
    let mut w_peq1 = FuncBuilder::new(d_global_peq.item, peq_sig.clone());
    let p1a = w_peq1.param(rc_ref, O);
    let p1b = w_peq1.param(rc_ref, O);
    let r1 = w_peq1.op(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: d_ptr_eq.item,
                link_name: d_ptr_eq.link_name,
            },
            args: vec![p1a, p1b],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        },
        bool_ty,
        O,
    );
    w_peq1.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(r1)));

    let mut w_peq2 = FuncBuilder::new(mk_item_id(305), peq_sig.clone());
    let p2a = w_peq2.param(rc_ref, O);
    let p2b = w_peq2.param(rc_ref, O);
    let r2 = w_peq2.op(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: d_global_peq.item,
                link_name: d_global_peq.link_name,
            },
            args: vec![p2a, p2b],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        },
        bool_ty,
        O,
    );
    w_peq2.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(r2)));

    // Negative: non-forwarding wrapper with an extra side-effect call before `mires_rc_deref`.
    let mut w_bad = FuncBuilder::new(mk_item_id(306), deref_sig.clone());
    let bp0 = w_bad.param(rc_ref, O);
    w_bad.effect(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: d_side.item,
                link_name: d_side.link_name,
            },
            args: vec![],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        },
        O,
    );
    let bres = w_bad.op(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: d_deref.item,
                link_name: d_deref.link_name,
            },
            args: vec![bp0],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        },
        u32_ref,
        O,
    );
    w_bad.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(bres)));

    let items = vec![
        mk_item(
            "entry",
            1,
            &interns,
            BodySemantic::Ordinary,
            mk_sig(vec![], unit, false),
            vec![
                "rc_new",
                "mires_rc_deref",
                "mires_rc_ptr_eq",
                "global_rc_deref",
                "global_rc_ptr_eq",
                "ops_rc_ptr_eq",
                "bad_extra_deref",
                "side_effect",
                "rc_dg",
            ],
            true,
        ),
        mk_item(
            "rc_new",
            300,
            &interns,
            BodySemantic::Standard(StandardOperation::RcNew),
            mk_sig(vec![u32_ty], rc_u32, false),
            vec![],
            false,
        ),
        mk_item(
            "mires_rc_deref",
            301,
            &interns,
            BodySemantic::Standard(StandardOperation::RcDeref),
            deref_sig.clone(),
            vec![],
            false,
        ),
        mk_item(
            "mires_rc_ptr_eq",
            302,
            &interns,
            BodySemantic::Standard(StandardOperation::RcPtrEq),
            peq_sig.clone(),
            vec![],
            false,
        ),
        mk_item(
            "global_rc_deref",
            303,
            &interns,
            BodySemantic::Ordinary,
            deref_sig.clone(),
            vec!["mires_rc_deref"],
            false,
        ),
        mk_item(
            "global_rc_ptr_eq",
            304,
            &interns,
            BodySemantic::Ordinary,
            peq_sig.clone(),
            vec!["mires_rc_ptr_eq"],
            false,
        ),
        mk_item(
            "ops_rc_ptr_eq",
            305,
            &interns,
            BodySemantic::Ordinary,
            peq_sig,
            vec!["global_rc_ptr_eq"],
            false,
        ),
        mk_item(
            "bad_extra_deref",
            306,
            &interns,
            BodySemantic::Ordinary,
            deref_sig,
            vec!["side_effect", "mires_rc_deref"],
            false,
        ),
        mk_item(
            "side_effect",
            307,
            &interns,
            BodySemantic::Ordinary,
            mk_sig(vec![], unit, false),
            vec![],
            false,
        ),
        mk_item(
            "rc_dg",
            308,
            &interns,
            BodySemantic::drop_glue(rc_u32),
            mk_sig(vec![rc_mut], unit, false),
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
    funcs.insert(
        JsName::new("global_rc_deref".to_owned()),
        Ok(w_deref.finish()),
    );
    funcs.insert(
        JsName::new("global_rc_ptr_eq".to_owned()),
        Ok(w_peq1.finish()),
    );
    funcs.insert(JsName::new("ops_rc_ptr_eq".to_owned()), Ok(w_peq2.finish()));
    funcs.insert(
        JsName::new("bad_extra_deref".to_owned()),
        Ok(w_bad.finish()),
    );

    let opts = Opts::for_profile(mires_object::opts::Profile::ReleaseSpeed);
    let drop_glue = DropGlueIndex::default();
    let heap = HeapPlan::test_unregistered();
    let cx = ReprCx {
        opts: &opts,
        drop_glue: &drop_glue,
        heap: &heap,
    };
    let mut outcome = ReprOutcome::default();
    plan_and_commit(&table, &funcs, &live, &cx, true, &mut outcome);

    assert!(outcome.committed_rc_cell_types.contains(&rc_u32));
    for wrapper in ["global_rc_deref", "global_rc_ptr_eq", "ops_rc_ptr_eq"] {
        assert!(
            outcome.rc_cell_ops.contains_key(wrapper) && outcome.bodies.contains_key(wrapper),
            "pure forwarding wrapper {wrapper} must be registered for direct inlining"
        );
    }
    assert!(
        !outcome.rc_cell_ops.contains_key("bad_extra_deref"),
        "wrapper with extra side-effecting call must NOT be treated as pure forwarding wrapper"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "positive and fail-closed regression suite for formatting &Rc<T> via core::fmt::rt::ArgumentType::Placeholder"
)]
fn rc_fmt_placeholder_display_promotes_and_pointer_or_punned_fails_closed() {
    use mires_object::jir::types::{
        EnumBoundaryKind, EnumTagLayout, SigAbi, SigDescriptor, VariantDescriptor,
    };

    #[derive(Clone, Copy)]
    enum Mode {
        CoreDisplayFmt,
        PointerFmtReadsField,
        FakeUserPlaceholder,
        MismatchedFormatterSig,
        RawPtrNotFromImmutRef,
    }

    let run = |mode: Mode| -> bool {
        const CORE_CRATE: u64 = 1;
        const USER_CRATE: u64 = 3;

        let mut interns = Interns::new();
        let unit = TypeId(1);
        let u32_ty = TypeId(2);
        let str_ty = TypeId(3);
        let rc_str = TypeId(10);
        let ref_rc_str = TypeId(11);
        let mut_rc_str = TypeId(12);
        let raw_rc_str = TypeId(13);
        let raw_unit = TypeId(14);
        let ref_str = TypeId(15);
        let ref_u32 = TypeId(16);
        let fmt_mut = TypeId(17);
        let core_result = TypeId(18);
        let fn_ptr = TypeId(19);
        let fndef_fmt = TypeId(20);
        let core_arg_type = TypeId(21);
        let user_arg_type = TypeId(22);

        let s_ok = interns.intern_str("Ok");
        let s_err = interns.intern_str("Err");
        let s_placeholder = interns.intern_str("Placeholder");
        let s_count = interns.intern_str("Count");
        let s_value = interns.intern_str("value");
        let s_formatter = interns.intern_str("formatter");
        let s_fmt_fn = interns.intern_str("rc_str_fmt_impl");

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
        interns.types.insert(TypeDescriptor {
            id: str_ty,
            name: None,
            kind: TypeKind::Str,
            layout: LayoutFacts::unsized_layout(0, std::num::NonZeroU64::new(1).unwrap()),
            js: JsFacts::plain(str_ty),
        });
        let _ = mk_rc_ty(&mut interns, 10, str_ty);
        let _ = mk_ref(&mut interns, 11, rc_str, false);
        let _ = mk_ref(&mut interns, 12, rc_str, true);
        let mut raw_rc_desc = mk_desc(
            13,
            TypeKind::RawPointer {
                pointee: rc_str,
                mutable: false,
            },
            4,
            false,
            DropKind::None,
        );
        raw_rc_desc.js.shape = JsShape::Pointer(PointerForm::Slot);
        interns.types.insert(raw_rc_desc);
        let mut raw_unit_desc = mk_desc(
            14,
            TypeKind::RawPointer {
                pointee: unit,
                mutable: false,
            },
            4,
            false,
            DropKind::None,
        );
        raw_unit_desc.js.shape = JsShape::Pointer(PointerForm::Thin);
        interns.types.insert(raw_unit_desc);
        let _ = mk_ref(&mut interns, 15, str_ty, false);
        let _ = mk_ref(&mut interns, 16, u32_ty, false);
        let _ = mk_ref(&mut interns, 17, unit, true);

        interns.types.insert(TypeDescriptor {
            id: core_result,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: CORE_CRATE,
                    local_hash: 99,
                },
                args: vec![unit, unit],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Enum {
                    variants: IndexVec::from(vec![
                        VariantDescriptor {
                            name: s_ok,
                            logical_discr: 0,
                            fields: IndexVec::new(),
                        },
                        VariantDescriptor {
                            name: s_err,
                            logical_discr: 1,
                            fields: IndexVec::new(),
                        },
                    ]),
                    tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                    result_ok_variant: Some(VariantIdx(0)),
                    tag_key: None,
                    meta: EnumMeta {
                        structural_eq: false,
                        boundary_kind: EnumBoundaryKind::Result,
                    },
                },
            },
            layout: LayoutFacts::sized(1, std::num::NonZeroU64::new(1).unwrap()),
            js: JsFacts::plain(core_result),
        });
        let sig_id = interns.intern_sig(SigDescriptor {
            inputs: vec![raw_unit, fmt_mut],
            output: core_result,
            abi: SigAbi::Rust,
            track_caller: false,
            unwind: false,
        });
        interns.types.insert(mk_desc(
            19,
            TypeKind::FnPtr { sig: sig_id },
            4,
            false,
            DropKind::None,
        ));
        interns.types.insert(mk_desc(
            20,
            TypeKind::FnDef {
                def: DefinitionId {
                    crate_id: USER_CRATE,
                    local_hash: 400,
                },
                sig: sig_id,
                instance: Some(DirectItemRef {
                    item: mk_item_id(400),
                    link_name: s_fmt_fn,
                }),
            },
            0,
            false,
            DropKind::None,
        ));
        let mk_ph_enum = |id: TypeId, crate_id: u64| {
            let mut ph_fields = IndexVec::new();
            ph_fields.push(FieldDescriptor {
                key: FieldKey::Name(s_value),
                ty: raw_unit,
                offset: 0,
            });
            ph_fields.push(FieldDescriptor {
                key: FieldKey::Name(s_formatter),
                ty: fn_ptr,
                offset: 4,
            });
            let mut count_fields = IndexVec::new();
            count_fields.push(FieldDescriptor {
                key: FieldKey::Index(0),
                ty: u32_ty,
                offset: 0,
            });
            TypeDescriptor {
                id,
                name: None,
                kind: TypeKind::Adt {
                    def: DefinitionId {
                        crate_id,
                        local_hash: 88,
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
                layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
                js: JsFacts::plain(id),
            }
        };
        interns.types.insert(mk_ph_enum(core_arg_type, CORE_CRATE));
        interns.types.insert(mk_ph_enum(user_arg_type, USER_CRATE));

        let d_from_str = mk_direct_ref(&mut interns, "rc_str_from", 300);
        let d_deref = mk_direct_ref(&mut interns, "mires_rc_deref_str", 301);
        let d_dg = mk_direct_ref(&mut interns, "rc_str_dg", 302);
        let d_fmt = mk_direct_ref(&mut interns, "rc_str_fmt_impl", 400);

        // Build `rc_str_fmt_impl`: either clean `Display::fmt` (calls `mires_rc_deref_str`),
        // `Pointer::fmt` (reads private field 0 of `Rc<str>`), or wrong-type `fn(&u32, &mut Fmt)`.
        let fmt_arg0_ty = if matches!(mode, Mode::MismatchedFormatterSig) {
            ref_u32
        } else {
            ref_rc_str
        };
        let fmt_sig = mk_sig(vec![fmt_arg0_ty, fmt_mut], core_result, false);
        let mut fb_fmt = FuncBuilder::new(d_fmt.item, fmt_sig.clone());
        let fp0 = fb_fmt.param(fmt_arg0_ty, O);
        let _fp1 = fb_fmt.param(fmt_mut, O);
        if matches!(mode, Mode::PointerFmtReadsField) {
            let derefed = fb_fmt.op(FuncBuilder::ENTRY, OpKind::Deref(fp0), rc_str, O);
            let _ = fb_fmt.op(
                FuncBuilder::ENTRY,
                OpKind::Field {
                    base: derefed,
                    variant: None,
                    field: 0,
                },
                raw_unit,
                O,
            );
        } else if !matches!(mode, Mode::MismatchedFormatterSig) {
            let _ = fb_fmt.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: d_deref.item,
                        link_name: d_deref.link_name,
                    },
                    args: vec![fp0],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                ref_str,
                O,
            );
        }
        let ok_res = fb_fmt.op(
            FuncBuilder::ENTRY,
            OpKind::Aggregate {
                ty: core_result,
                variant: 0,
                active_field: None,
                fields: vec![],
            },
            core_result,
            O,
        );
        fb_fmt.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(ok_res)));

        // Build `entry`: constructs `Rc<str>`, takes `&rc`, erases to `NonNull<()>` into
        // `Placeholder { value, formatter: rc_str_fmt_impl }`.
        // Keep `entry`'s root signature free of `Rc<str>` / `*const Rc<str>`.
        let ph_ty = if matches!(mode, Mode::FakeUserPlaceholder) {
            user_arg_type
        } else {
            core_arg_type
        };
        let d_raw_fmt_helper = mk_direct_ref(&mut interns, "raw_fmt_helper", 401);
        let raw_helper_sig = mk_sig(vec![raw_rc_str], unit, false);
        let mut fb_raw_helper = FuncBuilder::new(d_raw_fmt_helper.item, raw_helper_sig.clone());
        let rh_e = FuncBuilder::ENTRY;
        let rh_p_raw = fb_raw_helper.param(raw_rc_str, O);
        let rh_erased = fb_raw_helper.op(
            rh_e,
            OpKind::Cast {
                kind: CastKind::PtrToPtr,
                v: rh_p_raw,
                from: raw_rc_str,
                to: raw_unit,
            },
            raw_unit,
            O,
        );
        let rh_fndef = fb_raw_helper.op(rh_e, OpKind::Const(ConstTree::Unit), fndef_fmt, O);
        let rh_fnptr = fb_raw_helper.op(
            rh_e,
            OpKind::Cast {
                kind: CastKind::PointerCoercion,
                v: rh_fndef,
                from: fndef_fmt,
                to: fn_ptr,
            },
            fn_ptr,
            O,
        );
        let _rh_ph = fb_raw_helper.op(
            rh_e,
            OpKind::Aggregate {
                ty: ph_ty,
                variant: 0,
                active_field: None,
                fields: vec![rh_erased, rh_fnptr],
            },
            ph_ty,
            O,
        );
        fb_raw_helper.terminate(rh_e, RTerm::Return(None));

        let entry_sig = mk_sig(vec![ref_str], unit, false);
        let mut eb = FuncBuilder::new(mk_item_id(1), entry_sig.clone());
        let e = FuncBuilder::ENTRY;
        let p_str = eb.param(ref_str, O);
        let rc_v = eb.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: d_from_str.item,
                    link_name: d_from_str.link_name,
                },
                args: vec![p_str],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            rc_str,
            O,
        );
        let rc_cell = eb.cell(rc_str, false, O);
        eb.effect(
            e,
            OpKind::CellStore {
                cell: rc_cell,
                v: rc_v,
            },
            O,
        );
        let rc_ref_v = eb.op(
            e,
            OpKind::BorrowView {
                root: Root::Cell(rc_cell),
                path: vec![],
                mutable: false,
            },
            ref_rc_str,
            O,
        );
        if matches!(mode, Mode::RawPtrNotFromImmutRef) {
            let raw_rc_v = eb.op(
                e,
                OpKind::Cast {
                    kind: CastKind::PointerCoercion,
                    v: rc_ref_v,
                    from: ref_rc_str,
                    to: raw_rc_str,
                },
                raw_rc_str,
                O,
            );
            eb.effect(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: d_raw_fmt_helper.item,
                        link_name: d_raw_fmt_helper.link_name,
                    },
                    args: vec![raw_rc_v],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                O,
            );
        } else {
            let raw_rc_v = eb.op(
                e,
                OpKind::Cast {
                    kind: CastKind::PointerCoercion,
                    v: rc_ref_v,
                    from: ref_rc_str,
                    to: raw_rc_str,
                },
                raw_rc_str,
                O,
            );
            let erased_v = eb.op(
                e,
                OpKind::Cast {
                    kind: CastKind::PtrToPtr,
                    v: raw_rc_v,
                    from: raw_rc_str,
                    to: raw_unit,
                },
                raw_unit,
                O,
            );
            let fn_def_v = eb.op(e, OpKind::Const(ConstTree::Unit), fndef_fmt, O);
            let fn_ptr_v = eb.op(
                e,
                OpKind::Cast {
                    kind: CastKind::PointerCoercion,
                    v: fn_def_v,
                    from: fndef_fmt,
                    to: fn_ptr,
                },
                fn_ptr,
                O,
            );
            let _ph = eb.op(
                e,
                OpKind::Aggregate {
                    ty: ph_ty,
                    variant: 0,
                    active_field: None,
                    fields: vec![erased_v, fn_ptr_v],
                },
                ph_ty,
                O,
            );
        }
        eb.effect(
            e,
            OpKind::Drop {
                root: Root::Cell(rc_cell),
                path: vec![],
                glue: DropGlue::Direct(d_dg),
            },
            O,
        );
        eb.terminate(e, RTerm::Return(None));

        let mut entry_refs = vec!["rc_str_from", "rc_str_dg", "rc_str_fmt_impl"];
        if matches!(mode, Mode::RawPtrNotFromImmutRef) {
            entry_refs.push("raw_fmt_helper");
        }
        let items = vec![
            mk_item(
                "entry",
                1,
                &interns,
                BodySemantic::Ordinary,
                entry_sig,
                entry_refs,
                true,
            ),
            mk_item(
                "raw_fmt_helper",
                401,
                &interns,
                BodySemantic::Ordinary,
                raw_helper_sig,
                vec!["rc_str_fmt_impl"],
                false,
            ),
            mk_item(
                "rc_str_from",
                300,
                &interns,
                BodySemantic::Standard(StandardOperation::RcFromStr),
                mk_sig(vec![ref_str], rc_str, false),
                vec![],
                false,
            ),
            mk_item(
                "mires_rc_deref_str",
                301,
                &interns,
                BodySemantic::Standard(StandardOperation::RcDeref),
                mk_sig(vec![ref_rc_str], ref_str, false),
                vec![],
                false,
            ),
            mk_item(
                "rc_str_dg",
                302,
                &interns,
                BodySemantic::drop_glue(rc_str),
                mk_sig(vec![mut_rc_str], unit, false),
                vec![],
                false,
            ),
            mk_item(
                "rc_str_fmt_impl",
                400,
                &interns,
                BodySemantic::Ordinary,
                fmt_sig,
                vec!["mires_rc_deref_str"],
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
            JsName::new("raw_fmt_helper".to_owned()),
            Ok(fb_raw_helper.finish()),
        );
        funcs.insert(
            JsName::new("rc_str_fmt_impl".to_owned()),
            Ok(fb_fmt.finish()),
        );

        let opts = Opts::for_profile(mires_object::opts::Profile::ReleaseSpeed);
        let drop_glue = DropGlueIndex::default();
        let heap = HeapPlan::test_unregistered();
        let cx = ReprCx {
            opts: &opts,
            drop_glue: &drop_glue,
            heap: &heap,
        };
        let mut outcome = ReprOutcome::default();
        plan_and_commit(&table, &funcs, &live, &cx, true, &mut outcome);
        outcome.committed_rc_cell_types.contains(&rc_str)
    };

    assert!(
        run(Mode::CoreDisplayFmt),
        "formatting &Rc<str> via core::fmt::rt::ArgumentType::Placeholder with audited Display::fmt must promote Rc<str> to rcfree"
    );
    assert!(
        !run(Mode::PointerFmtReadsField),
        "Rc<str> formatted via Pointer::fmt reading private field MUST fail closed"
    );
    assert!(
        !run(Mode::FakeUserPlaceholder),
        "Rc<str> erased into fake user-crate Placeholder MUST fail closed"
    );
    assert!(
        !run(Mode::MismatchedFormatterSig),
        "Rc<str> erased into Placeholder with mismatched formatter param0 (&u32) MUST fail closed"
    );
    assert!(
        !run(Mode::RawPtrNotFromImmutRef),
        "arbitrary *const Rc<str> (not originating from local &Rc<str>) MUST fail closed"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "positive and fail-closed regression test for drop-flag-correlated RefCell borrow guards"
)]
fn refcell_conditional_drop_flag_borrow_commits_and_unreleased_path_fails_closed() {
    use mires_jir_ssa::repr::SwitchCase;

    let run = |set_drop_flag: bool| -> bool {
        let mut interns = Interns::new();
        let unit = TypeId(1);
        let u32_ty = TypeId(2);
        let bool_ty = TypeId(3);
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
        interns
            .types
            .insert(mk_desc(3, TypeKind::Bool, 1, false, DropKind::None));

        let (cell_ty, guard_ty, _guard_mut_ty) = mk_refcell_bundle(&mut interns, 10, u32_ty);
        let cell_ref = mk_ref(&mut interns, 15, cell_ty, false);
        let guard_ref = mk_ref(&mut interns, 16, guard_ty, false);
        let u32_ref = mk_ref(&mut interns, 17, u32_ty, false);

        let d_new = mk_direct_ref(&mut interns, "cell_new", 200);
        let d_borrow = mk_direct_ref(&mut interns, "cell_borrow", 201);
        let d_deref = mk_direct_ref(&mut interns, "guard_deref", 202);
        let d_gdg = mk_direct_ref(&mut interns, "guard_dg", 203);
        let d_replace = mk_direct_ref(&mut interns, "cell_replace", 204);

        // Models MIR for:
        //   if cond && *cell.borrow() != val {
        //       cell.replace(val);
        //   }
        // where a MIR bool drop-flag cell tracks whether `Ref` was acquired and drops it before
        // `cell.replace(val)`.
        let entry_sig = mk_sig(vec![bool_ty, u32_ty], unit, false);
        let mut eb = FuncBuilder::new(mk_item_id(1), entry_sig.clone());
        let b_entry = FuncBuilder::ENTRY;
        let b_borrow = eb.block();
        let b_join = eb.block();
        let b_drop = eb.block();
        let b_after_drop = eb.block();
        let b_exit = eb.block();

        let p_cond = eb.param(bool_ty, O);
        let p_val = eb.param(u32_ty, O);
        let c_cell = eb.cell(cell_ty, false, O);
        let c_guard = eb.cell(guard_ty, false, O);
        let c_flag = eb.cell(bool_ty, false, O);

        let zero_u32 = eb.op(
            b_entry,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            u32_ty,
            O,
        );
        let rc = eb.op(
            b_entry,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: d_new.item,
                    link_name: d_new.link_name,
                },
                args: vec![zero_u32],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            cell_ty,
            O,
        );
        eb.effect(
            b_entry,
            OpKind::CellStore {
                cell: c_cell,
                v: rc,
            },
            O,
        );
        let b_false = eb.op(
            b_entry,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W8,
            }),
            bool_ty,
            O,
        );
        eb.effect(
            b_entry,
            OpKind::CellStore {
                cell: c_flag,
                v: b_false,
            },
            O,
        );
        eb.terminate(
            b_entry,
            RTerm::Switch {
                scrut: p_cond,
                scrut_ty: bool_ty,
                cases: vec![SwitchCase {
                    value: 0,
                    target: BlockTarget::bare(b_join),
                }],
                default: BlockTarget::bare(b_borrow),
            },
        );

        // `b_borrow`: borrows cell, stores guard in `c_guard`, sets drop flag (if `set_drop_flag`),
        // reads `*guard`, then branches to `b_join`.
        let r_cell = eb.op(
            b_borrow,
            OpKind::BorrowView {
                root: Root::Cell(c_cell),
                path: vec![],
                mutable: false,
            },
            cell_ref,
            O,
        );
        let g = eb.op(
            b_borrow,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: d_borrow.item,
                    link_name: d_borrow.link_name,
                },
                args: vec![r_cell],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            guard_ty,
            O,
        );
        eb.effect(
            b_borrow,
            OpKind::CellStore {
                cell: c_guard,
                v: g,
            },
            O,
        );
        if set_drop_flag {
            let b_true = eb.op(
                b_borrow,
                OpKind::Const(ConstTree::Scalar {
                    bits: 1,
                    width: IntWidth::W8,
                }),
                bool_ty,
                O,
            );
            eb.effect(
                b_borrow,
                OpKind::CellStore {
                    cell: c_flag,
                    v: b_true,
                },
                O,
            );
        }
        let r_guard = eb.op(
            b_borrow,
            OpKind::BorrowView {
                root: Root::Cell(c_guard),
                path: vec![],
                mutable: false,
            },
            guard_ref,
            O,
        );
        let _r_u32 = eb.op(
            b_borrow,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: d_deref.item,
                    link_name: d_deref.link_name,
                },
                args: vec![r_guard],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            u32_ref,
            O,
        );
        eb.terminate(b_borrow, RTerm::Goto(BlockTarget::bare(b_join)));

        // `b_join`: checks drop flag; if true -> `b_drop` -> `b_after_drop`, if false -> `b_after_drop`.
        let flag_v = eb.op(b_join, OpKind::CellLoad(c_flag), bool_ty, O);
        eb.terminate(
            b_join,
            RTerm::Switch {
                scrut: flag_v,
                scrut_ty: bool_ty,
                cases: vec![SwitchCase {
                    value: 0,
                    target: BlockTarget::bare(b_after_drop),
                }],
                default: BlockTarget::bare(b_drop),
            },
        );

        eb.effect(
            b_drop,
            OpKind::Drop {
                root: Root::Cell(c_guard),
                path: vec![],
                glue: DropGlue::Direct(d_gdg),
            },
            O,
        );
        eb.terminate(b_drop, RTerm::Goto(BlockTarget::bare(b_after_drop)));

        // `b_after_drop`: calls `cell.replace(p_val)` — only safe if `g` was provably dropped on
        // every path where `g` was acquired!
        let r_cell2 = eb.op(
            b_after_drop,
            OpKind::BorrowView {
                root: Root::Cell(c_cell),
                path: vec![],
                mutable: false,
            },
            cell_ref,
            O,
        );
        let _old = eb.op(
            b_after_drop,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: d_replace.item,
                    link_name: d_replace.link_name,
                },
                args: vec![r_cell2, p_val],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            u32_ty,
            O,
        );
        eb.terminate(b_after_drop, RTerm::Goto(BlockTarget::bare(b_exit)));
        eb.terminate(b_exit, RTerm::Return(None));

        let items = vec![
            mk_item(
                "entry",
                1,
                &interns,
                BodySemantic::Ordinary,
                entry_sig,
                vec![
                    "cell_new",
                    "cell_borrow",
                    "guard_deref",
                    "guard_dg",
                    "cell_replace",
                ],
                true,
            ),
            mk_item(
                "cell_new",
                200,
                &interns,
                BodySemantic::Standard(StandardOperation::RefCellNew),
                mk_sig(vec![u32_ty], cell_ty, false),
                vec![],
                false,
            ),
            mk_item(
                "cell_borrow",
                201,
                &interns,
                BodySemantic::Standard(StandardOperation::RefCellBorrow),
                mk_sig(vec![cell_ref], guard_ty, false),
                vec![],
                false,
            ),
            mk_item(
                "guard_deref",
                202,
                &interns,
                BodySemantic::Standard(StandardOperation::RefCellRefDeref),
                mk_sig(vec![guard_ref], u32_ref, false),
                vec![],
                false,
            ),
            mk_item(
                "guard_dg",
                203,
                &interns,
                BodySemantic::drop_glue(guard_ty),
                mk_sig(vec![guard_ref], unit, false),
                vec![],
                false,
            ),
            mk_item(
                "cell_replace",
                204,
                &interns,
                BodySemantic::Standard(StandardOperation::RefCellReplace),
                mk_sig(vec![cell_ref, u32_ty], u32_ty, false),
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
        let heap = HeapPlan::test_unregistered();
        let cx = ReprCx {
            opts: &opts,
            drop_glue: &drop_glue,
            heap: &heap,
        };
        let mut outcome = ReprOutcome::default();
        plan_and_commit(&table, &funcs, &live, &cx, true, &mut outcome);
        outcome.committed_rc_cell_types.contains(&cell_ty)
    };

    assert!(
        run(true),
        "RefCell borrow released under MIR drop-flag before RefCell::replace must commit to cell_form"
    );
    assert!(
        !run(false),
        "RefCell borrow whose drop-flag is NOT set before Switch -> RefCell::replace MUST fail closed"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "positive and fail-closed regression test for RefCell/Mutex guards spanning proven built-in WeakMap/WeakSet extern calls"
)]
fn refcell_guard_across_proven_builtin_weakmap_weakset_commits_and_unknown_fails_closed() {
    use mires_jir_ssa::repr::Proj;
    use mires_marker_abi::descriptor::{BindingRoot, Descriptor, JsOp, MemberRoot, ReturnKind};
    use mires_object::jir::semantic::HostPayload;
    use mires_object::jir::types::{EnumBoundaryKind, EnumTagLayout, VariantDescriptor};

    #[derive(Clone, Copy)]
    enum Case {
        ProvenWeakMapAndWeakSet,
        UnknownParamJsValue,
        MixedFieldProvenanceTop,
        MutexPureCtorCommits,
        MutexUnwindPoisonMustFailClosed,
    }

    let run = |case: Case| -> bool {
        use mires_jir_ssa::repr::SwitchCase;
        use mires_object::jir::types::{SpecializedEnumRepr, WireEnumRepr};

        let mut interns = Interns::new();
        let unit = TypeId(1);
        let u32_ty = TypeId(2);
        let js_val = TypeId(3);
        let opt_js_val = TypeId(4);
        let opt_u32 = TypeId(5);
        let bucket_ty = TypeId(6);
        let bucket_ref = TypeId(7);
        let ctx_ty = TypeId(8);
        let ctx_mut = TypeId(9);
        let opt_js_mut = TypeId(10);
        let js_mut = TypeId(11);
        let bool_ty = TypeId(12);

        let s_none = interns.intern_str("None");
        let s_some = interns.intern_str("Some");
        let s_ok = interns.intern_str("Ok");
        let s_err = interns.intern_str("Err");
        let s_pe = interns.intern_str("PoisonError");
        let s_f0 = interns.intern_str("0");
        let s_bucket = interns.intern_str("Bucket");
        let s_ctx = interns.intern_str("Ctx");
        let s_index = interns.intern_str("index");
        let s_entries = interns.intern_str("entries");
        let s_back = interns.intern_str("back_edges");
        let s_jsval = interns.intern_str("JsValue");

        let bucket_def = DefinitionId {
            crate_id: 3,
            local_hash: 60,
        };
        let ctx_def = DefinitionId {
            crate_id: 3,
            local_hash: 61,
        };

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
        interns.types.insert(mk_desc(
            3,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 9,
                    local_hash: 1,
                },
                args: vec![],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_jsval,
                    fields: IndexVec::new(),
                    meta: StructMeta {
                        boundary_kind: StructBoundaryKind::HostAny,
                        ..StructMeta::default()
                    },
                },
            },
            4,
            false,
            DropKind::None,
        ));
        let mk_opt = |id: TypeId, inner: TypeId, hash: u64| TypeDescriptor {
            id,
            name: None,
            kind: TypeKind::Adt {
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
                            logical_discr: 0,
                            fields: IndexVec::new(),
                        },
                        VariantDescriptor {
                            name: s_some,
                            logical_discr: 1,
                            fields: IndexVec::from(vec![FieldDescriptor {
                                key: FieldKey::Index(0),
                                ty: inner,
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
            js: JsFacts::plain(id),
        };
        interns.types.insert(mk_opt(opt_js_val, js_val, 70));
        interns.types.insert(mk_opt(opt_u32, u32_ty, 71));
        interns
            .types
            .insert(mk_desc(12, TypeKind::Bool, 1, false, DropKind::None));

        let is_mutex = matches!(
            case,
            Case::MutexPureCtorCommits | Case::MutexUnwindPoisonMustFailClosed
        );
        let (cell_ty, guard_ty, borrow_ret_ty, cell_ref, guard_ref, new_op, borrow_op, deref_op) =
            if is_mutex {
                let m_ty = TypeId(20);
                let mg_ty = TypeId(21);
                let pe_ty = TypeId(26);
                let lr_ty = TypeId(27);
                interns.types.insert(mk_desc(
                    20,
                    TypeKind::Adt {
                        def: DefinitionId {
                            crate_id: 2,
                            local_hash: 20,
                        },
                        args: vec![u32_ty],
                        abi: NominalAbi::Rust,
                        boundary: PinnedBoundary::None,
                        kind: AdtKind::Struct {
                            name: mires_object::jir::StrId(0),
                            fields: IndexVec::new(),
                            meta: StructMeta {
                                candidate: StructCandidate::Mutex,
                                ..StructMeta::default()
                            },
                        },
                    },
                    8,
                    true,
                    DropKind::None,
                ));
                interns.types.insert(mk_desc(
                    21,
                    TypeKind::Adt {
                        def: DefinitionId {
                            crate_id: 2,
                            local_hash: 21,
                        },
                        args: vec![u32_ty],
                        abi: NominalAbi::Rust,
                        boundary: PinnedBoundary::None,
                        kind: AdtKind::Struct {
                            name: mires_object::jir::StrId(0),
                            fields: IndexVec::new(),
                            meta: StructMeta {
                                candidate: StructCandidate::MutexGuard,
                                ..StructMeta::default()
                            },
                        },
                    },
                    8,
                    true,
                    DropKind::Structural,
                ));
                interns.types.insert(mk_desc(
                    26,
                    TypeKind::Adt {
                        def: DefinitionId {
                            crate_id: 2,
                            local_hash: 26,
                        },
                        args: vec![mg_ty],
                        abi: NominalAbi::Rust,
                        boundary: PinnedBoundary::None,
                        kind: AdtKind::Struct {
                            name: s_pe,
                            fields: IndexVec::from(vec![FieldDescriptor {
                                key: FieldKey::Name(s_f0),
                                ty: mg_ty,
                                offset: 0,
                            }]),
                            meta: StructMeta::default(),
                        },
                    },
                    8,
                    true,
                    DropKind::Structural,
                ));
                let mut res_desc = mk_desc(
                    27,
                    TypeKind::Adt {
                        def: DefinitionId {
                            crate_id: 2,
                            local_hash: 27,
                        },
                        args: vec![mg_ty, pe_ty],
                        abi: NominalAbi::Rust,
                        boundary: PinnedBoundary::None,
                        kind: AdtKind::Enum {
                            variants: IndexVec::from(vec![
                                VariantDescriptor {
                                    name: s_ok,
                                    logical_discr: 0,
                                    fields: IndexVec::from(vec![FieldDescriptor {
                                        key: FieldKey::Name(s_f0),
                                        ty: mg_ty,
                                        offset: 0,
                                    }]),
                                },
                                VariantDescriptor {
                                    name: s_err,
                                    logical_discr: 1,
                                    fields: IndexVec::from(vec![FieldDescriptor {
                                        key: FieldKey::Name(s_f0),
                                        ty: pe_ty,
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
                    lr_ty,
                    SpecializedEnumRepr::ErrBox {
                        ok_variant: VariantIdx(0),
                        ok_field: FieldIdx(0),
                        err_variant: VariantIdx(1),
                        err_field: FieldIdx(0),
                    },
                );
                let m_ref = mk_ref(&mut interns, 22, m_ty, false);
                let mg_ref = mk_ref(&mut interns, 23, mg_ty, false);
                (
                    m_ty,
                    mg_ty,
                    lr_ty,
                    m_ref,
                    mg_ref,
                    StandardOperation::MutexNew,
                    StandardOperation::MutexLock,
                    StandardOperation::MutexGuardDeref,
                )
            } else {
                let (c_ty, g_ty, _gm_ty) = mk_refcell_bundle(&mut interns, 20, u32_ty);
                let c_ref = mk_ref(&mut interns, 23, c_ty, false);
                let g_ref = mk_ref(&mut interns, 24, g_ty, false);
                (
                    c_ty,
                    g_ty,
                    g_ty,
                    c_ref,
                    g_ref,
                    StandardOperation::RefCellNew,
                    StandardOperation::RefCellBorrow,
                    StandardOperation::RefCellRefDeref,
                )
            };
        let u32_ref = mk_ref(&mut interns, 25, u32_ty, false);

        interns.types.insert(mk_desc(
            6,
            TypeKind::Adt {
                def: bucket_def,
                args: vec![],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_bucket,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(s_index),
                            ty: js_val,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_entries),
                            ty: cell_ty,
                            offset: 4,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            12,
            true,
            DropKind::None,
        ));
        let _ = mk_ref(&mut interns, 7, bucket_ty, false);
        interns.types.insert(mk_desc(
            8,
            TypeKind::Adt {
                def: ctx_def,
                args: vec![],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_ctx,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_back),
                        ty: opt_js_val,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            8,
            true,
            DropKind::None,
        ));
        let _ = mk_ref(&mut interns, 9, ctx_ty, true);
        let _ = mk_ref(&mut interns, 10, opt_js_val, true);
        let _ = mk_ref(&mut interns, 11, js_val, true);

        let encode_desc = |interns: &mut Interns, desc: Descriptor| {
            let s = desc.encode();
            interns.intern_bytes(
                s.strip_prefix(crate::descriptor::PREFIX)
                    .expect("prefix")
                    .as_bytes(),
            )
        };
        let b_new_wm = encode_desc(
            &mut interns,
            Descriptor {
                op: JsOp::New {
                    root: BindingRoot::Global,
                    return_kind: ReturnKind::Plain,
                    variadic: false,
                },
                name: "WeakMap".to_owned(),
                slots: BTreeMap::new(),
            },
        );
        let b_new_ws = encode_desc(
            &mut interns,
            Descriptor {
                op: JsOp::New {
                    root: BindingRoot::Global,
                    return_kind: ReturnKind::Plain,
                    variadic: false,
                },
                name: "WeakSet".to_owned(),
                slots: BTreeMap::new(),
            },
        );
        let b_wm_get = encode_desc(
            &mut interns,
            Descriptor {
                op: JsOp::Method {
                    root: MemberRoot::Argument,
                    return_kind: ReturnKind::Nullable,
                    variadic: false,
                },
                name: "get".to_owned(),
                slots: BTreeMap::new(),
            },
        );
        let b_ws_add = encode_desc(
            &mut interns,
            Descriptor {
                op: JsOp::Method {
                    root: MemberRoot::Argument,
                    return_kind: ReturnKind::Plain,
                    variadic: false,
                },
                name: "add".to_owned(),
                slots: BTreeMap::new(),
            },
        );

        let d_cell_new = mk_direct_ref(&mut interns, "cell_new", 200);
        let d_cell_borrow = mk_direct_ref(&mut interns, "cell_borrow", 201);
        let d_guard_dg = mk_direct_ref(&mut interns, "guard_dg", 203);
        let d_host_new_wm = mk_direct_ref(&mut interns, "host_new_wm", 210);
        let d_host_new_ws = mk_direct_ref(&mut interns, "host_new_ws", 211);
        let d_host_wm_get = mk_direct_ref(&mut interns, "host_wm_get", 212);
        let d_host_ws_add = mk_direct_ref(&mut interns, "host_ws_add", 213);
        let d_opt_init = mk_direct_ref(&mut interns, "opt_get_or_insert_ws", 214);
        let d_memo = mk_direct_ref(&mut interns, "memoized", 215);
        let d_poison = mk_direct_ref(&mut interns, "poison_bucket", 216);

        // Thin `#[js_extern]` wrapper `host_new_ws() -> JsValue`
        let new_ws_sig = mk_sig(vec![], js_val, false);
        let mut fb_new_ws = FuncBuilder::new(d_host_new_ws.item, new_ws_sig.clone());
        let ws_v = fb_new_ws.op(
            FuncBuilder::ENTRY,
            OpKind::Host {
                payload: HostPayload::Extern(b_new_ws),
                args: vec![],
            },
            js_val,
            O,
        );
        fb_new_ws.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(ws_v)));

        // Thin `#[js_extern]` wrapper `host_wm_get(map, key) -> Option<u32>`
        let wm_get_sig = mk_sig(vec![js_val, js_val], opt_u32, false);
        let mut fb_wm_get = FuncBuilder::new(d_host_wm_get.item, wm_get_sig.clone());
        let wmg0 = fb_wm_get.param(js_val, O);
        let wmg1 = fb_wm_get.param(js_val, O);
        let wmg_r = fb_wm_get.op(
            FuncBuilder::ENTRY,
            OpKind::Host {
                payload: HostPayload::Extern(b_wm_get),
                args: vec![wmg0, wmg1],
            },
            opt_u32,
            O,
        );
        fb_wm_get.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(wmg_r)));

        // Monomorphized `Option::get_or_insert_with(&mut Option<JsValue>) -> &mut JsValue`
        let opt_init_sig = mk_sig(vec![opt_js_mut], js_mut, false);
        let mut fb_opt_init = FuncBuilder::new(d_opt_init.item, opt_init_sig.clone());
        let oi_p0 = fb_opt_init.param(opt_js_mut, O);
        let oi_ws = fb_opt_init.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: d_host_new_ws.item,
                    link_name: d_host_new_ws.link_name,
                },
                args: vec![],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            js_val,
            O,
        );
        let oi_some = fb_opt_init.op(
            FuncBuilder::ENTRY,
            OpKind::Aggregate {
                ty: opt_js_val,
                variant: 1,
                active_field: None,
                fields: vec![oi_ws],
            },
            opt_js_val,
            O,
        );
        fb_opt_init.effect(
            FuncBuilder::ENTRY,
            OpKind::StoreThrough {
                ptr: oi_p0,
                v: oi_some,
            },
            O,
        );
        let oi_ret = fb_opt_init.op(
            FuncBuilder::ENTRY,
            OpKind::BorrowView {
                root: Root::Value(oi_p0),
                path: vec![
                    Proj::Deref,
                    Proj::Downcast { variant: 1 },
                    Proj::Field {
                        field: 0,
                        ty: js_val,
                    },
                ],
                mutable: true,
            },
            js_mut,
            O,
        );
        fb_opt_init.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(oi_ret)));

        // `memoized(&Bucket, &mut Ctx, key: JsValue, unknown_map: JsValue)`:
        // Holds `bucket.entries.borrow()` across `host_wm_get`, `host_new_ws`, `opt_get_or_insert_ws`,
        // and `host_ws_add`!
        let memo_sig = mk_sig(vec![bucket_ref, ctx_mut, js_val, js_val], unit, false);
        let mut fb_memo = FuncBuilder::new(d_memo.item, memo_sig.clone());
        let me = FuncBuilder::ENTRY;
        let mp_bucket = fb_memo.param(bucket_ref, O);
        let mp_ctx = fb_memo.param(ctx_mut, O);
        let mp_key = fb_memo.param(js_val, O);
        let mp_unknown = fb_memo.param(js_val, O);

        let entries_ref = fb_memo.op(
            me,
            OpKind::BorrowView {
                root: Root::Value(mp_bucket),
                path: vec![
                    Proj::Deref,
                    Proj::Field {
                        field: 1,
                        ty: cell_ty,
                    },
                ],
                mutable: false,
            },
            cell_ref,
            O,
        );
        let borrow_res = fb_memo.op(
            me,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: d_cell_borrow.item,
                    link_name: d_cell_borrow.link_name,
                },
                args: vec![entries_ref],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            borrow_ret_ty,
            O,
        );
        let (work_bb, guard) = if is_mutex {
            let discr = fb_memo.op(me, OpKind::Discriminant(borrow_res), bool_ty, O);
            let b_ok = fb_memo.block();
            let b_err = fb_memo.block();
            fb_memo.terminate(
                me,
                RTerm::Switch {
                    scrut: discr,
                    scrut_ty: bool_ty,
                    cases: vec![SwitchCase {
                        value: 0,
                        target: BlockTarget::bare(b_ok),
                    }],
                    default: BlockTarget::bare(b_err),
                },
            );
            fb_memo.terminate(b_err, RTerm::Unreachable);
            let g = fb_memo.op(
                b_ok,
                OpKind::Field {
                    base: borrow_res,
                    variant: Some(0),
                    field: 0,
                },
                guard_ty,
                O,
            );
            (b_ok, g)
        } else {
            (me, borrow_res)
        };
        if matches!(case, Case::MutexPureCtorCommits) {
            let _ws = fb_memo.op(
                work_bb,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: d_host_new_ws.item,
                        link_name: d_host_new_ws.link_name,
                    },
                    args: vec![],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                js_val,
                O,
            );
        } else {
            let wm_recv = if matches!(case, Case::UnknownParamJsValue) {
                mp_unknown
            } else {
                let b_val = fb_memo.op(work_bb, OpKind::Deref(mp_bucket), bucket_ty, O);
                fb_memo.op(
                    work_bb,
                    OpKind::Field {
                        base: b_val,
                        variant: None,
                        field: 0,
                    },
                    js_val,
                    O,
                )
            };
            let _got = fb_memo.op(
                work_bb,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: d_host_wm_get.item,
                        link_name: d_host_wm_get.link_name,
                    },
                    args: vec![wm_recv, mp_key],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                opt_u32,
                O,
            );
            let opt_ref = fb_memo.op(
                work_bb,
                OpKind::BorrowView {
                    root: Root::Value(mp_ctx),
                    path: vec![
                        Proj::Deref,
                        Proj::Field {
                            field: 0,
                            ty: opt_js_val,
                        },
                    ],
                    mutable: true,
                },
                opt_js_mut,
                O,
            );
            let ws_ref = fb_memo.op(
                work_bb,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: d_opt_init.item,
                        link_name: d_opt_init.link_name,
                    },
                    args: vec![opt_ref],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                js_mut,
                O,
            );
            let ws_val = fb_memo.op(work_bb, OpKind::Deref(ws_ref), js_val, O);
            let _added = fb_memo.op(
                work_bb,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: d_host_ws_add.item,
                        link_name: d_host_ws_add.link_name,
                    },
                    args: vec![ws_val, mp_key],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Host(HostPayload::Extern(b_ws_add)),
                },
                js_val,
                O,
            );
        }
        fb_memo.effect(
            work_bb,
            OpKind::Drop {
                root: Root::Value(guard),
                path: vec![],
                glue: DropGlue::Direct(d_guard_dg),
            },
            O,
        );
        fb_memo.terminate(work_bb, RTerm::Return(None));

        // Optional poisoner for `MixedFieldProvenanceTop`: constructs `Bucket` with unknown `JsValue`.
        let poison_sig = mk_sig(vec![js_val], unit, false);
        let mut fb_poison = FuncBuilder::new(d_poison.item, poison_sig.clone());
        let pp0 = fb_poison.param(js_val, O);
        let z0 = fb_poison.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            u32_ty,
            O,
        );
        let pc = fb_poison.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: d_cell_new.item,
                    link_name: d_cell_new.link_name,
                },
                args: vec![z0],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            cell_ty,
            O,
        );
        let _bad_b = fb_poison.op(
            FuncBuilder::ENTRY,
            OpKind::Aggregate {
                ty: bucket_ty,
                variant: 0,
                active_field: None,
                fields: vec![pp0, pc],
            },
            bucket_ty,
            O,
        );
        fb_poison.terminate(FuncBuilder::ENTRY, RTerm::Return(None));

        // `entry`: creates `Bucket { index: new WeakMap(), entries: RefCell::new(0) }` and
        // `Ctx { back_edges: None }`, then calls `memoized`.
        let entry_sig = mk_sig(vec![js_val, js_val], unit, false);
        let mut eb = FuncBuilder::new(mk_item_id(1), entry_sig.clone());
        let ee = FuncBuilder::ENTRY;
        let ep_key = eb.param(js_val, O);
        let ep_unk = eb.param(js_val, O);
        let wm = eb.op(
            ee,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: d_host_new_wm.item,
                    link_name: d_host_new_wm.link_name,
                },
                args: vec![],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Host(HostPayload::Extern(b_new_wm)),
            },
            js_val,
            O,
        );
        let z = eb.op(
            ee,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            u32_ty,
            O,
        );
        let cell_v = eb.op(
            ee,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: d_cell_new.item,
                    link_name: d_cell_new.link_name,
                },
                args: vec![z],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            cell_ty,
            O,
        );
        let b_val = eb.op(
            ee,
            OpKind::Aggregate {
                ty: bucket_ty,
                variant: 0,
                active_field: None,
                fields: vec![wm, cell_v],
            },
            bucket_ty,
            O,
        );
        let c_b = eb.cell(bucket_ty, false, O);
        eb.effect(
            ee,
            OpKind::CellStore {
                cell: c_b,
                v: b_val,
            },
            O,
        );
        let r_b = eb.op(
            ee,
            OpKind::BorrowView {
                root: Root::Cell(c_b),
                path: vec![],
                mutable: false,
            },
            bucket_ref,
            O,
        );
        let none_v = eb.op(
            ee,
            OpKind::Aggregate {
                ty: opt_js_val,
                variant: 0,
                active_field: None,
                fields: vec![],
            },
            opt_js_val,
            O,
        );
        let ctx_v = eb.op(
            ee,
            OpKind::Aggregate {
                ty: ctx_ty,
                variant: 0,
                active_field: None,
                fields: vec![none_v],
            },
            ctx_ty,
            O,
        );
        let c_ctx = eb.cell(ctx_ty, false, O);
        eb.effect(
            ee,
            OpKind::CellStore {
                cell: c_ctx,
                v: ctx_v,
            },
            O,
        );
        let r_ctx = eb.op(
            ee,
            OpKind::BorrowView {
                root: Root::Cell(c_ctx),
                path: vec![],
                mutable: true,
            },
            ctx_mut,
            O,
        );
        eb.effect(
            ee,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: d_memo.item,
                    link_name: d_memo.link_name,
                },
                args: vec![r_b, r_ctx, ep_key, ep_unk],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            O,
        );
        if matches!(case, Case::MixedFieldProvenanceTop) {
            eb.effect(
                ee,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: d_poison.item,
                        link_name: d_poison.link_name,
                    },
                    args: vec![ep_unk],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                O,
            );
        }
        eb.terminate(ee, RTerm::Return(None));

        let mut entry_refs = vec!["cell_new", "memoized"];
        if matches!(case, Case::MixedFieldProvenanceTop) {
            entry_refs.push("poison_bucket");
        }
        let items = vec![
            mk_item(
                "entry",
                1,
                &interns,
                BodySemantic::Ordinary,
                entry_sig,
                entry_refs,
                true,
            ),
            mk_item(
                "memoized",
                215,
                &interns,
                BodySemantic::Ordinary,
                memo_sig,
                vec![
                    "cell_borrow",
                    "guard_dg",
                    "host_new_ws",
                    "host_wm_get",
                    "opt_get_or_insert_ws",
                ],
                false,
            ),
            mk_item(
                "opt_get_or_insert_ws",
                214,
                &interns,
                BodySemantic::Ordinary,
                opt_init_sig,
                vec!["host_new_ws"],
                false,
            ),
            mk_item(
                "host_new_ws",
                211,
                &interns,
                BodySemantic::Ordinary,
                new_ws_sig,
                vec![],
                false,
            ),
            mk_item(
                "host_wm_get",
                212,
                &interns,
                BodySemantic::Ordinary,
                wm_get_sig,
                vec![],
                false,
            ),
            mk_item(
                "poison_bucket",
                216,
                &interns,
                BodySemantic::Ordinary,
                poison_sig,
                vec!["cell_new"],
                false,
            ),
            mk_item(
                "cell_new",
                200,
                &interns,
                BodySemantic::Standard(new_op),
                mk_sig(vec![u32_ty], cell_ty, false),
                vec![],
                false,
            ),
            mk_item(
                "cell_borrow",
                201,
                &interns,
                BodySemantic::Standard(borrow_op),
                mk_sig(vec![cell_ref], borrow_ret_ty, false),
                vec![],
                false,
            ),
            mk_item(
                "guard_deref",
                202,
                &interns,
                BodySemantic::Standard(deref_op),
                mk_sig(vec![guard_ref], u32_ref, false),
                vec![],
                false,
            ),
            mk_item(
                "guard_dg",
                203,
                &interns,
                BodySemantic::drop_glue(guard_ty),
                mk_sig(vec![guard_ref], unit, false),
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
        funcs.insert(JsName::new("memoized".to_owned()), Ok(fb_memo.finish()));
        funcs.insert(
            JsName::new("opt_get_or_insert_ws".to_owned()),
            Ok(fb_opt_init.finish()),
        );
        funcs.insert(
            JsName::new("host_new_ws".to_owned()),
            Ok(fb_new_ws.finish()),
        );
        funcs.insert(
            JsName::new("host_wm_get".to_owned()),
            Ok(fb_wm_get.finish()),
        );
        funcs.insert(
            JsName::new("poison_bucket".to_owned()),
            Ok(fb_poison.finish()),
        );

        let opts = Opts::for_profile(mires_object::opts::Profile::ReleaseSpeed);
        let drop_glue = DropGlueIndex::default();
        let heap = HeapPlan::test_unregistered();
        let cx = ReprCx {
            opts: &opts,
            drop_glue: &drop_glue,
            heap: &heap,
        };
        let mut outcome = ReprOutcome::default();
        plan_and_commit(&table, &funcs, &live, &cx, true, &mut outcome);
        outcome.committed_rc_cell_types.contains(&cell_ty)
    };

    assert!(
        run(Case::ProvenWeakMapAndWeakSet),
        "RefCell borrow held across proven built-in WeakMap.get + lazy Option<WeakSet>.add must commit to cell_form"
    );
    assert!(
        !run(Case::UnknownParamJsValue),
        "RefCell borrow held across WeakMap.get on arbitrary unknown JsValue MUST fail closed"
    );
    assert!(
        !run(Case::MixedFieldProvenanceTop),
        "RefCell borrow MUST fail closed when another site writes unknown JsValue into Bucket.index"
    );
    assert!(
        run(Case::MutexPureCtorCommits),
        "Mutex lock held across PureNonReentrant 0-arg WeakSet constructor commits (control case)"
    );
    assert!(
        !run(Case::MutexUnwindPoisonMustFailClosed),
        "Mutex lock held across NonReentrantMayThrow WeakMap.get/WeakSet.add MUST fail closed due to unwind-poisoning"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies TypeKind::Pattern NonNull/NonZero transmute legality for Rc and RefCell with fail-closed punning control"
)]
fn pattern_nonnull_transmute_preserves_rc_and_refcell_and_punning_fails_closed() {
    use mires_object::jir::types::TransparentField;

    let run = |unsafe_pun: bool| -> (bool, bool) {
        let mut interns = Interns::new();
        let unit = TypeId(1);
        let u32_ty = TypeId(2);
        let s_node = interns.intern_str("Node");
        let s_rc_f = interns.intern_str("rc");
        let s_cell_f = interns.intern_str("cell");
        let s_nonnull = interns.intern_str("NonNull");
        let s_ptr_f = interns.intern_str("pointer");

        interns.types.insert(mk_desc(
            1,
            TypeKind::Tuple(Vec::new()),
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
        let rc_ty = mk_rc_ty(&mut interns, 10, u32_ty);
        let rc_ref = mk_ref(&mut interns, 11, rc_ty, false);
        let (cell_ty, guard_ty, _) = mk_refcell_bundle(&mut interns, 20, u32_ty);
        let cell_ref = mk_ref(&mut interns, 23, cell_ty, false);
        let guard_ref = mk_ref(&mut interns, 24, guard_ty, false);
        let u32_ref = mk_ref(&mut interns, 25, u32_ty, false);

        // `struct Node { rc: Rc<u32>, cell: RefCell<u32> }`
        let node_ty = TypeId(30);
        interns.types.insert(mk_desc(
            30,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 30,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_node,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(s_rc_f),
                            ty: rc_ty,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_cell_f),
                            ty: cell_ty,
                            offset: 4,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            12,
            true,
            DropKind::Structural,
        ));
        let ptr_node = TypeId(31);
        let mut ptr_node_d = mk_desc(
            31,
            TypeKind::RawPointer {
                pointee: node_ty,
                mutable: false,
            },
            4,
            false,
            DropKind::None,
        );
        ptr_node_d.js.shape = JsShape::Pointer(PointerForm::Slot);
        interns.types.insert(ptr_node_d);

        // `pattern_type!(*const Node is !null)` (`TypeKind::Pattern`) wrapped by `NonNull<Node>`.
        let pat_ptr_node = TypeId(32);
        let mut pat_d = mk_desc(32, TypeKind::Pattern(ptr_node), 4, false, DropKind::None);
        pat_d.js.peeled = ptr_node;
        interns.types.insert(pat_d);

        let nonnull_node = TypeId(33);
        let mut nn_d = mk_desc(
            33,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 33,
                },
                args: vec![node_ty],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_nonnull,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_ptr_f),
                        ty: pat_ptr_node,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            4,
            false,
            DropKind::None,
        );
        nn_d.js.peeled = ptr_node;
        nn_d.js.transparent = Some(TransparentField {
            field: FieldIdx(0),
            ty: pat_ptr_node,
        });
        interns.types.insert(nn_d);

        let ptr_u32 = TypeId(34);
        let mut ptr_u32_d = mk_desc(
            34,
            TypeKind::RawPointer {
                pointee: u32_ty,
                mutable: false,
            },
            4,
            false,
            DropKind::None,
        );
        ptr_u32_d.js.shape = JsShape::Pointer(PointerForm::Slot);
        interns.types.insert(ptr_u32_d);

        let d_rc_new = mk_direct_ref(&mut interns, "rc_new", 101);
        let d_cell_new = mk_direct_ref(&mut interns, "cell_new", 102);

        let entry_sig = mk_sig(vec![u32_ty], unit, false);
        let mut eb = FuncBuilder::new(mk_item_id(1), entry_sig.clone());
        let ee = FuncBuilder::ENTRY;
        let p_u = eb.param(u32_ty, O);
        let c_align = eb.op(
            ee,
            OpKind::Const(ConstTree::Scalar {
                bits: 4,
                width: IntWidth::W32,
            }),
            u32_ty,
            O,
        );
        // `NonNull::<Node>::dangling()` lowers to `transmute::<usize, NonNull<Node>>(4)` where
        // `NonNull<Node>` wraps `TypeKind::Pattern(*const Node)`.
        let p_nn = eb.op(
            ee,
            OpKind::Cast {
                kind: CastKind::Transmute,
                v: c_align,
                from: u32_ty,
                to: nonnull_node,
            },
            nonnull_node,
            O,
        );
        let _ = eb.op(
            ee,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: d_rc_new.item,
                    link_name: d_rc_new.link_name,
                },
                args: vec![p_u],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            rc_ty,
            O,
        );
        let _ = eb.op(
            ee,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: d_cell_new.item,
                    link_name: d_cell_new.link_name,
                },
                args: vec![p_u],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            cell_ty,
            O,
        );
        if unsafe_pun {
            let _ = eb.op(
                ee,
                OpKind::Cast {
                    kind: CastKind::Transmute,
                    v: p_nn,
                    from: nonnull_node,
                    to: ptr_u32,
                },
                ptr_u32,
                O,
            );
        } else {
            let _ = eb.op(
                ee,
                OpKind::Cast {
                    kind: CastKind::Transmute,
                    v: p_nn,
                    from: nonnull_node,
                    to: ptr_node,
                },
                ptr_node,
                O,
            );
        }
        eb.terminate(ee, RTerm::Return(None));

        let items = vec![
            mk_item(
                "entry",
                1,
                &interns,
                BodySemantic::Ordinary,
                entry_sig,
                vec!["rc_new", "cell_new"],
                true,
            ),
            mk_item(
                "rc_new",
                101,
                &interns,
                BodySemantic::Standard(StandardOperation::RcNew),
                mk_sig(vec![u32_ty], rc_ty, false),
                vec![],
                false,
            ),
            mk_item(
                "rc_clone",
                103,
                &interns,
                BodySemantic::Standard(StandardOperation::RcClone),
                mk_sig(vec![rc_ref], rc_ty, false),
                vec![],
                false,
            ),
            mk_item(
                "cell_new",
                102,
                &interns,
                BodySemantic::Standard(StandardOperation::RefCellNew),
                mk_sig(vec![u32_ty], cell_ty, false),
                vec![],
                false,
            ),
            mk_item(
                "cell_borrow",
                104,
                &interns,
                BodySemantic::Standard(StandardOperation::RefCellBorrow),
                mk_sig(vec![cell_ref], guard_ty, false),
                vec![],
                false,
            ),
            mk_item(
                "guard_deref",
                105,
                &interns,
                BodySemantic::Standard(StandardOperation::RefCellRefDeref),
                mk_sig(vec![guard_ref], u32_ref, false),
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
        funcs.insert(JsName::from("entry"), Ok(eb.finish()));

        let opts = Opts::for_profile(mires_object::opts::Profile::ReleaseSpeed);
        let drop_glue = DropGlueIndex::default();
        let heap = HeapPlan::test_unregistered();
        let cx = ReprCx {
            opts: &opts,
            drop_glue: &drop_glue,
            heap: &heap,
        };
        let mut outcome = ReprOutcome::default();
        plan_and_commit(&table, &funcs, &live, &cx, true, &mut outcome);
        (
            outcome.committed_rcfree_types.contains(&rc_ty),
            outcome.committed_rc_cell_types.contains(&cell_ty),
        )
    };

    assert_eq!(
        run(false),
        (true, true),
        "NonNull<Node> (wrapping TypeKind::Pattern(*const Node)) -> *const Node transmute must preserve both Rc and RefCell"
    );
    assert_eq!(
        run(true),
        (false, false),
        "punning transmute NonNull<Node> -> *const u32 MUST fail closed and decline both Rc and RefCell"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "covers positive CHA-closed rcfree Rc<Closure>->Rc<dyn Trait> and 4 fail-closed hazards"
)]
fn cha_closed_rcfree_rc_dyn_trait_positive_and_fail_closed() {
    use crate::analysis::heap::HeapPlanExt;

    #[derive(Clone, Copy)]
    enum Case {
        PositiveCleanClosure,
        FailNonNoopDynPrincipal,
        FailConcreteDemotedCounted,
        FailPtrEqOnRcDyn,
        FailClosureCapturesOwnDrop,
    }

    let run = |case: Case| -> (bool, bool) {
        let mut interns = Interns::new();
        let unit = TypeId(1);
        let u32_ty = TypeId(2);
        let bool_ty = TypeId(3);
        let drop_ty = TypeId(4);
        let clos_ty = TypeId(5);
        let dyn_ty = TypeId(6);
        let trait_def = DefinitionId {
            crate_id: 1,
            local_hash: 700,
        };
        let s_drop = interns.intern_str("CustomDrop");

        interns.types.insert(mk_desc(
            1,
            TypeKind::Tuple(Vec::new()),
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
        interns
            .types
            .insert(mk_desc(3, TypeKind::Bool, 1, false, DropKind::None));
        interns.types.insert(mk_desc(
            4,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 40,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_drop,
                    fields: IndexVec::new(),
                    meta: StructMeta::default(),
                },
            },
            4,
            true,
            DropKind::Own,
        ));
        let clos_upvar = if matches!(case, Case::FailClosureCapturesOwnDrop) {
            drop_ty
        } else {
            u32_ty
        };
        let clos_drop = if matches!(case, Case::FailClosureCapturesOwnDrop) {
            DropKind::Structural
        } else {
            DropKind::None
        };
        interns.types.insert(mk_desc(
            5,
            TypeKind::Closure {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 50,
                },
                upvars: vec![clos_upvar],
                fn_pointer_shim: None,
            },
            4,
            true,
            clos_drop,
        ));
        interns.types.insert(mk_unsized_desc(
            6,
            TypeKind::Dynamic {
                principal: Some(trait_def),
                auto: Vec::new(),
            },
            DropKind::None,
        ));

        let rc_clos = mk_rc_ty(&mut interns, 10, clos_ty);
        let rc_clos_ref = mk_ref(&mut interns, 11, rc_clos, false);
        let rc_dyn = mk_rc_ty(&mut interns, 12, dyn_ty);
        let rc_dyn_ref = mk_ref(&mut interns, 13, rc_dyn, false);
        let rc_dyn_mut = mk_ref(&mut interns, 14, rc_dyn, true);
        let dyn_ref = mk_ref(&mut interns, 15, dyn_ty, false);

        let d_rc_new = mk_direct_ref(&mut interns, "rc_clos_new", 101);
        let d_rc_sc = mk_direct_ref(&mut interns, "rc_clos_strong_count", 102);
        let d_rc_dyn_clone = mk_direct_ref(&mut interns, "rc_dyn_clone", 103);
        let d_rc_dyn_deref = mk_direct_ref(&mut interns, "rc_dyn_deref", 104);
        let d_rc_dyn_dg = mk_direct_ref(&mut interns, "rc_dyn_drop_glue", 105);
        let d_rc_dyn_peq = mk_direct_ref(&mut interns, "rc_dyn_ptr_eq", 106);

        let entry_sig = mk_sig(vec![clos_ty], unit, false);
        let mut eb = FuncBuilder::new(mk_item_id(1), entry_sig.clone());
        let ee = FuncBuilder::ENTRY;
        let p_c = eb.param(clos_ty, O);
        let r_c = eb.op(
            ee,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: d_rc_new.item,
                    link_name: d_rc_new.link_name,
                },
                args: vec![p_c],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            rc_clos,
            O,
        );
        if matches!(case, Case::FailConcreteDemotedCounted) {
            let ref_rc = eb.op(
                ee,
                OpKind::BorrowView {
                    root: Root::Value(r_c),
                    path: Vec::new(),
                    mutable: false,
                },
                rc_clos_ref,
                O,
            );
            let _ = eb.op(
                ee,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: d_rc_sc.item,
                        link_name: d_rc_sc.link_name,
                    },
                    args: vec![ref_rc],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                u32_ty,
                O,
            );
        }
        let r_dyn = eb.op(
            ee,
            OpKind::Cast {
                kind: CastKind::PointerCoercion,
                v: r_c,
                from: rc_clos,
                to: rc_dyn,
            },
            rc_dyn,
            O,
        );
        let ref_rd = eb.op(
            ee,
            OpKind::BorrowView {
                root: Root::Value(r_dyn),
                path: Vec::new(),
                mutable: false,
            },
            rc_dyn_ref,
            O,
        );
        let r_dyn2 = eb.op(
            ee,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: d_rc_dyn_clone.item,
                    link_name: d_rc_dyn_clone.link_name,
                },
                args: vec![ref_rd],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            rc_dyn,
            O,
        );
        let _ = eb.op(
            ee,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: d_rc_dyn_deref.item,
                    link_name: d_rc_dyn_deref.link_name,
                },
                args: vec![ref_rd],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            dyn_ref,
            O,
        );
        if matches!(case, Case::FailPtrEqOnRcDyn) {
            let ref_rd2 = eb.op(
                ee,
                OpKind::BorrowView {
                    root: Root::Value(r_dyn2),
                    path: Vec::new(),
                    mutable: false,
                },
                rc_dyn_ref,
                O,
            );
            let _ = eb.op(
                ee,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: d_rc_dyn_peq.item,
                        link_name: d_rc_dyn_peq.link_name,
                    },
                    args: vec![ref_rd, ref_rd2],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                bool_ty,
                O,
            );
        }
        let mut_rd = eb.op(
            ee,
            OpKind::BorrowView {
                root: Root::Value(r_dyn2),
                path: Vec::new(),
                mutable: true,
            },
            rc_dyn_mut,
            O,
        );
        eb.effect(
            ee,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: d_rc_dyn_dg.item,
                    link_name: d_rc_dyn_dg.link_name,
                },
                args: vec![mut_rd],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            O,
        );
        eb.terminate(ee, RTerm::Return(None));

        let mut entry_refs = vec![
            "rc_clos_new",
            "rc_dyn_clone",
            "rc_dyn_deref",
            "rc_dyn_drop_glue",
        ];
        if matches!(case, Case::FailConcreteDemotedCounted) {
            entry_refs.push("rc_clos_strong_count");
        }
        if matches!(case, Case::FailPtrEqOnRcDyn) {
            entry_refs.push("rc_dyn_ptr_eq");
        }
        let mut items = vec![
            mk_item(
                "entry",
                1,
                &interns,
                BodySemantic::Ordinary,
                entry_sig,
                entry_refs,
                true,
            ),
            mk_item(
                "rc_clos_new",
                101,
                &interns,
                BodySemantic::Standard(StandardOperation::RcNew),
                mk_sig(vec![clos_ty], rc_clos, false),
                vec![],
                false,
            ),
            mk_item(
                "rc_dyn_clone",
                103,
                &interns,
                BodySemantic::Standard(StandardOperation::RcClone),
                mk_sig(vec![rc_dyn_ref], rc_dyn, false),
                vec![],
                false,
            ),
            mk_item(
                "rc_dyn_deref",
                104,
                &interns,
                BodySemantic::Standard(StandardOperation::RcDeref),
                mk_sig(vec![rc_dyn_ref], dyn_ref, false),
                vec![],
                false,
            ),
            mk_item(
                "rc_dyn_drop_glue",
                105,
                &interns,
                BodySemantic::drop_glue(rc_dyn),
                mk_sig(vec![rc_dyn_mut], unit, false),
                vec![],
                false,
            ),
        ];
        if matches!(case, Case::FailConcreteDemotedCounted) {
            items.push(mk_item(
                "rc_clos_strong_count",
                102,
                &interns,
                BodySemantic::Standard(StandardOperation::RcStrongCount),
                mk_sig(vec![rc_clos_ref], u32_ty, false),
                vec![],
                false,
            ));
        }
        if matches!(case, Case::FailPtrEqOnRcDyn) {
            items.push(mk_item(
                "rc_dyn_ptr_eq",
                106,
                &interns,
                BodySemantic::Standard(StandardOperation::RcPtrEq),
                mk_sig(vec![rc_dyn_ref, rc_dyn_ref], bool_ty, false),
                vec![],
                false,
            ));
        }
        let mut table = BTreeMap::new();
        let mut live = BTreeSet::new();
        for item in items {
            live.insert(item.name.clone());
            table.insert(item.name.clone(), item);
        }
        let mut funcs: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::new();
        funcs.insert(JsName::from("entry"), Ok(eb.finish()));

        let opts = Opts::for_profile(mires_object::opts::Profile::ReleaseSpeed);
        let drop_glue = DropGlueIndex::default();
        let mut heap = HeapPlan::test_unregistered();
        if !matches!(case, Case::FailNonNoopDynPrincipal) {
            heap.set_ext(HeapPlanExt {
                noop_drop_dyn_principals: BTreeSet::from([trait_def]),
                ..HeapPlanExt::default()
            });
        }
        let cx = ReprCx {
            opts: &opts,
            drop_glue: &drop_glue,
            heap: &heap,
        };
        let mut outcome = ReprOutcome::default();
        plan_and_commit(&table, &funcs, &live, &cx, true, &mut outcome);
        (
            outcome.committed_rcfree_types.contains(&rc_clos),
            outcome.committed_rcfree_types.contains(&rc_dyn),
        )
    };

    assert_eq!(
        run(Case::PositiveCleanClosure),
        (true, true),
        "CHA-closed drop-free Rc<Closure> and Rc<dyn Trait> must both commit to rcfree"
    );
    assert_eq!(
        run(Case::FailNonNoopDynPrincipal),
        (false, false),
        "non-noop dyn principal MUST fail closed and decline both coupled Rc types"
    );
    assert_eq!(
        run(Case::FailConcreteDemotedCounted),
        (false, false),
        "Rc<Closure> demoted to Counted MUST fail closed on coupled CoerceUnsized to Rc<dyn Trait>"
    );
    assert_eq!(
        run(Case::FailPtrEqOnRcDyn),
        (false, false),
        "unsupported Rc::ptr_eq on Rc<dyn Trait> MUST fail closed on both coupled Rc types"
    );
    assert_eq!(
        run(Case::FailClosureCapturesOwnDrop),
        (false, false),
        "Closure capturing CustomDrop MUST fail drop-freeness and decline both coupled Rc types"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies Rc<str> PartialEq shortcut forms (Return, Goto join, Switch) and 4 fail-closed hazards"
)]
fn rc_str_partial_eq_shortcut_commits_and_user_ptr_eq_fails_closed() {
    use mires_jir_ssa::repr::SwitchCase;

    #[derive(Clone, Copy)]
    enum Case {
        PositiveReturn,
        PositiveGotoJoin,
        PositiveJumpThreadedSwitch,
        FailUserDirectPtrEq,
        FailBogusSlowPath,
        FailExportedPtrEq,
        FailFnPtrEscape,
    }

    let run = |case: Case| -> bool {
        let mut interns = Interns::new();
        let unit = TypeId(1);
        let bool_ty = TypeId(2);
        let str_ty = TypeId(3);
        let u32_ty = TypeId(4);
        interns.types.insert(mk_desc(
            1,
            TypeKind::Tuple(Vec::new()),
            0,
            false,
            DropKind::None,
        ));
        interns
            .types
            .insert(mk_desc(2, TypeKind::Bool, 1, false, DropKind::None));
        interns
            .types
            .insert(mk_unsized_desc(3, TypeKind::Str, DropKind::None));
        interns.types.insert(mk_desc(
            4,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            4,
            false,
            DropKind::None,
        ));
        let rc_str = mk_rc_ty(&mut interns, 10, str_ty);
        let rc_str_ref = mk_ref(&mut interns, 11, rc_str, false);
        let str_ref = mk_ref(&mut interns, 12, str_ty, false);
        let d_clone = mk_direct_ref(&mut interns, "rc_str_clone", 101);
        let d_deref = mk_direct_ref(&mut interns, "rc_str_deref", 102);
        let d_ptr_eq = mk_direct_ref(&mut interns, "rc_str_ptr_eq", 103);
        let d_str_eq = mk_direct_ref(&mut interns, "str_eq", 104);
        let d_caller = mk_direct_ref(&mut interns, "caller_eq", 105);

        let peq_sig_id = interns.intern_sig(mires_object::jir::types::SigDescriptor {
            inputs: vec![rc_str_ref, rc_str_ref],
            output: bool_ty,
            abi: mires_object::jir::types::SigAbi::Rust,
            track_caller: false,
            unwind: false,
        });
        let peq_fndef_ty = TypeId(13);
        interns.types.insert(mk_desc(
            13,
            TypeKind::FnDef {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 103,
                },
                sig: peq_sig_id,
                instance: Some(d_ptr_eq),
            },
            0,
            false,
            DropKind::None,
        ));
        let peq_fnptr_ty = TypeId(14);
        interns.types.insert(mk_desc(
            14,
            TypeKind::FnPtr { sig: peq_sig_id },
            4,
            false,
            DropKind::None,
        ));

        let caller_ret = if matches!(case, Case::PositiveJumpThreadedSwitch) {
            u32_ty
        } else {
            bool_ty
        };
        let caller_sig = mk_sig(vec![rc_str_ref, rc_str_ref], caller_ret, false);
        let mut cb = FuncBuilder::new(d_caller.item, caller_sig.clone());
        let b0 = FuncBuilder::ENTRY;
        let pa = cb.param(rc_str_ref, O);
        let pb = cb.param(rc_str_ref, O);

        match case {
            Case::PositiveReturn => {
                let peq = cb.op(
                    b0,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: d_ptr_eq.item,
                            link_name: d_ptr_eq.link_name,
                        },
                        args: vec![pa, pb],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                    bool_ty,
                    O,
                );
                let b_true = cb.block();
                let b_slow = cb.block();
                cb.terminate(
                    b0,
                    RTerm::Switch {
                        scrut: peq,
                        scrut_ty: bool_ty,
                        cases: vec![SwitchCase {
                            value: 1,
                            target: BlockTarget {
                                block: b_true,
                                args: vec![],
                            },
                        }],
                        default: BlockTarget {
                            block: b_slow,
                            args: vec![],
                        },
                    },
                );
                let c_true = cb.op(
                    b_true,
                    OpKind::Const(ConstTree::Scalar {
                        bits: 1,
                        width: IntWidth::W8,
                    }),
                    bool_ty,
                    O,
                );
                cb.terminate(b_true, RTerm::Return(Some(c_true)));
                let sa = cb.op(
                    b_slow,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: d_deref.item,
                            link_name: d_deref.link_name,
                        },
                        args: vec![pa],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                    str_ref,
                    O,
                );
                let sb = cb.op(
                    b_slow,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: d_deref.item,
                            link_name: d_deref.link_name,
                        },
                        args: vec![pb],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                    str_ref,
                    O,
                );
                let eq = cb.op(
                    b_slow,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: d_str_eq.item,
                            link_name: d_str_eq.link_name,
                        },
                        args: vec![sa, sb],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Standard(StandardOperation::StrEq),
                    },
                    bool_ty,
                    O,
                );
                cb.terminate(b_slow, RTerm::Return(Some(eq)));
            }
            Case::PositiveGotoJoin => {
                let peq = cb.op(
                    b0,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: d_ptr_eq.item,
                            link_name: d_ptr_eq.link_name,
                        },
                        args: vec![pa, pb],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                    bool_ty,
                    O,
                );
                let b_join = cb.block();
                let join_p = cb.block_param(b_join, bool_ty, O);
                let b_slow = cb.block();
                let c_true = cb.op(
                    b0,
                    OpKind::Const(ConstTree::Scalar {
                        bits: 1,
                        width: IntWidth::W8,
                    }),
                    bool_ty,
                    O,
                );
                cb.terminate(
                    b0,
                    RTerm::Switch {
                        scrut: peq,
                        scrut_ty: bool_ty,
                        cases: vec![SwitchCase {
                            value: 1,
                            target: BlockTarget {
                                block: b_join,
                                args: vec![c_true],
                            },
                        }],
                        default: BlockTarget {
                            block: b_slow,
                            args: vec![],
                        },
                    },
                );
                let sa = cb.op(
                    b_slow,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: d_deref.item,
                            link_name: d_deref.link_name,
                        },
                        args: vec![pa],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                    str_ref,
                    O,
                );
                let sb = cb.op(
                    b_slow,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: d_deref.item,
                            link_name: d_deref.link_name,
                        },
                        args: vec![pb],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                    str_ref,
                    O,
                );
                let eq = cb.op(
                    b_slow,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: d_str_eq.item,
                            link_name: d_str_eq.link_name,
                        },
                        args: vec![sa, sb],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Standard(StandardOperation::StrEq),
                    },
                    bool_ty,
                    O,
                );
                cb.terminate(
                    b_slow,
                    RTerm::Goto(BlockTarget {
                        block: b_join,
                        args: vec![eq],
                    }),
                );
                cb.terminate(b_join, RTerm::Return(Some(join_p)));
            }
            Case::PositiveJumpThreadedSwitch => {
                let peq = cb.op(
                    b0,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: d_ptr_eq.item,
                            link_name: d_ptr_eq.link_name,
                        },
                        args: vec![pa, pb],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                    bool_ty,
                    O,
                );
                let b_eq_hit = cb.block();
                let b_neq = cb.block();
                let b_slow = cb.block();
                cb.terminate(
                    b0,
                    RTerm::Switch {
                        scrut: peq,
                        scrut_ty: bool_ty,
                        cases: vec![SwitchCase {
                            value: 1,
                            target: BlockTarget {
                                block: b_eq_hit,
                                args: vec![],
                            },
                        }],
                        default: BlockTarget {
                            block: b_slow,
                            args: vec![],
                        },
                    },
                );
                let sa = cb.op(
                    b_slow,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: d_deref.item,
                            link_name: d_deref.link_name,
                        },
                        args: vec![pa],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                    str_ref,
                    O,
                );
                let sb = cb.op(
                    b_slow,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: d_deref.item,
                            link_name: d_deref.link_name,
                        },
                        args: vec![pb],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                    str_ref,
                    O,
                );
                let eq = cb.op(
                    b_slow,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: d_str_eq.item,
                            link_name: d_str_eq.link_name,
                        },
                        args: vec![sa, sb],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Standard(StandardOperation::StrEq),
                    },
                    bool_ty,
                    O,
                );
                cb.terminate(
                    b_slow,
                    RTerm::Switch {
                        scrut: eq,
                        scrut_ty: bool_ty,
                        cases: vec![SwitchCase {
                            value: 1,
                            target: BlockTarget {
                                block: b_eq_hit,
                                args: vec![],
                            },
                        }],
                        default: BlockTarget {
                            block: b_neq,
                            args: vec![],
                        },
                    },
                );
                let c1 = cb.op(
                    b_eq_hit,
                    OpKind::Const(ConstTree::Scalar {
                        bits: 1,
                        width: IntWidth::W32,
                    }),
                    u32_ty,
                    O,
                );
                cb.terminate(b_eq_hit, RTerm::Return(Some(c1)));
                let c0 = cb.op(
                    b_neq,
                    OpKind::Const(ConstTree::Scalar {
                        bits: 0,
                        width: IntWidth::W32,
                    }),
                    u32_ty,
                    O,
                );
                cb.terminate(b_neq, RTerm::Return(Some(c0)));
            }
            Case::FailUserDirectPtrEq | Case::FailExportedPtrEq => {
                let peq = cb.op(
                    b0,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: d_ptr_eq.item,
                            link_name: d_ptr_eq.link_name,
                        },
                        args: vec![pa, pb],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                    bool_ty,
                    O,
                );
                cb.terminate(b0, RTerm::Return(Some(peq)));
            }
            Case::FailBogusSlowPath => {
                let peq = cb.op(
                    b0,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: d_ptr_eq.item,
                            link_name: d_ptr_eq.link_name,
                        },
                        args: vec![pa, pb],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                    bool_ty,
                    O,
                );
                let b_true = cb.block();
                let b_slow = cb.block();
                cb.terminate(
                    b0,
                    RTerm::Switch {
                        scrut: peq,
                        scrut_ty: bool_ty,
                        cases: vec![SwitchCase {
                            value: 1,
                            target: BlockTarget {
                                block: b_true,
                                args: vec![],
                            },
                        }],
                        default: BlockTarget {
                            block: b_slow,
                            args: vec![],
                        },
                    },
                );
                let c_true = cb.op(
                    b_true,
                    OpKind::Const(ConstTree::Scalar {
                        bits: 1,
                        width: IntWidth::W8,
                    }),
                    bool_ty,
                    O,
                );
                cb.terminate(b_true, RTerm::Return(Some(c_true)));
                // Slow path returns `false` without comparing `*a == *b`!
                let c_false = cb.op(
                    b_slow,
                    OpKind::Const(ConstTree::Scalar {
                        bits: 0,
                        width: IntWidth::W8,
                    }),
                    bool_ty,
                    O,
                );
                cb.terminate(b_slow, RTerm::Return(Some(c_false)));
            }
            Case::FailFnPtrEscape => {
                let fz = cb.op(
                    b0,
                    OpKind::Const(ConstTree::Global {
                        target: mires_object::jir::semantic::GlobalReference::Function(d_ptr_eq),
                        offset: 0,
                    }),
                    peq_fndef_ty,
                    O,
                );
                let _ = cb.op(
                    b0,
                    OpKind::Cast {
                        kind: CastKind::PointerCoercion,
                        v: fz,
                        from: peq_fndef_ty,
                        to: peq_fnptr_ty,
                    },
                    peq_fnptr_ty,
                    O,
                );
                let c_false = cb.op(
                    b0,
                    OpKind::Const(ConstTree::Scalar {
                        bits: 0,
                        width: IntWidth::W8,
                    }),
                    bool_ty,
                    O,
                );
                cb.terminate(b0, RTerm::Return(Some(c_false)));
            }
        }

        let d_from_str = mk_direct_ref(&mut interns, "rc_str_from_str", 100);
        let entry_sig = mk_sig(vec![str_ref, str_ref], unit, false);
        let mut eb = FuncBuilder::new(mk_item_id(1), entry_sig.clone());
        let ee = FuncBuilder::ENTRY;
        let es1 = eb.param(str_ref, O);
        let es2 = eb.param(str_ref, O);
        let rc_a_v = eb.op(
            ee,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: d_from_str.item,
                    link_name: d_from_str.link_name,
                },
                args: vec![es1],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            rc_str,
            O,
        );
        let rc_b_v = eb.op(
            ee,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: d_from_str.item,
                    link_name: d_from_str.link_name,
                },
                args: vec![es2],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            rc_str,
            O,
        );
        let ea = eb.op(
            ee,
            OpKind::BorrowView {
                root: Root::Value(rc_a_v),
                path: Vec::new(),
                mutable: false,
            },
            rc_str_ref,
            O,
        );
        let eb_p = eb.op(
            ee,
            OpKind::BorrowView {
                root: Root::Value(rc_b_v),
                path: Vec::new(),
                mutable: false,
            },
            rc_str_ref,
            O,
        );
        let _ = eb.op(
            ee,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: d_clone.item,
                    link_name: d_clone.link_name,
                },
                args: vec![ea],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            rc_str,
            O,
        );
        if !matches!(case, Case::FailExportedPtrEq) {
            let _ = eb.op(
                ee,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: d_caller.item,
                        link_name: d_caller.link_name,
                    },
                    args: vec![ea, eb_p],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                caller_ret,
                O,
            );
        }
        eb.terminate(ee, RTerm::Return(None));

        let mut ptr_eq_item = mk_item(
            "rc_str_ptr_eq",
            103,
            &interns,
            BodySemantic::Standard(StandardOperation::RcPtrEq),
            mk_sig(vec![rc_str_ref, rc_str_ref], bool_ty, false),
            vec![],
            matches!(case, Case::FailExportedPtrEq),
        );
        if matches!(case, Case::FailExportedPtrEq) {
            ptr_eq_item.linkage = ItemLinkage::exported("rc_str_ptr_eq".into());
        }
        let items = vec![
            mk_item(
                "entry",
                1,
                &interns,
                BodySemantic::Ordinary,
                entry_sig,
                if matches!(case, Case::FailExportedPtrEq) {
                    vec!["rc_str_from_str", "rc_str_clone"]
                } else {
                    vec!["rc_str_from_str", "rc_str_clone", "caller_eq"]
                },
                true,
            ),
            mk_item(
                "rc_str_from_str",
                100,
                &interns,
                BodySemantic::Standard(StandardOperation::RcFromStr),
                mk_sig(vec![str_ref], rc_str, false),
                vec![],
                false,
            ),
            mk_item(
                "caller_eq",
                105,
                &interns,
                BodySemantic::Ordinary,
                caller_sig,
                vec!["rc_str_ptr_eq", "rc_str_deref", "str_eq"],
                false,
            ),
            mk_item(
                "rc_str_clone",
                101,
                &interns,
                BodySemantic::Standard(StandardOperation::RcClone),
                mk_sig(vec![rc_str_ref], rc_str, false),
                vec![],
                false,
            ),
            mk_item(
                "rc_str_deref",
                102,
                &interns,
                BodySemantic::Standard(StandardOperation::RcDeref),
                mk_sig(vec![rc_str_ref], str_ref, false),
                vec![],
                false,
            ),
            ptr_eq_item,
            mk_item(
                "str_eq",
                104,
                &interns,
                BodySemantic::Standard(StandardOperation::StrEq),
                mk_sig(vec![str_ref, str_ref], bool_ty, false),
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
        funcs.insert(JsName::from("entry"), Ok(eb.finish()));
        funcs.insert(JsName::from("caller_eq"), Ok(cb.finish()));

        let opts = Opts::for_profile(mires_object::opts::Profile::ReleaseSpeed);
        let drop_glue = DropGlueIndex::default();
        let heap = HeapPlan::test_unregistered();
        let cx = ReprCx {
            opts: &opts,
            drop_glue: &drop_glue,
            heap: &heap,
        };
        let mut outcome = ReprOutcome::default();
        plan_and_commit(&table, &funcs, &live, &cx, true, &mut outcome);
        outcome.committed_rcfree_types.contains(&rc_str)
    };

    assert!(
        run(Case::PositiveReturn),
        "Rc<str> PartialEq Return shortcut must commit to rcfree"
    );
    assert!(
        run(Case::PositiveGotoJoin),
        "Rc<str> PartialEq Goto-join shortcut must commit to rcfree"
    );
    assert!(
        run(Case::PositiveJumpThreadedSwitch),
        "Rc<str> PartialEq jump-threaded Switch shortcut must commit to rcfree"
    );
    assert!(
        !run(Case::FailUserDirectPtrEq),
        "direct user Rc<str>::ptr_eq MUST fail closed"
    );
    assert!(
        !run(Case::FailBogusSlowPath),
        "Rc<str>::ptr_eq Switch whose slow path does not compare *a == *b MUST fail closed"
    );
    assert!(
        !run(Case::FailExportedPtrEq),
        "exported Rc<str>::ptr_eq MUST fail closed"
    );
    assert!(
        !run(Case::FailFnPtrEscape),
        "Rc<str>::ptr_eq escaping as FnPtr MUST fail closed"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies Option<Ref<T>> local guard + DropGlue commit and fail-closed sig/overlap/overwrite hazards"
)]
fn refcell_option_guard_drop_glue_commits_and_sig_or_overlap_fails_closed() {
    use mires_jir_ssa::repr::{Proj, SwitchCase};
    use mires_object::jir::types::{EnumBoundaryKind, EnumTagLayout, VariantDescriptor};

    #[derive(Clone, Copy)]
    enum Case {
        PositiveOptionGuardDropGlue,
        FailNonDropGlueSig,
        FailOverlapWhileSome,
        FailOverwriteLiveOptionCell,
    }

    let run = |case: Case| -> (bool, bool) {
        let mut interns = Interns::new();
        let unit = TypeId(1);
        let u32_ty = TypeId(2);
        let bool_ty = TypeId(3);
        let s_none = interns.intern_str("None");
        let s_some = interns.intern_str("Some");
        let s_f0 = interns.intern_str("_0");

        interns.types.insert(mk_desc(
            1,
            TypeKind::Tuple(Vec::new()),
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
        interns
            .types
            .insert(mk_desc(3, TypeKind::Bool, 1, false, DropKind::None));

        let (cell_ty, guard_ty, guard_mut_ty) = mk_refcell_bundle(&mut interns, 20, u32_ty);
        let cell_ref = mk_ref(&mut interns, 23, cell_ty, false);
        let guard_ref = mk_ref(&mut interns, 24, guard_ty, false);
        let u32_ref = mk_ref(&mut interns, 25, u32_ty, false);
        let guard_mut_ref = mk_ref(&mut interns, 26, guard_mut_ty, false);

        // `Option<Ref<u32>>`
        let opt_guard_ty = TypeId(30);
        interns.types.insert(mk_desc(
            30,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 30,
                },
                args: vec![guard_ty],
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
                                ty: guard_ty,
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
            8,
            true,
            DropKind::Structural,
        ));
        let opt_guard_mut = mk_ref(&mut interns, 31, opt_guard_ty, true);

        let d_cell_new = mk_direct_ref(&mut interns, "cell_new", 200);
        let d_cell_borrow = mk_direct_ref(&mut interns, "cell_borrow", 201);
        let d_cell_borrow_mut = mk_direct_ref(&mut interns, "cell_borrow_mut", 206);
        let d_guard_deref = mk_direct_ref(&mut interns, "guard_deref", 202);
        let d_guard_mut_dg = mk_direct_ref(&mut interns, "guard_mut_dg", 207);
        let d_opt_guard_dg = mk_direct_ref(&mut interns, "opt_guard_dg", 204);
        let d_helper = mk_direct_ref(&mut interns, "helper_takes_opt", 205);

        let helper_sig = mk_sig(vec![opt_guard_ty], unit, false);
        let mut hb = FuncBuilder::new(d_helper.item, helper_sig.clone());
        let _hp = hb.param(opt_guard_ty, O);
        hb.terminate(FuncBuilder::ENTRY, RTerm::Return(None));

        let entry_sig = mk_sig(vec![bool_ty, u32_ty], u32_ty, false);
        let mut eb = FuncBuilder::new(mk_item_id(1), entry_sig.clone());
        let b0 = FuncBuilder::ENTRY;
        let p_flag = eb.param(bool_ty, O);
        let p_init = eb.param(u32_ty, O);
        let cell_v = eb.op(
            b0,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: d_cell_new.item,
                    link_name: d_cell_new.link_name,
                },
                args: vec![p_init],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            cell_ty,
            O,
        );
        let c_cell = eb.cell(cell_ty, false, O);
        eb.effect(
            b0,
            OpKind::CellStore {
                cell: c_cell,
                v: cell_v,
            },
            O,
        );
        let r_cell = eb.op(
            b0,
            OpKind::BorrowView {
                root: Root::Cell(c_cell),
                path: vec![],
                mutable: false,
            },
            cell_ref,
            O,
        );
        let c_opt = eb.cell(opt_guard_ty, false, O);

        let b_then = eb.block();
        let b_else = eb.block();
        let b_join = eb.block();
        eb.terminate(
            b0,
            RTerm::Switch {
                scrut: p_flag,
                scrut_ty: bool_ty,
                cases: vec![SwitchCase {
                    value: 1,
                    target: BlockTarget {
                        block: b_then,
                        args: vec![],
                    },
                }],
                default: BlockTarget {
                    block: b_else,
                    args: vec![],
                },
            },
        );
        // `b_then`: `c_opt = Some(cell.borrow())`
        let g = eb.op(
            b_then,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: d_cell_borrow.item,
                    link_name: d_cell_borrow.link_name,
                },
                args: vec![r_cell],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            guard_ty,
            O,
        );
        let some_g = eb.op(
            b_then,
            OpKind::Aggregate {
                ty: opt_guard_ty,
                variant: 1,
                active_field: None,
                fields: vec![g],
            },
            opt_guard_ty,
            O,
        );
        eb.effect(
            b_then,
            OpKind::CellStore {
                cell: c_opt,
                v: some_g,
            },
            O,
        );
        match case {
            Case::FailOverlapWhileSome => {
                // Mutably borrow `cell` while `c_opt = Some(Ref<u32>)` is still live (panics in Rust)!
                let g2 = eb.op(
                    b_then,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: d_cell_borrow_mut.item,
                            link_name: d_cell_borrow_mut.link_name,
                        },
                        args: vec![r_cell],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                    guard_mut_ty,
                    O,
                );
                eb.effect(
                    b_then,
                    OpKind::Drop {
                        root: Root::Value(g2),
                        path: vec![],
                        glue: DropGlue::Direct(d_guard_mut_dg),
                    },
                    O,
                );
            }
            Case::FailOverwriteLiveOptionCell => {
                let none2 = eb.op(
                    b_then,
                    OpKind::Aggregate {
                        ty: opt_guard_ty,
                        variant: 0,
                        active_field: None,
                        fields: vec![],
                    },
                    opt_guard_ty,
                    O,
                );
                eb.effect(
                    b_then,
                    OpKind::CellStore {
                        cell: c_opt,
                        v: none2,
                    },
                    O,
                );
            }
            Case::PositiveOptionGuardDropGlue | Case::FailNonDropGlueSig => {}
        }
        eb.terminate(
            b_then,
            RTerm::Goto(BlockTarget {
                block: b_join,
                args: vec![],
            }),
        );

        // `b_else`: `c_opt = None`
        let none_g = eb.op(
            b_else,
            OpKind::Aggregate {
                ty: opt_guard_ty,
                variant: 0,
                active_field: None,
                fields: vec![],
            },
            opt_guard_ty,
            O,
        );
        eb.effect(
            b_else,
            OpKind::CellStore {
                cell: c_opt,
                v: none_g,
            },
            O,
        );
        eb.terminate(
            b_else,
            RTerm::Goto(BlockTarget {
                block: b_join,
                args: vec![],
            }),
        );

        // `b_join`: inspect or drop `c_opt` via `DropGlue(Option<Ref<u32>>)`
        if matches!(case, Case::FailNonDropGlueSig) {
            let loaded_opt = eb.op(b_join, OpKind::CellLoad(c_opt), opt_guard_ty, O);
            eb.effect(
                b_join,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: d_helper.item,
                        link_name: d_helper.link_name,
                    },
                    args: vec![loaded_opt],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                O,
            );
        } else {
            let b_some = eb.block();
            let b_end = eb.block();
            let loaded_opt = eb.op(b_join, OpKind::CellLoad(c_opt), opt_guard_ty, O);
            let discr = eb.op(b_join, OpKind::Discriminant(loaded_opt), u32_ty, O);
            eb.terminate(
                b_join,
                RTerm::Switch {
                    scrut: discr,
                    scrut_ty: u32_ty,
                    cases: vec![SwitchCase {
                        value: 1,
                        target: BlockTarget {
                            block: b_some,
                            args: vec![],
                        },
                    }],
                    default: BlockTarget {
                        block: b_end,
                        args: vec![],
                    },
                },
            );
            let r_g = eb.op(
                b_some,
                OpKind::BorrowView {
                    root: Root::Cell(c_opt),
                    path: vec![
                        Proj::Downcast { variant: 1 },
                        Proj::Field {
                            field: 0,
                            ty: guard_ty,
                        },
                    ],
                    mutable: false,
                },
                guard_ref,
                O,
            );
            let _ = eb.op(
                b_some,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: d_guard_deref.item,
                        link_name: d_guard_deref.link_name,
                    },
                    args: vec![r_g],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                u32_ref,
                O,
            );
            eb.terminate(
                b_some,
                RTerm::Goto(BlockTarget {
                    block: b_end,
                    args: vec![],
                }),
            );
            eb.effect(
                b_end,
                OpKind::Drop {
                    root: Root::Cell(c_opt),
                    path: vec![],
                    glue: DropGlue::Direct(d_opt_guard_dg),
                },
                O,
            );
            eb.terminate(b_end, RTerm::Return(Some(p_init)));
        }
        if matches!(case, Case::FailNonDropGlueSig) {
            eb.terminate(b_join, RTerm::Return(Some(p_init)));
        }

        let mut entry_refs = vec![
            "cell_new",
            "cell_borrow",
            "guard_deref",
            "guard_dg",
            "opt_guard_dg",
        ];
        if matches!(case, Case::FailNonDropGlueSig) {
            entry_refs.push("helper_takes_opt");
        }
        if matches!(case, Case::FailOverlapWhileSome) {
            entry_refs.push("cell_borrow_mut");
            entry_refs.push("guard_mut_dg");
        }
        let items = vec![
            mk_item(
                "entry",
                1,
                &interns,
                BodySemantic::Ordinary,
                entry_sig,
                entry_refs,
                true,
            ),
            mk_item(
                "helper_takes_opt",
                205,
                &interns,
                BodySemantic::Ordinary,
                helper_sig,
                vec![],
                false,
            ),
            mk_item(
                "cell_new",
                200,
                &interns,
                BodySemantic::Standard(StandardOperation::RefCellNew),
                mk_sig(vec![u32_ty], cell_ty, false),
                vec![],
                false,
            ),
            mk_item(
                "cell_borrow",
                201,
                &interns,
                BodySemantic::Standard(StandardOperation::RefCellBorrow),
                mk_sig(vec![cell_ref], guard_ty, false),
                vec![],
                false,
            ),
            mk_item(
                "cell_borrow_mut",
                206,
                &interns,
                BodySemantic::Standard(StandardOperation::RefCellBorrowMut),
                mk_sig(vec![cell_ref], guard_mut_ty, false),
                vec![],
                false,
            ),
            mk_item(
                "guard_deref",
                202,
                &interns,
                BodySemantic::Standard(StandardOperation::RefCellRefDeref),
                mk_sig(vec![guard_ref], u32_ref, false),
                vec![],
                false,
            ),
            mk_item(
                "guard_dg",
                203,
                &interns,
                BodySemantic::drop_glue(guard_ty),
                mk_sig(vec![guard_ref], unit, false),
                vec![],
                false,
            ),
            mk_item(
                "guard_mut_dg",
                207,
                &interns,
                BodySemantic::drop_glue(guard_mut_ty),
                mk_sig(vec![guard_mut_ref], unit, false),
                vec![],
                false,
            ),
            mk_item(
                "opt_guard_dg",
                204,
                &interns,
                BodySemantic::drop_glue(opt_guard_ty),
                mk_sig(vec![opt_guard_mut], unit, false),
                vec!["guard_dg"],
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
        funcs.insert(JsName::from("entry"), Ok(eb.finish()));
        funcs.insert(JsName::from("helper_takes_opt"), Ok(hb.finish()));

        let opts = Opts::for_profile(mires_object::opts::Profile::ReleaseSpeed);
        let drop_glue = DropGlueIndex::default();
        let heap = HeapPlan::test_unregistered();
        let cx = ReprCx {
            opts: &opts,
            drop_glue: &drop_glue,
            heap: &heap,
        };
        let mut outcome = ReprOutcome::default();
        plan_and_commit(&table, &funcs, &live, &cx, true, &mut outcome);
        (
            outcome.committed_rc_cell_types.contains(&cell_ty),
            outcome
                .noop_drop_glues
                .contains(&JsName::from("opt_guard_dg")),
        )
    };

    assert_eq!(
        run(Case::PositiveOptionGuardDropGlue),
        (true, true),
        "local Option<Ref<u32>> with DropGlue(Option<Ref<u32>>) must commit RefCell to cell_form and mark drop glue noop"
    );
    assert!(
        !run(Case::FailNonDropGlueSig).0,
        "passing Option<Ref<u32>> across a non-drop-glue function signature MUST fail closed"
    );
    assert!(
        !run(Case::FailOverlapWhileSome).0,
        "overlapping RefCell borrow while Option<Ref<u32>> holds Some(guard) MUST fail closed"
    );
    assert!(
        !run(Case::FailOverwriteLiveOptionCell).0,
        "overwriting live Option<Ref<u32>> cell without dropping MUST fail closed"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies BuiltinCollectionIndex HostBox boundary, 2-hop WeakMap ctor, harmless Pattern cast, and fail-closed callback/punning"
)]
fn refcell_builtin_collection_hostbox_boundary_2hop_ctor_and_pattern_cast() {
    use crate::descriptor::{BindingRoot, Descriptor, JsOp, MemberRoot, ReturnKind};
    use mires_object::jir::semantic::HostPayload;
    use mires_object::jir::types::{
        EnumBoundaryKind, EnumTagLayout, TransparentField, VariantDescriptor,
    };

    #[derive(Clone, Copy)]
    enum Case {
        PositiveHostBox2HopAndPattern,
        FailArbitraryJsCallback,
        FailUnsafePunningCastOnBucket,
    }

    let run = |case: Case| -> bool {
        let mut interns = Interns::new();
        let unit = TypeId(1);
        let u32_ty = TypeId(2);
        let js_val = TypeId(3);
        let opt_u32 = TypeId(4);
        let bucket_ty = TypeId(5);
        let bucket_ref = TypeId(6);
        let host_box_ty = TypeId(7);
        let ptr_bucket = TypeId(8);
        let pat_ptr_bucket = TypeId(9);
        let nonnull_bucket = TypeId(10);
        let ptr_u32 = TypeId(11);

        let s_none = interns.intern_str("None");
        let s_some = interns.intern_str("Some");
        let s_f0 = interns.intern_str("_0");
        let s_bucket = interns.intern_str("Bucket");
        let s_index = interns.intern_str("index");
        let s_entries = interns.intern_str("entries");
        let s_hbox = interns.intern_str("HostBox");
        let s_nonnull = interns.intern_str("NonNull");
        let s_ptr = interns.intern_str("pointer");

        interns.types.insert(mk_desc(
            1,
            TypeKind::Tuple(Vec::new()),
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
        interns.types.insert(mk_desc(
            3,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 9,
                    local_hash: 3,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::Host,
                kind: AdtKind::Struct {
                    name: s_f0,
                    fields: IndexVec::new(),
                    meta: StructMeta {
                        boundary_kind: StructBoundaryKind::HostAny,
                        ..StructMeta::default()
                    },
                },
            },
            4,
            false,
            DropKind::None,
        ));
        interns.types.insert(mk_desc(
            4,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 4,
                },
                args: vec![u32_ty],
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
                                ty: u32_ty,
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
            8,
            false,
            DropKind::None,
        ));
        let (cell_ty, guard_ty, _) = mk_refcell_bundle(&mut interns, 20, u32_ty);
        let cell_ref = mk_ref(&mut interns, 23, cell_ty, false);
        let guard_ref = mk_ref(&mut interns, 24, guard_ty, false);
        let u32_ref = mk_ref(&mut interns, 25, u32_ty, false);

        interns.types.insert(mk_desc(
            5,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 50,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_bucket,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(s_index),
                            ty: js_val,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_entries),
                            ty: cell_ty,
                            offset: 4,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            12,
            true,
            DropKind::None,
        ));
        let _ = mk_ref(&mut interns, 6, bucket_ty, false);
        // `HostBox<Bucket>` on an exported root signature — must NOT mark `Bucket.index = Top`!
        interns.types.insert(mk_desc(
            7,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 9,
                    local_hash: 7,
                },
                args: vec![bucket_ty],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::Host,
                kind: AdtKind::Struct {
                    name: s_hbox,
                    fields: IndexVec::new(),
                    meta: StructMeta {
                        boundary_kind: StructBoundaryKind::HostBox,
                        ..StructMeta::default()
                    },
                },
            },
            4,
            false,
            DropKind::None,
        ));
        let mut pb_d = mk_desc(
            8,
            TypeKind::RawPointer {
                pointee: bucket_ty,
                mutable: false,
            },
            4,
            false,
            DropKind::None,
        );
        pb_d.js.shape = JsShape::Pointer(PointerForm::Slot);
        interns.types.insert(pb_d);
        let mut pat_d = mk_desc(9, TypeKind::Pattern(ptr_bucket), 4, false, DropKind::None);
        pat_d.js.peeled = ptr_bucket;
        interns.types.insert(pat_d);
        let mut nn_d = mk_desc(
            10,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 10,
                },
                args: vec![bucket_ty],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_nonnull,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_ptr),
                        ty: pat_ptr_bucket,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            4,
            false,
            DropKind::None,
        );
        nn_d.js.peeled = ptr_bucket;
        nn_d.js.transparent = Some(TransparentField {
            field: FieldIdx(0),
            ty: pat_ptr_bucket,
        });
        interns.types.insert(nn_d);
        let mut pu_d = mk_desc(
            11,
            TypeKind::RawPointer {
                pointee: u32_ty,
                mutable: false,
            },
            4,
            false,
            DropKind::None,
        );
        pu_d.js.shape = JsShape::Pointer(PointerForm::Slot);
        interns.types.insert(pu_d);

        let encode_desc = |interns: &mut Interns, desc: Descriptor| {
            let s = desc.encode();
            interns.intern_bytes(
                s.strip_prefix(crate::descriptor::PREFIX)
                    .expect("prefix")
                    .as_bytes(),
            )
        };
        let b_new_wm = encode_desc(
            &mut interns,
            Descriptor {
                op: JsOp::New {
                    root: BindingRoot::Global,
                    return_kind: ReturnKind::Plain,
                    variadic: false,
                },
                name: "WeakMap".to_owned(),
                slots: BTreeMap::new(),
            },
        );
        let b_wm_get = encode_desc(
            &mut interns,
            Descriptor {
                op: JsOp::Method {
                    root: MemberRoot::Argument,
                    return_kind: ReturnKind::Nullable,
                    variadic: false,
                },
                name: "get".to_owned(),
                slots: BTreeMap::new(),
            },
        );
        let b_user_cb = encode_desc(
            &mut interns,
            Descriptor {
                op: JsOp::Call {
                    root: BindingRoot::Global,
                    return_kind: ReturnKind::Plain,
                    variadic: false,
                },
                name: "userCallback".to_owned(),
                slots: BTreeMap::new(),
            },
        );

        let d_cell_new = mk_direct_ref(&mut interns, "cell_new", 200);
        let d_cell_borrow = mk_direct_ref(&mut interns, "cell_borrow", 201);
        let d_guard_dg = mk_direct_ref(&mut interns, "guard_dg", 203);
        let d_wm_inner = mk_direct_ref(&mut interns, "wm_ctor_inner", 210);
        let d_wm_outer = mk_direct_ref(&mut interns, "wm_ctor_outer", 211);
        let d_wm_get = mk_direct_ref(&mut interns, "host_wm_get", 212);
        let d_memo = mk_direct_ref(&mut interns, "memoized", 213);

        // 2-hop WeakMap constructor chain (`wm_ctor_outer -> wm_ctor_inner -> new WeakMap()`)
        let ctor_sig = mk_sig(vec![], js_val, false);
        let mut fb_inner = FuncBuilder::new(d_wm_inner.item, ctor_sig.clone());
        let wm0 = fb_inner.op(
            FuncBuilder::ENTRY,
            OpKind::Host {
                payload: HostPayload::Extern(b_new_wm),
                args: vec![],
            },
            js_val,
            O,
        );
        fb_inner.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(wm0)));

        let mut fb_outer = FuncBuilder::new(d_wm_outer.item, ctor_sig.clone());
        let wm1 = fb_outer.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: d_wm_inner.item,
                    link_name: d_wm_inner.link_name,
                },
                args: vec![],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            js_val,
            O,
        );
        fb_outer.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(wm1)));

        // `host_wm_get(map, key)` (or arbitrary `userCallback(map, key)` in fail-closed case)
        let get_sig = mk_sig(vec![js_val, js_val], opt_u32, false);
        let mut fb_get = FuncBuilder::new(d_wm_get.item, get_sig.clone());
        let gp0 = fb_get.param(js_val, O);
        let gp1 = fb_get.param(js_val, O);
        let gr = fb_get.op(
            FuncBuilder::ENTRY,
            OpKind::Host {
                payload: HostPayload::Extern(if matches!(case, Case::FailArbitraryJsCallback) {
                    b_user_cb
                } else {
                    b_wm_get
                }),
                args: vec![gp0, gp1],
            },
            opt_u32,
            O,
        );
        fb_get.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(gr)));

        // `memoized(&Bucket, key: JsValue)`: holds `Ref<u32>` guard across `host_wm_get(bucket.index, key)`
        let memo_sig = mk_sig(vec![bucket_ref, js_val], unit, false);
        let mut fb_memo = FuncBuilder::new(d_memo.item, memo_sig.clone());
        let me = FuncBuilder::ENTRY;
        let mp_b = fb_memo.param(bucket_ref, O);
        let mp_k = fb_memo.param(js_val, O);
        let r_cell = fb_memo.op(
            me,
            OpKind::BorrowView {
                root: Root::Value(mp_b),
                path: vec![
                    mires_jir_ssa::repr::Proj::Deref,
                    mires_jir_ssa::repr::Proj::Field {
                        field: 1,
                        ty: cell_ty,
                    },
                ],
                mutable: false,
            },
            cell_ref,
            O,
        );
        let guard = fb_memo.op(
            me,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: d_cell_borrow.item,
                    link_name: d_cell_borrow.link_name,
                },
                args: vec![r_cell],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            guard_ty,
            O,
        );
        let r_idx = fb_memo.op(
            me,
            OpKind::BorrowView {
                root: Root::Value(mp_b),
                path: vec![
                    mires_jir_ssa::repr::Proj::Deref,
                    mires_jir_ssa::repr::Proj::Field {
                        field: 0,
                        ty: js_val,
                    },
                ],
                mutable: false,
            },
            js_val,
            O,
        );
        let idx_v = fb_memo.op(me, OpKind::Deref(r_idx), js_val, O);
        let _ = fb_memo.op(
            me,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: d_wm_get.item,
                    link_name: d_wm_get.link_name,
                },
                args: vec![idx_v, mp_k],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            opt_u32,
            O,
        );
        fb_memo.effect(
            me,
            OpKind::Drop {
                root: Root::Value(guard),
                path: vec![],
                glue: DropGlue::Direct(d_guard_dg),
            },
            O,
        );
        fb_memo.terminate(me, RTerm::Return(None));

        // Exported root taking `HostBox<Bucket>` (opaque host wrapper!) + initializing `Bucket`
        // via 2-hop `wm_ctor_outer` stored through a local cell + harmless `NonNull<Bucket>` cast.
        let entry_sig = mk_sig(vec![host_box_ty, js_val], unit, false);
        let mut eb = FuncBuilder::new(mk_item_id(1), entry_sig.clone());
        let ee = FuncBuilder::ENTRY;
        let _p_hb = eb.param(host_box_ty, O);
        let p_key = eb.param(js_val, O);
        let c_align = eb.op(
            ee,
            OpKind::Const(ConstTree::Scalar {
                bits: 4,
                width: IntWidth::W32,
            }),
            u32_ty,
            O,
        );
        let p_nn = eb.op(
            ee,
            OpKind::Cast {
                kind: CastKind::Transmute,
                v: c_align,
                from: u32_ty,
                to: nonnull_bucket,
            },
            nonnull_bucket,
            O,
        );

        let wm_raw = eb.op(
            ee,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: d_wm_outer.item,
                    link_name: d_wm_outer.link_name,
                },
                args: vec![],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            js_val,
            O,
        );
        let c_wm = eb.cell(js_val, false, O);
        eb.effect(
            ee,
            OpKind::CellStore {
                cell: c_wm,
                v: wm_raw,
            },
            O,
        );
        let wm_loaded = eb.op(ee, OpKind::CellLoad(c_wm), js_val, O);
        let z = eb.op(
            ee,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            u32_ty,
            O,
        );
        let cell_v = eb.op(
            ee,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: d_cell_new.item,
                    link_name: d_cell_new.link_name,
                },
                args: vec![z],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            cell_ty,
            O,
        );
        let b_val = eb.op(
            ee,
            OpKind::Aggregate {
                ty: bucket_ty,
                variant: 0,
                active_field: None,
                fields: vec![wm_loaded, cell_v],
            },
            bucket_ty,
            O,
        );
        let c_b = eb.cell(bucket_ty, false, O);
        eb.effect(
            ee,
            OpKind::CellStore {
                cell: c_b,
                v: b_val,
            },
            O,
        );
        let r_b = eb.op(
            ee,
            OpKind::BorrowView {
                root: Root::Cell(c_b),
                path: vec![],
                mutable: false,
            },
            bucket_ref,
            O,
        );
        // Harmless `NonNull<Bucket> -> *const Bucket` vs unsafe punning `NonNull<Bucket> -> *const u32`
        if matches!(case, Case::FailUnsafePunningCastOnBucket) {
            let _ = eb.op(
                ee,
                OpKind::Cast {
                    kind: CastKind::Transmute,
                    v: p_nn,
                    from: nonnull_bucket,
                    to: ptr_u32,
                },
                ptr_u32,
                O,
            );
        } else {
            let _ = eb.op(
                ee,
                OpKind::Cast {
                    kind: CastKind::Transmute,
                    v: p_nn,
                    from: nonnull_bucket,
                    to: ptr_bucket,
                },
                ptr_bucket,
                O,
            );
        }
        eb.effect(
            ee,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: d_memo.item,
                    link_name: d_memo.link_name,
                },
                args: vec![r_b, p_key],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            O,
        );
        eb.terminate(ee, RTerm::Return(None));

        let mut entry_item = mk_item(
            "entry",
            1,
            &interns,
            BodySemantic::Ordinary,
            entry_sig,
            vec!["cell_new", "wm_ctor_outer", "memoized"],
            true,
        );
        entry_item.linkage = ItemLinkage::exported("entry".into());

        let items = vec![
            entry_item,
            mk_item(
                "wm_ctor_inner",
                210,
                &interns,
                BodySemantic::Ordinary,
                ctor_sig.clone(),
                vec![],
                false,
            ),
            mk_item(
                "wm_ctor_outer",
                211,
                &interns,
                BodySemantic::Ordinary,
                ctor_sig,
                vec!["wm_ctor_inner"],
                false,
            ),
            mk_item(
                "host_wm_get",
                212,
                &interns,
                BodySemantic::Ordinary,
                get_sig,
                vec![],
                false,
            ),
            mk_item(
                "memoized",
                213,
                &interns,
                BodySemantic::Ordinary,
                memo_sig,
                vec!["cell_borrow", "guard_dg", "host_wm_get"],
                false,
            ),
            mk_item(
                "cell_new",
                200,
                &interns,
                BodySemantic::Standard(StandardOperation::RefCellNew),
                mk_sig(vec![u32_ty], cell_ty, false),
                vec![],
                false,
            ),
            mk_item(
                "cell_borrow",
                201,
                &interns,
                BodySemantic::Standard(StandardOperation::RefCellBorrow),
                mk_sig(vec![cell_ref], guard_ty, false),
                vec![],
                false,
            ),
            mk_item(
                "guard_deref",
                202,
                &interns,
                BodySemantic::Standard(StandardOperation::RefCellRefDeref),
                mk_sig(vec![guard_ref], u32_ref, false),
                vec![],
                false,
            ),
            mk_item(
                "guard_dg",
                203,
                &interns,
                BodySemantic::drop_glue(guard_ty),
                mk_sig(vec![guard_ref], unit, false),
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
        funcs.insert(JsName::from("entry"), Ok(eb.finish()));
        funcs.insert(JsName::from("wm_ctor_inner"), Ok(fb_inner.finish()));
        funcs.insert(JsName::from("wm_ctor_outer"), Ok(fb_outer.finish()));
        funcs.insert(JsName::from("host_wm_get"), Ok(fb_get.finish()));
        funcs.insert(JsName::from("memoized"), Ok(fb_memo.finish()));

        let opts = Opts::for_profile(mires_object::opts::Profile::ReleaseSpeed);
        let drop_glue = DropGlueIndex::default();
        let heap = HeapPlan::test_unregistered();
        let cx = ReprCx {
            opts: &opts,
            drop_glue: &drop_glue,
            heap: &heap,
        };
        let mut outcome = ReprOutcome::default();
        plan_and_commit(&table, &funcs, &live, &cx, true, &mut outcome);
        outcome.committed_rc_cell_types.contains(&cell_ty)
    };

    assert!(
        run(Case::PositiveHostBox2HopAndPattern),
        "RefCell borrow held across WeakMap.get on 2-hop/cell-stored WeakMap with HostBox export & harmless Pattern NonNull cast must commit"
    );
    assert!(
        !run(Case::FailArbitraryJsCallback),
        "RefCell borrow held across arbitrary JS callback import MUST fail closed"
    );
    assert!(
        !run(Case::FailUnsafePunningCastOnBucket),
        "unsafe punning transmute on Bucket MUST fail closed and decline RefCell"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies Body::Static __ConstLocalStorage<RefCell<EmptyContainer<Rc<Item>>>> and get() reborrow positive + fail-closed cases"
)]
fn static_refcell_const_local_storage_and_get_reborrow_positive_and_fail_closed() {
    use mires_object::jir::semantic::{StaticBody, StaticRef};
    use mires_object::jir::types::{EnumTagLayout, TransparentField, VariantDescriptor};

    #[derive(Clone, Copy)]
    enum Case {
        PositiveEmptyQueueAndGetRawView,
        PositiveEmptyQueueAndGetPointerCoercion,
        FailNonZeroBorrowFlag,
        FailLiveRcInStatic,
        FailMutexStatic,
        FailEscapingRawCellPtr,
    }

    let run = |case: Case| -> (bool, bool) {
        let mut interns = Interns::new();
        let unit = TypeId(1);
        let u32_ty = TypeId(2);
        let isize_ty = TypeId(3);
        let item_ty = TypeId(4);
        let rc_item_ty = TypeId(5);
        let ref_rc_item_ty = TypeId(6);
        let raw_rc_item_ty = TypeId(7);
        let pat_raw_rc_ty = TypeId(8);
        let opt_rc_ty = TypeId(9);
        let queue_ty = TypeId(10);
        let ucell_queue_ty = TypeId(11);
        let cell_borrow_ty = TypeId(12);
        let refcell_ty = TypeId(13);
        let guard_ty = TypeId(14);
        let ucell_refcell_ty = TypeId(15);
        let cls_ty = TypeId(16);
        let ref_cls_ty = TypeId(17);
        let ref_ucell_refcell_ty = TypeId(18);
        let raw_ucell_refcell_ty = TypeId(19);
        let raw_mut_refcell_ty = TypeId(20);
        let ref_refcell_ty = TypeId(21);
        let ref_guard_ty = TypeId(22);
        let ref_queue_ty = TypeId(23);
        let ref_item_ty = TypeId(24);
        let phantom_rc_ty = TypeId(25);

        let s_item = interns.intern_str("Component");
        let s_queue = interns.intern_str("EmptyQueue");
        let s_borrow = interns.intern_str("borrow");
        let s_value = interns.intern_str("value");
        let s_data = interns.intern_str("data");
        let s_ptr = interns.intern_str("ptr");
        let s_opt = interns.intern_str("opt");
        let s_marker = interns.intern_str("marker");
        let s_none = interns.intern_str("None");
        let s_some = interns.intern_str("Some");
        let s_x = interns.intern_str("x");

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
        interns.types.insert(mk_desc(
            3,
            TypeKind::Integer {
                signed: true,
                width: IntWidth::W32,
            },
            4,
            false,
            DropKind::None,
        ));
        let mut item_fields = IndexVec::new();
        item_fields.push(FieldDescriptor {
            key: FieldKey::Name(s_x),
            ty: u32_ty,
            offset: 0,
        });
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
                    name: s_item,
                    fields: item_fields,
                    meta: StructMeta::default(),
                },
            },
            4,
            true,
            DropKind::None,
        ));
        mk_rc_ty(&mut interns, 5, item_ty);
        mk_ref(&mut interns, 6, rc_item_ty, false);
        let mut raw_rc = mk_desc(
            7,
            TypeKind::RawPointer {
                pointee: rc_item_ty,
                mutable: false,
            },
            4,
            false,
            DropKind::None,
        );
        raw_rc.js.shape = JsShape::Pointer(PointerForm::Slot);
        interns.types.insert(raw_rc);
        let mut pat_raw = mk_desc(
            8,
            TypeKind::Pattern(raw_rc_item_ty),
            4,
            false,
            DropKind::None,
        );
        pat_raw.js.shape = JsShape::Pointer(PointerForm::Slot);
        interns.types.insert(pat_raw);
        let mut opt_vars = IndexVec::new();
        opt_vars.push(VariantDescriptor {
            name: s_none,
            logical_discr: 0,
            fields: IndexVec::new(),
        });
        let mut some_fields = IndexVec::new();
        some_fields.push(FieldDescriptor {
            key: FieldKey::Index(0),
            ty: rc_item_ty,
            offset: 0,
        });
        opt_vars.push(VariantDescriptor {
            name: s_some,
            logical_discr: 1,
            fields: some_fields,
        });
        interns.types.insert(mk_desc(
            9,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 9,
                },
                args: vec![rc_item_ty],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Enum {
                    variants: opt_vars,
                    tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                    result_ok_variant: None,
                    tag_key: None,
                    meta: EnumMeta {
                        structural_eq: false,
                        boundary_kind: mires_object::jir::types::EnumBoundaryKind::Option,
                    },
                },
            },
            4,
            true,
            DropKind::Structural,
        ));
        interns.types.insert(mk_desc(
            25,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 25,
                },
                args: vec![rc_item_ty],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_marker,
                    fields: IndexVec::new(),
                    meta: StructMeta::default(),
                },
            },
            0,
            false,
            DropKind::None,
        ));
        let mut q_fields = IndexVec::new();
        q_fields.push(FieldDescriptor {
            key: FieldKey::Name(s_ptr),
            ty: pat_raw_rc_ty,
            offset: 0,
        });
        q_fields.push(FieldDescriptor {
            key: FieldKey::Name(s_opt),
            ty: opt_rc_ty,
            offset: 4,
        });
        q_fields.push(FieldDescriptor {
            key: FieldKey::Name(s_marker),
            ty: phantom_rc_ty,
            offset: 8,
        });
        interns.types.insert(mk_desc(
            10,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 10,
                },
                args: vec![rc_item_ty],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_queue,
                    fields: q_fields,
                    meta: StructMeta::default(),
                },
            },
            12,
            true,
            DropKind::None,
        ));
        // `UnsafeCell<EmptyQueue>` (transparent around `EmptyQueue`)
        let mut uq_fields = IndexVec::new();
        uq_fields.push(FieldDescriptor {
            key: FieldKey::Name(s_value),
            ty: queue_ty,
            offset: 0,
        });
        let mut uq = mk_desc(
            11,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 11,
                },
                args: vec![queue_ty],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_value,
                    fields: uq_fields,
                    meta: StructMeta::default(),
                },
            },
            12,
            true,
            DropKind::None,
        );
        uq.js.peeled = queue_ty;
        uq.js.transparent = Some(TransparentField {
            field: FieldIdx(0),
            ty: queue_ty,
        });
        interns.types.insert(uq);
        // `Cell<isize>` (transparent around `isize`)
        let mut cb_fields = IndexVec::new();
        cb_fields.push(FieldDescriptor {
            key: FieldKey::Name(s_value),
            ty: isize_ty,
            offset: 0,
        });
        let mut cb = mk_desc(
            12,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 12,
                },
                args: vec![isize_ty],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_borrow,
                    fields: cb_fields,
                    meta: StructMeta::default(),
                },
            },
            4,
            false,
            DropKind::None,
        );
        cb.js.peeled = isize_ty;
        cb.js.transparent = Some(TransparentField {
            field: FieldIdx(0),
            ty: isize_ty,
        });
        interns.types.insert(cb);

        // `RefCell<EmptyQueue>` (or `Mutex<EmptyQueue>` with `"data"` field in FailMutexStatic)
        let is_mutex = matches!(case, Case::FailMutexStatic);
        let mut cell_fields = IndexVec::new();
        cell_fields.push(FieldDescriptor {
            key: FieldKey::Name(s_borrow),
            ty: cell_borrow_ty,
            offset: 0,
        });
        cell_fields.push(FieldDescriptor {
            key: FieldKey::Name(if is_mutex { s_data } else { s_value }),
            ty: ucell_queue_ty,
            offset: 4,
        });
        interns.types.insert(mk_desc(
            13,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 13,
                },
                args: vec![queue_ty],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_value,
                    fields: cell_fields,
                    meta: StructMeta {
                        candidate: if is_mutex {
                            StructCandidate::Mutex
                        } else {
                            StructCandidate::RefCell
                        },
                        ..StructMeta::default()
                    },
                },
            },
            16,
            true,
            DropKind::None,
        ));
        interns.types.insert(mk_desc(
            14,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 14,
                },
                args: vec![queue_ty],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_value,
                    fields: IndexVec::new(),
                    meta: StructMeta {
                        candidate: if is_mutex {
                            StructCandidate::MutexGuard
                        } else {
                            StructCandidate::RefCellRef
                        },
                        ..StructMeta::default()
                    },
                },
            },
            8,
            true,
            DropKind::Structural,
        ));

        // `UnsafeCell<RefCell<...>>` and `__ConstLocalStorage<RefCell<...>>` (transparent to `refcell_ty`).
        let mut uc_rc_fields = IndexVec::new();
        uc_rc_fields.push(FieldDescriptor {
            key: FieldKey::Name(s_value),
            ty: refcell_ty,
            offset: 0,
        });
        let mut uc_rc = mk_desc(
            15,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 15,
                },
                args: vec![refcell_ty],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_value,
                    fields: uc_rc_fields,
                    meta: StructMeta::default(),
                },
            },
            16,
            true,
            DropKind::None,
        );
        uc_rc.js.peeled = refcell_ty;
        uc_rc.js.transparent = Some(TransparentField {
            field: FieldIdx(0),
            ty: refcell_ty,
        });
        interns.types.insert(uc_rc);

        let mut cls_fields = IndexVec::new();
        cls_fields.push(FieldDescriptor {
            key: FieldKey::Name(s_value),
            ty: ucell_refcell_ty,
            offset: 0,
        });
        let mut cls = mk_desc(
            16,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 16,
                },
                args: vec![refcell_ty],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_value,
                    fields: cls_fields,
                    meta: StructMeta::default(),
                },
            },
            16,
            true,
            DropKind::None,
        );
        cls.js.peeled = refcell_ty;
        cls.js.transparent = Some(TransparentField {
            field: FieldIdx(0),
            ty: ucell_refcell_ty,
        });
        interns.types.insert(cls);

        mk_ref(&mut interns, 17, cls_ty, false);
        mk_ref(&mut interns, 18, ucell_refcell_ty, false);
        let mut raw_uc = mk_desc(
            19,
            TypeKind::RawPointer {
                pointee: ucell_refcell_ty,
                mutable: false,
            },
            4,
            false,
            DropKind::None,
        );
        raw_uc.js.shape = JsShape::Pointer(PointerForm::Slot);
        interns.types.insert(raw_uc);
        let mut raw_mut_rc = mk_desc(
            20,
            TypeKind::RawPointer {
                pointee: refcell_ty,
                mutable: true,
            },
            4,
            false,
            DropKind::None,
        );
        raw_mut_rc.js.shape = JsShape::Pointer(PointerForm::Slot);
        interns.types.insert(raw_mut_rc);
        mk_ref(&mut interns, 21, refcell_ty, false);
        mk_ref(&mut interns, 22, guard_ty, false);
        mk_ref(&mut interns, 23, queue_ty, false);
        mk_ref(&mut interns, 24, item_ty, false);

        let d_rc_new = mk_direct_ref(&mut interns, "rc_new", 200);
        let d_rc_clone = mk_direct_ref(&mut interns, "rc_clone", 201);
        let d_rc_deref = mk_direct_ref(&mut interns, "rc_deref", 202);
        let d_cell_borrow = mk_direct_ref(&mut interns, "cell_borrow", 210);
        let d_guard_dg = mk_direct_ref(&mut interns, "guard_dg", 212);
        let d_tls_get = mk_direct_ref(&mut interns, "tls_get", 220);
        let d_tls_static = mk_direct_ref(&mut interns, "TLS_STATIC", 221);

        // `tls_get(&__ConstLocalStorage<RefCell<EmptyQueue>>) -> &RefCell<EmptyQueue>` (or `*mut` in FailEscapingRawCellPtr)
        let get_ret_ty = if matches!(case, Case::FailEscapingRawCellPtr) {
            raw_mut_refcell_ty
        } else {
            ref_refcell_ty
        };
        let mut fb_get =
            FuncBuilder::new(mk_item_id(220), mk_sig(vec![ref_cls_ty], get_ret_ty, false));
        let g0 = FuncBuilder::ENTRY;
        let p_cls = fb_get.param(ref_cls_ty, O);
        let raw_uc_v = if matches!(case, Case::PositiveEmptyQueueAndGetPointerCoercion) {
            let b_uc = fb_get.op(
                g0,
                OpKind::BorrowView {
                    root: Root::Value(p_cls),
                    path: vec![
                        mires_jir_ssa::repr::Proj::Deref,
                        mires_jir_ssa::repr::Proj::Field {
                            field: 0,
                            ty: ucell_refcell_ty,
                        },
                    ],
                    mutable: false,
                },
                ref_ucell_refcell_ty,
                O,
            );
            fb_get.op(
                g0,
                OpKind::Cast {
                    kind: CastKind::PointerCoercion,
                    v: b_uc,
                    from: ref_ucell_refcell_ty,
                    to: raw_ucell_refcell_ty,
                },
                raw_ucell_refcell_ty,
                O,
            )
        } else {
            fb_get.op(
                g0,
                OpKind::RawView {
                    root: Root::Value(p_cls),
                    path: vec![
                        mires_jir_ssa::repr::Proj::Deref,
                        mires_jir_ssa::repr::Proj::Field {
                            field: 0,
                            ty: ucell_refcell_ty,
                        },
                    ],
                    mutable: false,
                },
                raw_ucell_refcell_ty,
                O,
            )
        };
        let raw_mut_v = fb_get.op(
            g0,
            OpKind::Cast {
                kind: CastKind::PtrToPtr,
                v: raw_uc_v,
                from: raw_ucell_refcell_ty,
                to: raw_mut_refcell_ty,
            },
            raw_mut_refcell_ty,
            O,
        );
        if matches!(case, Case::FailEscapingRawCellPtr) {
            fb_get.terminate(g0, RTerm::Return(Some(raw_mut_v)));
        } else {
            let reborrow = fb_get.op(
                g0,
                OpKind::BorrowView {
                    root: Root::Value(raw_mut_v),
                    path: vec![mires_jir_ssa::repr::Proj::Deref],
                    mutable: false,
                },
                ref_refcell_ty,
                O,
            );
            fb_get.terminate(g0, RTerm::Return(Some(reborrow)));
        }

        // `entry`: touches `TLS_STATIC` via `tls_get`, borrows cell, and uses `Rc<Component>`.
        let mut eb = FuncBuilder::new(mk_item_id(1), mk_sig(vec![], unit, false));
        let e0 = FuncBuilder::ENTRY;
        let st_ref = eb.op(
            e0,
            OpKind::Const(ConstTree::Global {
                target: mires_object::jir::semantic::GlobalReference::Static(StaticRef {
                    definition: d_tls_static.item.definition,
                    link_name: d_tls_static.link_name,
                }),
                offset: 0,
            }),
            ref_cls_ty,
            O,
        );
        let cell_ref_v = eb.op(
            e0,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: d_tls_get.item,
                    link_name: d_tls_get.link_name,
                },
                args: vec![st_ref],
                semantic: CallSemantic::Ordinary,
                track_caller: CallerLocation::None,
            },
            get_ret_ty,
            O,
        );
        if !matches!(case, Case::FailEscapingRawCellPtr) {
            let g = eb.op(
                e0,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: d_cell_borrow.item,
                        link_name: d_cell_borrow.link_name,
                    },
                    args: vec![cell_ref_v],
                    semantic: CallSemantic::Standard(if is_mutex {
                        StandardOperation::MutexLock
                    } else {
                        StandardOperation::RefCellBorrow
                    }),
                    track_caller: CallerLocation::None,
                },
                guard_ty,
                O,
            );
            eb.effect(
                e0,
                OpKind::Drop {
                    root: Root::Value(g),
                    path: vec![],
                    glue: DropGlue::Direct(d_guard_dg),
                },
                O,
            );
        }
        let u0 = eb.op(
            e0,
            OpKind::Const(ConstTree::Scalar {
                bits: 7,
                width: IntWidth::W32,
            }),
            u32_ty,
            O,
        );
        let it = eb.op(
            e0,
            OpKind::Aggregate {
                ty: item_ty,
                variant: 0,
                active_field: None,
                fields: vec![u0],
            },
            item_ty,
            O,
        );
        let r = eb.op(
            e0,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: d_rc_new.item,
                    link_name: d_rc_new.link_name,
                },
                args: vec![it],
                semantic: CallSemantic::Standard(StandardOperation::RcNew),
                track_caller: CallerLocation::None,
            },
            rc_item_ty,
            O,
        );
        let r_ref = eb.op(
            e0,
            OpKind::BorrowView {
                root: Root::Value(r),
                path: vec![],
                mutable: false,
            },
            ref_rc_item_ty,
            O,
        );
        let _r2 = eb.op(
            e0,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: d_rc_clone.item,
                    link_name: d_rc_clone.link_name,
                },
                args: vec![r_ref],
                semantic: CallSemantic::Standard(StandardOperation::RcClone),
                track_caller: CallerLocation::None,
            },
            rc_item_ty,
            O,
        );
        let _d = eb.op(
            e0,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: d_rc_deref.item,
                    link_name: d_rc_deref.link_name,
                },
                args: vec![r_ref],
                semantic: CallSemantic::Standard(StandardOperation::RcDeref),
                track_caller: CallerLocation::None,
            },
            ref_item_ty,
            O,
        );
        eb.terminate(e0, RTerm::Return(None));

        let borrow_bits = if matches!(case, Case::FailNonZeroBorrowFlag) {
            1
        } else {
            0
        };
        let opt_init = if matches!(case, Case::FailLiveRcInStatic) {
            ConstTree::Variant {
                variant: VariantIdx(1),
                fields: vec![ConstTree::Address(0x1000)],
            }
        } else {
            ConstTree::Variant {
                variant: VariantIdx(0),
                fields: vec![],
            }
        };
        let queue_init = ConstTree::Aggregate(vec![
            ConstTree::Scalar {
                bits: 8,
                width: IntWidth::W32,
            },
            opt_init,
            ConstTree::Unit,
        ]);
        let refcell_init = ConstTree::Aggregate(vec![
            ConstTree::Aggregate(vec![ConstTree::Scalar {
                bits: borrow_bits,
                width: IntWidth::W32,
            }]),
            ConstTree::Aggregate(vec![queue_init]),
        ]);
        let static_init = ConstTree::Aggregate(vec![ConstTree::Aggregate(vec![refcell_init])]);
        let static_item = LinkItem {
            name: JsName::from("TLS_STATIC"),
            kind: ItemKind::Static,
            js: String::new(),
            refs: BTreeSet::new(),
            zombies: Vec::new(),
            linkage: ItemLinkage::internal(),
            debug_path: "TLS_STATIC".to_owned(),
            crate_name: "test".to_owned(),
            synthesized: None,
            map: Default::default(),
            dts: None,
            optimization: Default::default(),
            allocator_provider: AllocatorProvider::Default,
            jir: crate::item::LinkJir::from_decoded(
                crate::jir::summary::ItemSummary::synthetic_available(
                    JsName::from("TLS_STATIC"),
                    Some(mk_item_id(221)),
                ),
                Body::Static(StaticBody {
                    item: mk_item_id(221),
                    ty: cls_ty,
                    mutable: false,
                    init: static_init,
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
                mk_sig(vec![], unit, false),
                vec![
                    "TLS_STATIC",
                    "tls_get",
                    "cell_borrow",
                    "guard_dg",
                    "rc_new",
                    "rc_clone",
                    "rc_deref",
                ],
                true,
            ),
            static_item,
            mk_item(
                "tls_get",
                220,
                &interns,
                BodySemantic::Ordinary,
                mk_sig(vec![ref_cls_ty], get_ret_ty, false),
                vec![],
                false,
            ),
            mk_item(
                "rc_new",
                200,
                &interns,
                BodySemantic::Standard(StandardOperation::RcNew),
                mk_sig(vec![item_ty], rc_item_ty, false),
                vec![],
                false,
            ),
            mk_item(
                "rc_clone",
                201,
                &interns,
                BodySemantic::Standard(StandardOperation::RcClone),
                mk_sig(vec![ref_rc_item_ty], rc_item_ty, false),
                vec![],
                false,
            ),
            mk_item(
                "rc_deref",
                202,
                &interns,
                BodySemantic::Standard(StandardOperation::RcDeref),
                mk_sig(vec![ref_rc_item_ty], ref_item_ty, false),
                vec![],
                false,
            ),
            mk_item(
                "cell_borrow",
                210,
                &interns,
                BodySemantic::Standard(if is_mutex {
                    StandardOperation::MutexLock
                } else {
                    StandardOperation::RefCellBorrow
                }),
                mk_sig(vec![ref_refcell_ty], guard_ty, false),
                vec![],
                false,
            ),
            mk_item(
                "guard_deref",
                211,
                &interns,
                BodySemantic::Standard(if is_mutex {
                    StandardOperation::MutexGuardDeref
                } else {
                    StandardOperation::RefCellRefDeref
                }),
                mk_sig(vec![ref_guard_ty], ref_queue_ty, false),
                vec![],
                false,
            ),
            mk_item(
                "guard_dg",
                212,
                &interns,
                BodySemantic::drop_glue(guard_ty),
                mk_sig(vec![ref_guard_ty], unit, false),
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
        funcs.insert(JsName::from("entry"), Ok(eb.finish()));
        funcs.insert(JsName::from("tls_get"), Ok(fb_get.finish()));

        let opts = Opts::for_profile(mires_object::opts::Profile::ReleaseSpeed);
        let drop_glue = DropGlueIndex::default();
        let heap = HeapPlan::test_unregistered();
        let cx = ReprCx {
            opts: &opts,
            drop_glue: &drop_glue,
            heap: &heap,
        };
        let mut outcome = ReprOutcome::default();
        plan_and_commit(&table, &funcs, &live, &cx, true, &mut outcome);
        (
            outcome.committed_rc_cell_types.contains(&refcell_ty),
            outcome.committed_rcfree_types.contains(&rc_item_ty),
        )
    };

    assert_eq!(
        run(Case::PositiveEmptyQueueAndGetRawView),
        (true, true),
        "Body::Static __ConstLocalStorage<RefCell<EmptyQueue<Rc<Component>>>> with RawView get() must commit BOTH RefCell and Rc"
    );
    assert_eq!(
        run(Case::PositiveEmptyQueueAndGetPointerCoercion),
        (true, true),
        "Body::Static __ConstLocalStorage<RefCell<EmptyQueue<Rc<Component>>>> with PointerCoercion get() must commit BOTH RefCell and Rc"
    );
    assert!(
        !run(Case::FailNonZeroBorrowFlag).0,
        "non-zero RefCell borrow flag in Body::Static MUST fail closed on RefCell"
    );
    assert_eq!(
        run(Case::FailLiveRcInStatic),
        (true, false),
        "live Rc address inside Body::Static MUST fail closed on Rc"
    );
    assert!(
        !run(Case::FailMutexStatic).0,
        "Mutex Body::Static (data field, not RefCell) MUST fail closed"
    );
    assert!(
        !run(Case::FailEscapingRawCellPtr).0,
        "escaping raw pointer to RefCell MUST fail closed"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies multi-block Goto and Invoke chains in is_verified_rc_str_partial_eq_shortcut"
)]
fn rc_str_partial_eq_shortcut_multi_block_goto_and_invoke_chain() {
    use mires_jir_ssa::repr::SwitchCase;

    #[derive(Clone, Copy)]
    enum Case {
        PositiveGoto,
        PositiveInvoke,
        FailSideEffectInSlow,
    }

    let run = |case: Case| -> bool {
        let mut interns = Interns::new();
        let unit = TypeId(1);
        let bool_ty = TypeId(2);
        let str_ty = TypeId(3);
        let ref_str_ty = TypeId(4);
        let rc_str_ty = TypeId(5);
        let ref_rc_str_ty = TypeId(6);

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
        interns.types.insert(TypeDescriptor {
            id: str_ty,
            name: None,
            kind: TypeKind::Str,
            layout: LayoutFacts::unsized_layout(0, std::num::NonZeroU64::new(1).unwrap()),
            js: JsFacts::plain(str_ty),
        });
        let mut rstr = mk_desc(
            4,
            TypeKind::Reference {
                pointee: str_ty,
                mutable: false,
            },
            8,
            false,
            DropKind::None,
        );
        rstr.js.shape = JsShape::Pointer(PointerForm::FatSlice);
        interns.types.insert(rstr);
        mk_rc_ty(&mut interns, 5, str_ty);
        mk_ref(&mut interns, 6, rc_str_ty, false);

        let d_ptr_eq = mk_direct_ref(&mut interns, "rc_str_ptr_eq", 10);
        let d_deref = mk_direct_ref(&mut interns, "rc_str_deref", 11);
        let d_str_eq = mk_direct_ref(&mut interns, "str_eq", 12);
        let d_side = mk_direct_ref(&mut interns, "side_effect", 13);
        let d_caller = mk_direct_ref(&mut interns, "caller_eq", 14);

        // `entry() -> ()` root with clean signature referencing internal `caller_eq`.
        let mut root_b = FuncBuilder::new(mk_item_id(1), mk_sig(vec![], unit, false));
        let _r0 = root_b.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Global {
                target: mires_object::jir::semantic::GlobalReference::Function(d_caller),
                offset: 0,
            }),
            unit,
            O,
        );
        root_b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));

        let mut eb = FuncBuilder::new(
            d_caller.item,
            mk_sig(vec![ref_rc_str_ty, ref_rc_str_ty], bool_ty, false),
        );
        let b0 = FuncBuilder::ENTRY;
        let pa = eb.param(ref_rc_str_ty, O);
        let pb = eb.param(ref_rc_str_ty, O);

        match case {
            Case::PositiveGoto | Case::FailSideEffectInSlow => {
                // bb0 (RcSameAlloc + Switch) -> bb_a (RcDeref a) -> bb_b (RcDeref b) -> bb_cmp (StrEq) -> bb_join(bool)
                let b_fast = eb.block();
                let b_a = eb.block();
                let b_b = eb.block();
                let b_cmp = eb.block();
                let b_join = eb.block();
                let join_res = eb.block_param(b_join, bool_ty, O);

                let same = eb.op(
                    b0,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: d_ptr_eq.item,
                            link_name: d_ptr_eq.link_name,
                        },
                        args: vec![pa, pb],
                        semantic: CallSemantic::Standard(StandardOperation::RcSameAlloc),
                        track_caller: CallerLocation::None,
                    },
                    bool_ty,
                    O,
                );
                eb.terminate(
                    b0,
                    RTerm::Switch {
                        scrut: same,
                        scrut_ty: bool_ty,
                        cases: vec![SwitchCase {
                            value: 1,
                            target: BlockTarget {
                                block: b_fast,
                                args: vec![],
                            },
                        }],
                        default: BlockTarget {
                            block: b_a,
                            args: vec![],
                        },
                    },
                );

                let c_true = eb.op(
                    b_fast,
                    OpKind::Const(ConstTree::Scalar {
                        bits: 1,
                        width: IntWidth::W8,
                    }),
                    bool_ty,
                    O,
                );
                eb.terminate(
                    b_fast,
                    RTerm::Goto(BlockTarget {
                        block: b_join,
                        args: vec![c_true],
                    }),
                );

                let sa = eb.op(
                    b_a,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: d_deref.item,
                            link_name: d_deref.link_name,
                        },
                        args: vec![pa],
                        semantic: CallSemantic::Standard(StandardOperation::NativeRcDeref),
                        track_caller: CallerLocation::None,
                    },
                    ref_str_ty,
                    O,
                );
                eb.terminate(
                    b_a,
                    RTerm::Goto(BlockTarget {
                        block: b_b,
                        args: vec![],
                    }),
                );

                let sb = eb.op(
                    b_b,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: d_deref.item,
                            link_name: d_deref.link_name,
                        },
                        args: vec![pb],
                        semantic: CallSemantic::Standard(StandardOperation::NativeRcDeref),
                        track_caller: CallerLocation::None,
                    },
                    ref_str_ty,
                    O,
                );
                if matches!(case, Case::FailSideEffectInSlow) {
                    eb.effect(
                        b_b,
                        OpKind::Call {
                            callee: RCallee::Direct {
                                item: d_side.item,
                                link_name: d_side.link_name,
                            },
                            args: vec![],
                            semantic: CallSemantic::Ordinary,
                            track_caller: CallerLocation::None,
                        },
                        O,
                    );
                }
                eb.terminate(
                    b_b,
                    RTerm::Goto(BlockTarget {
                        block: b_cmp,
                        args: vec![],
                    }),
                );

                let eq = eb.op(
                    b_cmp,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: d_str_eq.item,
                            link_name: d_str_eq.link_name,
                        },
                        args: vec![sa, sb],
                        semantic: CallSemantic::Standard(StandardOperation::StrEq),
                        track_caller: CallerLocation::None,
                    },
                    bool_ty,
                    O,
                );
                eb.terminate(
                    b_cmp,
                    RTerm::Goto(BlockTarget {
                        block: b_join,
                        args: vec![eq],
                    }),
                );
                eb.terminate(b_join, RTerm::Return(Some(join_res)));
            }
            Case::PositiveInvoke => {
                use mires_jir_ssa::repr::CallLikeThrowingOpKind;
                let b_sw = eb.block();
                let b_fast = eb.block();
                let b_a = eb.block();
                let b_b = eb.block();
                let b_cmp = eb.block();
                let b_ret = eb.block();
                let b_unw = eb.block();

                let same = eb.invoke_op(
                    b0,
                    CallLikeThrowingOpKind::Call {
                        callee: RCallee::Direct {
                            item: d_ptr_eq.item,
                            link_name: d_ptr_eq.link_name,
                        },
                        args: vec![pa, pb],
                        semantic: CallSemantic::Standard(StandardOperation::RcSameAlloc),
                        track_caller: CallerLocation::None,
                    },
                    bool_ty,
                    O,
                    BlockTarget {
                        block: b_sw,
                        args: vec![],
                    },
                    BlockTarget {
                        block: b_unw,
                        args: vec![],
                    },
                );
                eb.terminate(
                    b_sw,
                    RTerm::Switch {
                        scrut: same,
                        scrut_ty: bool_ty,
                        cases: vec![SwitchCase {
                            value: 1,
                            target: BlockTarget {
                                block: b_fast,
                                args: vec![],
                            },
                        }],
                        default: BlockTarget {
                            block: b_a,
                            args: vec![],
                        },
                    },
                );
                let c_true = eb.op(
                    b_fast,
                    OpKind::Const(ConstTree::Scalar {
                        bits: 1,
                        width: IntWidth::W8,
                    }),
                    bool_ty,
                    O,
                );
                eb.terminate(b_fast, RTerm::Return(Some(c_true)));

                let sa = eb.invoke_op(
                    b_a,
                    CallLikeThrowingOpKind::Call {
                        callee: RCallee::Direct {
                            item: d_deref.item,
                            link_name: d_deref.link_name,
                        },
                        args: vec![pa],
                        semantic: CallSemantic::Standard(StandardOperation::NativeRcDeref),
                        track_caller: CallerLocation::None,
                    },
                    ref_str_ty,
                    O,
                    BlockTarget {
                        block: b_b,
                        args: vec![],
                    },
                    BlockTarget {
                        block: b_unw,
                        args: vec![],
                    },
                );
                let sb = eb.invoke_op(
                    b_b,
                    CallLikeThrowingOpKind::Call {
                        callee: RCallee::Direct {
                            item: d_deref.item,
                            link_name: d_deref.link_name,
                        },
                        args: vec![pb],
                        semantic: CallSemantic::Standard(StandardOperation::NativeRcDeref),
                        track_caller: CallerLocation::None,
                    },
                    ref_str_ty,
                    O,
                    BlockTarget {
                        block: b_cmp,
                        args: vec![],
                    },
                    BlockTarget {
                        block: b_unw,
                        args: vec![],
                    },
                );
                let eq = eb.invoke_op(
                    b_cmp,
                    CallLikeThrowingOpKind::Call {
                        callee: RCallee::Direct {
                            item: d_str_eq.item,
                            link_name: d_str_eq.link_name,
                        },
                        args: vec![sa, sb],
                        semantic: CallSemantic::Standard(StandardOperation::StrEq),
                        track_caller: CallerLocation::None,
                    },
                    bool_ty,
                    O,
                    BlockTarget {
                        block: b_ret,
                        args: vec![],
                    },
                    BlockTarget {
                        block: b_unw,
                        args: vec![],
                    },
                );
                eb.terminate(b_ret, RTerm::Return(Some(eq)));
                eb.terminate(b_unw, RTerm::Unreachable);
            }
        }

        let mut f_side = FuncBuilder::new(mk_item_id(13), mk_sig(vec![], unit, false));
        f_side.terminate(FuncBuilder::ENTRY, RTerm::Return(None));

        let items = vec![
            mk_item(
                "entry",
                1,
                &interns,
                BodySemantic::Ordinary,
                mk_sig(vec![], unit, false),
                vec!["caller_eq"],
                true,
            ),
            mk_item(
                "caller_eq",
                14,
                &interns,
                BodySemantic::Ordinary,
                mk_sig(vec![ref_rc_str_ty, ref_rc_str_ty], bool_ty, false),
                vec!["rc_str_ptr_eq", "rc_str_deref", "str_eq", "side_effect"],
                false,
            ),
            mk_item(
                "rc_str_ptr_eq",
                10,
                &interns,
                BodySemantic::Standard(StandardOperation::RcPtrEq),
                mk_sig(vec![ref_rc_str_ty, ref_rc_str_ty], bool_ty, false),
                vec![],
                false,
            ),
            mk_item(
                "rc_str_deref",
                11,
                &interns,
                BodySemantic::Standard(StandardOperation::RcDeref),
                mk_sig(vec![ref_rc_str_ty], ref_str_ty, false),
                vec![],
                false,
            ),
            mk_item(
                "str_eq",
                12,
                &interns,
                BodySemantic::Standard(StandardOperation::StrEq),
                mk_sig(vec![ref_str_ty, ref_str_ty], bool_ty, false),
                vec![],
                false,
            ),
            mk_item(
                "side_effect",
                13,
                &interns,
                BodySemantic::Ordinary,
                mk_sig(vec![], unit, false),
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
        funcs.insert(JsName::from("entry"), Ok(root_b.finish()));
        funcs.insert(JsName::from("caller_eq"), Ok(eb.finish()));
        funcs.insert(JsName::from("side_effect"), Ok(f_side.finish()));

        let opts = Opts::for_profile(mires_object::opts::Profile::ReleaseSpeed);
        let drop_glue = DropGlueIndex::default();
        let heap = HeapPlan::test_unregistered();
        let cx = ReprCx {
            opts: &opts,
            drop_glue: &drop_glue,
            heap: &heap,
        };
        let mut outcome = ReprOutcome::default();
        plan_and_commit(&table, &funcs, &live, &cx, true, &mut outcome);
        outcome.committed_rcfree_types.contains(&rc_str_ty)
    };

    assert!(
        run(Case::PositiveGoto),
        "multi-block linear Goto chain (RcSameAlloc -> RcDeref -> RcDeref -> StrEq -> join) must commit Rc<str>"
    );
    assert!(
        run(Case::PositiveInvoke),
        "multi-block linear Invoke chain (RcSameAlloc -> Switch -> RcDeref -> RcDeref -> StrEq -> Return) must commit Rc<str>"
    );
    assert!(
        !run(Case::FailSideEffectInSlow),
        "side-effecting call inside slow chain MUST fail closed and decline Rc<str>"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies Result<Ref, Ref> (both + mixed), DropGlue preservation, and SliceGetUnchecked purity"
)]
fn refcell_result_guard_wrappers_and_slice_get_unchecked() {
    use mires_jir_ssa::repr::{Proj, SwitchCase};
    use mires_object::jir::types::{EnumBoundaryKind, EnumTagLayout, VariantDescriptor};

    #[derive(Clone, Copy)]
    enum Case {
        PositiveSameCellResultAndSliceGetUnchecked,
        PositiveMixedGuardResultPreservesDropGlue,
        FailMixedResultSigEscape,
        FailMixedDropGlueUnexpectedCall,
    }

    let run = |case: Case| -> (bool, bool) {
        let mut interns = Interns::new();
        let unit = TypeId(1);
        let u32_ty = TypeId(2);
        let usize_ty = TypeId(3);
        let str_ty = TypeId(4);
        let (cell_ty, guard_ty, _) = mk_refcell_bundle(&mut interns, 10, u32_ty);
        let other_guard_ty = TypeId(20);
        let res_both_ty = TypeId(21);
        let res_mixed_ty = TypeId(22);
        let ref_cell_ty = TypeId(23);
        let ref_guard_ty = TypeId(24);
        let ref_u32_ty = TypeId(25);
        let ref_other_guard_ty = TypeId(26);
        let mut_res_both_ty = TypeId(27);
        let mut_res_mixed_ty = TypeId(28);
        let raw_u32_ty = TypeId(29);

        let s_ok = interns.intern_str("Ok");
        let s_err = interns.intern_str("Err");
        let s_slice_get = interns.intern_str("slice_get_unchecked");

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
        interns.types.insert(mk_desc(
            3,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            4,
            false,
            DropKind::None,
        ));
        interns.types.insert(TypeDescriptor {
            id: str_ty,
            name: None,
            kind: TypeKind::Str,
            layout: LayoutFacts::unsized_layout(0, std::num::NonZeroU64::new(1).unwrap()),
            js: JsFacts::plain(str_ty),
        });
        // `Ref<'_, str>`: an unowned `RefCellRef` (unsized payload, NOT in `guard_to_cell`).
        interns.types.insert(mk_desc(
            20,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 20,
                },
                args: vec![str_ty],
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
            12,
            true,
            DropKind::Structural,
        ));

        let mk_res_enum = |id: u128, v0_ty: TypeId, v1_ty: TypeId| {
            let mut vars = IndexVec::new();
            let mut f0 = IndexVec::new();
            f0.push(FieldDescriptor {
                key: FieldKey::Index(0),
                ty: v0_ty,
                offset: 0,
            });
            vars.push(VariantDescriptor {
                name: s_ok,
                logical_discr: 0,
                fields: f0,
            });
            let mut f1 = IndexVec::new();
            f1.push(FieldDescriptor {
                key: FieldKey::Index(0),
                ty: v1_ty,
                offset: 0,
            });
            vars.push(VariantDescriptor {
                name: s_err,
                logical_discr: 1,
                fields: f1,
            });
            mk_desc(
                id,
                TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 1,
                        local_hash: id as u64,
                    },
                    args: vec![v0_ty, v1_ty],
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Enum {
                        variants: vars,
                        tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                        result_ok_variant: Some(VariantIdx(0)),
                        tag_key: None,
                        meta: EnumMeta {
                            structural_eq: false,
                            boundary_kind: EnumBoundaryKind::Result,
                        },
                    },
                },
                16,
                true,
                DropKind::Structural,
            )
        };
        interns.types.insert(mk_res_enum(21, guard_ty, guard_ty));
        interns
            .types
            .insert(mk_res_enum(22, other_guard_ty, guard_ty));
        mk_ref(&mut interns, 23, cell_ty, false);
        mk_ref(&mut interns, 24, guard_ty, false);
        mk_ref(&mut interns, 25, u32_ty, false);
        mk_ref(&mut interns, 26, other_guard_ty, false);
        mk_ref(&mut interns, 27, res_both_ty, true);
        mk_ref(&mut interns, 28, res_mixed_ty, true);
        let mut raw_u32 = mk_desc(
            29,
            TypeKind::RawPointer {
                pointee: u32_ty,
                mutable: false,
            },
            4,
            false,
            DropKind::None,
        );
        raw_u32.js.shape = JsShape::Pointer(PointerForm::Slot);
        interns.types.insert(raw_u32);

        let d_new = mk_direct_ref(&mut interns, "cell_new", 200);
        let d_borrow = mk_direct_ref(&mut interns, "cell_borrow", 201);
        let d_guard_dg = mk_direct_ref(&mut interns, "guard_dg", 203);
        let d_other_dg = mk_direct_ref(&mut interns, "other_guard_dg", 204);
        let d_both_dg = mk_direct_ref(&mut interns, "both_res_dg", 205);
        let d_mixed_dg = mk_direct_ref(&mut interns, "mixed_res_dg", 206);
        let d_slice_helper = mk_direct_ref(&mut interns, "slice_get_helper", 207);
        let d_escape_fn = mk_direct_ref(&mut interns, "escape_mixed", 208);

        // `slice_get_helper(ptr: *const u32, idx: usize) -> *const u32` using `slice_get_unchecked`.
        let mut fb_slice = FuncBuilder::new(
            mk_item_id(207),
            mk_sig(vec![raw_u32_ty, usize_ty], raw_u32_ty, false),
        );
        let ps = fb_slice.param(raw_u32_ty, O);
        let pi = fb_slice.param(usize_ty, O);
        let got = fb_slice.op(
            FuncBuilder::ENTRY,
            OpKind::Intrinsic {
                name: s_slice_get,
                types: vec![raw_u32_ty, u32_ty],
                fallback: None,
                args: vec![ps, pi],
                track_caller: CallerLocation::None,
            },
            raw_u32_ty,
            O,
        );
        fb_slice.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(got)));

        // `other_guard_dg(&Ref<str>)`: pure drop glue for the unowned `Ref<str>` variant.
        let mut fb_other_dg = FuncBuilder::new(
            mk_item_id(204),
            mk_sig(vec![ref_other_guard_ty], unit, false),
        );
        let _ = fb_other_dg.param(ref_other_guard_ty, O);
        fb_other_dg.terminate(FuncBuilder::ENTRY, RTerm::Return(None));

        // `mixed_res_dg(&mut Result<Ref<str>, Ref<u32>>)`: compiler-generated drop glue switching on
        // discriminant and dropping variant 0 via `other_guard_dg` and variant 1 via `guard_dg`.
        let mut fb_mixed_dg =
            FuncBuilder::new(mk_item_id(206), mk_sig(vec![mut_res_mixed_ty], unit, false));
        let md0 = FuncBuilder::ENTRY;
        let md_ok = fb_mixed_dg.block();
        let md_err = fb_mixed_dg.block();
        let md_end = fb_mixed_dg.block();
        let p_res = fb_mixed_dg.param(mut_res_mixed_ty, O);
        let res_val = fb_mixed_dg.op(md0, OpKind::Deref(p_res), res_mixed_ty, O);
        let disc = fb_mixed_dg.op(md0, OpKind::Discriminant(res_val), u32_ty, O);
        fb_mixed_dg.terminate(
            md0,
            RTerm::Switch {
                scrut: disc,
                scrut_ty: u32_ty,
                cases: vec![SwitchCase {
                    value: 0,
                    target: BlockTarget {
                        block: md_ok,
                        args: vec![],
                    },
                }],
                default: BlockTarget {
                    block: md_err,
                    args: vec![],
                },
            },
        );
        fb_mixed_dg.effect(
            md_ok,
            OpKind::Drop {
                root: Root::Value(p_res),
                path: vec![
                    Proj::Deref,
                    Proj::Downcast { variant: 0 },
                    Proj::Field {
                        field: 0,
                        ty: other_guard_ty,
                    },
                ],
                glue: DropGlue::Direct(d_other_dg),
            },
            O,
        );
        if matches!(case, Case::FailMixedDropGlueUnexpectedCall) {
            let dummy_ptr = fb_mixed_dg.op(md_ok, OpKind::Const(ConstTree::Unit), raw_u32_ty, O);
            let dummy_idx = fb_mixed_dg.op(
                md_ok,
                OpKind::Const(ConstTree::Scalar {
                    bits: 0,
                    width: IntWidth::W32,
                }),
                usize_ty,
                O,
            );
            let _ = fb_mixed_dg.op(
                md_ok,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: d_slice_helper.item,
                        link_name: d_slice_helper.link_name,
                    },
                    args: vec![dummy_ptr, dummy_idx],
                    semantic: CallSemantic::Ordinary,
                    track_caller: CallerLocation::None,
                },
                raw_u32_ty,
                O,
            );
        }
        fb_mixed_dg.terminate(
            md_ok,
            RTerm::Goto(BlockTarget {
                block: md_end,
                args: vec![],
            }),
        );
        fb_mixed_dg.effect(
            md_err,
            OpKind::Drop {
                root: Root::Value(p_res),
                path: vec![
                    Proj::Deref,
                    Proj::Downcast { variant: 1 },
                    Proj::Field {
                        field: 0,
                        ty: guard_ty,
                    },
                ],
                glue: DropGlue::Direct(d_guard_dg),
            },
            O,
        );
        fb_mixed_dg.terminate(
            md_err,
            RTerm::Goto(BlockTarget {
                block: md_end,
                args: vec![],
            }),
        );
        fb_mixed_dg.terminate(md_end, RTerm::Return(None));

        let mut fb_escape =
            FuncBuilder::new(mk_item_id(208), mk_sig(vec![res_mixed_ty], unit, false));
        let _ = fb_escape.param(res_mixed_ty, O);
        fb_escape.terminate(FuncBuilder::ENTRY, RTerm::Return(None));

        // `entry`: constructs `RefCell`, borrows it, calls `slice_get_helper` while borrowed,
        // wraps guard in `Result`, and drops via `both_res_dg` or `mixed_res_dg`.
        let mut eb = FuncBuilder::new(mk_item_id(1), mk_sig(vec![raw_u32_ty], unit, false));
        let e0 = FuncBuilder::ENTRY;
        let p_raw = eb.param(raw_u32_ty, O);
        let c0 = eb.op(
            e0,
            OpKind::Const(ConstTree::Scalar {
                bits: 5,
                width: IntWidth::W32,
            }),
            u32_ty,
            O,
        );
        let cell = eb.op(
            e0,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: d_new.item,
                    link_name: d_new.link_name,
                },
                args: vec![c0],
                semantic: CallSemantic::Standard(StandardOperation::RefCellNew),
                track_caller: CallerLocation::None,
            },
            cell_ty,
            O,
        );
        let cell_ref = eb.op(
            e0,
            OpKind::BorrowView {
                root: Root::Value(cell),
                path: vec![],
                mutable: false,
            },
            ref_cell_ty,
            O,
        );
        let g = eb.op(
            e0,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: d_borrow.item,
                    link_name: d_borrow.link_name,
                },
                args: vec![cell_ref],
                semantic: CallSemantic::Standard(StandardOperation::RefCellBorrow),
                track_caller: CallerLocation::None,
            },
            guard_ty,
            O,
        );
        // Call `slice_get_helper` (uses `IntrinsicId::SliceGetUnchecked`) WHILE `g` is live!
        let _ = eb.op(
            e0,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: d_slice_helper.item,
                    link_name: d_slice_helper.link_name,
                },
                args: vec![p_raw, c0],
                semantic: CallSemantic::Ordinary,
                track_caller: CallerLocation::None,
            },
            raw_u32_ty,
            O,
        );

        let mut entry_refs = vec!["cell_new", "cell_borrow", "guard_dg", "slice_get_helper"];
        match case {
            Case::PositiveSameCellResultAndSliceGetUnchecked => {
                let res = eb.op(
                    e0,
                    OpKind::Aggregate {
                        ty: res_both_ty,
                        variant: 1,
                        active_field: None,
                        fields: vec![g],
                    },
                    res_both_ty,
                    O,
                );
                eb.effect(
                    e0,
                    OpKind::Drop {
                        root: Root::Value(res),
                        path: vec![],
                        glue: DropGlue::Direct(d_both_dg),
                    },
                    O,
                );
                entry_refs.push("both_res_dg");
            }
            Case::PositiveMixedGuardResultPreservesDropGlue
            | Case::FailMixedDropGlueUnexpectedCall => {
                let res = eb.op(
                    e0,
                    OpKind::Aggregate {
                        ty: res_mixed_ty,
                        variant: 1,
                        active_field: None,
                        fields: vec![g],
                    },
                    res_mixed_ty,
                    O,
                );
                eb.effect(
                    e0,
                    OpKind::Drop {
                        root: Root::Value(res),
                        path: vec![],
                        glue: DropGlue::Direct(d_mixed_dg),
                    },
                    O,
                );
                entry_refs.push("mixed_res_dg");
            }
            Case::FailMixedResultSigEscape => {
                let res = eb.op(
                    e0,
                    OpKind::Aggregate {
                        ty: res_mixed_ty,
                        variant: 1,
                        active_field: None,
                        fields: vec![g],
                    },
                    res_mixed_ty,
                    O,
                );
                eb.effect(
                    e0,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: d_escape_fn.item,
                            link_name: d_escape_fn.link_name,
                        },
                        args: vec![res],
                        semantic: CallSemantic::Ordinary,
                        track_caller: CallerLocation::None,
                    },
                    O,
                );
                entry_refs.push("escape_mixed");
            }
        }
        eb.terminate(e0, RTerm::Return(None));

        let items = vec![
            mk_item(
                "entry",
                1,
                &interns,
                BodySemantic::Ordinary,
                mk_sig(vec![raw_u32_ty], unit, false),
                entry_refs,
                true,
            ),
            mk_item(
                "cell_new",
                200,
                &interns,
                BodySemantic::Standard(StandardOperation::RefCellNew),
                mk_sig(vec![u32_ty], cell_ty, false),
                vec![],
                false,
            ),
            mk_item(
                "cell_borrow",
                201,
                &interns,
                BodySemantic::Standard(StandardOperation::RefCellBorrow),
                mk_sig(vec![ref_cell_ty], guard_ty, false),
                vec![],
                false,
            ),
            mk_item(
                "guard_deref",
                202,
                &interns,
                BodySemantic::Standard(StandardOperation::RefCellRefDeref),
                mk_sig(vec![ref_guard_ty], ref_u32_ty, false),
                vec![],
                false,
            ),
            mk_item(
                "guard_dg",
                203,
                &interns,
                BodySemantic::drop_glue(guard_ty),
                mk_sig(vec![ref_guard_ty], unit, false),
                vec![],
                false,
            ),
            mk_item(
                "other_guard_dg",
                204,
                &interns,
                BodySemantic::drop_glue(other_guard_ty),
                mk_sig(vec![ref_other_guard_ty], unit, false),
                vec![],
                false,
            ),
            mk_item(
                "both_res_dg",
                205,
                &interns,
                BodySemantic::drop_glue(res_both_ty),
                mk_sig(vec![mut_res_both_ty], unit, false),
                vec![],
                false,
            ),
            mk_item(
                "mixed_res_dg",
                206,
                &interns,
                BodySemantic::drop_glue(res_mixed_ty),
                mk_sig(vec![mut_res_mixed_ty], unit, false),
                vec!["other_guard_dg", "guard_dg"],
                false,
            ),
            mk_item(
                "slice_get_helper",
                207,
                &interns,
                BodySemantic::Ordinary,
                mk_sig(vec![raw_u32_ty, usize_ty], raw_u32_ty, false),
                vec![],
                false,
            ),
            mk_item(
                "escape_mixed",
                208,
                &interns,
                BodySemantic::Ordinary,
                mk_sig(vec![res_mixed_ty], unit, false),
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
        funcs.insert(JsName::from("entry"), Ok(eb.finish()));
        funcs.insert(JsName::from("slice_get_helper"), Ok(fb_slice.finish()));
        funcs.insert(JsName::from("other_guard_dg"), Ok(fb_other_dg.finish()));
        funcs.insert(JsName::from("mixed_res_dg"), Ok(fb_mixed_dg.finish()));
        funcs.insert(JsName::from("escape_mixed"), Ok(fb_escape.finish()));

        let opts = Opts::for_profile(mires_object::opts::Profile::ReleaseSpeed);
        let drop_glue = DropGlueIndex::default();
        let heap = HeapPlan::test_unregistered();
        let cx = ReprCx {
            opts: &opts,
            drop_glue: &drop_glue,
            heap: &heap,
        };
        let mut outcome = ReprOutcome::default();
        plan_and_commit(&table, &funcs, &live, &cx, true, &mut outcome);
        let cell_ok = outcome.committed_rc_cell_types.contains(&cell_ty);
        let dg_replaced = outcome.bodies.contains_key("both_res_dg")
            || outcome.bodies.contains_key("mixed_res_dg");
        (cell_ok, dg_replaced)
    };

    assert_eq!(
        run(Case::PositiveSameCellResultAndSliceGetUnchecked),
        (true, true),
        "Result<Ref<u32>, Ref<u32>> + SliceGetUnchecked while borrowed must commit RefCell and replace both_res_dg with noop"
    );
    assert_eq!(
        run(Case::PositiveMixedGuardResultPreservesDropGlue),
        (true, false),
        "Result<Ref<str>, Ref<u32>> must commit RefCell while PRESERVING mixed_res_dg real MIR body so Ok(Ref<str>) still drops"
    );
    assert!(
        !run(Case::FailMixedResultSigEscape).0,
        "escaping Result<Ref<str>, Ref<u32>> across non-drop-glue signature MUST fail closed"
    );
    assert!(
        !run(Case::FailMixedDropGlueUnexpectedCall).0,
        "mixed drop glue with unexpected extra call MUST fail verification and decline RefCell"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies per-monomorphized noop_drop_dyn_tys and identity-only NativeRcAsPtr positive + fail-closed cases"
)]
fn rc_as_ptr_identity_only_and_per_monomorphized_dyn_rcfree() {
    use crate::analysis::heap::HeapPlanExt;
    use crate::lower::semantic_ops::map::{MapProofs, ObjIdRawPtrMode};
    use mires_jir_ssa::repr::{
        NativeMapAction, NativeMapKey, NativeMapMeta, NativeMapOp, NativeMapStorage,
    };
    use mires_object::jir::semantic::BinaryOp;

    #[derive(Clone, Copy)]
    enum AsPtrCase {
        PositiveEqAndCommittedObjIdMapAndNativeMap,
        FailDeref,
        FailUncommittedMap,
        FailExposeAddr,
        FailCopyScalarPayload,
    }

    let run_as_ptr = |case: AsPtrCase| -> (bool, Option<StandardOperation>) {
        let mut interns = Interns::new();
        let unit = TypeId(1);
        let u32_ty = TypeId(2);
        let bool_ty = TypeId(3);
        let item_ty = TypeId(4);
        let payload_ty = if matches!(case, AsPtrCase::FailCopyScalarPayload) {
            u32_ty
        } else {
            item_ty
        };
        let rc_ty = TypeId(5);
        let ref_rc_ty = TypeId(6);
        let raw_payload_ty = TypeId(7);
        let ref_raw_payload_ty = TypeId(8);
        let map_ty = TypeId(9);
        let ref_map_ty = TypeId(10);

        let s_item = interns.intern_str("LayoutItem");
        let s_x = interns.intern_str("x");
        let s_map = interns.intern_str("HashMap");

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
        interns
            .types
            .insert(mk_desc(3, TypeKind::Bool, 1, false, DropKind::None));
        let mut item_fields = IndexVec::new();
        item_fields.push(FieldDescriptor {
            key: FieldKey::Name(s_x),
            ty: u32_ty,
            offset: 0,
        });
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
                    name: s_item,
                    fields: item_fields,
                    meta: StructMeta::default(),
                },
            },
            4,
            true,
            DropKind::None,
        ));
        mk_rc_ty(&mut interns, 5, payload_ty);
        mk_ref(&mut interns, 6, rc_ty, false);
        let mut raw_p = mk_desc(
            7,
            TypeKind::RawPointer {
                pointee: payload_ty,
                mutable: false,
            },
            4,
            false,
            DropKind::None,
        );
        raw_p.js.shape = JsShape::Pointer(PointerForm::Slot);
        interns.types.insert(raw_p);
        mk_ref(&mut interns, 8, raw_payload_ty, false);
        interns.types.insert(mk_desc(
            9,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 9,
                },
                args: vec![raw_payload_ty, u32_ty],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_map,
                    fields: IndexVec::new(),
                    meta: StructMeta {
                        boundary_kind: StructBoundaryKind::StdHashMap,
                        ..StructMeta::default()
                    },
                },
            },
            8,
            true,
            DropKind::None,
        ));
        mk_ref(&mut interns, 10, map_ty, false);

        let d_rc_as_ptr = mk_direct_ref(&mut interns, "mires_rc_as_ptr", 300);
        let d_map_get = mk_direct_ref(&mut interns, "hashmap_get", 301);
        let d_helper = mk_direct_ref(&mut interns, "helper_as_ptr", 302);

        let mut root_b = FuncBuilder::new(mk_item_id(1), mk_sig(vec![], unit, false));
        let _ = root_b.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Global {
                target: mires_object::jir::semantic::GlobalReference::Function(d_helper),
                offset: 0,
            }),
            unit,
            O,
        );
        root_b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));

        let mut eb = FuncBuilder::new(
            d_helper.item,
            mk_sig(vec![ref_rc_ty, ref_rc_ty, ref_map_ty], bool_ty, false),
        );
        let e0 = FuncBuilder::ENTRY;
        let pa = eb.param(ref_rc_ty, O);
        let pb = eb.param(ref_rc_ty, O);
        let pmap = eb.param(ref_map_ty, O);
        let ptr_a = eb.op(
            e0,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: d_rc_as_ptr.item,
                    link_name: d_rc_as_ptr.link_name,
                },
                args: vec![pa],
                semantic: CallSemantic::Standard(StandardOperation::NativeRcAsPtr),
                track_caller: CallerLocation::None,
            },
            raw_payload_ty,
            O,
        );
        let ptr_b = eb.op(
            e0,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: d_rc_as_ptr.item,
                    link_name: d_rc_as_ptr.link_name,
                },
                args: vec![pb],
                semantic: CallSemantic::Standard(StandardOperation::NativeRcAsPtr),
                track_caller: CallerLocation::None,
            },
            raw_payload_ty,
            O,
        );
        let eq = eb.op(
            e0,
            OpKind::Binary {
                op: BinaryOp::Eq,
                l: ptr_a,
                r: ptr_b,
                ty: raw_payload_ty,
            },
            bool_ty,
            O,
        );
        match case {
            AsPtrCase::PositiveEqAndCommittedObjIdMapAndNativeMap
            | AsPtrCase::FailUncommittedMap
            | AsPtrCase::FailCopyScalarPayload => {
                // Spill `ptr_a` to a local cell, take immutable `&*const T`, pass to `hashmap_get`,
                // AND probe directly via `OpKind::NativeMap`.
                let c_tmp = eb.cell(raw_payload_ty, false, O);
                eb.effect(e0, OpKind::CellAlloc(c_tmp), O);
                eb.effect(
                    e0,
                    OpKind::CellStore {
                        cell: c_tmp,
                        v: ptr_a,
                    },
                    O,
                );
                let ref_ptr = eb.op(
                    e0,
                    OpKind::BorrowView {
                        root: Root::Cell(c_tmp),
                        path: vec![],
                        mutable: false,
                    },
                    ref_raw_payload_ty,
                    O,
                );
                let _ = eb.op(
                    e0,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: d_map_get.item,
                            link_name: d_map_get.link_name,
                        },
                        args: vec![pmap, ref_ptr],
                        semantic: CallSemantic::Ordinary,
                        track_caller: CallerLocation::None,
                    },
                    bool_ty,
                    O,
                );
                let _ = eb.op(
                    e0,
                    OpKind::NativeMap(Box::new(NativeMapOp {
                        meta: NativeMapMeta {
                            map_ty,
                            key_ty: raw_payload_ty,
                            storage: NativeMapStorage::JsSet,
                            checks_hash_capacity: false,
                        },
                        action: NativeMapAction::Has {
                            map: pmap,
                            key: NativeMapKey::Direct {
                                val: ptr_b,
                                is_bool: false,
                            },
                        },
                    })),
                    bool_ty,
                    O,
                );
            }
            AsPtrCase::FailDeref => {
                let _ = eb.op(e0, OpKind::Deref(ptr_a), payload_ty, O);
            }
            AsPtrCase::FailExposeAddr => {
                let _ = eb.op(
                    e0,
                    OpKind::Cast {
                        kind: CastKind::PointerExposeProvenance,
                        v: ptr_a,
                        from: raw_payload_ty,
                        to: u32_ty,
                    },
                    u32_ty,
                    O,
                );
            }
        }
        eb.terminate(e0, RTerm::Return(Some(eq)));

        let mut fb_map_get = FuncBuilder::new(
            mk_item_id(301),
            mk_sig(vec![ref_map_ty, ref_raw_payload_ty], bool_ty, false),
        );
        let _ = fb_map_get.param(ref_map_ty, O);
        let _ = fb_map_get.param(ref_raw_payload_ty, O);
        let c_f = fb_map_get.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W8,
            }),
            bool_ty,
            O,
        );
        fb_map_get.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(c_f)));

        let items = vec![
            mk_item(
                "entry",
                1,
                &interns,
                BodySemantic::Ordinary,
                mk_sig(vec![], unit, false),
                vec!["helper_as_ptr"],
                true,
            ),
            mk_item(
                "helper_as_ptr",
                302,
                &interns,
                BodySemantic::Ordinary,
                mk_sig(vec![ref_rc_ty, ref_rc_ty, ref_map_ty], bool_ty, false),
                vec!["mires_rc_as_ptr", "hashmap_get"],
                false,
            ),
            mk_item(
                "mires_rc_as_ptr",
                300,
                &interns,
                BodySemantic::Standard(StandardOperation::NativeRcAsPtr),
                mk_sig(vec![ref_rc_ty], raw_payload_ty, false),
                vec![],
                false,
            ),
            mk_item(
                "hashmap_get",
                301,
                &interns,
                BodySemantic::Ordinary,
                mk_sig(vec![ref_map_ty, ref_raw_payload_ty], bool_ty, false),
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
        funcs.insert(JsName::from("entry"), Ok(root_b.finish()));
        funcs.insert(JsName::from("helper_as_ptr"), Ok(eb.finish()));
        funcs.insert(JsName::from("hashmap_get"), Ok(fb_map_get.finish()));

        let opts = Opts::for_profile(mires_object::opts::Profile::ReleaseSpeed);
        let drop_glue = DropGlueIndex::default();
        let heap = HeapPlan::test_unregistered();
        let cx = ReprCx {
            opts: &opts,
            drop_glue: &drop_glue,
            heap: &heap,
        };
        let mut outcome = ReprOutcome::default();
        if !matches!(case, AsPtrCase::FailUncommittedMap) {
            outcome.bodies.insert(
                JsName::from("hashmap_get"),
                crate::plan::native_types::NativeBody {
                    parameters: vec!["m".to_owned(), "k".to_owned()],
                    statements: vec![],
                },
            );
            outcome.committed_map_proofs.insert(
                map_ty,
                MapProofs {
                    obj_id_raw_ptr: Some(ObjIdRawPtrMode::DirectObj),
                    ..MapProofs::default()
                },
            );
        }
        plan_and_commit(&table, &funcs, &live, &cx, true, &mut outcome);
        let inline_op = outcome
            .rc_cell_ops
            .get("mires_rc_as_ptr")
            .map(|inline| inline.op);
        (outcome.committed_rcfree_types.contains(&rc_ty), inline_op)
    };

    assert_eq!(
        run_as_ptr(AsPtrCase::PositiveEqAndCommittedObjIdMapAndNativeMap),
        (true, Some(StandardOperation::RcDeref)),
        "identity-only Rc<LayoutItem>::as_ptr (Eq + committed ObjIdRawPtr map + NativeMap key) must commit rcfree and inline as RcDeref"
    );
    assert!(
        !run_as_ptr(AsPtrCase::FailDeref).0,
        "dereferencing Rc::as_ptr result MUST fail closed"
    );
    assert!(
        !run_as_ptr(AsPtrCase::FailUncommittedMap).0,
        "passing Rc::as_ptr to an uncommitted HashMap MUST fail closed"
    );
    assert!(
        !run_as_ptr(AsPtrCase::FailExposeAddr).0,
        "exposing Rc::as_ptr address via PointerExposeProvenance MUST fail closed"
    );
    assert!(
        !run_as_ptr(AsPtrCase::FailCopyScalarPayload).0,
        "Rc<u32>::as_ptr (non-unique scalar payload) MUST fail closed"
    );

    // Part 2 (Gate 4.3A): Per-monomorphized `noop_drop_dyn_tys` commits `Rc<dyn Fn(usize)>`
    // even when `noop_drop_dyn_principals` does NOT contain `def_fn` (sibling `Rc<dyn Fn(Drop)>`
    // stays declined!).
    let mut interns = Interns::new();
    let unit = TypeId(1);
    let def_fn = DefinitionId {
        crate_id: 1,
        local_hash: 900,
    };
    let dyn_clean = TypeId(2);
    let dyn_drop = TypeId(3);
    let rc_dyn_clean = TypeId(4);
    let rc_dyn_drop = TypeId(5);
    let ref_rc_clean = TypeId(6);
    let ref_rc_drop = TypeId(7);

    interns.types.insert(mk_desc(
        1,
        TypeKind::Tuple(vec![]),
        0,
        false,
        DropKind::None,
    ));
    for tid in [dyn_clean, dyn_drop] {
        interns.types.insert(TypeDescriptor {
            id: tid,
            name: None,
            kind: TypeKind::Dynamic {
                principal: Some(def_fn),
                auto: vec![],
            },
            layout: LayoutFacts::unsized_layout(0, std::num::NonZeroU64::new(1).unwrap())
                .with_drop(DropKind::Structural),
            js: JsFacts::plain(tid),
        });
    }
    mk_rc_ty(&mut interns, 4, dyn_clean);
    mk_rc_ty(&mut interns, 5, dyn_drop);
    mk_ref(&mut interns, 6, rc_dyn_clean, false);
    mk_ref(&mut interns, 7, rc_dyn_drop, false);

    let d_clone_clean = mk_direct_ref(&mut interns, "rc_clone_clean", 400);
    let d_clone_drop = mk_direct_ref(&mut interns, "rc_clone_drop", 401);
    let d_helper_dyn = mk_direct_ref(&mut interns, "helper_dyn", 402);

    let mut root_dyn = FuncBuilder::new(mk_item_id(1), mk_sig(vec![], unit, false));
    let _ = root_dyn.op(
        FuncBuilder::ENTRY,
        OpKind::Const(ConstTree::Global {
            target: mires_object::jir::semantic::GlobalReference::Function(d_helper_dyn),
            offset: 0,
        }),
        unit,
        O,
    );
    root_dyn.terminate(FuncBuilder::ENTRY, RTerm::Return(None));

    let mut eb = FuncBuilder::new(
        d_helper_dyn.item,
        mk_sig(vec![ref_rc_clean, ref_rc_drop], unit, false),
    );
    let e0 = FuncBuilder::ENTRY;
    let pc = eb.param(ref_rc_clean, O);
    let pd = eb.param(ref_rc_drop, O);
    let _ = eb.op(
        e0,
        OpKind::Call {
            callee: RCallee::Direct {
                item: d_clone_clean.item,
                link_name: d_clone_clean.link_name,
            },
            args: vec![pc],
            semantic: CallSemantic::Standard(StandardOperation::RcClone),
            track_caller: CallerLocation::None,
        },
        rc_dyn_clean,
        O,
    );
    let _ = eb.op(
        e0,
        OpKind::Call {
            callee: RCallee::Direct {
                item: d_clone_drop.item,
                link_name: d_clone_drop.link_name,
            },
            args: vec![pd],
            semantic: CallSemantic::Standard(StandardOperation::RcClone),
            track_caller: CallerLocation::None,
        },
        rc_dyn_drop,
        O,
    );
    eb.terminate(e0, RTerm::Return(None));

    let items = vec![
        mk_item(
            "entry",
            1,
            &interns,
            BodySemantic::Ordinary,
            mk_sig(vec![], unit, false),
            vec!["helper_dyn"],
            true,
        ),
        mk_item(
            "helper_dyn",
            402,
            &interns,
            BodySemantic::Ordinary,
            mk_sig(vec![ref_rc_clean, ref_rc_drop], unit, false),
            vec!["rc_clone_clean", "rc_clone_drop"],
            false,
        ),
        mk_item(
            "rc_clone_clean",
            400,
            &interns,
            BodySemantic::Standard(StandardOperation::RcClone),
            mk_sig(vec![ref_rc_clean], rc_dyn_clean, false),
            vec![],
            false,
        ),
        mk_item(
            "rc_clone_drop",
            401,
            &interns,
            BodySemantic::Standard(StandardOperation::RcClone),
            mk_sig(vec![ref_rc_drop], rc_dyn_drop, false),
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
    funcs.insert(JsName::from("entry"), Ok(root_dyn.finish()));
    funcs.insert(JsName::from("helper_dyn"), Ok(eb.finish()));

    let opts = Opts::for_profile(mires_object::opts::Profile::ReleaseSpeed);
    let drop_glue = DropGlueIndex::default();
    let mut heap = HeapPlan::test_unregistered();
    heap.set_ext(HeapPlanExt {
        // Note: `noop_drop_dyn_principals` is EMPTY; only `dyn_clean` is in `noop_drop_dyn_tys`!
        noop_drop_dyn_tys: BTreeSet::from([dyn_clean]),
        ..HeapPlanExt::default()
    });
    let cx = ReprCx {
        opts: &opts,
        drop_glue: &drop_glue,
        heap: &heap,
    };
    let mut outcome = ReprOutcome::default();
    plan_and_commit(&table, &funcs, &live, &cx, true, &mut outcome);
    assert!(
        outcome.committed_rcfree_types.contains(&rc_dyn_clean),
        "per-monomorphized noop_drop_dyn_tys must commit Rc<dyn_clean> to rcfree even when def_fn has droppable sibling"
    );
    assert!(
        !outcome.committed_rcfree_types.contains(&rc_dyn_drop),
        "droppable sibling Rc<dyn_drop> MUST stay declined"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "covers Task 1A ZST marker transmutes and Task 1B container heap-indirection cast isolation (positive + fail-closed negative)"
)]
fn zst_marker_transmute_and_heap_indirection_container_cast() {
    use mires_object::jir::types::{StructBoundaryKind, StructCandidate, StructMeta};

    let mut interns = Interns::new();
    let unit = TypeId(1);
    let u32_ty = TypeId(2);
    let usize_ty = TypeId(3);
    let zst_immut = TypeId(4);
    let zst_mut = TypeId(5);
    let cell_u32 = TypeId(6);
    let cell_u32_ref = TypeId(7);
    let guard_u32 = TypeId(8);
    let rc_leaf = TypeId(9);
    let rc_leaf_ref = TypeId(10);
    let node_ty = TypeId(11); // Node { cell: RefCell<u32>, rc: Rc<u32> }
    let box_node = TypeId(12); // Box<Node>
    let box_cell = TypeId(13); // Box<RefCell<u32>>
    let box_u32 = TypeId(14); // Box<u32>
    let rc_node = TypeId(15); // Rc<Node>
    let node_ref_immut = TypeId(16); // NodeRef<Immut, Node> { height: usize, ptr: Box<Node>, _m: PhantomData<Immut> }
    let node_ref_mut = TypeId(17); // NodeRef<Mut, Node>   { height: usize, ptr: Box<Node>, _m: PhantomData<Mut> }
    let node_ref_diff_field = TypeId(18); // NodeRef<Mut, u32> { height: usize, ptr: Box<u32>, _m: PhantomData<Mut> }
    let cont_a = TypeId(19); // ContA { r: Rc<Node>, tag: u32 }
    let cont_b = TypeId(20); // ContB { r: Rc<Node>, tag: u32 } (different def -> transmute not harmless)
    let ptr_cont_a = TypeId(21);
    let ptr_cont_b = TypeId(22);
    let inline_cell_a = TypeId(23); // InlineCellA { c: RefCell<u32> }
    let inline_cell_b = TypeId(24); // InlineCellB { c: RefCell<u32> }
    let mismatch_a = TypeId(25); // MismatchA { b: Box<RefCell<u32>> }
    let mismatch_b = TypeId(26); // MismatchB { b: Box<u32> }

    let s_cell = interns.intern_str("RefCell");
    let s_guard = interns.intern_str("Ref");
    let s_rc = interns.intern_str("Rc");
    let s_box = interns.intern_str("Box");
    let s_node = interns.intern_str("Node");
    let s_noderef = interns.intern_str("NodeRef");
    let s_ca = interns.intern_str("ContA");
    let s_cb = interns.intern_str("ContB");
    let s_ica = interns.intern_str("InlineCellA");
    let s_icb = interns.intern_str("InlineCellB");
    let s_ma = interns.intern_str("MismatchA");
    let s_mb = interns.intern_str("MismatchB");
    let s_z1 = interns.intern_str("Immut");
    let s_z2 = interns.intern_str("Mut");
    let f_h = FieldKey::Name(interns.intern_str("height"));
    let f_p = FieldKey::Name(interns.intern_str("ptr"));
    let f_m = FieldKey::Name(interns.intern_str("_m"));
    let f_c = FieldKey::Name(interns.intern_str("c"));
    let f_r = FieldKey::Name(interns.intern_str("r"));
    let f_t = FieldKey::Name(interns.intern_str("tag"));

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
            width: IntWidth::W32,
        },
        4,
        false,
        DropKind::None,
    ));
    for (id, s) in [(4u128, s_z1), (5u128, s_z2)] {
        interns.types.insert(mk_desc(
            id,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 9,
                    local_hash: id as u64,
                },
                args: vec![],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s,
                    fields: IndexVec::new(),
                    meta: StructMeta::default(),
                },
            },
            0,
            false,
            DropKind::None,
        ));
    }
    interns.types.insert(mk_desc(
        6,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 60,
            },
            args: vec![u32_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_cell,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Index(0),
                    ty: u32_ty,
                    offset: 0,
                }]),
                meta: StructMeta {
                    candidate: StructCandidate::RefCell,
                    ..StructMeta::default()
                },
            },
        },
        8,
        true,
        DropKind::None,
    ));
    interns.types.insert(mk_desc(
        7,
        TypeKind::Reference {
            pointee: cell_u32,
            mutable: false,
        },
        4,
        false,
        DropKind::None,
    ));
    interns.types.insert(mk_desc(
        8,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 61,
            },
            args: vec![u32_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_guard,
                fields: IndexVec::new(),
                meta: StructMeta {
                    candidate: StructCandidate::RefCellRef,
                    ..StructMeta::default()
                },
            },
        },
        8,
        true,
        DropKind::Own,
    ));
    let mk_rc_desc = |id: u128, payload: TypeId| {
        mk_desc(
            id,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 70,
                },
                args: vec![payload],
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
            4,
            true,
            DropKind::Own,
        )
    };
    let mk_box_desc = |id: u128, payload: TypeId| {
        mk_desc(
            id,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 71,
                },
                args: vec![payload],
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
            4,
            false,
            DropKind::Own,
        )
    };
    interns.types.insert(mk_rc_desc(9, u32_ty));
    interns.types.insert(mk_desc(
        10,
        TypeKind::Reference {
            pointee: rc_leaf,
            mutable: false,
        },
        4,
        false,
        DropKind::None,
    ));
    interns.types.insert(mk_desc(
        11,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 9,
                local_hash: 11,
            },
            args: vec![],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_node,
                fields: IndexVec::from(vec![
                    FieldDescriptor {
                        key: f_c,
                        ty: cell_u32,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: f_r,
                        ty: rc_leaf,
                        offset: 8,
                    },
                ]),
                meta: StructMeta::default(),
            },
        },
        12,
        true,
        DropKind::Structural,
    ));
    interns.types.insert(mk_box_desc(12, node_ty));
    interns.types.insert(mk_box_desc(13, cell_u32));
    interns.types.insert(mk_box_desc(14, u32_ty));
    interns.types.insert(mk_rc_desc(15, node_ty));

    let def_noderef = DefinitionId {
        crate_id: 2,
        local_hash: 80,
    };
    let mk_noderef = |id: u128, ptr_ty: TypeId, marker_ty: TypeId| {
        mk_desc(
            id,
            TypeKind::Adt {
                def: def_noderef,
                args: vec![marker_ty, ptr_ty],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_noderef,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: f_h,
                            ty: usize_ty,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: f_p,
                            ty: ptr_ty,
                            offset: 4,
                        },
                        FieldDescriptor {
                            key: f_m,
                            ty: marker_ty,
                            offset: 8,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            8,
            true,
            DropKind::None,
        )
    };
    interns.types.insert(mk_noderef(16, box_node, zst_immut));
    interns.types.insert(mk_noderef(17, box_node, zst_mut));
    interns.types.insert(mk_noderef(18, box_u32, zst_mut));

    for (id, hash, name) in [(19u128, 81u64, s_ca), (20u128, 82u64, s_cb)] {
        interns.types.insert(mk_desc(
            id,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 9,
                    local_hash: hash,
                },
                args: vec![],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: f_r,
                            ty: rc_node,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: f_t,
                            ty: u32_ty,
                            offset: 4,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            8,
            true,
            DropKind::None,
        ));
    }
    interns.types.insert(mk_desc(
        21,
        TypeKind::RawPointer {
            pointee: cont_a,
            mutable: true,
        },
        4,
        false,
        DropKind::None,
    ));
    interns.types.insert(mk_desc(
        22,
        TypeKind::RawPointer {
            pointee: cont_b,
            mutable: true,
        },
        4,
        false,
        DropKind::None,
    ));
    for (id, hash, name, fty) in [
        (23u128, 83u64, s_ica, cell_u32),
        (24u128, 84u64, s_icb, cell_u32),
        (25u128, 85u64, s_ma, box_cell),
        (26u128, 86u64, s_mb, box_u32),
    ] {
        interns.types.insert(mk_desc(
            id,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 9,
                    local_hash: hash,
                },
                args: vec![],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: f_c,
                        ty: fty,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            8,
            true,
            DropKind::None,
        ));
    }

    let d_rc_new = mk_direct_ref(&mut interns, "rc_leaf_new", 101);
    let d_rc_clone = mk_direct_ref(&mut interns, "rc_leaf_clone", 102);
    let d_cell_new = mk_direct_ref(&mut interns, "cell_new", 103);
    let d_cell_borrow = mk_direct_ref(&mut interns, "cell_borrow", 104);
    let d_guard_dg = mk_direct_ref(&mut interns, "guard_dg", 105);
    let d_cast_fn = mk_direct_ref(&mut interns, "cast_fn", 106);
    let d_helper_cast = mk_direct_ref(&mut interns, "helper_cast", 107);

    #[derive(Clone, Copy)]
    enum CastCase {
        PosZstMarkerTransmute,
        NegDiffNonZstField,
        PosContainerPtrHoldingRcNode,
        NegDirectBoxCellTransmute,
        NegInlineCellFieldTransmute,
        NegMismatchedBoxPayloadTransmute,
    }

    let run = |case: CastCase| -> (bool, bool) {
        let (from_ty, to_ty) = match case {
            CastCase::PosZstMarkerTransmute => (node_ref_immut, node_ref_mut),
            CastCase::NegDiffNonZstField => (node_ref_immut, node_ref_diff_field),
            CastCase::PosContainerPtrHoldingRcNode => (ptr_cont_a, ptr_cont_b),
            CastCase::NegDirectBoxCellTransmute => (box_cell, box_u32),
            CastCase::NegInlineCellFieldTransmute => (inline_cell_a, inline_cell_b),
            CastCase::NegMismatchedBoxPayloadTransmute => (mismatch_a, mismatch_b),
        };
        let mut root_eb = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 9,
                    local_hash: 1,
                },
                instantiation: 0,
            },
            mk_sig(vec![], unit, false),
        );
        root_eb.terminate(FuncBuilder::ENTRY, RTerm::Return(None));

        let mut eb = FuncBuilder::new(d_helper_cast.item, mk_sig(vec![from_ty], unit, false));
        let p0 = eb.param(from_ty, O);
        let bb0 = FuncBuilder::ENTRY;
        let zero = eb.op(
            bb0,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            u32_ty,
            O,
        );
        let rc_v = eb.op(
            bb0,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: d_rc_new.item,
                    link_name: d_rc_new.link_name,
                },
                args: vec![zero],
                semantic: CallSemantic::Standard(StandardOperation::RcNew),
                track_caller: CallerLocation::None,
            },
            rc_leaf,
            O,
        );
        let rc_ref = eb.op(
            bb0,
            OpKind::BorrowView {
                root: Root::Value(rc_v),
                path: vec![],
                mutable: false,
            },
            rc_leaf_ref,
            O,
        );
        let _ = eb.op(
            bb0,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: d_rc_clone.item,
                    link_name: d_rc_clone.link_name,
                },
                args: vec![rc_ref],
                semantic: CallSemantic::Standard(StandardOperation::RcClone),
                track_caller: CallerLocation::None,
            },
            rc_leaf,
            O,
        );
        let cell_v = eb.op(
            bb0,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: d_cell_new.item,
                    link_name: d_cell_new.link_name,
                },
                args: vec![zero],
                semantic: CallSemantic::Standard(StandardOperation::RefCellNew),
                track_caller: CallerLocation::None,
            },
            cell_u32,
            O,
        );
        let cell_r = eb.op(
            bb0,
            OpKind::BorrowView {
                root: Root::Value(cell_v),
                path: vec![],
                mutable: false,
            },
            cell_u32_ref,
            O,
        );
        let g = eb.op(
            bb0,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: d_cell_borrow.item,
                    link_name: d_cell_borrow.link_name,
                },
                args: vec![cell_r],
                semantic: CallSemantic::Standard(StandardOperation::RefCellBorrow),
                track_caller: CallerLocation::None,
            },
            guard_u32,
            O,
        );
        let _ = eb.op(
            bb0,
            OpKind::Drop {
                root: Root::Value(g),
                path: vec![],
                glue: DropGlue::Direct(d_guard_dg),
            },
            unit,
            O,
        );
        let _ = eb.op(
            bb0,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: d_cast_fn.item,
                    link_name: d_cast_fn.link_name,
                },
                args: vec![p0],
                semantic: CallSemantic::Ordinary,
                track_caller: CallerLocation::None,
            },
            to_ty,
            O,
        );
        eb.terminate(bb0, RTerm::Return(None));

        let mut cb = FuncBuilder::new(d_cast_fn.item, mk_sig(vec![from_ty], to_ty, false));
        let cp = cb.param(from_ty, O);
        let cast_res = cb.op(
            FuncBuilder::ENTRY,
            OpKind::Cast {
                kind: CastKind::Transmute,
                v: cp,
                from: from_ty,
                to: to_ty,
            },
            to_ty,
            O,
        );
        cb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(cast_res)));

        let items = vec![
            mk_item(
                "entry",
                1,
                &interns,
                BodySemantic::Ordinary,
                mk_sig(vec![], unit, false),
                vec!["helper_cast"],
                true,
            ),
            mk_item(
                "helper_cast",
                107,
                &interns,
                BodySemantic::Ordinary,
                mk_sig(vec![from_ty], unit, false),
                vec![
                    "rc_leaf_new",
                    "rc_leaf_clone",
                    "cell_new",
                    "cell_borrow",
                    "guard_dg",
                    "cast_fn",
                ],
                false,
            ),
            mk_item(
                "cast_fn",
                106,
                &interns,
                BodySemantic::Ordinary,
                mk_sig(vec![from_ty], to_ty, false),
                vec![],
                false,
            ),
            mk_item(
                "rc_leaf_new",
                101,
                &interns,
                BodySemantic::Standard(StandardOperation::RcNew),
                mk_sig(vec![u32_ty], rc_leaf, false),
                vec![],
                false,
            ),
            mk_item(
                "rc_leaf_clone",
                102,
                &interns,
                BodySemantic::Standard(StandardOperation::RcClone),
                mk_sig(vec![rc_leaf_ref], rc_leaf, false),
                vec![],
                false,
            ),
            mk_item(
                "cell_new",
                103,
                &interns,
                BodySemantic::Standard(StandardOperation::RefCellNew),
                mk_sig(vec![u32_ty], cell_u32, false),
                vec![],
                false,
            ),
            mk_item(
                "cell_borrow",
                104,
                &interns,
                BodySemantic::Standard(StandardOperation::RefCellBorrow),
                mk_sig(vec![cell_u32_ref], guard_u32, false),
                vec![],
                false,
            ),
            mk_item(
                "guard_dg",
                105,
                &interns,
                BodySemantic::DropGlue {
                    ty: guard_u32,
                    loop_bound: mires_object::jir::semantic::DropGlueLoop::General,
                },
                mk_sig(vec![guard_u32], unit, false),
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
        funcs.insert(JsName::from("entry"), Ok(root_eb.finish()));
        funcs.insert(JsName::from("helper_cast"), Ok(eb.finish()));
        funcs.insert(JsName::from("cast_fn"), Ok(cb.finish()));
        let opts = Opts::for_profile(mires_object::opts::Profile::ReleaseSpeed);
        let drop_glue = DropGlueIndex::default();
        let heap = HeapPlan::default();
        let cx = ReprCx {
            opts: &opts,
            drop_glue: &drop_glue,
            heap: &heap,
        };
        let mut out = ReprOutcome::default();
        plan_and_commit(&table, &funcs, &live, &cx, true, &mut out);
        (
            out.committed_rcfree_types.contains(&rc_leaf),
            out.committed_rc_cell_types.contains(&cell_u32),
        )
    };

    assert_eq!(
        run(CastCase::PosZstMarkerTransmute),
        (true, true),
        "ZST-only marker struct transmute (NodeRef<Immut> -> NodeRef<Mut>) must preserve Rc and RefCell"
    );
    assert_eq!(
        run(CastCase::NegDiffNonZstField),
        (false, false),
        "struct transmute with differing non-ZST field (Box<Node> -> Box<u32>) MUST fail closed"
    );
    assert_eq!(
        run(CastCase::PosContainerPtrHoldingRcNode),
        (true, true),
        "container pointer cast holding matching Rc<Node> must NOT mass-disqualify inner RefCell/Rc inside Node"
    );
    assert_eq!(
        run(CastCase::NegDirectBoxCellTransmute),
        (true, false),
        "direct transmute Box<RefCell<u32>> -> Box<u32> MUST fail closed on RefCell<u32>"
    );
    assert_eq!(
        run(CastCase::NegInlineCellFieldTransmute),
        (true, false),
        "container cast touching inline non-indirected RefCell field MUST fail closed"
    );
    assert_eq!(
        run(CastCase::NegMismatchedBoxPayloadTransmute),
        (true, false),
        "container cast mismatching Box<RefCell<u32>> -> Box<u32> MUST fail closed"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "covers Task 2A Callback*/BoxNew + &WeakSet/&WeakMap and Task 2B v0-mangled/AllocShim alloc + OOM under RefCell/Mutex"
)]
fn refcell_callback_ctor_weak_collections_and_alloc_shims() {
    use mires_marker_abi::descriptor::{BindingRoot, Descriptor, JsOp, MemberRoot, ReturnKind};
    use mires_marker_abi::host::HostIntrinsic as H;
    use mires_object::item::{AllocShimBody, SynthesizedItem};
    use mires_object::jir::semantic::HostPayload;
    use mires_object::jir::types::{
        EnumBoundaryKind, EnumMeta, EnumTagLayout, StructBoundaryKind, StructCandidate, StructMeta,
        TransparentField, VariantDescriptor, WireEnumRepr,
    };

    let mut interns = Interns::new();
    let unit = TypeId(1);
    let u32_ty = TypeId(2);
    let bool_ty = TypeId(3);
    let cell_u32 = TypeId(4);
    let cell_ref = TypeId(5);
    let guard_u32 = TypeId(6);
    let jsval_ty = TypeId(7);
    let ref_jsval = TypeId(8);
    let weakset_wrap = TypeId(9); // #[repr(transparent)] struct WeakSet(JsValue)
    let ref_weakset = TypeId(10);
    let mutex_u32 = TypeId(11);
    let mutex_ref = TypeId(12);
    let mguard_u32 = TypeId(13);
    let lock_res_ty = TypeId(14);
    let poison_err_ty = TypeId(15);

    let s_cell = interns.intern_str("RefCell");
    let s_guard = interns.intern_str("RefMut");
    let s_mutex = interns.intern_str("Mutex");
    let s_poisoned = interns.intern_str("poisoned");
    let s_mguard = interns.intern_str("MutexGuard");
    let s_jsval = interns.intern_str("JsValue");
    let s_ws = interns.intern_str("WeakSetWrap");
    let _s_res = interns.intern_str("Result");
    let s_ok = interns.intern_str("Ok");
    let s_err = interns.intern_str("Err");
    let s_pe = interns.intern_str("PoisonError");
    let s_cb0 = interns.intern_str(H::Callback0.section_name());
    let s_cb_mut = interns.intern_str(H::CallbackMut.section_name());
    let s_cb_once = interns.intern_str(H::CallbackOnce.section_name());
    let s_cb_disp = interns.intern_str(H::CallbackDisposable.section_name());
    let s_box_new = interns.intern_str(H::BoxNew.section_name());
    let s_cb_scoped = interns.intern_str(H::CallbackScoped.section_name());
    let s_mangled_alloc = interns.intern_str("_RNvCs1234_4test___rust_alloc");
    let s_mangled_oom = interns.intern_str("_RNvCs1234_4test___rust_alloc_error_handler");
    let s_shim_empty = interns.intern_str("__rust_no_alloc_shim_is_unstable_v2");
    let s_shim_fwd = interns.intern_str("_RNvCs9999_4test___custom_fwd_alloc");

    let intern_desc = |interns: &mut Interns, d: Descriptor| {
        let enc = d.encode();
        let body = enc
            .strip_prefix(mires_marker_abi::descriptor::PREFIX)
            .expect("descriptor prefix");
        interns.intern_bytes(body.as_bytes())
    };
    let b_new_ws = intern_desc(
        &mut interns,
        Descriptor {
            op: JsOp::New {
                root: BindingRoot::Global,
                return_kind: ReturnKind::Plain,
                variadic: false,
            },
            name: "WeakSet".to_owned(),
            slots: BTreeMap::new(),
        },
    );
    let b_ws_add = intern_desc(
        &mut interns,
        Descriptor {
            op: JsOp::Method {
                root: MemberRoot::Argument,
                return_kind: ReturnKind::Plain,
                variadic: false,
            },
            name: "add".to_owned(),
            slots: BTreeMap::new(),
        },
    );
    let b_ws_has = intern_desc(
        &mut interns,
        Descriptor {
            op: JsOp::Method {
                root: MemberRoot::Argument,
                return_kind: ReturnKind::Plain,
                variadic: false,
            },
            name: "has".to_owned(),
            slots: BTreeMap::new(),
        },
    );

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
    interns
        .types
        .insert(mk_desc(3, TypeKind::Bool, 1, false, DropKind::None));
    interns.types.insert(mk_desc(
        4,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 201,
            },
            args: vec![u32_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_cell,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Index(0),
                    ty: u32_ty,
                    offset: 0,
                }]),
                meta: StructMeta {
                    candidate: StructCandidate::RefCell,
                    ..StructMeta::default()
                },
            },
        },
        8,
        true,
        DropKind::None,
    ));
    interns.types.insert(mk_desc(
        5,
        TypeKind::Reference {
            pointee: cell_u32,
            mutable: false,
        },
        4,
        false,
        DropKind::None,
    ));
    interns.types.insert(mk_desc(
        6,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 202,
            },
            args: vec![u32_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_guard,
                fields: IndexVec::new(),
                meta: StructMeta {
                    candidate: StructCandidate::RefCellRefMut,
                    ..StructMeta::default()
                },
            },
        },
        8,
        true,
        DropKind::Own,
    ));
    interns.types.insert(mk_desc(
        7,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 203,
            },
            args: vec![],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::Host,
            kind: AdtKind::Struct {
                name: s_jsval,
                fields: IndexVec::new(),
                meta: StructMeta {
                    boundary_kind: StructBoundaryKind::HostAny,
                    ..StructMeta::default()
                },
            },
        },
        4,
        false,
        DropKind::None,
    ));
    interns.types.insert(mk_desc(
        8,
        TypeKind::Reference {
            pointee: jsval_ty,
            mutable: false,
        },
        4,
        false,
        DropKind::None,
    ));
    let mut ws_desc = mk_desc(
        9,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 9,
                local_hash: 204,
            },
            args: vec![],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_ws,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Index(0),
                    ty: jsval_ty,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
        },
        4,
        false,
        DropKind::None,
    );
    ws_desc.js.peeled = jsval_ty;
    ws_desc.js.transparent = Some(TransparentField {
        field: FieldIdx(0),
        ty: jsval_ty,
    });
    interns.types.insert(ws_desc);
    interns.types.insert(mk_desc(
        10,
        TypeKind::Reference {
            pointee: weakset_wrap,
            mutable: false,
        },
        4,
        false,
        DropKind::None,
    ));
    interns.types.insert(mk_desc(
        11,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 211,
            },
            args: vec![u32_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_mutex,
                fields: IndexVec::from(vec![
                    FieldDescriptor {
                        key: FieldKey::Index(0),
                        ty: u32_ty,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: FieldKey::Name(s_poisoned),
                        ty: bool_ty,
                        offset: 4,
                    },
                ]),
                meta: StructMeta {
                    candidate: StructCandidate::Mutex,
                    ..StructMeta::default()
                },
            },
        },
        8,
        true,
        DropKind::None,
    ));
    interns.types.insert(mk_desc(
        12,
        TypeKind::Reference {
            pointee: mutex_u32,
            mutable: false,
        },
        4,
        false,
        DropKind::None,
    ));
    interns.types.insert(mk_desc(
        13,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 212,
            },
            args: vec![u32_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_mguard,
                fields: IndexVec::new(),
                meta: StructMeta {
                    candidate: StructCandidate::MutexGuard,
                    ..StructMeta::default()
                },
            },
        },
        8,
        true,
        DropKind::Own,
    ));
    interns.types.insert(mk_desc(
        15,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 213,
            },
            args: vec![mguard_u32],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_pe,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Index(0),
                    ty: mguard_u32,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
        },
        8,
        true,
        DropKind::Structural,
    ));
    let mut lr_desc = mk_desc(
        14,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 214,
            },
            args: vec![mguard_u32, poison_err_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Enum {
                variants: IndexVec::from(vec![
                    VariantDescriptor {
                        name: s_ok,
                        logical_discr: 0,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Index(0),
                            ty: mguard_u32,
                            offset: 4,
                        }]),
                    },
                    VariantDescriptor {
                        name: s_err,
                        logical_discr: 1,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Index(0),
                            ty: poison_err_ty,
                            offset: 4,
                        }]),
                    },
                ]),
                tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                result_ok_variant: Some(mires_object::jir::types::VariantIdx(0)),
                tag_key: None,
                meta: EnumMeta {
                    boundary_kind: EnumBoundaryKind::Result,
                    ..EnumMeta::default()
                },
            },
        },
        16,
        true,
        DropKind::Structural,
    );
    lr_desc.js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
    interns.types.insert(lr_desc);

    let d_cell_new = mk_direct_ref(&mut interns, "cell_new", 301);
    let d_cell_bm = mk_direct_ref(&mut interns, "cell_bm", 302);
    let d_guard_dg = mk_direct_ref(&mut interns, "guard_dg", 303);
    let d_mtx_new = mk_direct_ref(&mut interns, "mtx_new", 304);
    let d_mtx_lock = mk_direct_ref(&mut interns, "mtx_lock", 305);
    let d_mguard_dg = mk_direct_ref(&mut interns, "mguard_dg", 306);
    let d_hook_install = mk_direct_ref(&mut interns, "panic_hook_install", 307);

    #[derive(Clone, Copy)]
    enum OpCase {
        PosCallbackCtorsAndBoxNew,
        NegCallbackScoped,
        PosWeakSetNewtypeRefAddHas,
        PosMangledAllocAndOomRefCell,
        NegMangledAllocCustomAllocator,
        NegMangledOomWithCustomPanicHook,
        NegForwardAllocShim,
        NegMangledOomMutexPoison,
    }

    let run = |case: OpCase| -> bool {
        let use_mutex = matches!(case, OpCase::NegMangledOomMutexPoison);
        let default_alloc = !matches!(case, OpCase::NegMangledAllocCustomAllocator);
        let custom_hook = matches!(case, OpCase::NegMangledOomWithCustomPanicHook);

        let mut eb = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 9,
                    local_hash: 1,
                },
                instantiation: 0,
            },
            mk_sig(vec![jsval_ty], unit, false),
        );
        let key_arg = eb.param(jsval_ty, O);
        let bb0 = FuncBuilder::ENTRY;
        let zero = eb.op(
            bb0,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            u32_ty,
            O,
        );
        let raw_ws = eb.op(
            bb0,
            OpKind::Host {
                payload: HostPayload::Extern(b_new_ws),
                args: vec![],
            },
            jsval_ty,
            O,
        );
        let ws_val = eb.op(
            bb0,
            OpKind::Aggregate {
                ty: weakset_wrap,
                variant: 0,
                active_field: None,
                fields: vec![raw_ws],
            },
            weakset_wrap,
            O,
        );
        let ws_ref = eb.op(
            bb0,
            OpKind::BorrowView {
                root: Root::Value(ws_val),
                path: vec![],
                mutable: false,
            },
            ref_weakset,
            O,
        );
        let key_ref = eb.op(
            bb0,
            OpKind::BorrowView {
                root: Root::Value(key_arg),
                path: vec![],
                mutable: false,
            },
            ref_jsval,
            O,
        );
        if custom_hook {
            let _ = eb.op(
                bb0,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: d_hook_install.item,
                        link_name: d_hook_install.link_name,
                    },
                    args: vec![],
                    semantic: CallSemantic::Standard(StandardOperation::PanicHookInstall),
                    track_caller: CallerLocation::None,
                },
                unit,
                O,
            );
        }

        let guard_val = if use_mutex {
            let m = eb.op(
                bb0,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: d_mtx_new.item,
                        link_name: d_mtx_new.link_name,
                    },
                    args: vec![zero],
                    semantic: CallSemantic::Standard(StandardOperation::MutexNew),
                    track_caller: CallerLocation::None,
                },
                mutex_u32,
                O,
            );
            let mr = eb.op(
                bb0,
                OpKind::BorrowView {
                    root: Root::Value(m),
                    path: vec![],
                    mutable: false,
                },
                mutex_ref,
                O,
            );
            let lr = eb.op(
                bb0,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: d_mtx_lock.item,
                        link_name: d_mtx_lock.link_name,
                    },
                    args: vec![mr],
                    semantic: CallSemantic::Standard(StandardOperation::MutexLock),
                    track_caller: CallerLocation::None,
                },
                lock_res_ty,
                O,
            );
            eb.op(
                bb0,
                OpKind::Field {
                    base: lr,
                    variant: Some(0),
                    field: 0,
                },
                mguard_u32,
                O,
            )
        } else {
            let c = eb.op(
                bb0,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: d_cell_new.item,
                        link_name: d_cell_new.link_name,
                    },
                    args: vec![zero],
                    semantic: CallSemantic::Standard(StandardOperation::RefCellNew),
                    track_caller: CallerLocation::None,
                },
                cell_u32,
                O,
            );
            let cr = eb.op(
                bb0,
                OpKind::BorrowView {
                    root: Root::Value(c),
                    path: vec![],
                    mutable: false,
                },
                cell_ref,
                O,
            );
            eb.op(
                bb0,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: d_cell_bm.item,
                        link_name: d_cell_bm.link_name,
                    },
                    args: vec![cr],
                    semantic: CallSemantic::Standard(StandardOperation::RefCellBorrowMut),
                    track_caller: CallerLocation::None,
                },
                guard_u32,
                O,
            )
        };

        // Perform the tested op WHILE the exclusive borrow guard is live!
        match case {
            OpCase::PosCallbackCtorsAndBoxNew => {
                for sec in [s_cb0, s_cb_mut, s_cb_once, s_cb_disp, s_box_new] {
                    let _ = eb.op(
                        bb0,
                        OpKind::Host {
                            payload: HostPayload::Marker {
                                section: sec,
                                def: DefinitionId {
                                    crate_id: 2,
                                    local_hash: 400,
                                },
                                helpers: vec![],
                            },
                            args: vec![],
                        },
                        jsval_ty,
                        O,
                    );
                }
            }
            OpCase::NegCallbackScoped => {
                let _ = eb.op(
                    bb0,
                    OpKind::Host {
                        payload: HostPayload::Marker {
                            section: s_cb_scoped,
                            def: DefinitionId {
                                crate_id: 2,
                                local_hash: 401,
                            },
                            helpers: vec![],
                        },
                        args: vec![],
                    },
                    unit,
                    O,
                );
            }
            OpCase::PosWeakSetNewtypeRefAddHas => {
                let _ = eb.op(
                    bb0,
                    OpKind::Host {
                        payload: HostPayload::Extern(b_ws_add),
                        args: vec![ws_ref, key_ref],
                    },
                    jsval_ty,
                    O,
                );
                let _ = eb.op(
                    bb0,
                    OpKind::Host {
                        payload: HostPayload::Extern(b_ws_has),
                        args: vec![ws_ref, key_ref],
                    },
                    bool_ty,
                    O,
                );
            }
            OpCase::PosMangledAllocAndOomRefCell
            | OpCase::NegMangledAllocCustomAllocator
            | OpCase::NegMangledOomWithCustomPanicHook
            | OpCase::NegMangledOomMutexPoison => {
                for sym in [s_shim_empty, s_mangled_alloc, s_mangled_oom] {
                    let _ = eb.op(
                        bb0,
                        OpKind::Call {
                            callee: RCallee::Foreign {
                                definition: DefinitionId {
                                    crate_id: 2,
                                    local_hash: 990,
                                },
                                symbol: sym,
                            },
                            args: vec![],
                            semantic: CallSemantic::Ordinary,
                            track_caller: CallerLocation::None,
                        },
                        unit,
                        O,
                    );
                }
            }
            OpCase::NegForwardAllocShim => {
                let _ = eb.op(
                    bb0,
                    OpKind::Call {
                        callee: RCallee::Foreign {
                            definition: DefinitionId {
                                crate_id: 2,
                                local_hash: 991,
                            },
                            symbol: s_shim_fwd,
                        },
                        args: vec![],
                        semantic: CallSemantic::Ordinary,
                        track_caller: CallerLocation::None,
                    },
                    unit,
                    O,
                );
            }
        }

        let _ = eb.op(
            bb0,
            OpKind::Drop {
                root: Root::Value(guard_val),
                path: vec![],
                glue: DropGlue::Direct(if use_mutex { d_mguard_dg } else { d_guard_dg }),
            },
            unit,
            O,
        );
        eb.terminate(bb0, RTerm::Return(None));

        let mut items = vec![
            mk_item(
                "entry",
                1,
                &interns,
                BodySemantic::Ordinary,
                mk_sig(vec![jsval_ty], unit, false),
                if use_mutex {
                    vec!["mtx_new", "mtx_lock", "mguard_dg"]
                } else if custom_hook {
                    vec!["cell_new", "cell_bm", "guard_dg", "panic_hook_install"]
                } else {
                    vec!["cell_new", "cell_bm", "guard_dg"]
                },
                true,
            ),
            mk_item(
                "cell_new",
                301,
                &interns,
                BodySemantic::Standard(StandardOperation::RefCellNew),
                mk_sig(vec![u32_ty], cell_u32, false),
                vec![],
                false,
            ),
            mk_item(
                "cell_bm",
                302,
                &interns,
                BodySemantic::Standard(StandardOperation::RefCellBorrowMut),
                mk_sig(vec![cell_ref], guard_u32, false),
                vec![],
                false,
            ),
            mk_item(
                "guard_dg",
                303,
                &interns,
                BodySemantic::DropGlue {
                    ty: guard_u32,
                    loop_bound: mires_object::jir::semantic::DropGlueLoop::General,
                },
                mk_sig(vec![guard_u32], unit, false),
                vec![],
                false,
            ),
            mk_item(
                "mtx_new",
                304,
                &interns,
                BodySemantic::Standard(StandardOperation::MutexNew),
                mk_sig(vec![u32_ty], mutex_u32, false),
                vec![],
                false,
            ),
            mk_item(
                "mtx_lock",
                305,
                &interns,
                BodySemantic::Standard(StandardOperation::MutexLock),
                mk_sig(vec![mutex_ref], lock_res_ty, false),
                vec![],
                false,
            ),
            mk_item(
                "mguard_dg",
                306,
                &interns,
                BodySemantic::DropGlue {
                    ty: mguard_u32,
                    loop_bound: mires_object::jir::semantic::DropGlueLoop::General,
                },
                mk_sig(vec![mguard_u32], unit, false),
                vec![],
                false,
            ),
            mk_item(
                "panic_hook_install",
                307,
                &interns,
                BodySemantic::Standard(StandardOperation::PanicHookInstall),
                mk_sig(vec![], unit, false),
                vec![],
                false,
            ),
        ];
        // Add synthesized `ItemKind::Alloc` items for the shims (matching real rustc/mires objects).
        let mk_alloc_item = |name: &str, body: AllocShimBody| {
            let mut it = mk_item(
                name,
                390,
                &interns,
                BodySemantic::Ordinary,
                mk_sig(vec![], unit, false),
                vec![],
                false,
            );
            it.kind = mires_object::object::ItemKind::Alloc;
            it.synthesized = Some(SynthesizedItem::AllocShim {
                params: vec![],
                body,
            });
            it
        };
        items.push(mk_alloc_item(
            "__rust_no_alloc_shim_is_unstable_v2",
            AllocShimBody::Empty,
        ));
        items.push(mk_alloc_item(
            "_RNvCs1234_4test___rust_alloc",
            AllocShimBody::Runtime {
                member: "alloc".to_owned(),
                returns: true,
            },
        ));
        items.push(mk_alloc_item(
            "_RNvCs1234_4test___rust_alloc_error_handler",
            AllocShimBody::Runtime {
                member: "alloc_error".to_owned(),
                returns: false,
            },
        ));
        items.push(mk_alloc_item(
            "_RNvCs9999_4test___custom_fwd_alloc",
            AllocShimBody::Forward {
                callee: JsName::from("user_custom_alloc"),
                returns: true,
            },
        ));

        let mut table = BTreeMap::new();
        let mut live = BTreeSet::new();
        for item in items {
            live.insert(item.name.clone());
            table.insert(item.name.clone(), item);
        }
        let mut funcs: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::new();
        funcs.insert(JsName::from("entry"), Ok(eb.finish()));

        let opts = Opts::for_profile(mires_object::opts::Profile::ReleaseSpeed);
        let drop_glue = DropGlueIndex::default();
        let heap = HeapPlan::default();
        let cx = ReprCx {
            opts: &opts,
            drop_glue: &drop_glue,
            heap: &heap,
        };
        let mut out = ReprOutcome::default();
        plan_and_commit(&table, &funcs, &live, &cx, default_alloc, &mut out);
        out.committed_rc_cell_types
            .contains(if use_mutex { &mutex_u32 } else { &cell_u32 })
    };

    assert!(
        run(OpCase::PosCallbackCtorsAndBoxNew),
        "Callback0/CallbackMut/CallbackOnce/CallbackDisposable/BoxNew construction while RefCell borrowed must commit"
    );
    assert!(
        !run(OpCase::NegCallbackScoped),
        "CallbackScoped synchronously invokes user scope closure and MUST fail closed"
    );
    assert!(
        run(OpCase::PosWeakSetNewtypeRefAddHas),
        "&WeakSet(JsValue) .add/.has while RefCell borrowed must commit"
    );
    assert!(
        run(OpCase::PosMangledAllocAndOomRefCell),
        "v0-mangled __rust_alloc + __rust_alloc_error_handler + Empty AllocShim under Global + !custom_panic_hook must commit RefCell"
    );
    assert!(
        !run(OpCase::NegMangledAllocCustomAllocator),
        "custom allocator (!default_allocator) MUST fail closed on __rust_alloc"
    );
    assert!(
        !run(OpCase::NegMangledOomWithCustomPanicHook),
        "custom panic hook MUST fail closed on __rust_alloc_error_handler"
    );
    assert!(
        !run(OpCase::NegForwardAllocShim),
        "AllocShimBody::Forward MUST fail closed"
    );
    assert!(
        !run(OpCase::NegMangledOomMutexPoison),
        "SOUNDNESS: __rust_alloc_error_handler may throw and MUST fail closed on Mutex (unwind poisoning)"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "covers Task 2C bounded RootTokenState::Set (2-branch, 4-branch, CellStore overwrite, 5-branch overflow, and co-live adversarial merge)"
)]
fn refcell_bounded_multi_branch_guard_token_set() {
    use mires_jir_ssa::repr::SwitchCase;
    use mires_object::jir::types::{StructCandidate, StructMeta};

    let mut interns = Interns::new();
    let unit = TypeId(1);
    let u32_ty = TypeId(2);
    let cell_u32 = TypeId(3);
    let cell_ref = TypeId(4);
    let guard_u32 = TypeId(5);
    let s_cell = interns.intern_str("RefCell");
    let s_guard = interns.intern_str("Ref");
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
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 501,
            },
            args: vec![u32_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_cell,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Index(0),
                    ty: u32_ty,
                    offset: 0,
                }]),
                meta: StructMeta {
                    candidate: StructCandidate::RefCell,
                    ..StructMeta::default()
                },
            },
        },
        8,
        true,
        DropKind::None,
    ));
    interns.types.insert(mk_desc(
        4,
        TypeKind::Reference {
            pointee: cell_u32,
            mutable: false,
        },
        4,
        false,
        DropKind::None,
    ));
    interns.types.insert(mk_desc(
        5,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 502,
            },
            args: vec![u32_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_guard,
                fields: IndexVec::new(),
                meta: StructMeta {
                    candidate: StructCandidate::RefCellRef,
                    ..StructMeta::default()
                },
            },
        },
        8,
        true,
        DropKind::Own,
    ));

    let d_new = mk_direct_ref(&mut interns, "cell_new", 511);
    let d_borrow = mk_direct_ref(&mut interns, "cell_borrow", 512);
    let d_dg = mk_direct_ref(&mut interns, "guard_dg", 513);

    // Build `n_branches` mutually-exclusive branches each calling `cell.borrow()` and storing into
    // a shared `CellId` slot, joining at `bb_join`, dropping the guard from the slot, then
    // overwriting the slot with a fresh borrow and dropping it too.
    let run_branches = |n_branches: usize, co_live_attack: bool| -> bool {
        let mut eb = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 9,
                    local_hash: 1,
                },
                instantiation: 0,
            },
            mk_sig(vec![u32_ty], unit, false),
        );
        let discr = eb.param(u32_ty, O);
        let bb0 = FuncBuilder::ENTRY;
        let slot = eb.cell(guard_u32, false, O);
        let zero = eb.op(
            bb0,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            u32_ty,
            O,
        );
        let c = eb.op(
            bb0,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: d_new.item,
                    link_name: d_new.link_name,
                },
                args: vec![zero],
                semantic: CallSemantic::Standard(StandardOperation::RefCellNew),
                track_caller: CallerLocation::None,
            },
            cell_u32,
            O,
        );
        let cr = eb.op(
            bb0,
            OpKind::BorrowView {
                root: Root::Value(c),
                path: vec![],
                mutable: false,
            },
            cell_ref,
            O,
        );
        let bb_join = eb.block();

        if co_live_attack {
            // Acquire g1 and g2 SIMULTANEOUSLY (both shared borrows), then branch-select into
            // `slot` and drop ONLY `slot` (leaking the unselected guard!). Must fail closed!
            let g1 = eb.op(
                bb0,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: d_borrow.item,
                        link_name: d_borrow.link_name,
                    },
                    args: vec![cr],
                    semantic: CallSemantic::Standard(StandardOperation::RefCellBorrow),
                    track_caller: CallerLocation::None,
                },
                guard_u32,
                O,
            );
            let g2 = eb.op(
                bb0,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: d_borrow.item,
                        link_name: d_borrow.link_name,
                    },
                    args: vec![cr],
                    semantic: CallSemantic::Standard(StandardOperation::RefCellBorrow),
                    track_caller: CallerLocation::None,
                },
                guard_u32,
                O,
            );
            let b1 = eb.block();
            let b2 = eb.block();
            eb.terminate(
                bb0,
                RTerm::Switch {
                    scrut: discr,
                    scrut_ty: u32_ty,
                    cases: vec![SwitchCase {
                        value: 0,
                        target: BlockTarget {
                            block: b1,
                            args: vec![],
                        },
                    }],
                    default: BlockTarget {
                        block: b2,
                        args: vec![],
                    },
                },
            );
            let _ = eb.op(b1, OpKind::CellStore { cell: slot, v: g1 }, unit, O);
            eb.terminate(
                b1,
                RTerm::Goto(BlockTarget {
                    block: bb_join,
                    args: vec![],
                }),
            );
            let _ = eb.op(b2, OpKind::CellStore { cell: slot, v: g2 }, unit, O);
            eb.terminate(
                b2,
                RTerm::Goto(BlockTarget {
                    block: bb_join,
                    args: vec![],
                }),
            );
            let _ = eb.op(
                bb_join,
                OpKind::Drop {
                    root: Root::Cell(slot),
                    path: vec![],
                    glue: DropGlue::Direct(d_dg),
                },
                unit,
                O,
            );
            eb.terminate(bb_join, RTerm::Return(None));
        } else {
            let mut bbs = Vec::with_capacity(n_branches);
            for _ in 0..n_branches {
                bbs.push(eb.block());
            }
            let mut cases = Vec::new();
            for (i, &bb) in bbs.iter().enumerate().take(n_branches - 1) {
                cases.push(SwitchCase {
                    value: i as u128,
                    target: BlockTarget {
                        block: bb,
                        args: vec![],
                    },
                });
            }
            eb.terminate(
                bb0,
                RTerm::Switch {
                    scrut: discr,
                    scrut_ty: u32_ty,
                    cases,
                    default: BlockTarget {
                        block: *bbs.last().unwrap(),
                        args: vec![],
                    },
                },
            );
            for &bb in &bbs {
                let g = eb.op(
                    bb,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: d_borrow.item,
                            link_name: d_borrow.link_name,
                        },
                        args: vec![cr],
                        semantic: CallSemantic::Standard(StandardOperation::RefCellBorrow),
                        track_caller: CallerLocation::None,
                    },
                    guard_u32,
                    O,
                );
                let _ = eb.op(bb, OpKind::CellStore { cell: slot, v: g }, unit, O);
                eb.terminate(
                    bb,
                    RTerm::Goto(BlockTarget {
                        block: bb_join,
                        args: vec![],
                    }),
                );
            }
            // Drop merged guard set, then overwrite `slot` via CellStore with a fresh borrow and drop it.
            let _ = eb.op(
                bb_join,
                OpKind::Drop {
                    root: Root::Cell(slot),
                    path: vec![],
                    glue: DropGlue::Direct(d_dg),
                },
                unit,
                O,
            );
            let g_after = eb.op(
                bb_join,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: d_borrow.item,
                        link_name: d_borrow.link_name,
                    },
                    args: vec![cr],
                    semantic: CallSemantic::Standard(StandardOperation::RefCellBorrow),
                    track_caller: CallerLocation::None,
                },
                guard_u32,
                O,
            );
            let _ = eb.op(
                bb_join,
                OpKind::CellStore {
                    cell: slot,
                    v: g_after,
                },
                unit,
                O,
            );
            let _ = eb.op(
                bb_join,
                OpKind::Drop {
                    root: Root::Cell(slot),
                    path: vec![],
                    glue: DropGlue::Direct(d_dg),
                },
                unit,
                O,
            );
            eb.terminate(bb_join, RTerm::Return(None));
        }

        let items = vec![
            mk_item(
                "entry",
                1,
                &interns,
                BodySemantic::Ordinary,
                mk_sig(vec![u32_ty], unit, false),
                vec!["cell_new", "cell_borrow", "guard_dg"],
                true,
            ),
            mk_item(
                "cell_new",
                511,
                &interns,
                BodySemantic::Standard(StandardOperation::RefCellNew),
                mk_sig(vec![u32_ty], cell_u32, false),
                vec![],
                false,
            ),
            mk_item(
                "cell_borrow",
                512,
                &interns,
                BodySemantic::Standard(StandardOperation::RefCellBorrow),
                mk_sig(vec![cell_ref], guard_u32, false),
                vec![],
                false,
            ),
            mk_item(
                "guard_dg",
                513,
                &interns,
                BodySemantic::DropGlue {
                    ty: guard_u32,
                    loop_bound: mires_object::jir::semantic::DropGlueLoop::General,
                },
                mk_sig(vec![guard_u32], unit, false),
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
        funcs.insert(JsName::from("entry"), Ok(eb.finish()));

        let opts = Opts::for_profile(mires_object::opts::Profile::ReleaseSpeed);
        let drop_glue = DropGlueIndex::default();
        let heap = HeapPlan::default();
        let cx = ReprCx {
            opts: &opts,
            drop_glue: &drop_glue,
            heap: &heap,
        };
        let mut out = ReprOutcome::default();
        plan_and_commit(&table, &funcs, &live, &cx, true, &mut out);
        out.committed_rc_cell_types.contains(&cell_u32)
    };

    assert!(
        run_branches(2, false),
        "2-branch merged guard tokens (drop + CellStore overwrite) must commit RefCell"
    );
    assert!(
        run_branches(4, false),
        "4-branch merged guard tokens (within MAX_EXACT=4) must commit RefCell"
    );
    assert!(
        !run_branches(5, false),
        "5-branch merge overflows MAX_EXACT=4 to Ambiguous and MUST fail closed"
    );
    assert!(
        !run_branches(2, true),
        "SOUNDNESS: co-live guards merged into one slot then dropped MUST fail closed"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "covers Task 3A Rc<[Rc<dyn LayoutConstraint>]> + Rc<LayoutItem> (with Rc::as_ptr) drop-freeness positive + fail-closed negative"
)]
fn rc_slice_of_rc_dyn_and_layout_item_as_ptr_drop_free() {
    use crate::analysis::heap::native_rc::NativeRcPlan;
    use crate::analysis::heap::{HeapPlanExt, RawAllocReach};
    use mires_object::jir::types::{
        EnumBoundaryKind, EnumMeta, EnumTagLayout, StructCandidate, StructMeta, VariantDescriptor,
        WireEnumRepr,
    };

    let mut interns = Interns::new();
    let unit = TypeId(1);
    let bool_ty = TypeId(2);
    let dyn_clean = TypeId(3);
    let dyn_drop = TypeId(4);
    let rc_dyn_clean = TypeId(5);
    let rc_dyn_drop = TypeId(6);
    let slice_rc_dyn_clean = TypeId(7);
    let slice_rc_dyn_drop = TypeId(8);
    let rc_slice_clean = TypeId(9);
    let rc_slice_clean_ref = TypeId(10);
    let rc_slice_drop = TypeId(11);
    let rc_slice_drop_ref = TypeId(12);
    let opt_rc_slice_clean = TypeId(13);
    let opt_rc_slice_drop = TypeId(14);
    let layout_clean = TypeId(15);
    let layout_drop = TypeId(16);
    let rc_layout_clean = TypeId(17);
    let rc_layout_clean_ref = TypeId(18);
    let ptr_layout_clean = TypeId(19);
    let rc_layout_drop = TypeId(20);
    let rc_layout_drop_ref = TypeId(21);
    let ptr_layout_drop = TypeId(22);

    let s_rc = interns.intern_str("Rc");
    let _s_opt = interns.intern_str("Option");
    let s_none = interns.intern_str("None");
    let s_some = interns.intern_str("Some");
    let s_item = interns.intern_str("LayoutItem");
    let f_c = FieldKey::Name(interns.intern_str("constraints"));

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
    let def_trait = DefinitionId {
        crate_id: 9,
        local_hash: 600,
    };
    for (id, principal) in [(3u128, Some(def_trait)), (4u128, None)] {
        let mut d = mk_unsized_desc(
            id,
            TypeKind::Dynamic {
                principal,
                auto: vec![],
            },
            DropKind::Own,
        );
        d.js.is_indirect = true;
        interns.types.insert(d);
    }
    let mk_rc = |id: u128, payload: TypeId, size: u64| {
        mk_desc(
            id,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 700,
                },
                args: vec![payload],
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
            size,
            true,
            DropKind::Own,
        )
    };
    interns.types.insert(mk_rc(5, dyn_clean, 8));
    interns.types.insert(mk_rc(6, dyn_drop, 8));
    interns.types.insert(mk_unsized_desc(
        7,
        TypeKind::Slice(rc_dyn_clean),
        DropKind::Structural,
    ));
    interns.types.insert(mk_unsized_desc(
        8,
        TypeKind::Slice(rc_dyn_drop),
        DropKind::Structural,
    ));
    interns.types.insert(mk_rc(9, slice_rc_dyn_clean, 8));
    interns.types.insert(mk_desc(
        10,
        TypeKind::Reference {
            pointee: rc_slice_clean,
            mutable: false,
        },
        4,
        false,
        DropKind::None,
    ));
    interns.types.insert(mk_rc(11, slice_rc_dyn_drop, 8));
    interns.types.insert(mk_desc(
        12,
        TypeKind::Reference {
            pointee: rc_slice_drop,
            mutable: false,
        },
        4,
        false,
        DropKind::None,
    ));
    let mk_opt = |id: u128, inner: TypeId| {
        let mut d = mk_desc(
            id,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 701,
                },
                args: vec![inner],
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
                                ty: inner,
                                offset: 4,
                            }]),
                        },
                    ]),
                    tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                    result_ok_variant: None,
                    tag_key: None,
                    meta: EnumMeta {
                        boundary_kind: EnumBoundaryKind::Option,
                        ..EnumMeta::default()
                    },
                },
            },
            12,
            true,
            DropKind::Structural,
        );
        d.js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
        d
    };
    interns.types.insert(mk_opt(13, rc_slice_clean));
    interns.types.insert(mk_opt(14, rc_slice_drop));
    for (id, opt_ty, hash) in [
        (15u128, opt_rc_slice_clean, 710u64),
        (16u128, opt_rc_slice_drop, 711u64),
    ] {
        interns.types.insert(mk_desc(
            id,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 9,
                    local_hash: hash,
                },
                args: vec![],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_item,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: f_c,
                        ty: opt_ty,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            12,
            true,
            DropKind::Structural,
        ));
    }
    interns.types.insert(mk_rc(17, layout_clean, 4));
    interns.types.insert(mk_desc(
        18,
        TypeKind::Reference {
            pointee: rc_layout_clean,
            mutable: false,
        },
        4,
        false,
        DropKind::None,
    ));
    interns.types.insert(mk_desc(
        19,
        TypeKind::RawPointer {
            pointee: layout_clean,
            mutable: false,
        },
        4,
        false,
        DropKind::None,
    ));
    interns.types.insert(mk_rc(20, layout_drop, 4));
    interns.types.insert(mk_desc(
        21,
        TypeKind::Reference {
            pointee: rc_layout_drop,
            mutable: false,
        },
        4,
        false,
        DropKind::None,
    ));
    interns.types.insert(mk_desc(
        22,
        TypeKind::RawPointer {
            pointee: layout_drop,
            mutable: false,
        },
        4,
        false,
        DropKind::None,
    ));

    // 1. Direct `payload_is_drop_free` check even when `Rc<dyn LayoutConstraint>` is `NativeRc`
    //    (not in `active_rcfree`) AND `non_rc_raw_alloc_reachable == true`.
    let mut heap = HeapPlan::default()
        .with_raw_alloc_reach(RawAllocReach::General)
        .with_native_rc(true);
    let nrc = NativeRcPlan {
        raw_map_handles: crate::analysis::heap::TrackedSet::empty(),
        count_observed_handles: crate::analysis::heap::TrackedSet::empty(),
    };
    heap.set_ext(HeapPlanExt {
        noop_drop_dyn_tys: BTreeSet::from([dyn_clean]),
        native_rc: nrc,
        ..HeapPlanExt::default()
    });
    let empty_rc = BTreeSet::new();
    let empty_native = BTreeSet::new();
    assert!(
        payload_is_drop_free(
            &interns.types,
            slice_rc_dyn_clean,
            &empty_rc,
            &empty_native,
            true,
            &heap
        ),
        "[Rc<dyn_clean>] must be drop-free when Rc<dyn_clean> is NativeRc and dyn_clean is CHA noop-drop"
    );
    assert!(
        !payload_is_drop_free(
            &interns.types,
            slice_rc_dyn_drop,
            &empty_rc,
            &empty_native,
            true,
            &heap
        ),
        "[Rc<dyn_drop>] with observable dyn drop MUST fail closed"
    );

    // 2. End-to-end `plan_and_commit`: `Rc<[Rc<dyn_clean>]>` AND `Rc<LayoutItem>` (with `Rc::as_ptr`)
    //    both commit to `rcfree`, while droppable `Rc<[Rc<dyn_drop>]>` / `Rc<LayoutItemDrop>` decline!
    let d_sc_clone = mk_direct_ref(&mut interns, "rc_sc_clone", 720);
    let d_sd_clone = mk_direct_ref(&mut interns, "rc_sd_clone", 721);
    let d_lc_clone = mk_direct_ref(&mut interns, "rc_lc_clone", 722);
    let d_lc_as_ptr = mk_direct_ref(&mut interns, "rc_lc_as_ptr", 723);
    let d_ld_clone = mk_direct_ref(&mut interns, "rc_ld_clone", 724);
    let d_ld_as_ptr = mk_direct_ref(&mut interns, "rc_ld_as_ptr", 725);
    let d_helper = mk_direct_ref(&mut interns, "helper_layout", 726);

    let mut eb = FuncBuilder::new(
        ItemId {
            definition: DefinitionId {
                crate_id: 9,
                local_hash: 1,
            },
            instantiation: 0,
        },
        mk_sig(vec![], unit, false),
    );
    let _ = eb.op(
        FuncBuilder::ENTRY,
        OpKind::Const(ConstTree::Global {
            target: mires_object::jir::semantic::GlobalReference::Function(d_helper),
            offset: 0,
        }),
        unit,
        O,
    );
    eb.terminate(FuncBuilder::ENTRY, RTerm::Return(None));

    let mut hb = FuncBuilder::new(
        d_helper.item,
        mk_sig(
            vec![
                rc_slice_clean_ref,
                rc_slice_drop_ref,
                rc_layout_clean_ref,
                rc_layout_drop_ref,
            ],
            unit,
            false,
        ),
    );
    let h0 = FuncBuilder::ENTRY;
    let p_sc = hb.param(rc_slice_clean_ref, O);
    let p_sd = hb.param(rc_slice_drop_ref, O);
    let p_lc = hb.param(rc_layout_clean_ref, O);
    let p_ld = hb.param(rc_layout_drop_ref, O);
    let _ = hb.op(
        h0,
        OpKind::Call {
            callee: RCallee::Direct {
                item: d_sc_clone.item,
                link_name: d_sc_clone.link_name,
            },
            args: vec![p_sc],
            semantic: CallSemantic::Standard(StandardOperation::RcClone),
            track_caller: CallerLocation::None,
        },
        rc_slice_clean,
        O,
    );
    let _ = hb.op(
        h0,
        OpKind::Call {
            callee: RCallee::Direct {
                item: d_sd_clone.item,
                link_name: d_sd_clone.link_name,
            },
            args: vec![p_sd],
            semantic: CallSemantic::Standard(StandardOperation::RcClone),
            track_caller: CallerLocation::None,
        },
        rc_slice_drop,
        O,
    );
    let _ = hb.op(
        h0,
        OpKind::Call {
            callee: RCallee::Direct {
                item: d_lc_clone.item,
                link_name: d_lc_clone.link_name,
            },
            args: vec![p_lc],
            semantic: CallSemantic::Standard(StandardOperation::RcClone),
            track_caller: CallerLocation::None,
        },
        rc_layout_clean,
        O,
    );
    let lc_ptr = hb.op(
        h0,
        OpKind::Call {
            callee: RCallee::Direct {
                item: d_lc_as_ptr.item,
                link_name: d_lc_as_ptr.link_name,
            },
            args: vec![p_lc],
            semantic: CallSemantic::Standard(StandardOperation::NativeRcAsPtr),
            track_caller: CallerLocation::None,
        },
        ptr_layout_clean,
        O,
    );
    let _ = hb.op(
        h0,
        OpKind::Binary {
            op: mires_object::jir::semantic::BinaryOp::Eq,
            l: lc_ptr,
            r: lc_ptr,
            ty: ptr_layout_clean,
        },
        bool_ty,
        O,
    );
    let _ = hb.op(
        h0,
        OpKind::Call {
            callee: RCallee::Direct {
                item: d_ld_clone.item,
                link_name: d_ld_clone.link_name,
            },
            args: vec![p_ld],
            semantic: CallSemantic::Standard(StandardOperation::RcClone),
            track_caller: CallerLocation::None,
        },
        rc_layout_drop,
        O,
    );
    let ld_ptr = hb.op(
        h0,
        OpKind::Call {
            callee: RCallee::Direct {
                item: d_ld_as_ptr.item,
                link_name: d_ld_as_ptr.link_name,
            },
            args: vec![p_ld],
            semantic: CallSemantic::Standard(StandardOperation::NativeRcAsPtr),
            track_caller: CallerLocation::None,
        },
        ptr_layout_drop,
        O,
    );
    let _ = hb.op(
        h0,
        OpKind::Binary {
            op: mires_object::jir::semantic::BinaryOp::Eq,
            l: ld_ptr,
            r: ld_ptr,
            ty: ptr_layout_drop,
        },
        bool_ty,
        O,
    );
    hb.terminate(h0, RTerm::Return(None));

    let items = vec![
        mk_item(
            "entry",
            1,
            &interns,
            BodySemantic::Ordinary,
            mk_sig(vec![], unit, false),
            vec!["helper_layout"],
            true,
        ),
        mk_item(
            "helper_layout",
            726,
            &interns,
            BodySemantic::Ordinary,
            mk_sig(
                vec![
                    rc_slice_clean_ref,
                    rc_slice_drop_ref,
                    rc_layout_clean_ref,
                    rc_layout_drop_ref,
                ],
                unit,
                false,
            ),
            vec![
                "rc_sc_clone",
                "rc_sd_clone",
                "rc_lc_clone",
                "rc_lc_as_ptr",
                "rc_ld_clone",
                "rc_ld_as_ptr",
            ],
            false,
        ),
        mk_item(
            "rc_sc_clone",
            720,
            &interns,
            BodySemantic::Standard(StandardOperation::RcClone),
            mk_sig(vec![rc_slice_clean_ref], rc_slice_clean, false),
            vec![],
            false,
        ),
        mk_item(
            "rc_sd_clone",
            721,
            &interns,
            BodySemantic::Standard(StandardOperation::RcClone),
            mk_sig(vec![rc_slice_drop_ref], rc_slice_drop, false),
            vec![],
            false,
        ),
        mk_item(
            "rc_lc_clone",
            722,
            &interns,
            BodySemantic::Standard(StandardOperation::RcClone),
            mk_sig(vec![rc_layout_clean_ref], rc_layout_clean, false),
            vec![],
            false,
        ),
        mk_item(
            "rc_lc_as_ptr",
            723,
            &interns,
            BodySemantic::Standard(StandardOperation::NativeRcAsPtr),
            mk_sig(vec![rc_layout_clean_ref], ptr_layout_clean, false),
            vec![],
            false,
        ),
        mk_item(
            "rc_ld_clone",
            724,
            &interns,
            BodySemantic::Standard(StandardOperation::RcClone),
            mk_sig(vec![rc_layout_drop_ref], rc_layout_drop, false),
            vec![],
            false,
        ),
        mk_item(
            "rc_ld_as_ptr",
            725,
            &interns,
            BodySemantic::Standard(StandardOperation::NativeRcAsPtr),
            mk_sig(vec![rc_layout_drop_ref], ptr_layout_drop, false),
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
    funcs.insert(JsName::from("entry"), Ok(eb.finish()));
    funcs.insert(JsName::from("helper_layout"), Ok(hb.finish()));

    let opts = Opts::for_profile(mires_object::opts::Profile::ReleaseSpeed);
    let drop_glue = DropGlueIndex::default();
    let cx = ReprCx {
        opts: &opts,
        drop_glue: &drop_glue,
        heap: &heap,
    };
    let mut out = ReprOutcome::default();
    plan_and_commit(&table, &funcs, &live, &cx, true, &mut out);

    assert!(
        out.committed_rcfree_types.contains(&rc_slice_clean),
        "Rc<[Rc<dyn_clean>]> must commit to rcfree"
    );
    assert!(
        out.committed_rcfree_types.contains(&rc_layout_clean),
        "Rc<LayoutItem> containing Option<Rc<[Rc<dyn_clean>]>> with Rc::as_ptr must commit to rcfree"
    );
    assert!(
        !out.committed_rcfree_types.contains(&rc_slice_drop),
        "Rc<[Rc<dyn_drop>]> with droppable dyn MUST stay declined"
    );
    assert!(
        !out.committed_rcfree_types.contains(&rc_layout_drop),
        "Rc<LayoutItemDrop> containing droppable dyn MUST stay declined"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "covers Task 3B Invoke forwarding wrappers for Rc<str> From<&str>/From<String>/ptr_eq and Task 3C Rc<[T]> ptr_eq bounds + extended PartialEq shortcut"
)]
fn rc_str_invoke_wrappers_shortcut_and_slice_ptr_eq_bounds() {
    use mires_jir_ssa::repr::{CallLikeThrowingOpKind, Proj, SwitchCase, ValueId};
    use mires_object::jir::semantic::DirectItemRef;
    use mires_object::jir::types::{StructBoundaryKind, StructCandidate, StructMeta};

    let mut interns = Interns::new();
    let unit = TypeId(1);
    let bool_ty = TypeId(2);
    let u8_ty = TypeId(3);
    let u16_ty = TypeId(4);
    let u32_ty = TypeId(5);
    let str_ty = TypeId(6);
    let ref_str = TypeId(7);
    let string_ty = TypeId(8);
    let rc_str = TypeId(9);
    let rc_str_ref = TypeId(10);
    let slice_u8 = TypeId(11);
    let ref_slice_u8 = TypeId(12);
    let holder_str = TypeId(13); // struct Holder { name: Rc<str> }
    let ref_holder_str = TypeId(14);
    let slice_zst = TypeId(15);
    let rc_slice_zst = TypeId(16);
    let rc_slice_zst_ref = TypeId(17);
    let slice_u16 = TypeId(18);
    let rc_slice_u16 = TypeId(19);
    let rc_slice_u16_ref = TypeId(20);
    let slice_u32 = TypeId(21);
    let rc_slice_u32 = TypeId(22);
    let rc_slice_u32_ref = TypeId(23);
    let box_slice_u32 = TypeId(24);

    let s_rc = interns.intern_str("Rc");
    let s_str_adt = interns.intern_str("String");
    let s_box = interns.intern_str("Box");
    let s_holder = interns.intern_str("Holder");
    let s_u8_eq_path = interns.intern_str("core::slice::cmp::<impl PartialEq<[u8]> for [u8]>::eq");
    let f_name = FieldKey::Name(interns.intern_str("name"));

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
            width: IntWidth::W8,
        },
        1,
        false,
        DropKind::None,
    ));
    interns.types.insert(mk_desc(
        4,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W16,
        },
        2,
        false,
        DropKind::None,
    ));
    interns.types.insert(mk_desc(
        5,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        4,
        false,
        DropKind::None,
    ));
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
                crate_id: 2,
                local_hash: 800,
            },
            args: vec![],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_str_adt,
                fields: IndexVec::new(),
                meta: StructMeta {
                    candidate: StructCandidate::String,
                    boundary_kind: StructBoundaryKind::String,
                    ..StructMeta::default()
                },
            },
        },
        12,
        true,
        DropKind::Own,
    ));
    let mk_rc = |id: u128, payload: TypeId| {
        mk_desc(
            id,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 801,
                },
                args: vec![payload],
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
            8,
            true,
            DropKind::Own,
        )
    };
    interns.types.insert(mk_rc(9, str_ty));
    interns.types.insert(mk_desc(
        10,
        TypeKind::Reference {
            pointee: rc_str,
            mutable: false,
        },
        4,
        false,
        DropKind::None,
    ));
    interns
        .types
        .insert(mk_unsized_desc(11, TypeKind::Slice(u8_ty), DropKind::None));
    interns.types.insert(mk_desc(
        12,
        TypeKind::Reference {
            pointee: slice_u8,
            mutable: false,
        },
        8,
        false,
        DropKind::None,
    ));
    interns.types.insert(mk_desc(
        13,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 9,
                local_hash: 802,
            },
            args: vec![],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_holder,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: f_name,
                    ty: rc_str,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
        },
        8,
        true,
        DropKind::Structural,
    ));
    interns.types.insert(mk_desc(
        14,
        TypeKind::Reference {
            pointee: holder_str,
            mutable: false,
        },
        4,
        false,
        DropKind::None,
    ));
    interns
        .types
        .insert(mk_unsized_desc(15, TypeKind::Slice(unit), DropKind::None));
    interns.types.insert(mk_rc(16, slice_zst));
    interns.types.insert(mk_desc(
        17,
        TypeKind::Reference {
            pointee: rc_slice_zst,
            mutable: false,
        },
        4,
        false,
        DropKind::None,
    ));
    interns
        .types
        .insert(mk_unsized_desc(18, TypeKind::Slice(u16_ty), DropKind::None));
    interns.types.insert(mk_rc(19, slice_u16));
    interns.types.insert(mk_desc(
        20,
        TypeKind::Reference {
            pointee: rc_slice_u16,
            mutable: false,
        },
        4,
        false,
        DropKind::None,
    ));
    interns
        .types
        .insert(mk_unsized_desc(21, TypeKind::Slice(u32_ty), DropKind::None));
    interns.types.insert(mk_rc(22, slice_u32));
    interns.types.insert(mk_desc(
        23,
        TypeKind::Reference {
            pointee: rc_slice_u32,
            mutable: false,
        },
        4,
        false,
        DropKind::None,
    ));
    interns.types.insert(mk_desc(
        24,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 803,
            },
            args: vec![slice_u32],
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
        8,
        true,
        DropKind::Own,
    ));

    let d_from_str_hook = mk_direct_ref(&mut interns, "mires_rc_from_str", 810);
    let d_from_string_hook = mk_direct_ref(&mut interns, "mires_rc_from_string", 811);
    let d_from_str_wrap = mk_direct_ref(&mut interns, "into_rc_str_wrap", 812);
    let d_from_string_wrap = mk_direct_ref(&mut interns, "into_rc_string_wrap", 813);
    let d_ptr_eq_hook = mk_direct_ref(&mut interns, "mires_rc_ptr_eq_str", 814);
    let d_ptr_eq_wrap = mk_direct_ref(&mut interns, "rc_ptr_eq_global_str", 815);
    let d_rc_str_deref = mk_direct_ref(&mut interns, "rc_str_deref", 816);
    let d_u8_eq = mk_direct_ref(&mut interns, "slice_u8_eq", 817);
    let d_holder_eq = mk_direct_ref(&mut interns, "holder_eq", 818);
    let d_zst_peq = mk_direct_ref(&mut interns, "rc_zst_slice_peq", 819);
    let d_u16_peq = mk_direct_ref(&mut interns, "rc_u16_slice_peq", 820);
    let d_u32_peq = mk_direct_ref(&mut interns, "rc_u32_slice_peq", 821);
    let d_u32_from_box = mk_direct_ref(&mut interns, "rc_u32_from_box", 822);
    let d_helper_str = mk_direct_ref(&mut interns, "helper_str", 823);

    // Helper building a 3-block `panic = "unwind"` `Invoke` forwarding wrapper.
    let mk_invoke_forwarder = |item_ref: DirectItemRef,
                               callee_ref: DirectItemRef,
                               args_ty: Vec<TypeId>,
                               ret_ty: TypeId,
                               sem: CallSemantic| {
        let mut fb = FuncBuilder::new(item_ref.item, mk_sig(args_ty.clone(), ret_ty, false));
        let bb0 = FuncBuilder::ENTRY;
        let bb_ok = fb.block();
        let bb_unw = fb.block();
        let params: Vec<ValueId> = args_ty.iter().map(|&t| fb.param(t, O)).collect();
        let inv_res = fb.invoke_op(
            bb0,
            CallLikeThrowingOpKind::Call {
                callee: RCallee::Direct {
                    item: callee_ref.item,
                    link_name: callee_ref.link_name,
                },
                args: params,
                semantic: sem,
                track_caller: CallerLocation::None,
            },
            ret_ty,
            O,
            BlockTarget {
                block: bb_ok,
                args: vec![],
            },
            BlockTarget {
                block: bb_unw,
                args: vec![],
            },
        );
        fb.terminate(bb_ok, RTerm::Return(Some(inv_res)));
        fb.terminate(bb_unw, RTerm::Unreachable);
        fb.finish()
    };

    // Build `holder_eq(&Holder, &Holder) -> bool`:
    //   a1 = &(*p0).name; b1 = &(*p1).name;
    //   peq = rc_ptr_eq_global_str(a1, b1);
    //   switch peq { 1 => bb_true, 0 => bb_slow }
    //   bb_slow: a2 = &(*p0).name; b2 = &(*p1).name; // re-borrowed fields!
    //            sa = rc_str_deref(a2); sb = rc_str_deref(b2);
    //            ba = Transmute(&str -> &[u8])(sa); bb = Transmute(&str -> &[u8])(sb);
    //            eq = slice_u8_eq(ba, bb); return eq;
    //   bb_true: return true;
    let build_holder_eq = |is_shortcut: bool| {
        let mut fb = FuncBuilder::new(
            d_holder_eq.item,
            mk_sig(vec![ref_holder_str, ref_holder_str], bool_ty, false),
        );
        let bb0 = FuncBuilder::ENTRY;
        let h0 = fb.param(ref_holder_str, O);
        let h1 = fb.param(ref_holder_str, O);
        let a1 = fb.op(
            bb0,
            OpKind::BorrowView {
                root: Root::Value(h0),
                path: vec![
                    Proj::Deref,
                    Proj::Field {
                        field: 0,
                        ty: rc_str,
                    },
                ],
                mutable: false,
            },
            rc_str_ref,
            O,
        );
        let b1 = fb.op(
            bb0,
            OpKind::BorrowView {
                root: Root::Value(h1),
                path: vec![
                    Proj::Deref,
                    Proj::Field {
                        field: 0,
                        ty: rc_str,
                    },
                ],
                mutable: false,
            },
            rc_str_ref,
            O,
        );
        let peq = fb.op(
            bb0,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: d_ptr_eq_wrap.item,
                    link_name: d_ptr_eq_wrap.link_name,
                },
                args: vec![a1, b1],
                semantic: CallSemantic::Ordinary,
                track_caller: CallerLocation::None,
            },
            bool_ty,
            O,
        );
        if !is_shortcut {
            fb.terminate(bb0, RTerm::Return(Some(peq)));
            return fb.finish();
        }
        let bb_true = fb.block();
        let bb_slow = fb.block();
        fb.terminate(
            bb0,
            RTerm::Switch {
                scrut: peq,
                scrut_ty: bool_ty,
                cases: vec![SwitchCase {
                    value: 1,
                    target: BlockTarget {
                        block: bb_true,
                        args: vec![],
                    },
                }],
                default: BlockTarget {
                    block: bb_slow,
                    args: vec![],
                },
            },
        );
        let c_true = fb.op(
            bb_true,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W8,
            }),
            bool_ty,
            O,
        );
        fb.terminate(bb_true, RTerm::Return(Some(c_true)));

        let a2 = fb.op(
            bb_slow,
            OpKind::BorrowView {
                root: Root::Value(h0),
                path: vec![
                    Proj::Deref,
                    Proj::Field {
                        field: 0,
                        ty: rc_str,
                    },
                ],
                mutable: false,
            },
            rc_str_ref,
            O,
        );
        let b2 = fb.op(
            bb_slow,
            OpKind::BorrowView {
                root: Root::Value(h1),
                path: vec![
                    Proj::Deref,
                    Proj::Field {
                        field: 0,
                        ty: rc_str,
                    },
                ],
                mutable: false,
            },
            rc_str_ref,
            O,
        );
        let sa = fb.op(
            bb_slow,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: d_rc_str_deref.item,
                    link_name: d_rc_str_deref.link_name,
                },
                args: vec![a2],
                semantic: CallSemantic::Standard(StandardOperation::RcDeref),
                track_caller: CallerLocation::None,
            },
            ref_str,
            O,
        );
        let sb = fb.op(
            bb_slow,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: d_rc_str_deref.item,
                    link_name: d_rc_str_deref.link_name,
                },
                args: vec![b2],
                semantic: CallSemantic::Standard(StandardOperation::RcDeref),
                track_caller: CallerLocation::None,
            },
            ref_str,
            O,
        );
        let ba = fb.op(
            bb_slow,
            OpKind::Cast {
                kind: CastKind::Transmute,
                v: sa,
                from: ref_str,
                to: ref_slice_u8,
            },
            ref_slice_u8,
            O,
        );
        let bb_bytes = fb.op(
            bb_slow,
            OpKind::Cast {
                kind: CastKind::Transmute,
                v: sb,
                from: ref_str,
                to: ref_slice_u8,
            },
            ref_slice_u8,
            O,
        );
        let eq = fb.op(
            bb_slow,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: d_u8_eq.item,
                    link_name: d_u8_eq.link_name,
                },
                args: vec![ba, bb_bytes],
                semantic: CallSemantic::Ordinary,
                track_caller: CallerLocation::None,
            },
            bool_ty,
            O,
        );
        fb.terminate(bb_slow, RTerm::Return(Some(eq)));
        fb.finish()
    };

    let run = |is_shortcut: bool, utf16_enabled: bool, include_u32_from_box: bool| {
        let mut root_eb = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 9,
                    local_hash: 1,
                },
                instantiation: 0,
            },
            mk_sig(vec![], unit, false),
        );
        let _ = root_eb.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Global {
                target: mires_object::jir::semantic::GlobalReference::Function(d_helper_str),
                offset: 0,
            }),
            unit,
            O,
        );
        root_eb.terminate(FuncBuilder::ENTRY, RTerm::Return(None));

        let mut eb = FuncBuilder::new(
            d_helper_str.item,
            mk_sig(
                vec![
                    ref_str,
                    string_ty,
                    ref_holder_str,
                    rc_slice_zst_ref,
                    rc_slice_u16_ref,
                    rc_slice_u32_ref,
                    box_slice_u32,
                ],
                unit,
                false,
            ),
        );
        let bb0 = FuncBuilder::ENTRY;
        let p_s = eb.param(ref_str, O);
        let p_string = eb.param(string_ty, O);
        let p_h = eb.param(ref_holder_str, O);
        let p_zst = eb.param(rc_slice_zst_ref, O);
        let p_u16 = eb.param(rc_slice_u16_ref, O);
        let p_u32 = eb.param(rc_slice_u32_ref, O);
        let p_box = eb.param(box_slice_u32, O);
        let _ = eb.op(
            bb0,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: d_from_str_wrap.item,
                    link_name: d_from_str_wrap.link_name,
                },
                args: vec![p_s],
                semantic: CallSemantic::Ordinary,
                track_caller: CallerLocation::None,
            },
            rc_str,
            O,
        );
        let _ = eb.op(
            bb0,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: d_from_string_wrap.item,
                    link_name: d_from_string_wrap.link_name,
                },
                args: vec![p_string],
                semantic: CallSemantic::Ordinary,
                track_caller: CallerLocation::None,
            },
            rc_str,
            O,
        );
        let _ = eb.op(
            bb0,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: d_holder_eq.item,
                    link_name: d_holder_eq.link_name,
                },
                args: vec![p_h, p_h],
                semantic: CallSemantic::Ordinary,
                track_caller: CallerLocation::None,
            },
            bool_ty,
            O,
        );
        let _ = eb.op(
            bb0,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: d_zst_peq.item,
                    link_name: d_zst_peq.link_name,
                },
                args: vec![p_zst, p_zst],
                semantic: CallSemantic::Standard(StandardOperation::RcPtrEq),
                track_caller: CallerLocation::None,
            },
            bool_ty,
            O,
        );
        let _ = eb.op(
            bb0,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: d_u16_peq.item,
                    link_name: d_u16_peq.link_name,
                },
                args: vec![p_u16, p_u16],
                semantic: CallSemantic::Standard(StandardOperation::RcPtrEq),
                track_caller: CallerLocation::None,
            },
            bool_ty,
            O,
        );
        let _ = eb.op(
            bb0,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: d_u32_peq.item,
                    link_name: d_u32_peq.link_name,
                },
                args: vec![p_u32, p_u32],
                semantic: CallSemantic::Standard(StandardOperation::RcPtrEq),
                track_caller: CallerLocation::None,
            },
            bool_ty,
            O,
        );
        if include_u32_from_box {
            let _ = eb.op(
                bb0,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: d_u32_from_box.item,
                        link_name: d_u32_from_box.link_name,
                    },
                    args: vec![p_box],
                    semantic: CallSemantic::Standard(StandardOperation::RcFromBox),
                    track_caller: CallerLocation::None,
                },
                rc_slice_u32,
                O,
            );
        }
        eb.terminate(bb0, RTerm::Return(None));

        let mut u8_eq_item = mk_item(
            "slice_u8_eq",
            817,
            &interns,
            BodySemantic::Ordinary,
            mk_sig(vec![ref_slice_u8, ref_slice_u8], bool_ty, false),
            vec![],
            false,
        );
        u8_eq_item.debug_path = "core::slice::cmp::<impl PartialEq<[u8]> for [u8]>::eq".to_owned();
        if let Some(body) = u8_eq_item.jir.body().cloned() {
            let jname = u8_eq_item.name.clone();
            let id = d_u8_eq.item;
            u8_eq_item.jir = crate::item::LinkJir::from_decoded(
                mires_object::jir::summary::ItemSummary::synthetic_available(jname, Some(id)),
                body,
                mires_object::jir::origin::OriginTable::empty(s_u8_eq_path),
                std::sync::Arc::new(interns.clone()),
            );
        }
        let mut u8_eq_fb = FuncBuilder::new(
            d_u8_eq.item,
            mk_sig(vec![ref_slice_u8, ref_slice_u8], bool_ty, false),
        );
        let _ = u8_eq_fb.param(ref_slice_u8, O);
        let _ = u8_eq_fb.param(ref_slice_u8, O);
        let c0 = u8_eq_fb.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W8,
            }),
            bool_ty,
            O,
        );
        u8_eq_fb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(c0)));

        let mut entry_refs = vec![
            "into_rc_str_wrap",
            "into_rc_string_wrap",
            "holder_eq",
            "rc_zst_slice_peq",
            "rc_u16_slice_peq",
            "rc_u32_slice_peq",
        ];
        if include_u32_from_box {
            entry_refs.push("rc_u32_from_box");
        }
        let mut items = vec![
            mk_item(
                "entry",
                1,
                &interns,
                BodySemantic::Ordinary,
                mk_sig(vec![], unit, false),
                vec!["helper_str"],
                true,
            ),
            mk_item(
                "helper_str",
                823,
                &interns,
                BodySemantic::Ordinary,
                mk_sig(
                    vec![
                        ref_str,
                        string_ty,
                        ref_holder_str,
                        rc_slice_zst_ref,
                        rc_slice_u16_ref,
                        rc_slice_u32_ref,
                        box_slice_u32,
                    ],
                    unit,
                    false,
                ),
                entry_refs,
                false,
            ),
            mk_item(
                "into_rc_str_wrap",
                812,
                &interns,
                BodySemantic::Ordinary,
                mk_sig(vec![ref_str], rc_str, false),
                vec!["mires_rc_from_str"],
                false,
            ),
            mk_item(
                "into_rc_string_wrap",
                813,
                &interns,
                BodySemantic::Ordinary,
                mk_sig(vec![string_ty], rc_str, false),
                vec!["mires_rc_from_string"],
                false,
            ),
            mk_item(
                "mires_rc_from_str",
                810,
                &interns,
                BodySemantic::Standard(StandardOperation::NativeRcFromStr),
                mk_sig(vec![ref_str], rc_str, false),
                vec![],
                false,
            ),
            mk_item(
                "mires_rc_from_string",
                811,
                &interns,
                BodySemantic::Standard(StandardOperation::NativeRcFromString),
                mk_sig(vec![string_ty], rc_str, false),
                vec![],
                false,
            ),
            mk_item(
                "rc_ptr_eq_global_str",
                815,
                &interns,
                BodySemantic::Ordinary,
                mk_sig(vec![rc_str_ref, rc_str_ref], bool_ty, false),
                vec!["mires_rc_ptr_eq_str"],
                false,
            ),
            mk_item(
                "mires_rc_ptr_eq_str",
                814,
                &interns,
                BodySemantic::Standard(StandardOperation::RcPtrEq),
                mk_sig(vec![rc_str_ref, rc_str_ref], bool_ty, false),
                vec![],
                false,
            ),
            mk_item(
                "rc_str_deref",
                816,
                &interns,
                BodySemantic::Standard(StandardOperation::RcDeref),
                mk_sig(vec![rc_str_ref], ref_str, false),
                vec![],
                false,
            ),
            u8_eq_item,
            mk_item(
                "holder_eq",
                818,
                &interns,
                BodySemantic::Ordinary,
                mk_sig(vec![ref_holder_str, ref_holder_str], bool_ty, false),
                vec!["rc_ptr_eq_global_str", "rc_str_deref", "slice_u8_eq"],
                false,
            ),
            mk_item(
                "rc_zst_slice_peq",
                819,
                &interns,
                BodySemantic::Standard(StandardOperation::RcPtrEq),
                mk_sig(vec![rc_slice_zst_ref, rc_slice_zst_ref], bool_ty, false),
                vec![],
                false,
            ),
            mk_item(
                "rc_u16_slice_peq",
                820,
                &interns,
                BodySemantic::Standard(StandardOperation::RcPtrEq),
                mk_sig(vec![rc_slice_u16_ref, rc_slice_u16_ref], bool_ty, false),
                vec![],
                false,
            ),
            mk_item(
                "rc_u32_slice_peq",
                821,
                &interns,
                BodySemantic::Standard(StandardOperation::RcPtrEq),
                mk_sig(vec![rc_slice_u32_ref, rc_slice_u32_ref], bool_ty, false),
                vec![],
                false,
            ),
        ];
        if include_u32_from_box {
            items.push(mk_item(
                "rc_u32_from_box",
                822,
                &interns,
                BodySemantic::Standard(StandardOperation::RcFromBox),
                mk_sig(vec![box_slice_u32], rc_slice_u32, false),
                vec![],
                false,
            ));
        }

        let mut table = BTreeMap::new();
        let mut live = BTreeSet::new();
        for item in items {
            // Leave `mires_rc_from_str`, `mires_rc_from_string`, and `mires_rc_ptr_eq_str`
            // pruned from `live` to verify `scan_live_items` discovers them from refs/calls too!
            if !matches!(
                item.name.as_str(),
                "mires_rc_from_str" | "mires_rc_from_string" | "mires_rc_ptr_eq_str"
            ) {
                live.insert(item.name.clone());
            }
            table.insert(item.name.clone(), item);
        }
        let mut funcs: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::new();
        funcs.insert(JsName::from("entry"), Ok(root_eb.finish()));
        funcs.insert(JsName::from("helper_str"), Ok(eb.finish()));
        funcs.insert(
            JsName::from("into_rc_str_wrap"),
            Ok(mk_invoke_forwarder(
                d_from_str_wrap,
                d_from_str_hook,
                vec![ref_str],
                rc_str,
                CallSemantic::Standard(StandardOperation::NativeRcFromStr),
            )),
        );
        funcs.insert(
            JsName::from("into_rc_string_wrap"),
            Ok(mk_invoke_forwarder(
                d_from_string_wrap,
                d_from_string_hook,
                vec![string_ty],
                rc_str,
                CallSemantic::Standard(StandardOperation::NativeRcFromString),
            )),
        );
        funcs.insert(
            JsName::from("rc_ptr_eq_global_str"),
            Ok(mk_invoke_forwarder(
                d_ptr_eq_wrap,
                d_ptr_eq_hook,
                vec![rc_str_ref, rc_str_ref],
                bool_ty,
                CallSemantic::Standard(StandardOperation::RcPtrEq),
            )),
        );
        funcs.insert(JsName::from("holder_eq"), Ok(build_holder_eq(is_shortcut)));
        funcs.insert(JsName::from("slice_u8_eq"), Ok(u8_eq_fb.finish()));

        let opts = Opts::for_profile(mires_object::opts::Profile::ReleaseSpeed);
        let drop_glue = DropGlueIndex::default();
        let mut heap = HeapPlan::default().with_native_string(true);
        heap.set_utf16_str_enabled(utf16_enabled);
        let cx = ReprCx {
            opts: &opts,
            drop_glue: &drop_glue,
            heap: &heap,
        };
        let mut out = ReprOutcome::default();
        plan_and_commit(&table, &funcs, &live, &cx, true, &mut out);
        out.committed_rcfree_types
    };

    let pos = run(true, false, false);
    assert!(
        pos.contains(&rc_str),
        "Rc<str> with Invoke From<&str>/From<String>/rc_ptr_eq wrappers + field BorrowView + as_bytes PartialEq shortcut must commit to rcfree"
    );
    assert!(
        pos.contains(&rc_slice_u32),
        "Rc<[u32]> with PtrEq (no FromBox) must commit to rcfree"
    );
    assert!(
        pos.contains(&rc_slice_u16),
        "Rc<[u16]> with PtrEq when utf16_str_enabled=false must commit to rcfree"
    );
    assert!(
        !pos.contains(&rc_slice_zst),
        "SOUNDNESS: Rc<[()]> with PtrEq MUST fail closed"
    );

    let neg_non_shortcut = run(false, false, false);
    assert!(
        !neg_non_shortcut.contains(&rc_str),
        "SOUNDNESS: direct user Rc<str>::ptr_eq without PartialEq shortcut MUST fail closed"
    );

    let neg_utf16 = run(true, true, false);
    assert!(
        !neg_utf16.contains(&rc_slice_u16),
        "SOUNDNESS: Rc<[u16]> with PtrEq under utf16_str_enabled=true MUST fail closed"
    );

    let neg_from_box = run(true, false, true);
    assert!(
        !neg_from_box.contains(&rc_slice_u32),
        "SOUNDNESS: Rc<[u32]> combining PtrEq + FromBox (hoisted empty slice hazard) MUST fail closed"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "covers authenticated *const/*mut dyn core::any::Any -> *const/*mut T downcast plus spoofed-trait, mutability-escalation, direct-cell, and escaping-ptr fail-closed negatives"
)]
fn authenticated_dyn_any_downcast_preserves_rc_and_refcell_and_fails_closed() {
    use mires_jir_ssa::repr::Proj;
    use mires_object::jir::semantic::{VtableBody, VtableMethod};

    #[derive(Clone, Copy)]
    enum AnyCase {
        ConstDowncastRead,
        MutDowncastBorrowMut,
        SpoofedUserTraitAny,
        MutabilityEscalation,
        DirectRefCellTarget,
        EscapingDowncastPtr,
    }

    let run = |case: AnyCase| -> (bool, bool) {
        let mut interns = Interns::new();
        let unit = TypeId(1);
        let i32_ty = TypeId(2);
        let u64_ty = TypeId(3);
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
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W64,
            },
            8,
            false,
            DropKind::None,
        ));

        let rc_ty = mk_rc_ty(&mut interns, 10, i32_ty);
        let rc_ref = mk_ref(&mut interns, 11, rc_ty, false);
        let rc_mut = mk_ref(&mut interns, 12, rc_ty, true);
        let (cell_ty, guard_ref_ty, guard_mut_ty) = mk_refcell_bundle(&mut interns, 20, i32_ty);
        let cell_ref = mk_ref(&mut interns, 23, cell_ty, false);
        let guard_ref_mut = mk_ref(&mut interns, 24, guard_ref_ty, true);
        let guard_mut_mut = mk_ref(&mut interns, 25, guard_mut_ty, true);

        let s_props = interns.intern_str("Props");
        let s_f_rc = interns.intern_str("rc");
        let s_f_cell = interns.intern_str("cell");
        let props_ty = TypeId(30);
        interns.types.insert(mk_desc(
            30,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 5,
                    local_hash: 30,
                },
                args: vec![],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_props,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(s_f_rc),
                            ty: rc_ty,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_f_cell),
                            ty: cell_ty,
                            offset: 4,
                        },
                    ]),
                    meta: StructMeta::default(),
                },
            },
            16,
            true,
            DropKind::Structural,
        ));

        let trait_crate_id = if matches!(case, AnyCase::SpoofedUserTraitAny) {
            99
        } else {
            // Matches `mk_refcell_bundle`'s authenticated `core` crate ID (`2`).
            2
        };
        let any_def = DefinitionId {
            crate_id: trait_crate_id,
            local_hash: 900,
        };
        let dyn_any_ty = TypeId(40);
        let mut dyn_any_desc = TypeDescriptor {
            id: dyn_any_ty,
            name: None,
            kind: TypeKind::Dynamic {
                principal: Some(any_def),
                auto: vec![],
            },
            layout: LayoutFacts::unsized_layout(0, std::num::NonZeroU64::new(1).unwrap())
                .with_drop(DropKind::Own),
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                ..JsFacts::plain(dyn_any_ty)
            },
        };
        dyn_any_desc.name = Some(interns.intern_str("dyn core::any::Any"));
        interns.types.insert(dyn_any_desc);

        let from_mut = matches!(case, AnyCase::MutDowncastBorrowMut);
        let to_mut = matches!(
            case,
            AnyCase::MutDowncastBorrowMut | AnyCase::MutabilityEscalation
        );
        let ptr_dyn_any = TypeId(41);
        let mut p_any = mk_desc(
            41,
            TypeKind::RawPointer {
                pointee: dyn_any_ty,
                mutable: from_mut,
            },
            8,
            false,
            DropKind::None,
        );
        p_any.js.shape = JsShape::Pointer(PointerForm::Slot);
        interns.types.insert(p_any);

        let target_pointee = if matches!(case, AnyCase::DirectRefCellTarget) {
            cell_ty
        } else {
            props_ty
        };
        let ptr_target = TypeId(42);
        let mut p_tgt = mk_desc(
            42,
            TypeKind::RawPointer {
                pointee: target_pointee,
                mutable: to_mut,
            },
            4,
            false,
            DropKind::None,
        );
        p_tgt.js.shape = JsShape::Pointer(PointerForm::Slot);
        interns.types.insert(p_tgt);
        let cell_mut_ref = mk_ref(&mut interns, 43, cell_ty, true);
        let i32_ref = mk_ref(&mut interns, 44, i32_ty, false);
        let ref_dyn_any = mk_ref(&mut interns, 45, dyn_any_ty, false);

        let d_rc_new = mk_direct_ref(&mut interns, "rc_new", 101);
        let d_rc_deref = mk_direct_ref(&mut interns, "rc_deref", 102);
        let d_rc_dg = mk_direct_ref(&mut interns, "rc_dg", 103);
        let d_cell_new = mk_direct_ref(&mut interns, "cell_new", 201);
        let d_cell_borrow = mk_direct_ref(&mut interns, "cell_borrow", 202);
        let d_cell_bmut = mk_direct_ref(&mut interns, "cell_bmut", 203);
        let d_gref_dg = mk_direct_ref(&mut interns, "gref_dg", 204);
        let d_gmut_dg = mk_direct_ref(&mut interns, "gmut_dg", 205);
        let d_escape_sink = mk_direct_ref(&mut interns, "escape_sink", 301);
        let d_any_type_id = DirectItemRef {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: trait_crate_id,
                    local_hash: 901,
                },
                instantiation: 901,
            },
            link_name: interns.intern_str("any_type_id"),
        };
        let s_type_id_path = interns.intern_str("core::any::Any::type_id");

        let mut eb = FuncBuilder::new(mk_item_id(1), mk_sig(vec![ptr_dyn_any], unit, false));
        let b0 = FuncBuilder::ENTRY;
        let p_in = eb.param(ptr_dyn_any, O);
        let c1 = eb.op(
            b0,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            i32_ty,
            O,
        );
        let rc_v = eb.op(
            b0,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: d_rc_new.item,
                    link_name: d_rc_new.link_name,
                },
                args: vec![c1],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::RcNew),
            },
            rc_ty,
            O,
        );
        let rc_cell = eb.cell(rc_ty, false, O);
        eb.effect(
            b0,
            OpKind::CellStore {
                cell: rc_cell,
                v: rc_v,
            },
            O,
        );
        let r_rc = eb.op(
            b0,
            OpKind::BorrowView {
                root: Root::Cell(rc_cell),
                path: vec![],
                mutable: false,
            },
            rc_ref,
            O,
        );
        let _ = eb.op(
            b0,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: d_rc_deref.item,
                    link_name: d_rc_deref.link_name,
                },
                args: vec![r_rc],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::RcDeref),
            },
            i32_ref,
            O,
        );

        let cell_v = eb.op(
            b0,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: d_cell_new.item,
                    link_name: d_cell_new.link_name,
                },
                args: vec![c1],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::RefCellNew),
            },
            cell_ty,
            O,
        );
        let cell_slot = eb.cell(cell_ty, false, O);
        eb.effect(
            b0,
            OpKind::CellStore {
                cell: cell_slot,
                v: cell_v,
            },
            O,
        );
        let r_c = eb.op(
            b0,
            OpKind::BorrowView {
                root: Root::Cell(cell_slot),
                path: vec![],
                mutable: false,
            },
            cell_ref,
            O,
        );
        let g = eb.op(
            b0,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: d_cell_borrow.item,
                    link_name: d_cell_borrow.link_name,
                },
                args: vec![r_c],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::RefCellBorrow),
            },
            guard_ref_ty,
            O,
        );
        eb.effect(
            b0,
            OpKind::Drop {
                root: Root::Value(g),
                path: vec![],
                glue: DropGlue::Direct(d_gref_dg),
            },
            O,
        );

        let cast_ptr = eb.op(
            b0,
            OpKind::Cast {
                kind: CastKind::PtrToPtr,
                v: p_in,
                from: ptr_dyn_any,
                to: ptr_target,
            },
            ptr_target,
            O,
        );
        match case {
            AnyCase::ConstDowncastRead | AnyCase::SpoofedUserTraitAny => {
                let rc_field_ref = eb.op(
                    b0,
                    OpKind::BorrowView {
                        root: Root::Value(cast_ptr),
                        path: vec![
                            Proj::Deref,
                            Proj::Field {
                                field: 0,
                                ty: rc_ty,
                            },
                        ],
                        mutable: false,
                    },
                    rc_ref,
                    O,
                );
                let _ = eb.op(
                    b0,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: d_rc_deref.item,
                            link_name: d_rc_deref.link_name,
                        },
                        args: vec![rc_field_ref],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Standard(StandardOperation::RcDeref),
                    },
                    i32_ref,
                    O,
                );
            }
            AnyCase::MutDowncastBorrowMut | AnyCase::MutabilityEscalation => {
                let cell_field_ref = eb.op(
                    b0,
                    OpKind::BorrowView {
                        root: Root::Value(cast_ptr),
                        path: vec![
                            Proj::Deref,
                            Proj::Field {
                                field: 1,
                                ty: cell_ty,
                            },
                        ],
                        mutable: true,
                    },
                    cell_mut_ref,
                    O,
                );
                let _ = cell_field_ref;
            }
            AnyCase::DirectRefCellTarget => {
                let r_direct = eb.op(
                    b0,
                    OpKind::BorrowView {
                        root: Root::Value(cast_ptr),
                        path: vec![Proj::Deref],
                        mutable: false,
                    },
                    cell_ref,
                    O,
                );
                let g2 = eb.op(
                    b0,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: d_cell_bmut.item,
                            link_name: d_cell_bmut.link_name,
                        },
                        args: vec![r_direct],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Standard(StandardOperation::RefCellBorrowMut),
                    },
                    guard_mut_ty,
                    O,
                );
                eb.effect(
                    b0,
                    OpKind::Drop {
                        root: Root::Value(g2),
                        path: vec![],
                        glue: DropGlue::Direct(d_gmut_dg),
                    },
                    O,
                );
            }
            AnyCase::EscapingDowncastPtr => {
                eb.effect(
                    b0,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: d_escape_sink.item,
                            link_name: d_escape_sink.link_name,
                        },
                        args: vec![cast_ptr],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                    O,
                );
            }
        }
        eb.effect(
            b0,
            OpKind::Drop {
                root: Root::Cell(rc_cell),
                path: vec![],
                glue: DropGlue::Direct(d_rc_dg),
            },
            O,
        );
        eb.terminate(b0, RTerm::Return(None));

        let mut sink_b =
            FuncBuilder::new(d_escape_sink.item, mk_sig(vec![ptr_target], unit, false));
        let _ = sink_b.param(ptr_target, O);
        sink_b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));

        let mut tid_b =
            FuncBuilder::new(d_any_type_id.item, mk_sig(vec![ref_dyn_any], u64_ty, false));
        let _ = tid_b.param(ref_dyn_any, O);
        let c0 = tid_b.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W64,
            }),
            u64_ty,
            O,
        );
        tid_b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(c0)));

        let mut tid_item = LinkItem {
            name: JsName::from("any_type_id"),
            kind: ItemKind::Fn,
            js: String::new(),
            refs: BTreeSet::new(),
            zombies: vec![],
            linkage: ItemLinkage::internal(),
            debug_path: "core::any::Any::type_id".to_owned(),
            // Deliberately spoof `crate_name = "core"` even in `SpoofedUserTraitAny` so
            // authentication MUST rely on `auth_core` `crate_id`, never `crate_name` alone!
            crate_name: "core".to_owned(),
            synthesized: None,
            map: Default::default(),
            dts: None,
            optimization: Default::default(),
            allocator_provider: AllocatorProvider::Default,
            jir: crate::item::LinkJir::from_decoded(
                crate::jir::summary::ItemSummary::synthetic_available(
                    JsName::from("any_type_id"),
                    Some(d_any_type_id.item),
                ),
                Body::Function(FnBody {
                    item: d_any_type_id.item,
                    locals: IndexVec::new(),
                    blocks: IndexVec::new(),
                    semantic: BodySemantic::Ordinary,
                    signature: mk_sig(vec![ref_dyn_any], u64_ty, false),
                }),
                crate::jir::origin::OriginTable::empty(s_type_id_path),
                std::sync::Arc::new(interns.clone()),
            ),
        };
        let vt_id = ItemId {
            definition: any_def,
            instantiation: 902,
        };
        let vt_item = LinkItem {
            name: JsName::from("vt_any_props"),
            kind: ItemKind::Vtable,
            js: String::new(),
            refs: BTreeSet::from([JsName::from("any_type_id")]),
            zombies: vec![],
            linkage: ItemLinkage::internal(),
            debug_path: "vt_any_props".to_owned(),
            crate_name: "test".to_owned(),
            synthesized: None,
            map: Default::default(),
            dts: None,
            optimization: Default::default(),
            allocator_provider: AllocatorProvider::Default,
            jir: crate::item::LinkJir::from_decoded(
                crate::jir::summary::ItemSummary::synthetic_available(
                    JsName::from("vt_any_props"),
                    Some(vt_id),
                ),
                Body::Vtable(VtableBody {
                    item: vt_id,
                    concrete: props_ty,
                    trait_ref: Some(any_def),
                    drop_in_place: None,
                    size: 16,
                    align: std::num::NonZeroU64::new(8).unwrap(),
                    methods: vec![VtableMethod::Method(d_any_type_id)],
                }),
                crate::jir::origin::OriginTable::empty(mires_object::jir::StrId(0)),
                std::sync::Arc::new(interns.clone()),
            ),
        };
        // Ensure `tid_item` stays live in the table for vtable lookup.
        tid_item.linkage = ItemLinkage::internal();

        let mut entry_refs = vec![
            "rc_new",
            "rc_deref",
            "rc_dg",
            "cell_new",
            "cell_borrow",
            "cell_bmut",
            "gref_dg",
            "gmut_dg",
            "vt_any_props",
        ];
        if matches!(case, AnyCase::EscapingDowncastPtr) {
            entry_refs.push("escape_sink");
        }
        let items = vec![
            mk_item(
                "entry",
                1,
                &interns,
                BodySemantic::Ordinary,
                mk_sig(vec![ptr_dyn_any], unit, false),
                entry_refs,
                true,
            ),
            mk_item(
                "rc_new",
                101,
                &interns,
                BodySemantic::Standard(StandardOperation::RcNew),
                mk_sig(vec![i32_ty], rc_ty, false),
                vec![],
                false,
            ),
            mk_item(
                "rc_deref",
                102,
                &interns,
                BodySemantic::Standard(StandardOperation::RcDeref),
                mk_sig(vec![rc_ref], i32_ref, false),
                vec![],
                false,
            ),
            mk_item(
                "rc_dg",
                103,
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
                "cell_new",
                201,
                &interns,
                BodySemantic::Standard(StandardOperation::RefCellNew),
                mk_sig(vec![i32_ty], cell_ty, false),
                vec![],
                false,
            ),
            mk_item(
                "cell_borrow",
                202,
                &interns,
                BodySemantic::Standard(StandardOperation::RefCellBorrow),
                mk_sig(vec![cell_ref], guard_ref_ty, false),
                vec![],
                false,
            ),
            mk_item(
                "cell_bmut",
                203,
                &interns,
                BodySemantic::Standard(StandardOperation::RefCellBorrowMut),
                mk_sig(vec![cell_ref], guard_mut_ty, false),
                vec![],
                false,
            ),
            mk_item(
                "gref_dg",
                204,
                &interns,
                BodySemantic::DropGlue {
                    ty: guard_ref_ty,
                    loop_bound: DropGlueLoop::General,
                },
                mk_sig(vec![guard_ref_mut], unit, false),
                vec![],
                false,
            ),
            mk_item(
                "gmut_dg",
                205,
                &interns,
                BodySemantic::DropGlue {
                    ty: guard_mut_ty,
                    loop_bound: DropGlueLoop::General,
                },
                mk_sig(vec![guard_mut_mut], unit, false),
                vec![],
                false,
            ),
            mk_item(
                "escape_sink",
                301,
                &interns,
                BodySemantic::Ordinary,
                mk_sig(vec![ptr_target], unit, false),
                vec![],
                false,
            ),
            tid_item,
            vt_item,
        ];

        let mut table = BTreeMap::new();
        let mut live = BTreeSet::new();
        for item in items {
            live.insert(item.name.clone());
            table.insert(item.name.clone(), item);
        }
        let mut funcs: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::new();
        funcs.insert(JsName::from("entry"), Ok(eb.finish()));
        funcs.insert(JsName::from("escape_sink"), Ok(sink_b.finish()));
        funcs.insert(JsName::from("any_type_id"), Ok(tid_b.finish()));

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
        (
            outcome.committed_rc_cell_types.contains(&rc_ty),
            outcome.committed_rc_cell_types.contains(&cell_ty),
        )
    };

    assert_eq!(
        run(AnyCase::ConstDowncastRead),
        (true, true),
        "authenticated *const dyn core::any::Any -> *const Props downcast must preserve Rc and RefCell"
    );
    assert_eq!(
        run(AnyCase::MutDowncastBorrowMut),
        (true, true),
        "authenticated *mut dyn core::any::Any -> *mut Props downcast must preserve Rc and RefCell"
    );
    assert_eq!(
        run(AnyCase::SpoofedUserTraitAny),
        (false, false),
        "SOUNDNESS: spoofed user `trait Any` (non-core crate_id, even with crate_name=\"core\") MUST fail closed"
    );
    assert_eq!(
        run(AnyCase::MutabilityEscalation),
        (false, false),
        "SOUNDNESS: *const dyn Any -> *mut Props mutability escalation MUST fail closed"
    );
    assert!(
        !run(AnyCase::DirectRefCellTarget).1,
        "SOUNDNESS: *const dyn Any -> *const RefCell<T> direct active cell target MUST fail closed"
    );
    assert_eq!(
        run(AnyCase::EscapingDowncastPtr),
        (false, false),
        "SOUNDNESS: downcasted *const Props escaping into a function call MUST fail closed"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "covers T <-> [MaybeUninit<T>; 1] 1-element array transmute for Rc<i32> plus fail-closed raw-inner, len!=1, and guard transmute cases"
)]
fn one_element_array_maybe_uninit_transmute_commits_rcfree_and_fails_closed() {
    use mires_object::jir::types::TransparentField;

    #[derive(Clone, Copy)]
    enum ArrCase {
        RcRoundTripLen1,
        RcToRawInnerPointer,
        RcToLen2Array,
        GuardToLen1Array,
    }

    let run = |case: ArrCase| -> (bool, bool) {
        let mut interns = Interns::new();
        let unit = TypeId(1);
        let i32_ty = TypeId(2);
        let rc_inner_ty = TypeId(3);
        let ptr_rc_inner = TypeId(4);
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
                    crate_id: 2,
                    local_hash: 3,
                },
                args: vec![i32_ty],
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
            DropKind::None,
        ));
        let mut ptr_inner_d = mk_desc(
            4,
            TypeKind::RawPointer {
                pointee: rc_inner_ty,
                mutable: false,
            },
            4,
            false,
            DropKind::None,
        );
        ptr_inner_d.js.shape = JsShape::Pointer(PointerForm::Slot);
        interns.types.insert(ptr_inner_d);

        // Give `Rc<i32>` realistic transparent peeling to `*const RcInner<i32>` so we verify
        // `unwrap_maybe_uninit_preserving_rc` stops at `active_rc`!
        let rc_ty = TypeId(10);
        let mut rc_d = mk_desc(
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
        rc_d.js.transparent = Some(TransparentField {
            field: FieldIdx(0),
            ty: ptr_rc_inner,
        });
        rc_d.js.peeled = ptr_rc_inner;
        interns.types.insert(rc_d);

        let rc_ref = mk_ref(&mut interns, 11, rc_ty, false);
        let rc_mut = mk_ref(&mut interns, 12, rc_ty, true);
        let i32_ref = mk_ref(&mut interns, 13, i32_ty, false);

        let (cell_ty, guard_ref_ty, _) = mk_refcell_bundle(&mut interns, 20, i32_ty);
        let cell_ref = mk_ref(&mut interns, 23, cell_ty, false);
        let guard_ref_mut = mk_ref(&mut interns, 24, guard_ref_ty, true);

        let s_uninit = interns.intern_str("uninit");
        let s_value = interns.intern_str("value");
        let mk_maybe_uninit = |interns: &mut Interns, id: u128, inner: TypeId| -> TypeId {
            let mut d = mk_desc(
                id,
                TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 2,
                        local_hash: id as u64,
                    },
                    args: vec![inner],
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Union {
                        name: s_value,
                        fields: IndexVec::from(vec![
                            FieldDescriptor {
                                key: FieldKey::Name(s_uninit),
                                ty: unit,
                                offset: 0,
                            },
                            FieldDescriptor {
                                key: FieldKey::Name(s_value),
                                ty: inner,
                                offset: 0,
                            },
                        ]),
                        opaque: false,
                    },
                },
                4,
                true,
                DropKind::None,
            );
            d.js.transparent = Some(TransparentField {
                field: FieldIdx(1),
                ty: inner,
            });
            d.js.peeled = interns.types.peeled(inner);
            interns.types.insert(d);
            TypeId(id)
        };

        let mu_rc = mk_maybe_uninit(&mut interns, 30, rc_ty);
        let arr1_mu_rc = TypeId(31);
        interns.types.insert(mk_desc(
            31,
            TypeKind::Array {
                element: mu_rc,
                length: 1,
            },
            4,
            true,
            DropKind::None,
        ));
        let arr2_mu_rc = TypeId(32);
        interns.types.insert(mk_desc(
            32,
            TypeKind::Array {
                element: mu_rc,
                length: 2,
            },
            8,
            true,
            DropKind::None,
        ));
        let mu_guard = mk_maybe_uninit(&mut interns, 33, guard_ref_ty);
        let arr1_mu_guard = TypeId(34);
        interns.types.insert(mk_desc(
            34,
            TypeKind::Array {
                element: mu_guard,
                length: 1,
            },
            8,
            true,
            DropKind::None,
        ));

        let d_rc_new = mk_direct_ref(&mut interns, "rc_new", 101);
        let d_rc_deref = mk_direct_ref(&mut interns, "rc_deref", 102);
        let d_rc_dg = mk_direct_ref(&mut interns, "rc_dg", 103);
        let d_cell_new = mk_direct_ref(&mut interns, "cell_new", 201);
        let d_cell_borrow = mk_direct_ref(&mut interns, "cell_borrow", 202);
        let d_gref_dg = mk_direct_ref(&mut interns, "gref_dg", 204);

        let mut eb = FuncBuilder::new(mk_item_id(1), mk_sig(vec![], unit, false));
        let b0 = FuncBuilder::ENTRY;
        let c5 = eb.op(
            b0,
            OpKind::Const(ConstTree::Scalar {
                bits: 5,
                width: IntWidth::W32,
            }),
            i32_ty,
            O,
        );
        let rc_v = eb.op(
            b0,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: d_rc_new.item,
                    link_name: d_rc_new.link_name,
                },
                args: vec![c5],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::RcNew),
            },
            rc_ty,
            O,
        );
        let cell_v = eb.op(
            b0,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: d_cell_new.item,
                    link_name: d_cell_new.link_name,
                },
                args: vec![c5],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::RefCellNew),
            },
            cell_ty,
            O,
        );
        let cell_slot = eb.cell(cell_ty, false, O);
        eb.effect(
            b0,
            OpKind::CellStore {
                cell: cell_slot,
                v: cell_v,
            },
            O,
        );
        let r_c = eb.op(
            b0,
            OpKind::BorrowView {
                root: Root::Cell(cell_slot),
                path: vec![],
                mutable: false,
            },
            cell_ref,
            O,
        );
        let g = eb.op(
            b0,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: d_cell_borrow.item,
                    link_name: d_cell_borrow.link_name,
                },
                args: vec![r_c],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::RefCellBorrow),
            },
            guard_ref_ty,
            O,
        );

        let final_rc = match case {
            ArrCase::RcRoundTripLen1 => {
                let wrapped = eb.op(
                    b0,
                    OpKind::Cast {
                        kind: CastKind::Transmute,
                        v: rc_v,
                        from: rc_ty,
                        to: arr1_mu_rc,
                    },
                    arr1_mu_rc,
                    O,
                );
                eb.op(
                    b0,
                    OpKind::Cast {
                        kind: CastKind::Transmute,
                        v: wrapped,
                        from: arr1_mu_rc,
                        to: rc_ty,
                    },
                    rc_ty,
                    O,
                )
            }
            ArrCase::RcToRawInnerPointer => {
                let _raw = eb.op(
                    b0,
                    OpKind::Cast {
                        kind: CastKind::Transmute,
                        v: rc_v,
                        from: rc_ty,
                        to: ptr_rc_inner,
                    },
                    ptr_rc_inner,
                    O,
                );
                rc_v
            }
            ArrCase::RcToLen2Array => {
                let _bad = eb.op(
                    b0,
                    OpKind::Cast {
                        kind: CastKind::Transmute,
                        v: rc_v,
                        from: rc_ty,
                        to: arr2_mu_rc,
                    },
                    arr2_mu_rc,
                    O,
                );
                rc_v
            }
            ArrCase::GuardToLen1Array => {
                let _bad_g = eb.op(
                    b0,
                    OpKind::Cast {
                        kind: CastKind::Transmute,
                        v: g,
                        from: guard_ref_ty,
                        to: arr1_mu_guard,
                    },
                    arr1_mu_guard,
                    O,
                );
                rc_v
            }
        };

        eb.effect(
            b0,
            OpKind::Drop {
                root: Root::Value(g),
                path: vec![],
                glue: DropGlue::Direct(d_gref_dg),
            },
            O,
        );
        let rc_slot = eb.cell(rc_ty, false, O);
        eb.effect(
            b0,
            OpKind::CellStore {
                cell: rc_slot,
                v: final_rc,
            },
            O,
        );
        let r_rc = eb.op(
            b0,
            OpKind::BorrowView {
                root: Root::Cell(rc_slot),
                path: vec![],
                mutable: false,
            },
            rc_ref,
            O,
        );
        let _ = eb.op(
            b0,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: d_rc_deref.item,
                    link_name: d_rc_deref.link_name,
                },
                args: vec![r_rc],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::RcDeref),
            },
            i32_ref,
            O,
        );
        eb.effect(
            b0,
            OpKind::Drop {
                root: Root::Cell(rc_slot),
                path: vec![],
                glue: DropGlue::Direct(d_rc_dg),
            },
            O,
        );
        eb.terminate(b0, RTerm::Return(None));

        let items = vec![
            mk_item(
                "entry",
                1,
                &interns,
                BodySemantic::Ordinary,
                mk_sig(vec![], unit, false),
                vec![
                    "rc_new",
                    "rc_deref",
                    "rc_dg",
                    "cell_new",
                    "cell_borrow",
                    "gref_dg",
                ],
                true,
            ),
            mk_item(
                "rc_new",
                101,
                &interns,
                BodySemantic::Standard(StandardOperation::RcNew),
                mk_sig(vec![i32_ty], rc_ty, false),
                vec![],
                false,
            ),
            mk_item(
                "rc_deref",
                102,
                &interns,
                BodySemantic::Standard(StandardOperation::RcDeref),
                mk_sig(vec![rc_ref], i32_ref, false),
                vec![],
                false,
            ),
            mk_item(
                "rc_dg",
                103,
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
                "cell_new",
                201,
                &interns,
                BodySemantic::Standard(StandardOperation::RefCellNew),
                mk_sig(vec![i32_ty], cell_ty, false),
                vec![],
                false,
            ),
            mk_item(
                "cell_borrow",
                202,
                &interns,
                BodySemantic::Standard(StandardOperation::RefCellBorrow),
                mk_sig(vec![cell_ref], guard_ref_ty, false),
                vec![],
                false,
            ),
            mk_item(
                "gref_dg",
                204,
                &interns,
                BodySemantic::DropGlue {
                    ty: guard_ref_ty,
                    loop_bound: DropGlueLoop::General,
                },
                mk_sig(vec![guard_ref_mut], unit, false),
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
        funcs.insert(JsName::from("entry"), Ok(eb.finish()));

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
        (
            outcome.committed_rcfree_types.contains(&rc_ty),
            outcome.committed_rc_cell_types.contains(&cell_ty),
        )
    };

    assert_eq!(
        run(ArrCase::RcRoundTripLen1),
        (true, true),
        "Rc<T> <-> [MaybeUninit<Rc<T>>; 1] transmute must commit Rc<T> to rcfree"
    );
    assert!(
        !run(ArrCase::RcToRawInnerPointer).0,
        "SOUNDNESS: Rc<T> -> *const RcInner<T> transmute MUST STILL fail closed"
    );
    assert!(
        !run(ArrCase::RcToLen2Array).0,
        "SOUNDNESS: Rc<T> -> [MaybeUninit<Rc<T>>; 2] (length != 1) MUST fail closed"
    );
    assert!(
        !run(ArrCase::GuardToLen1Array).1,
        "SOUNDNESS: Ref<T> -> [MaybeUninit<Ref<T>>; 1] guard transmute MUST fail closed"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "covers local_noop_drop_dyn solving Rc<LayoutItem> containing Rc<[Rc<dyn Constraint>]> with empty HeapPlanExt::noop_drop_dyn_tys plus fail-closed droppable vtable, upcast, missing-body fn, and count-observed inner Rc cases"
)]
fn local_noop_drop_dyn_commits_rc_containing_fat_rc_slice_dyn_and_fails_closed() {
    use crate::analysis::heap::native_rc::NativeRcPlan;
    use crate::analysis::heap::{HeapPlanExt, RawAllocReach, TrackedSet};
    use mires_object::item::{AllocShimBody, SynthesizedItem};
    use mires_object::jir::semantic::VtableBody;

    #[derive(Clone, Copy)]
    enum DynCase {
        CleanNoopWithAllocShim,
        DroppableVtable,
        DroppableSubtraitUpcast,
        UnknownMissingBodyFn,
        InnerRcCountObserved,
    }

    let run = |case: DynCase| -> bool {
        let mut interns = Interns::new();
        let unit = TypeId(1);
        let i32_ty = TypeId(2);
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

        let trait_def = DefinitionId {
            crate_id: 7,
            local_hash: 500,
        };
        let sub_trait_def = DefinitionId {
            crate_id: 7,
            local_hash: 501,
        };
        let dyn_constraint = TypeId(10);
        interns.types.insert(TypeDescriptor {
            id: dyn_constraint,
            name: None,
            kind: TypeKind::Dynamic {
                principal: Some(trait_def),
                auto: vec![],
            },
            layout: LayoutFacts::unsized_layout(0, std::num::NonZeroU64::new(1).unwrap())
                .with_drop(DropKind::Own),
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                ..JsFacts::plain(dyn_constraint)
            },
        });
        let dyn_sub = TypeId(11);
        interns.types.insert(TypeDescriptor {
            id: dyn_sub,
            name: None,
            kind: TypeKind::Dynamic {
                principal: Some(sub_trait_def),
                auto: vec![],
            },
            layout: LayoutFacts::unsized_layout(0, std::num::NonZeroU64::new(1).unwrap())
                .with_drop(DropKind::Own),
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                ..JsFacts::plain(dyn_sub)
            },
        });

        let concrete_clean = TypeId(12);
        interns.types.insert(mk_desc(
            12,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 7,
                    local_hash: 12,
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
            DropKind::None,
        ));
        let concrete_drop = TypeId(13);
        interns.types.insert(mk_desc(
            13,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 7,
                    local_hash: 13,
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

        let rc_dyn = mk_rc_ty(&mut interns, 20, dyn_constraint);
        let slice_rc_dyn = TypeId(21);
        interns.types.insert(TypeDescriptor {
            id: slice_rc_dyn,
            name: None,
            kind: TypeKind::Slice(rc_dyn),
            layout: LayoutFacts::unsized_layout(0, std::num::NonZeroU64::new(4).unwrap())
                .with_drop(DropKind::Structural),
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                ..JsFacts::plain(slice_rc_dyn)
            },
        });
        let rc_slice = mk_rc_ty(&mut interns, 22, slice_rc_dyn);

        let s_item = interns.intern_str("LayoutItem");
        let s_f = interns.intern_str("constraints");
        let layout_item = TypeId(30);
        interns.types.insert(mk_desc(
            30,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 7,
                    local_hash: 30,
                },
                args: vec![],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_item,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_f),
                        ty: rc_slice,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            8,
            true,
            DropKind::Structural,
        ));

        let rc_item = mk_rc_ty(&mut interns, 40, layout_item);
        let rc_item_ref = mk_ref(&mut interns, 41, rc_item, false);
        let rc_item_mut = mk_ref(&mut interns, 42, rc_item, true);
        let item_ref = mk_ref(&mut interns, 43, layout_item, false);
        let ref_dyn_sub = mk_ref(&mut interns, 44, dyn_sub, false);
        let ref_dyn_constraint = mk_ref(&mut interns, 45, dyn_constraint, false);

        let d_new = mk_direct_ref(&mut interns, "rc_item_new", 101);
        let d_deref = mk_direct_ref(&mut interns, "rc_item_deref", 102);
        let d_dg = mk_direct_ref(&mut interns, "rc_item_dg", 103);
        let d_drop_concrete = mk_direct_ref(&mut interns, "drop_concrete", 104);
        let d_helper = mk_direct_ref(&mut interns, "helper_layout", 105);

        // Keep `entry` root signature free of `dyn` so `collect_dyn_principals_strict` does not
        // disqualify `Constraint` as an externally-supplied root argument.
        let mut root_eb = FuncBuilder::new(mk_item_id(1), mk_sig(vec![], unit, false));
        root_eb.terminate(FuncBuilder::ENTRY, RTerm::Return(None));

        let mut eb = FuncBuilder::new(
            d_helper.item,
            mk_sig(vec![layout_item, ref_dyn_sub], unit, false),
        );
        let b0 = FuncBuilder::ENTRY;
        let p_item = eb.param(layout_item, O);
        let p_sub = eb.param(ref_dyn_sub, O);
        let rc_v = eb.op(
            b0,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: d_new.item,
                    link_name: d_new.link_name,
                },
                args: vec![p_item],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::RcNew),
            },
            rc_item,
            O,
        );
        let rc_slot = eb.cell(rc_item, false, O);
        eb.effect(
            b0,
            OpKind::CellStore {
                cell: rc_slot,
                v: rc_v,
            },
            O,
        );
        let r_rc = eb.op(
            b0,
            OpKind::BorrowView {
                root: Root::Cell(rc_slot),
                path: vec![],
                mutable: false,
            },
            rc_item_ref,
            O,
        );
        let _ = eb.op(
            b0,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: d_deref.item,
                    link_name: d_deref.link_name,
                },
                args: vec![r_rc],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::RcDeref),
            },
            item_ref,
            O,
        );
        if matches!(case, DynCase::DroppableSubtraitUpcast) {
            let _up = eb.op(
                b0,
                OpKind::Cast {
                    kind: CastKind::DynUpcast { slot: None },
                    v: p_sub,
                    from: ref_dyn_sub,
                    to: ref_dyn_constraint,
                },
                ref_dyn_constraint,
                O,
            );
        }
        eb.effect(
            b0,
            OpKind::Drop {
                root: Root::Cell(rc_slot),
                path: vec![],
                glue: DropGlue::Direct(d_dg),
            },
            O,
        );
        eb.terminate(b0, RTerm::Return(None));

        let mk_vt = |name: &str,
                     id_h: u64,
                     concrete: TypeId,
                     tr: DefinitionId,
                     drop_fn: Option<DirectItemRef>|
         -> LinkItem {
            let vid = mk_item_id(id_h);
            LinkItem {
                name: JsName::from(name),
                kind: ItemKind::Vtable,
                js: String::new(),
                refs: BTreeSet::new(),
                zombies: vec![],
                linkage: ItemLinkage::internal(),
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
                        Some(vid),
                    ),
                    Body::Vtable(VtableBody {
                        item: vid,
                        concrete,
                        trait_ref: Some(tr),
                        drop_in_place: drop_fn,
                        size: 4,
                        align: std::num::NonZeroU64::new(4).unwrap(),
                        methods: vec![],
                    }),
                    crate::jir::origin::OriginTable::empty(mires_object::jir::StrId(0)),
                    std::sync::Arc::new(interns.clone()),
                ),
            }
        };

        let mut alloc_shim_item = mk_item(
            "__rust_alloc",
            501,
            &interns,
            BodySemantic::Ordinary,
            mk_sig(vec![], unit, false),
            vec![],
            false,
        );
        alloc_shim_item.synthesized = Some(SynthesizedItem::AllocShim {
            params: vec![],
            body: AllocShimBody::Empty,
        });

        let mut items = vec![
            mk_item(
                "entry",
                1,
                &interns,
                BodySemantic::Ordinary,
                mk_sig(vec![], unit, false),
                vec!["helper_layout"],
                true,
            ),
            mk_item(
                "helper_layout",
                105,
                &interns,
                BodySemantic::Ordinary,
                mk_sig(vec![layout_item, ref_dyn_sub], unit, false),
                vec!["rc_item_new", "rc_item_deref", "rc_item_dg", "vt_clean"],
                false,
            ),
            mk_item(
                "rc_item_new",
                101,
                &interns,
                BodySemantic::Standard(StandardOperation::RcNew),
                mk_sig(vec![layout_item], rc_item, false),
                vec![],
                false,
            ),
            mk_item(
                "rc_item_deref",
                102,
                &interns,
                BodySemantic::Standard(StandardOperation::RcDeref),
                mk_sig(vec![rc_item_ref], item_ref, false),
                vec![],
                false,
            ),
            mk_item(
                "rc_item_dg",
                103,
                &interns,
                BodySemantic::DropGlue {
                    ty: rc_item,
                    loop_bound: DropGlueLoop::General,
                },
                mk_sig(vec![rc_item_mut], unit, false),
                vec![],
                false,
            ),
            mk_vt("vt_clean", 601, concrete_clean, trait_def, None),
            alloc_shim_item,
        ];
        if matches!(case, DynCase::DroppableVtable) {
            items.push(mk_vt(
                "vt_drop",
                602,
                concrete_drop,
                trait_def,
                Some(d_drop_concrete),
            ));
        }
        if matches!(case, DynCase::DroppableSubtraitUpcast) {
            items.push(mk_vt(
                "vt_sub_drop",
                603,
                concrete_drop,
                sub_trait_def,
                Some(d_drop_concrete),
            ));
        }
        if matches!(case, DynCase::UnknownMissingBodyFn) {
            items.push(mk_item(
                "unknown_unlowered_fn",
                604,
                &interns,
                BodySemantic::Ordinary,
                mk_sig(vec![i32_ty], unit, false),
                vec![],
                false,
            ));
        }

        let mut table = BTreeMap::new();
        let mut live = BTreeSet::new();
        for item in items {
            live.insert(item.name.clone());
            table.insert(item.name.clone(), item);
        }
        let mut new_fb = FuncBuilder::new(d_new.item, mk_sig(vec![layout_item], rc_item, false));
        let _ = new_fb.param(layout_item, O);
        let c_rc = new_fb.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Unit),
            rc_item,
            O,
        );
        new_fb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(c_rc)));

        let mut deref_fb =
            FuncBuilder::new(d_deref.item, mk_sig(vec![rc_item_ref], item_ref, false));
        let _ = deref_fb.param(rc_item_ref, O);
        let c_ir = deref_fb.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Unit),
            item_ref,
            O,
        );
        deref_fb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(c_ir)));

        let mut dg_fb = FuncBuilder::new(d_dg.item, mk_sig(vec![rc_item_mut], unit, false));
        let _ = dg_fb.param(rc_item_mut, O);
        dg_fb.terminate(FuncBuilder::ENTRY, RTerm::Return(None));

        let mut funcs: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::new();
        funcs.insert(JsName::from("entry"), Ok(root_eb.finish()));
        funcs.insert(JsName::from("helper_layout"), Ok(eb.finish()));
        funcs.insert(JsName::from("rc_item_new"), Ok(new_fb.finish()));
        funcs.insert(JsName::from("rc_item_deref"), Ok(deref_fb.finish()));
        funcs.insert(JsName::from("rc_item_dg"), Ok(dg_fb.finish()));

        let opts = Opts::for_profile(mires_object::opts::Profile::ReleaseSpeed);
        let drop_glue = DropGlueIndex::default();
        // Deliberately keep `HeapPlanExt::noop_drop_dyn_tys` EMPTY so `local_noop_drop_dyn`
        // must prove `dyn Constraint` drop-free on its own!
        let mut heap = HeapPlan::default()
            .with_raw_alloc_reach(RawAllocReach::General)
            .with_native_rc(true);
        let count_observed_handles = if matches!(case, DynCase::InnerRcCountObserved) {
            TrackedSet::from_parts(false, BTreeSet::from([rc_slice]))
        } else {
            TrackedSet::empty()
        };
        heap.set_ext(HeapPlanExt {
            noop_drop_dyn_tys: BTreeSet::new(),
            native_rc: NativeRcPlan {
                raw_map_handles: TrackedSet::empty(),
                count_observed_handles,
            },
            ..HeapPlanExt::default()
        });
        let cx = ReprCx {
            opts: &opts,
            drop_glue: &drop_glue,
            heap: &heap,
        };
        let mut outcome = ReprOutcome::default();
        plan_and_commit(&table, &funcs, &live, &cx, true, &mut outcome);
        outcome.committed_rcfree_types.contains(&rc_item)
    };

    assert!(
        run(DynCase::CleanNoopWithAllocShim),
        "Rc<LayoutItem> containing Rc<[Rc<dyn Constraint>]> must commit rcfree via local_noop_drop_dyn even with empty HeapPlanExt::noop_drop_dyn_tys and AllocShim present"
    );
    assert!(
        !run(DynCase::DroppableVtable),
        "SOUNDNESS: droppable Constraint vtable MUST decline Rc<LayoutItem>"
    );
    assert!(
        !run(DynCase::DroppableSubtraitUpcast),
        "SOUNDNESS: DynUpcast from droppable subtrait to Constraint MUST decline Rc<LayoutItem>"
    );
    assert!(
        !run(DynCase::UnknownMissingBodyFn),
        "SOUNDNESS: unknown missing-body ItemKind::Fn MUST fail closed local_noop_drop_dyn"
    );
    assert!(
        !run(DynCase::InnerRcCountObserved),
        "SOUNDNESS: count-observed inner native Rc<[Rc<dyn Constraint>]> MUST decline Rc<LayoutItem>"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "covers HostBox::with_ref static closure resolution for disjoint RefCell borrows plus conflicting borrow, opaque FnPtr, and Mutex unwind-poison fail-closed negatives"
)]
fn host_box_with_ref_resolves_static_closure_and_fails_closed() {
    use mires_jir_ssa::repr::SwitchCase;
    use mires_object::jir::semantic::HostPayload;
    use mires_object::jir::types::{
        EnumTagLayout, SigAbi, SigDescriptor, SpecializedEnumRepr, VariantDescriptor, WireEnumRepr,
    };

    #[derive(Clone, Copy)]
    enum BoxCase {
        DisjointRefCellClosure,
        ConflictingBorrowInClosure,
        OpaqueFnPtrClosure,
        MutexUnwindPoisonMustFailClosed,
    }

    let run = |case: BoxCase| -> (bool, bool) {
        let use_mutex = matches!(case, BoxCase::MutexUnwindPoisonMustFailClosed);
        let mut interns = Interns::new();
        let unit = TypeId(1);
        let bool_ty = TypeId(2);
        let i32_ty = TypeId(3);
        let i64_ty = TypeId(4);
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
                signed: true,
                width: IntWidth::W32,
            },
            4,
            false,
            DropKind::None,
        ));
        interns.types.insert(mk_desc(
            4,
            TypeKind::Integer {
                signed: true,
                width: IntWidth::W64,
            },
            8,
            false,
            DropKind::None,
        ));

        let (cell_a, guard_a_ty, lock_ret_a) = if use_mutex {
            let s_ok = interns.intern_str("Ok");
            let s_err = interns.intern_str("Err");
            let s_f0 = interns.intern_str("_0");
            let s_pe = interns.intern_str("PoisonError");
            let cell = TypeId(10);
            interns.types.insert(mk_desc(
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
                        fields: IndexVec::new(),
                        meta: StructMeta {
                            candidate: StructCandidate::Mutex,
                            ..StructMeta::default()
                        },
                    },
                },
                8,
                true,
                DropKind::None,
            ));
            let guard = TypeId(11);
            interns.types.insert(mk_desc(
                11,
                TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 2,
                        local_hash: 11,
                    },
                    args: vec![i32_ty],
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name: mires_object::jir::StrId(0),
                        fields: IndexVec::new(),
                        meta: StructMeta {
                            candidate: StructCandidate::MutexGuard,
                            ..StructMeta::default()
                        },
                    },
                },
                8,
                true,
                DropKind::Structural,
            ));
            let poison = TypeId(12);
            interns.types.insert(mk_desc(
                12,
                TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 2,
                        local_hash: 12,
                    },
                    args: vec![guard],
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name: s_pe,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Name(s_f0),
                            ty: guard,
                            offset: 0,
                        }]),
                        meta: StructMeta::default(),
                    },
                },
                8,
                true,
                DropKind::Structural,
            ));
            let lock_res = TypeId(13);
            let mut res_d = mk_desc(
                13,
                TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 2,
                        local_hash: 13,
                    },
                    args: vec![guard, poison],
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Enum {
                        variants: IndexVec::from(vec![
                            VariantDescriptor {
                                name: s_ok,
                                logical_discr: 0,
                                fields: IndexVec::from(vec![FieldDescriptor {
                                    key: FieldKey::Name(s_f0),
                                    ty: guard,
                                    offset: 0,
                                }]),
                            },
                            VariantDescriptor {
                                name: s_err,
                                logical_discr: 1,
                                fields: IndexVec::from(vec![FieldDescriptor {
                                    key: FieldKey::Name(s_f0),
                                    ty: poison,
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
            res_d.js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
            interns.types.insert(res_d);
            interns.types.set_specialized_enum_repr(
                lock_res,
                SpecializedEnumRepr::ErrBox {
                    ok_variant: VariantIdx(0),
                    ok_field: FieldIdx(0),
                    err_variant: VariantIdx(1),
                    err_field: FieldIdx(0),
                },
            );
            (cell, guard, lock_res)
        } else {
            let (cell, gref, _) = mk_refcell_bundle(&mut interns, 10, i32_ty);
            (cell, gref, gref)
        };
        let guard_a_mut_ty = TypeId(12);
        let (cell_b, guard_b_ty, _) = mk_refcell_bundle(&mut interns, 20, i64_ty);

        let cell_a_ref = mk_ref(&mut interns, 30, cell_a, false);
        let guard_a_ref_mut = mk_ref(&mut interns, 31, guard_a_ty, true);
        let guard_a_mut_ref_mut = mk_ref(&mut interns, 32, guard_a_mut_ty, true);
        let cell_b_ref = mk_ref(&mut interns, 33, cell_b, false);
        let guard_b_ref_mut = mk_ref(&mut interns, 34, guard_b_ty, true);

        let clos_def = DefinitionId {
            crate_id: 5,
            local_hash: 800,
        };
        let clos_ty = TypeId(50);
        interns.types.insert(mk_desc(
            50,
            TypeKind::Closure {
                def: clos_def,
                upvars: vec![],
                fn_pointer_shim: None,
            },
            0,
            false,
            DropKind::None,
        ));
        let fn_sig_id = interns.intern_sig(SigDescriptor {
            inputs: vec![cell_b_ref],
            output: unit,
            abi: SigAbi::Rust,
            track_caller: false,
            unwind: false,
        });
        let fn_ptr_ty = TypeId(51);
        interns.types.insert(mk_desc(
            51,
            TypeKind::FnPtr { sig: fn_sig_id },
            4,
            false,
            DropKind::None,
        ));
        let box_handle_ty = TypeId(52);
        let bh_d = mk_desc(
            52,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 5,
                    local_hash: 52,
                },
                args: vec![],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::Host,
                kind: AdtKind::Struct {
                    name: mires_object::jir::StrId(0),
                    fields: IndexVec::new(),
                    meta: StructMeta {
                        boundary_kind: StructBoundaryKind::HostAny,
                        ..StructMeta::default()
                    },
                },
            },
            4,
            false,
            DropKind::None,
        );
        interns.types.insert(bh_d);

        let s_boxref = interns.intern_str("mires.host.boxref");
        let d_a_new = mk_direct_ref(&mut interns, "cell_a_new", 101);
        let d_a_borrow = mk_direct_ref(&mut interns, "cell_a_borrow", 102);
        let d_a_bmut = mk_direct_ref(&mut interns, "cell_a_bmut", 103);
        let d_a_gdg = mk_direct_ref(&mut interns, "guard_a_dg", 104);
        let d_a_gmdg = mk_direct_ref(&mut interns, "guard_a_mut_dg", 105);
        let d_b_new = mk_direct_ref(&mut interns, "cell_b_new", 201);
        let d_b_borrow = mk_direct_ref(&mut interns, "cell_b_borrow", 202);
        let d_b_gdg = mk_direct_ref(&mut interns, "guard_b_dg", 203);

        let clos_item_id = ItemId {
            definition: clos_def,
            instantiation: clos_ty.0,
        };
        let clos_arg_ty = if matches!(case, BoxCase::ConflictingBorrowInClosure) {
            cell_a_ref
        } else {
            cell_b_ref
        };
        let mut cb = FuncBuilder::new(
            clos_item_id,
            mk_sig(vec![clos_ty, clos_arg_ty], unit, false),
        );
        let _c_env = cb.param(clos_ty, O);
        let c_arg = cb.param(clos_arg_ty, O);
        if matches!(case, BoxCase::ConflictingBorrowInClosure) {
            let gm = cb.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: d_a_bmut.item,
                        link_name: d_a_bmut.link_name,
                    },
                    args: vec![c_arg],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::RefCellBorrowMut),
                },
                guard_a_mut_ty,
                O,
            );
            cb.effect(
                FuncBuilder::ENTRY,
                OpKind::Drop {
                    root: Root::Value(gm),
                    path: vec![],
                    glue: DropGlue::Direct(d_a_gmdg),
                },
                O,
            );
        } else if !use_mutex {
            let gb = cb.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: d_b_borrow.item,
                        link_name: d_b_borrow.link_name,
                    },
                    args: vec![c_arg],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::RefCellBorrow),
                },
                guard_b_ty,
                O,
            );
            cb.effect(
                FuncBuilder::ENTRY,
                OpKind::Drop {
                    root: Root::Value(gb),
                    path: vec![],
                    glue: DropGlue::Direct(d_b_gdg),
                },
                O,
            );
        }
        cb.terminate(FuncBuilder::ENTRY, RTerm::Return(None));

        let mut eb = FuncBuilder::new(mk_item_id(1), mk_sig(vec![box_handle_ty], unit, false));
        let b0 = FuncBuilder::ENTRY;
        let p_box = eb.param(box_handle_ty, O);
        let c1 = eb.op(
            b0,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            i32_ty,
            O,
        );
        let c2 = eb.op(
            b0,
            OpKind::Const(ConstTree::Scalar {
                bits: 2,
                width: IntWidth::W64,
            }),
            i64_ty,
            O,
        );
        let ca_v = eb.op(
            b0,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: d_a_new.item,
                    link_name: d_a_new.link_name,
                },
                args: vec![c1],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(if use_mutex {
                    StandardOperation::MutexNew
                } else {
                    StandardOperation::RefCellNew
                }),
            },
            cell_a,
            O,
        );
        let ca_slot = eb.cell(cell_a, false, O);
        eb.effect(
            b0,
            OpKind::CellStore {
                cell: ca_slot,
                v: ca_v,
            },
            O,
        );
        let cb_v = eb.op(
            b0,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: d_b_new.item,
                    link_name: d_b_new.link_name,
                },
                args: vec![c2],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::RefCellNew),
            },
            cell_b,
            O,
        );
        let cb_slot = eb.cell(cell_b, false, O);
        eb.effect(
            b0,
            OpKind::CellStore {
                cell: cb_slot,
                v: cb_v,
            },
            O,
        );
        let r_a = eb.op(
            b0,
            OpKind::BorrowView {
                root: Root::Cell(ca_slot),
                path: vec![],
                mutable: false,
            },
            cell_a_ref,
            O,
        );
        let lock_val = eb.op(
            b0,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: d_a_borrow.item,
                    link_name: d_a_borrow.link_name,
                },
                args: vec![r_a],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(if use_mutex {
                    StandardOperation::MutexLock
                } else {
                    StandardOperation::RefCellBorrow
                }),
            },
            lock_ret_a,
            O,
        );
        let (work_bb, ga) = if use_mutex {
            let discr = eb.op(b0, OpKind::Discriminant(lock_val), bool_ty, O);
            let b_ok = eb.block();
            let b_err = eb.block();
            eb.terminate(
                b0,
                RTerm::Switch {
                    scrut: discr,
                    scrut_ty: bool_ty,
                    cases: vec![SwitchCase {
                        value: 0,
                        target: BlockTarget::bare(b_ok),
                    }],
                    default: BlockTarget::bare(b_err),
                },
            );
            eb.terminate(b_err, RTerm::Unreachable);
            let g = eb.op(
                b_ok,
                OpKind::Field {
                    base: lock_val,
                    variant: Some(0),
                    field: 0,
                },
                guard_a_ty,
                O,
            );
            (b_ok, g)
        } else {
            (b0, lock_val)
        };

        let clos_val = if matches!(case, BoxCase::OpaqueFnPtrClosure) {
            eb.op(work_bb, OpKind::Const(ConstTree::Unit), fn_ptr_ty, O)
        } else {
            eb.op(work_bb, OpKind::Const(ConstTree::Unit), clos_ty, O)
        };
        eb.effect(
            work_bb,
            OpKind::Host {
                payload: HostPayload::Marker {
                    section: s_boxref,
                    def: DefinitionId {
                        crate_id: 9,
                        local_hash: 1,
                    },
                    helpers: vec![],
                },
                args: vec![p_box, clos_val],
            },
            O,
        );
        eb.effect(
            work_bb,
            OpKind::Drop {
                root: Root::Value(ga),
                path: vec![],
                glue: DropGlue::Direct(d_a_gdg),
            },
            O,
        );
        eb.terminate(work_bb, RTerm::Return(None));

        let mut clos_item = mk_item(
            "box_closure",
            800,
            &interns,
            BodySemantic::Ordinary,
            mk_sig(vec![clos_ty, clos_arg_ty], unit, false),
            if matches!(case, BoxCase::ConflictingBorrowInClosure) {
                vec!["cell_a_bmut", "guard_a_mut_dg"]
            } else if !use_mutex {
                vec!["cell_b_borrow", "guard_b_dg"]
            } else {
                vec![]
            },
            false,
        );
        clos_item.jir = crate::item::LinkJir::from_decoded(
            crate::jir::summary::ItemSummary::synthetic_available(
                JsName::from("box_closure"),
                Some(clos_item_id),
            ),
            Body::Function(FnBody {
                item: clos_item_id,
                locals: IndexVec::new(),
                blocks: IndexVec::new(),
                semantic: BodySemantic::Ordinary,
                signature: mk_sig(vec![clos_ty, clos_arg_ty], unit, false),
            }),
            crate::jir::origin::OriginTable::empty(mires_object::jir::StrId(0)),
            std::sync::Arc::new(interns.clone()),
        );

        let items = vec![
            mk_item(
                "entry",
                1,
                &interns,
                BodySemantic::Ordinary,
                mk_sig(vec![box_handle_ty], unit, false),
                vec![
                    "cell_a_new",
                    "cell_a_borrow",
                    "guard_a_dg",
                    "cell_b_new",
                    "box_closure",
                ],
                true,
            ),
            mk_item(
                "cell_a_new",
                101,
                &interns,
                BodySemantic::Standard(if use_mutex {
                    StandardOperation::MutexNew
                } else {
                    StandardOperation::RefCellNew
                }),
                mk_sig(vec![i32_ty], cell_a, false),
                vec![],
                false,
            ),
            mk_item(
                "cell_a_borrow",
                102,
                &interns,
                BodySemantic::Standard(if use_mutex {
                    StandardOperation::MutexLock
                } else {
                    StandardOperation::RefCellBorrow
                }),
                mk_sig(vec![cell_a_ref], lock_ret_a, false),
                vec![],
                false,
            ),
            mk_item(
                "cell_a_bmut",
                103,
                &interns,
                BodySemantic::Standard(StandardOperation::RefCellBorrowMut),
                mk_sig(vec![cell_a_ref], guard_a_mut_ty, false),
                vec![],
                false,
            ),
            mk_item(
                "guard_a_dg",
                104,
                &interns,
                BodySemantic::DropGlue {
                    ty: guard_a_ty,
                    loop_bound: DropGlueLoop::General,
                },
                mk_sig(vec![guard_a_ref_mut], unit, false),
                vec![],
                false,
            ),
            mk_item(
                "guard_a_mut_dg",
                105,
                &interns,
                BodySemantic::DropGlue {
                    ty: guard_a_mut_ty,
                    loop_bound: DropGlueLoop::General,
                },
                mk_sig(vec![guard_a_mut_ref_mut], unit, false),
                vec![],
                false,
            ),
            mk_item(
                "cell_b_new",
                201,
                &interns,
                BodySemantic::Standard(StandardOperation::RefCellNew),
                mk_sig(vec![i64_ty], cell_b, false),
                vec![],
                false,
            ),
            mk_item(
                "cell_b_borrow",
                202,
                &interns,
                BodySemantic::Standard(StandardOperation::RefCellBorrow),
                mk_sig(vec![cell_b_ref], guard_b_ty, false),
                vec![],
                false,
            ),
            mk_item(
                "guard_b_dg",
                203,
                &interns,
                BodySemantic::DropGlue {
                    ty: guard_b_ty,
                    loop_bound: DropGlueLoop::General,
                },
                mk_sig(vec![guard_b_ref_mut], unit, false),
                vec![],
                false,
            ),
            clos_item,
        ];

        let mut table = BTreeMap::new();
        let mut live = BTreeSet::new();
        for item in items {
            live.insert(item.name.clone());
            table.insert(item.name.clone(), item);
        }
        let mut funcs: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::new();
        funcs.insert(JsName::from("entry"), Ok(eb.finish()));
        funcs.insert(JsName::from("box_closure"), Ok(cb.finish()));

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
        (
            outcome.committed_rc_cell_types.contains(&cell_a),
            outcome.committed_rc_cell_types.contains(&cell_b),
        )
    };

    assert_eq!(
        run(BoxCase::DisjointRefCellClosure),
        (true, true),
        "HostBox::with_ref with static closure borrowing disjoint RefCell must commit both cells"
    );
    assert!(
        !run(BoxCase::ConflictingBorrowInClosure).0,
        "SOUNDNESS: HostBox::with_ref closure mutably borrowing already-borrowed RefCell MUST fail closed"
    );
    assert!(
        !run(BoxCase::OpaqueFnPtrClosure).0,
        "SOUNDNESS: HostBox::with_ref with opaque FnPtr closure MUST fail closed"
    );
    assert!(
        !run(BoxCase::MutexUnwindPoisonMustFailClosed).0,
        "SOUNDNESS: Mutex lock held across HostBox::with_ref (may throw) MUST fail closed due to unwind-poisoning"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "covers Stage-2 RefCell gates: Drop(DropGlue::None) guard release, BodySemantic::DropGlue value-field access, and zero-init RefCell Aggregate, plus fail-closed negatives for each"
)]
fn stage2_refcell_drop_none_drop_glue_value_and_zero_init_aggregate() {
    use mires_jir_ssa::repr::Proj;

    #[derive(Clone, Copy)]
    enum Stage2Case {
        DropNoneSequentialRelease,
        DropNoneOverlappingConflict,
        DropGlueReadsValueField,
        DropGlueReadsBorrowField,
        OrdinaryFnReadsValueField,
        ZeroInitAggregate,
        NonZeroBorrowAggregate,
    }

    let run = |case: Stage2Case| -> bool {
        let mut interns = Interns::new();
        let unit = TypeId(1);
        let isize_ty = TypeId(2);
        let i32_ty = TypeId(3);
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
            TypeKind::Integer {
                signed: true,
                width: IntWidth::W32,
            },
            4,
            false,
            DropKind::None,
        ));

        let s_borrow = interns.intern_str("borrow");
        let s_value = interns.intern_str("value");
        let s_rcell = interns.intern_str("RefCell");
        let cell_ty = TypeId(10);
        interns.types.insert(mk_desc(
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
                    name: s_rcell,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(s_borrow),
                            ty: isize_ty,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_value),
                            ty: i32_ty,
                            offset: 4,
                        },
                    ]),
                    meta: StructMeta {
                        candidate: StructCandidate::RefCell,
                        ..StructMeta::default()
                    },
                },
            },
            8,
            true,
            DropKind::None,
        ));
        let guard_ref_ty = TypeId(11);
        interns.types.insert(mk_desc(
            11,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 11,
                },
                args: vec![i32_ty],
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
        ));
        let guard_mut_ty = TypeId(12);
        interns.types.insert(mk_desc(
            12,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 12,
                },
                args: vec![i32_ty],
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
        ));

        let s_wrap = interns.intern_str("Wrap");
        let s_cell = interns.intern_str("cell");
        let wrap_ty = TypeId(15);
        interns.types.insert(mk_desc(
            15,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 5,
                    local_hash: 15,
                },
                args: vec![],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_wrap,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_cell),
                        ty: cell_ty,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            8,
            true,
            DropKind::Structural,
        ));

        let cell_ref = mk_ref(&mut interns, 20, cell_ty, false);
        let wrap_mut = mk_ref(&mut interns, 21, wrap_ty, true);
        let i32_mut = mk_ref(&mut interns, 22, i32_ty, true);

        let d_new = mk_direct_ref(&mut interns, "cell_new", 101);
        let d_borrow = mk_direct_ref(&mut interns, "cell_borrow", 102);
        let d_bmut = mk_direct_ref(&mut interns, "cell_bmut", 103);
        let d_helper_dg = mk_direct_ref(&mut interns, "wrap_drop_glue", 104);

        let mut eb = FuncBuilder::new(mk_item_id(1), mk_sig(vec![], unit, false));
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
        let cell_v = match case {
            Stage2Case::ZeroInitAggregate | Stage2Case::NonZeroBorrowAggregate => {
                let borrow_bits = if matches!(case, Stage2Case::ZeroInitAggregate) {
                    0u128
                } else {
                    u32::MAX as u128
                };
                let cb = eb.op(
                    b0,
                    OpKind::Const(ConstTree::Scalar {
                        bits: borrow_bits,
                        width: IntWidth::W32,
                    }),
                    isize_ty,
                    O,
                );
                eb.op(
                    b0,
                    OpKind::Aggregate {
                        ty: cell_ty,
                        variant: 0,
                        fields: vec![cb, c42],
                        active_field: None,
                    },
                    cell_ty,
                    O,
                )
            }
            Stage2Case::DropNoneSequentialRelease
            | Stage2Case::DropNoneOverlappingConflict
            | Stage2Case::DropGlueReadsValueField
            | Stage2Case::DropGlueReadsBorrowField
            | Stage2Case::OrdinaryFnReadsValueField => eb.op(
                b0,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: d_new.item,
                        link_name: d_new.link_name,
                    },
                    args: vec![c42],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::RefCellNew),
                },
                cell_ty,
                O,
            ),
        };
        let cell_slot = eb.cell(cell_ty, false, O);
        eb.effect(
            b0,
            OpKind::CellStore {
                cell: cell_slot,
                v: cell_v,
            },
            O,
        );
        let r_c = eb.op(
            b0,
            OpKind::BorrowView {
                root: Root::Cell(cell_slot),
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
                    item: d_borrow.item,
                    link_name: d_borrow.link_name,
                },
                args: vec![r_c],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::RefCellBorrow),
            },
            guard_ref_ty,
            O,
        );
        if matches!(case, Stage2Case::DropNoneOverlappingConflict) {
            let g2 = eb.op(
                b0,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: d_bmut.item,
                        link_name: d_bmut.link_name,
                    },
                    args: vec![r_c],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::RefCellBorrowMut),
                },
                guard_mut_ty,
                O,
            );
            eb.effect(
                b0,
                OpKind::Drop {
                    root: Root::Value(g2),
                    path: vec![],
                    glue: DropGlue::None,
                },
                O,
            );
            eb.effect(
                b0,
                OpKind::Drop {
                    root: Root::Value(g1),
                    path: vec![],
                    glue: DropGlue::None,
                },
                O,
            );
        } else {
            eb.effect(
                b0,
                OpKind::Drop {
                    root: Root::Value(g1),
                    path: vec![],
                    glue: DropGlue::None,
                },
                O,
            );
            let g2 = eb.op(
                b0,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: d_bmut.item,
                        link_name: d_bmut.link_name,
                    },
                    args: vec![r_c],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::RefCellBorrowMut),
                },
                guard_mut_ty,
                O,
            );
            eb.effect(
                b0,
                OpKind::Drop {
                    root: Root::Value(g2),
                    path: vec![],
                    glue: DropGlue::None,
                },
                O,
            );
        }

        if matches!(
            case,
            Stage2Case::DropGlueReadsValueField
                | Stage2Case::DropGlueReadsBorrowField
                | Stage2Case::OrdinaryFnReadsValueField
        ) {
            let loaded_cell = eb.op(b0, OpKind::CellLoad(cell_slot), cell_ty, O);
            let wrap_v = eb.op(
                b0,
                OpKind::Aggregate {
                    ty: wrap_ty,
                    variant: 0,
                    fields: vec![loaded_cell],
                    active_field: None,
                },
                wrap_ty,
                O,
            );
            let wrap_slot = eb.cell(wrap_ty, false, O);
            eb.effect(
                b0,
                OpKind::CellStore {
                    cell: wrap_slot,
                    v: wrap_v,
                },
                O,
            );
            let r_wmut = eb.op(
                b0,
                OpKind::BorrowView {
                    root: Root::Cell(wrap_slot),
                    path: vec![],
                    mutable: true,
                },
                wrap_mut,
                O,
            );
            eb.effect(
                b0,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: d_helper_dg.item,
                        link_name: d_helper_dg.link_name,
                    },
                    args: vec![r_wmut],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                O,
            );
        }
        eb.terminate(b0, RTerm::Return(None));

        let mut dgb = FuncBuilder::new(d_helper_dg.item, mk_sig(vec![wrap_mut], unit, false));
        let p_w = dgb.param(wrap_mut, O);
        let (field_idx, field_ty) = if matches!(case, Stage2Case::DropGlueReadsBorrowField) {
            (0, isize_ty)
        } else {
            (1, i32_ty)
        };
        let _f_ref = dgb.op(
            FuncBuilder::ENTRY,
            OpKind::BorrowView {
                root: Root::Value(p_w),
                path: vec![
                    Proj::Deref,
                    Proj::Field {
                        field: 0,
                        ty: cell_ty,
                    },
                    Proj::Field {
                        field: field_idx,
                        ty: field_ty,
                    },
                ],
                mutable: true,
            },
            i32_mut,
            O,
        );
        dgb.effect(
            FuncBuilder::ENTRY,
            OpKind::Drop {
                root: Root::Value(p_w),
                path: vec![
                    Proj::Deref,
                    Proj::Field {
                        field: 0,
                        ty: cell_ty,
                    },
                    Proj::Field {
                        field: field_idx,
                        ty: field_ty,
                    },
                ],
                glue: DropGlue::None,
            },
            O,
        );
        dgb.terminate(FuncBuilder::ENTRY, RTerm::Return(None));

        let helper_sem = if matches!(case, Stage2Case::OrdinaryFnReadsValueField) {
            BodySemantic::Ordinary
        } else {
            // Enclosing struct's `DropGlue` (NOT `RefCell`'s own replaced `CellOpKind::DropGlue`)
            // so `wrap_drop_glue` is audited directly by Stage-2 `rc_cell`!
            BodySemantic::DropGlue {
                ty: wrap_ty,
                loop_bound: DropGlueLoop::General,
            }
        };

        let mut entry_refs = vec!["cell_new", "cell_borrow", "cell_bmut"];
        if matches!(
            case,
            Stage2Case::DropGlueReadsValueField
                | Stage2Case::DropGlueReadsBorrowField
                | Stage2Case::OrdinaryFnReadsValueField
        ) {
            entry_refs.push("wrap_drop_glue");
        }
        let items = vec![
            mk_item(
                "entry",
                1,
                &interns,
                BodySemantic::Ordinary,
                mk_sig(vec![], unit, false),
                entry_refs,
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
                "cell_borrow",
                102,
                &interns,
                BodySemantic::Standard(StandardOperation::RefCellBorrow),
                mk_sig(vec![cell_ref], guard_ref_ty, false),
                vec![],
                false,
            ),
            mk_item(
                "cell_bmut",
                103,
                &interns,
                BodySemantic::Standard(StandardOperation::RefCellBorrowMut),
                mk_sig(vec![cell_ref], guard_mut_ty, false),
                vec![],
                false,
            ),
            mk_item(
                "wrap_drop_glue",
                104,
                &interns,
                helper_sem,
                mk_sig(vec![wrap_mut], unit, false),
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
        funcs.insert(JsName::from("entry"), Ok(eb.finish()));
        funcs.insert(JsName::from("wrap_drop_glue"), Ok(dgb.finish()));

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
    };

    assert!(
        run(Stage2Case::DropNoneSequentialRelease),
        "Stage-2 Drop(DropGlue::None) on Ref guard must release token so subsequent borrow_mut commits"
    );
    assert!(
        !run(Stage2Case::DropNoneOverlappingConflict),
        "SOUNDNESS: borrow_mut before Drop(DropGlue::None) MUST fail closed"
    );
    assert!(
        run(Stage2Case::DropGlueReadsValueField),
        "Stage-2 BodySemantic::DropGlue projecting/dropping RefCell::value must commit"
    );
    assert!(
        !run(Stage2Case::DropGlueReadsBorrowField),
        "SOUNDNESS: BodySemantic::DropGlue reading RefCell::borrow MUST fail closed"
    );
    assert!(
        !run(Stage2Case::OrdinaryFnReadsValueField),
        "SOUNDNESS: ordinary (non-DropGlue) function projecting RefCell::value MUST fail closed"
    );
    assert!(
        run(Stage2Case::ZeroInitAggregate),
        "Stage-2 zero-initialized Aggregate(RefCell, [0, val]) must commit"
    );
    assert!(
        !run(Stage2Case::NonZeroBorrowAggregate),
        "SOUNDNESS: Aggregate(RefCell, [-1, val]) with non-zero borrow flag MUST fail closed"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "covers BuiltinCollectionIndex transitive &mut Option<JsValue> block-param phi tracking for inlined Option::get_or_insert_with(WeakSet::new) + WeakSet::add, plus tainted-store and escaping-ref fail-closed negatives"
)]
fn builtin_collection_inlined_option_get_or_insert_with_phi_and_fail_closed() {
    use mires_jir_ssa::repr::{Proj, SwitchCase};
    use mires_marker_abi::descriptor::{BindingRoot, Descriptor, JsOp, MemberRoot, ReturnKind};
    use mires_object::jir::semantic::HostPayload;
    use mires_object::jir::types::{
        EnumBoundaryKind, EnumTagLayout, VariantDescriptor, WireEnumRepr,
    };

    #[derive(Clone, Copy)]
    enum PhiCase {
        InlinedGetOrInsertPhi,
        TaintedUnknownStore,
        EscapingMutRef,
    }

    let run = |case: PhiCase| -> bool {
        let mut interns = Interns::new();
        let unit = TypeId(1);
        let bool_ty = TypeId(2);
        let i32_ty = TypeId(3);
        let js_val = TypeId(4);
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
                signed: true,
                width: IntWidth::W32,
            },
            4,
            false,
            DropKind::None,
        ));
        let jv_d = mk_desc(
            4,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 8,
                    local_hash: 4,
                },
                args: vec![],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::Host,
                kind: AdtKind::Struct {
                    name: mires_object::jir::StrId(0),
                    fields: IndexVec::new(),
                    meta: StructMeta {
                        boundary_kind: StructBoundaryKind::HostAny,
                        ..StructMeta::default()
                    },
                },
            },
            4,
            false,
            DropKind::None,
        );
        interns.types.insert(jv_d);

        let s_none = interns.intern_str("None");
        let s_some = interns.intern_str("Some");
        let s_f0 = interns.intern_str("_0");
        let opt_js_val = TypeId(5);
        let mut opt_d = mk_desc(
            5,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 5,
                },
                args: vec![js_val],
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
                                ty: js_val,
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
            8,
            true,
            DropKind::None,
        );
        opt_d.js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
        interns.types.insert(opt_d);

        let s_ctx = interns.intern_str("Ctx");
        let s_back = interns.intern_str("back_edges");
        let ctx_ty = TypeId(6);
        interns.types.insert(mk_desc(
            6,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 8,
                    local_hash: 6,
                },
                args: vec![],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_ctx,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_back),
                        ty: opt_js_val,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            8,
            true,
            DropKind::None,
        ));
        let mut_opt_ref = mk_ref(&mut interns, 7, opt_js_val, true);
        let mut_js_ref = mk_ref(&mut interns, 8, js_val, true);

        let (cell_ty, guard_ref_ty, _) = mk_refcell_bundle(&mut interns, 10, i32_ty);
        let cell_ref = mk_ref(&mut interns, 13, cell_ty, false);
        let guard_ref_mut = mk_ref(&mut interns, 14, guard_ref_ty, true);

        let encode_desc = |interns: &mut Interns, desc: Descriptor| {
            let s = desc.encode();
            interns.intern_bytes(
                s.strip_prefix(crate::descriptor::PREFIX)
                    .expect("prefix")
                    .as_bytes(),
            )
        };
        let b_new_ws = encode_desc(
            &mut interns,
            Descriptor {
                op: JsOp::New {
                    root: BindingRoot::Global,
                    return_kind: ReturnKind::Plain,
                    variadic: false,
                },
                name: "WeakSet".to_owned(),
                slots: BTreeMap::new(),
            },
        );
        let b_ws_add = encode_desc(
            &mut interns,
            Descriptor {
                op: JsOp::Method {
                    root: MemberRoot::Argument,
                    return_kind: ReturnKind::Plain,
                    variadic: false,
                },
                name: "add".to_owned(),
                slots: BTreeMap::new(),
            },
        );

        let d_cell_new = mk_direct_ref(&mut interns, "cell_new", 200);
        let d_cell_borrow = mk_direct_ref(&mut interns, "cell_borrow", 201);
        let d_guard_dg = mk_direct_ref(&mut interns, "guard_dg", 202);
        let d_escape_opt = mk_direct_ref(&mut interns, "escape_opt_mut", 203);

        let mut eb = FuncBuilder::new(mk_item_id(1), mk_sig(vec![js_val, opt_js_val], unit, false));
        let b0 = FuncBuilder::ENTRY;
        let p_key = eb.param(js_val, O);
        let p_unknown_opt = eb.param(opt_js_val, O);

        let c1 = eb.op(
            b0,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            i32_ty,
            O,
        );
        let cell_v = eb.op(
            b0,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: d_cell_new.item,
                    link_name: d_cell_new.link_name,
                },
                args: vec![c1],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::RefCellNew),
            },
            cell_ty,
            O,
        );
        let cell_slot = eb.cell(cell_ty, false, O);
        eb.effect(
            b0,
            OpKind::CellStore {
                cell: cell_slot,
                v: cell_v,
            },
            O,
        );
        let none_v = eb.op(
            b0,
            OpKind::Aggregate {
                ty: opt_js_val,
                variant: 0,
                fields: vec![],
                active_field: None,
            },
            opt_js_val,
            O,
        );
        let ctx_v = eb.op(
            b0,
            OpKind::Aggregate {
                ty: ctx_ty,
                variant: 0,
                fields: vec![none_v],
                active_field: None,
            },
            ctx_ty,
            O,
        );
        let ctx_slot = eb.cell(ctx_ty, false, O);
        eb.effect(
            b0,
            OpKind::CellStore {
                cell: ctx_slot,
                v: ctx_v,
            },
            O,
        );

        let r_c = eb.op(
            b0,
            OpKind::BorrowView {
                root: Root::Cell(cell_slot),
                path: vec![],
                mutable: false,
            },
            cell_ref,
            O,
        );
        let g = eb.op(
            b0,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: d_cell_borrow.item,
                    link_name: d_cell_borrow.link_name,
                },
                args: vec![r_c],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::RefCellBorrow),
            },
            guard_ref_ty,
            O,
        );

        // Inlined `ctx.back_edges.get_or_insert_with(|| WeakSet::new())` passing `&mut Option<JsValue>`
        // through `Copy` + a block-param phi before `StoreThrough` and `BorrowView([Deref, Field(0)])`!
        let r_opt = eb.op(
            b0,
            OpKind::BorrowView {
                root: Root::Cell(ctx_slot),
                path: vec![Proj::Field {
                    field: 0,
                    ty: opt_js_val,
                }],
                mutable: true,
            },
            mut_opt_ref,
            O,
        );
        let r_opt_copy = eb.op(b0, OpKind::Copy(r_opt), mut_opt_ref, O);

        let b_check = eb.block();
        let phi_opt_ref = eb.block_param(b_check, mut_opt_ref, O);
        let b_init = eb.block();
        let b_join = eb.block();
        let phi_ws_ref = eb.block_param(b_join, mut_js_ref, O);

        eb.terminate(
            b0,
            RTerm::Goto(BlockTarget {
                block: b_check,
                args: vec![r_opt_copy],
            }),
        );

        let loaded_opt = eb.op(b_check, OpKind::Deref(phi_opt_ref), opt_js_val, O);
        let discr = eb.op(b_check, OpKind::Discriminant(loaded_opt), bool_ty, O);
        let existing_ws_ref = eb.op(
            b_check,
            OpKind::BorrowView {
                root: Root::Value(phi_opt_ref),
                path: vec![
                    Proj::Deref,
                    Proj::Downcast { variant: 1 },
                    Proj::Field {
                        field: 0,
                        ty: js_val,
                    },
                ],
                mutable: true,
            },
            mut_js_ref,
            O,
        );
        eb.terminate(
            b_check,
            RTerm::Switch {
                scrut: discr,
                scrut_ty: bool_ty,
                cases: vec![SwitchCase {
                    value: 0,
                    target: BlockTarget::bare(b_init),
                }],
                default: BlockTarget {
                    block: b_join,
                    args: vec![existing_ws_ref],
                },
            },
        );

        match case {
            PhiCase::InlinedGetOrInsertPhi => {
                let ws_new = eb.op(
                    b_init,
                    OpKind::Host {
                        payload: HostPayload::Extern(b_new_ws),
                        args: vec![],
                    },
                    js_val,
                    O,
                );
                let some_ws = eb.op(
                    b_init,
                    OpKind::Aggregate {
                        ty: opt_js_val,
                        variant: 1,
                        fields: vec![ws_new],
                        active_field: None,
                    },
                    opt_js_val,
                    O,
                );
                eb.effect(
                    b_init,
                    OpKind::StoreThrough {
                        ptr: phi_opt_ref,
                        v: some_ws,
                    },
                    O,
                );
            }
            PhiCase::TaintedUnknownStore => {
                eb.effect(
                    b_init,
                    OpKind::StoreThrough {
                        ptr: phi_opt_ref,
                        v: p_unknown_opt,
                    },
                    O,
                );
            }
            PhiCase::EscapingMutRef => {
                eb.effect(
                    b_init,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: d_escape_opt.item,
                            link_name: d_escape_opt.link_name,
                        },
                        args: vec![phi_opt_ref],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                    O,
                );
            }
        }
        let inited_ws_ref = eb.op(
            b_init,
            OpKind::BorrowView {
                root: Root::Value(phi_opt_ref),
                path: vec![
                    Proj::Deref,
                    Proj::Downcast { variant: 1 },
                    Proj::Field {
                        field: 0,
                        ty: js_val,
                    },
                ],
                mutable: true,
            },
            mut_js_ref,
            O,
        );
        eb.terminate(
            b_init,
            RTerm::Goto(BlockTarget {
                block: b_join,
                args: vec![inited_ws_ref],
            }),
        );

        let ws_val = eb.op(b_join, OpKind::Deref(phi_ws_ref), js_val, O);
        let _ = eb.op(
            b_join,
            OpKind::Host {
                payload: HostPayload::Extern(b_ws_add),
                args: vec![ws_val, p_key],
            },
            js_val,
            O,
        );
        eb.effect(
            b_join,
            OpKind::Drop {
                root: Root::Value(g),
                path: vec![],
                glue: DropGlue::Direct(d_guard_dg),
            },
            O,
        );
        eb.terminate(b_join, RTerm::Return(None));

        let mut esc_b = FuncBuilder::new(d_escape_opt.item, mk_sig(vec![mut_opt_ref], unit, false));
        let _ = esc_b.param(mut_opt_ref, O);
        esc_b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));

        let mut entry_refs = vec!["cell_new", "cell_borrow", "guard_dg"];
        if matches!(case, PhiCase::EscapingMutRef) {
            entry_refs.push("escape_opt_mut");
        }
        let items = vec![
            mk_item(
                "entry",
                1,
                &interns,
                BodySemantic::Ordinary,
                mk_sig(vec![js_val, opt_js_val], unit, false),
                entry_refs,
                true,
            ),
            mk_item(
                "cell_new",
                200,
                &interns,
                BodySemantic::Standard(StandardOperation::RefCellNew),
                mk_sig(vec![i32_ty], cell_ty, false),
                vec![],
                false,
            ),
            mk_item(
                "cell_borrow",
                201,
                &interns,
                BodySemantic::Standard(StandardOperation::RefCellBorrow),
                mk_sig(vec![cell_ref], guard_ref_ty, false),
                vec![],
                false,
            ),
            mk_item(
                "guard_dg",
                202,
                &interns,
                BodySemantic::DropGlue {
                    ty: guard_ref_ty,
                    loop_bound: DropGlueLoop::General,
                },
                mk_sig(vec![guard_ref_mut], unit, false),
                vec![],
                false,
            ),
            mk_item(
                "escape_opt_mut",
                203,
                &interns,
                BodySemantic::Ordinary,
                mk_sig(vec![mut_opt_ref], unit, false),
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
        funcs.insert(JsName::from("entry"), Ok(eb.finish()));
        funcs.insert(JsName::from("escape_opt_mut"), Ok(esc_b.finish()));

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
    };

    assert!(
        run(PhiCase::InlinedGetOrInsertPhi),
        "RefCell borrow held across inlined Option::get_or_insert_with(&mut ctx.back_edges) block-param phi + WeakSet::add must commit"
    );
    assert!(
        !run(PhiCase::TaintedUnknownStore),
        "SOUNDNESS: storing unknown Option<JsValue> through &mut ctx.back_edges phi MUST taint provenance to Top and fail closed"
    );
    assert!(
        !run(PhiCase::EscapingMutRef),
        "SOUNDNESS: escaping &mut ctx.back_edges phi into a function call MUST taint provenance to Top and fail closed"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "tests Task 1 (OpaqueToJs/OpaqueFromJs vs RawFromJs fail-closed) for local_noop_drop_dyn"
)]
fn task1_opaque_to_from_js_preserves_local_noop_drop_dyn_and_raw_fails_closed() {
    use mires_object::jir::semantic::{HostPayload, VtableBody};

    #[derive(Clone, Copy)]
    enum Mode {
        OpaqueRoundTrip,
        FailRawFromJs,
    }

    let run = |mode: Mode| -> bool {
        let mut interns = Interns::new();
        let unit = TypeId(1);
        let js_val = TypeId(2);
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

        let trait_def = DefinitionId {
            crate_id: 7,
            local_hash: 9001,
        };
        let dyn_constraint = TypeId(10);
        interns.types.insert(TypeDescriptor {
            id: dyn_constraint,
            name: None,
            kind: TypeKind::Dynamic {
                principal: Some(trait_def),
                auto: vec![],
            },
            layout: LayoutFacts::unsized_layout(0, std::num::NonZeroU64::new(1).unwrap())
                .with_drop(DropKind::Own),
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                ..JsFacts::plain(dyn_constraint)
            },
        });
        let conc_ty = TypeId(11);
        let s_constraint_impl = interns.intern_str("ConstraintImpl");
        interns.types.insert(mk_desc(
            11,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 7,
                    local_hash: 9011,
                },
                args: vec![],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_constraint_impl,
                    fields: IndexVec::new(),
                    meta: StructMeta::default(),
                },
            },
            4,
            true,
            DropKind::None,
        ));
        let rc_conc = mk_rc_ty(&mut interns, 12, conc_ty);
        let rc_dyn = mk_rc_ty(&mut interns, 13, dyn_constraint);
        let ref_rc_dyn = mk_ref(&mut interns, 14, rc_dyn, true);

        let d_rc_new = mk_direct_ref(&mut interns, "rc_conc_new", 101);
        let d_rc_drop = mk_direct_ref(&mut interns, "rc_dyn_drop", 102);

        let s_opaque_to = interns.intern_str("mires.host.opaquetojs");
        let s_opaque_from = interns.intern_str("mires.host.opaquefromjs");
        let s_raw_from = interns.intern_str("mires.host.rawfromjs");
        let mk_marker = |section| HostPayload::Marker {
            section,
            def: DefinitionId {
                crate_id: 9,
                local_hash: 1,
            },
            helpers: vec![],
        };

        let entry_sig = mk_sig(vec![conc_ty, js_val], unit, false);
        let mut eb = FuncBuilder::new(mk_item_id(1), entry_sig.clone());
        let p_c = eb.param(conc_ty, O);
        let p_js = eb.param(js_val, O);
        let e = FuncBuilder::ENTRY;
        let rc_c = eb.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: d_rc_new.item,
                    link_name: d_rc_new.link_name,
                },
                semantic: CallSemantic::Standard(StandardOperation::RcNew),
                args: vec![p_c],
                track_caller: CallerLocation::None,
            },
            rc_conc,
            O,
        );
        let rc_d = eb.op(
            e,
            OpKind::Cast {
                kind: CastKind::PointerCoercion,
                v: rc_c,
                from: rc_conc,
                to: rc_dyn,
            },
            rc_dyn,
            O,
        );
        let boxed_js = eb.op(
            e,
            OpKind::Host {
                payload: mk_marker(s_opaque_to),
                args: vec![rc_d],
            },
            js_val,
            O,
        );
        let recovered = match mode {
            Mode::OpaqueRoundTrip => eb.op(
                e,
                OpKind::Host {
                    payload: mk_marker(s_opaque_from),
                    args: vec![boxed_js],
                },
                rc_dyn,
                O,
            ),
            Mode::FailRawFromJs => eb.op(
                e,
                OpKind::Host {
                    payload: mk_marker(s_raw_from),
                    args: vec![p_js],
                },
                rc_dyn,
                O,
            ),
        };
        eb.effect(
            e,
            OpKind::Drop {
                root: Root::Value(recovered),
                path: vec![],
                glue: DropGlue::Direct(d_rc_drop),
            },
            O,
        );
        eb.terminate(e, RTerm::Return(None));

        let vt_item = LinkItem {
            name: JsName::from("vt_constraint"),
            kind: ItemKind::Vtable,
            js: String::new(),
            refs: BTreeSet::new(),
            zombies: Vec::new(),
            linkage: ItemLinkage::internal(),
            debug_path: "vt_constraint".to_owned(),
            crate_name: "test".to_owned(),
            synthesized: None,
            map: Default::default(),
            dts: None,
            optimization: Default::default(),
            allocator_provider: AllocatorProvider::Default,
            jir: crate::item::LinkJir::from_decoded(
                crate::jir::summary::ItemSummary::synthetic_available(
                    JsName::from("vt_constraint"),
                    Some(mk_item_id(109)),
                ),
                Body::Vtable(VtableBody {
                    item: mk_item_id(109),
                    concrete: conc_ty,
                    trait_ref: Some(trait_def),
                    drop_in_place: None,
                    size: 4,
                    align: std::num::NonZeroU64::new(4).unwrap(),
                    methods: vec![],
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
                vec!["rc_conc_new", "rc_dyn_drop", "vt_constraint"],
                true,
            ),
            mk_item(
                "rc_conc_new",
                101,
                &interns,
                BodySemantic::Standard(StandardOperation::RcNew),
                mk_sig(vec![conc_ty], rc_conc, false),
                vec![],
                false,
            ),
            mk_item(
                "rc_dyn_drop",
                102,
                &interns,
                BodySemantic::DropGlue {
                    ty: rc_dyn,
                    loop_bound: DropGlueLoop::General,
                },
                mk_sig(vec![ref_rc_dyn], unit, false),
                vec![],
                false,
            ),
            vt_item,
        ];
        let mut table = BTreeMap::new();
        let mut live = BTreeSet::new();
        for item in items {
            live.insert(item.name.clone());
            table.insert(item.name.clone(), item);
        }
        let mut funcs: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::new();
        funcs.insert(JsName::from("entry"), Ok(eb.finish()));
        let mut rc_new_b = FuncBuilder::new(d_rc_new.item, mk_sig(vec![conc_ty], rc_conc, false));
        let _ = rc_new_b.param(conc_ty, O);
        rc_new_b.terminate(FuncBuilder::ENTRY, RTerm::Unreachable);
        funcs.insert(JsName::from("rc_conc_new"), Ok(rc_new_b.finish()));
        let mut rc_drop_b = FuncBuilder::new(d_rc_drop.item, mk_sig(vec![ref_rc_dyn], unit, false));
        let _ = rc_drop_b.param(ref_rc_dyn, O);
        rc_drop_b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
        funcs.insert(JsName::from("rc_dyn_drop"), Ok(rc_drop_b.finish()));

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
        outcome.committed_rcfree_types.contains(&rc_dyn)
    };

    assert!(
        run(Mode::OpaqueRoundTrip),
        "OpaqueToJs + OpaqueFromJs must NOT forge dyn vtables and must allow Rc<dyn Constraint> rcfree"
    );
    assert!(
        !run(Mode::FailRawFromJs),
        "SOUNDNESS: RawFromJs MUST fail closed and decline Rc<dyn Constraint> rcfree"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "tests Task 2a Rc<[Style; 3]> -> Rc<[Style]> and Arc<[Style; 3]> -> Arc<[Style]> preserving inner Rc<str>, plus structural Rc<RefCell<[u32; 3]>> fail-closed"
)]
fn task2a_rc_array_to_slice_coercion_preserves_inner_rc_str_and_structural_cell_fails_closed() {
    #[derive(Clone, Copy)]
    enum Mode {
        RcArrayToSlice,
        ArcArrayToSlice,
        FailStructuralRefCellArrayToSlice,
        FailMismatchedElem,
    }

    let mk_rc_or_arc = |interns: &mut Interns, id: u128, payload: TypeId, is_arc: bool| {
        if !is_arc {
            return mk_rc_ty(interns, id, payload);
        }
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
                        candidate: StructCandidate::Arc(HeapAllocator::Global),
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
    };

    let run = |mode: Mode| -> (bool, bool, bool) {
        let mut interns = Interns::new();
        let unit = TypeId(1);
        let u32_ty = TypeId(2);
        let i32_ty = TypeId(3);
        let str_ty = TypeId(4);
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
        interns.types.insert(mk_desc(
            3,
            TypeKind::Integer {
                signed: true,
                width: IntWidth::W32,
            },
            4,
            false,
            DropKind::None,
        ));
        interns.types.insert(TypeDescriptor {
            id: str_ty,
            name: None,
            kind: TypeKind::Str,
            layout: LayoutFacts::unsized_layout(0, std::num::NonZeroU64::new(1).unwrap()),
            js: JsFacts::plain(str_ty),
        });
        let ref_str = mk_ref(&mut interns, 5, str_ty, false);
        let is_arc = matches!(mode, Mode::ArcArrayToSlice);
        let rc_str = mk_rc_or_arc(&mut interns, 6, str_ty, is_arc);
        let style_ty = TypeId(7);
        let s_style = interns.intern_str("Style");
        let s_name = interns.intern_str("name");
        interns.types.insert(mk_desc(
            7,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 7,
                    local_hash: 707,
                },
                args: vec![],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_style,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_name),
                        ty: rc_str,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            8,
            true,
            DropKind::Structural,
        ));
        let style_arr = TypeId(8);
        interns.types.insert(mk_desc(
            8,
            TypeKind::Array {
                element: style_ty,
                length: 3,
            },
            24,
            true,
            DropKind::Structural,
        ));
        let style_slice = TypeId(9);
        interns.types.insert(TypeDescriptor {
            id: style_slice,
            name: None,
            kind: TypeKind::Slice(style_ty),
            layout: LayoutFacts::unsized_layout(0, std::num::NonZeroU64::new(4).unwrap())
                .with_drop(DropKind::Structural),
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                ..JsFacts::plain(style_slice)
            },
        });
        let i32_slice = TypeId(10);
        interns.types.insert(TypeDescriptor {
            id: i32_slice,
            name: None,
            kind: TypeKind::Slice(i32_ty),
            layout: LayoutFacts::unsized_layout(0, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                is_indirect: true,
                ..JsFacts::plain(i32_slice)
            },
        });
        let rc_style_arr = mk_rc_or_arc(&mut interns, 11, style_arr, is_arc);
        let rc_style_slice = mk_rc_or_arc(&mut interns, 12, style_slice, is_arc);
        let rc_i32_slice = mk_rc_or_arc(&mut interns, 13, i32_slice, is_arc);

        let u32_arr = TypeId(20);
        interns.types.insert(mk_desc(
            20,
            TypeKind::Array {
                element: u32_ty,
                length: 3,
            },
            12,
            true,
            DropKind::None,
        ));
        let u32_slice = TypeId(21);
        interns.types.insert(TypeDescriptor {
            id: u32_slice,
            name: None,
            kind: TypeKind::Slice(u32_ty),
            layout: LayoutFacts::unsized_layout(0, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts {
                is_indirect: true,
                ..JsFacts::plain(u32_slice)
            },
        });
        let (cell_arr, _g1, _g2) = mk_refcell_bundle(&mut interns, 22, u32_arr);
        let (cell_slice, _g3, _g4) = mk_refcell_bundle(&mut interns, 25, u32_slice);
        let rc_cell_arr = mk_rc_ty(&mut interns, 28, cell_arr);
        let rc_cell_slice = mk_rc_ty(&mut interns, 29, cell_slice);

        let d_rc_str_from = mk_direct_ref(&mut interns, "rc_str_from", 101);
        let d_rc_arr_new = mk_direct_ref(&mut interns, "rc_arr_new", 102);
        let d_cell_new = mk_direct_ref(&mut interns, "cell_new", 103);
        let d_rc_cell_new = mk_direct_ref(&mut interns, "rc_cell_new", 104);

        // Keep `entry` exported signature free of `Rc`/`RefCell` targets so only the
        // coercion itself is under test!
        let entry_sig = mk_sig(vec![ref_str, u32_arr], unit, false);
        let mut eb = FuncBuilder::new(mk_item_id(1), entry_sig.clone());
        let p_s = eb.param(ref_str, O);
        let p_u32_arr = eb.param(u32_arr, O);
        let e = FuncBuilder::ENTRY;
        let rstr = eb.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: d_rc_str_from.item,
                    link_name: d_rc_str_from.link_name,
                },
                semantic: CallSemantic::Standard(StandardOperation::RcFromStr),
                args: vec![p_s],
                track_caller: CallerLocation::None,
            },
            rc_str,
            O,
        );
        let style_v = eb.op(
            e,
            OpKind::Aggregate {
                ty: style_ty,
                variant: 0,
                active_field: None,
                fields: vec![rstr],
            },
            style_ty,
            O,
        );
        let style_arr_v = eb.op(
            e,
            OpKind::Aggregate {
                ty: style_arr,
                variant: 0,
                active_field: None,
                fields: vec![style_v, style_v, style_v],
            },
            style_arr,
            O,
        );
        let cell_v = eb.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: d_cell_new.item,
                    link_name: d_cell_new.link_name,
                },
                semantic: CallSemantic::Standard(StandardOperation::RefCellNew),
                args: vec![p_u32_arr],
                track_caller: CallerLocation::None,
            },
            cell_arr,
            O,
        );
        let rc_cell_arr_v = eb.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: d_rc_cell_new.item,
                    link_name: d_rc_cell_new.link_name,
                },
                semantic: CallSemantic::Standard(StandardOperation::RcNew),
                args: vec![cell_v],
                track_caller: CallerLocation::None,
            },
            rc_cell_arr,
            O,
        );
        let r_arr = eb.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: d_rc_arr_new.item,
                    link_name: d_rc_arr_new.link_name,
                },
                semantic: CallSemantic::Standard(StandardOperation::RcNew),
                args: vec![style_arr_v],
                track_caller: CallerLocation::None,
            },
            rc_style_arr,
            O,
        );
        match mode {
            Mode::RcArrayToSlice | Mode::ArcArrayToSlice => {
                let _coerced = eb.op(
                    e,
                    OpKind::Cast {
                        kind: CastKind::PointerCoercion,
                        v: r_arr,
                        from: rc_style_arr,
                        to: rc_style_slice,
                    },
                    rc_style_slice,
                    O,
                );
            }
            Mode::FailMismatchedElem => {
                let _coerced = eb.op(
                    e,
                    OpKind::Cast {
                        kind: CastKind::PointerCoercion,
                        v: r_arr,
                        from: rc_style_arr,
                        to: rc_i32_slice,
                    },
                    rc_i32_slice,
                    O,
                );
            }
            Mode::FailStructuralRefCellArrayToSlice => {
                let _coerced = eb.op(
                    e,
                    OpKind::Cast {
                        kind: CastKind::PointerCoercion,
                        v: rc_cell_arr_v,
                        from: rc_cell_arr,
                        to: rc_cell_slice,
                    },
                    rc_cell_slice,
                    O,
                );
            }
        }
        eb.terminate(e, RTerm::Return(None));

        let items = vec![
            mk_item(
                "entry",
                1,
                &interns,
                BodySemantic::Ordinary,
                entry_sig,
                vec!["rc_str_from", "rc_arr_new", "cell_new", "rc_cell_new"],
                true,
            ),
            mk_item(
                "rc_str_from",
                101,
                &interns,
                BodySemantic::Standard(StandardOperation::RcFromStr),
                mk_sig(vec![ref_str], rc_str, false),
                vec![],
                false,
            ),
            mk_item(
                "rc_arr_new",
                102,
                &interns,
                BodySemantic::Standard(StandardOperation::RcNew),
                mk_sig(vec![style_arr], rc_style_arr, false),
                vec![],
                false,
            ),
            mk_item(
                "cell_new",
                103,
                &interns,
                BodySemantic::Standard(StandardOperation::RefCellNew),
                mk_sig(vec![u32_arr], cell_arr, false),
                vec![],
                false,
            ),
            mk_item(
                "rc_cell_new",
                104,
                &interns,
                BodySemantic::Standard(StandardOperation::RcNew),
                mk_sig(vec![cell_arr], rc_cell_arr, false),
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
        funcs.insert(JsName::from("entry"), Ok(eb.finish()));
        let mk_stub = |item: ItemId, args: Vec<TypeId>, ret: TypeId| {
            let mut b = FuncBuilder::new(item, mk_sig(args.clone(), ret, false));
            for a in args {
                let _ = b.param(a, O);
            }
            b.terminate(FuncBuilder::ENTRY, RTerm::Unreachable);
            b.finish()
        };
        funcs.insert(
            JsName::from("rc_str_from"),
            Ok(mk_stub(d_rc_str_from.item, vec![ref_str], rc_str)),
        );
        funcs.insert(
            JsName::from("rc_arr_new"),
            Ok(mk_stub(d_rc_arr_new.item, vec![style_arr], rc_style_arr)),
        );
        funcs.insert(
            JsName::from("cell_new"),
            Ok(mk_stub(d_cell_new.item, vec![u32_arr], cell_arr)),
        );
        funcs.insert(
            JsName::from("rc_cell_new"),
            Ok(mk_stub(d_rc_cell_new.item, vec![cell_arr], rc_cell_arr)),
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
        (
            outcome.committed_rcfree_types.contains(&rc_str),
            outcome.committed_rcfree_types.contains(&rc_style_arr),
            outcome.committed_rc_cell_types.contains(&cell_arr),
        )
    };

    for (label, mode) in [
        ("Rc<[Style; 3]> -> Rc<[Style]>", Mode::RcArrayToSlice),
        ("Arc<[Style; 3]> -> Arc<[Style]>", Mode::ArcArrayToSlice),
    ] {
        let (inner_rc_str, outer_rc_arr, _) = run(mode);
        assert!(
            inner_rc_str,
            "{label} MUST preserve inner Rc<str> as rcfree instead of transitively disqualifying Style"
        );
        assert!(
            !outer_rc_arr,
            "SOUNDNESS: {label} MUST keep outer Rc<[Style; 3]> off rcfree until unsize.rs lowers rcfree slices"
        );
    }

    let (inner_rc_str_mismatch, _, _) = run(Mode::FailMismatchedElem);
    assert!(
        !inner_rc_str_mismatch,
        "SOUNDNESS: mismatched element coercion Rc<[Style; 3]> -> Rc<[i32]> MUST fail closed on inner Rc<str>"
    );

    let (_, _, cell_arr_committed) = run(Mode::FailStructuralRefCellArrayToSlice);
    assert!(
        !cell_arr_committed,
        "SOUNDNESS: structural Rc<RefCell<[u32; 3]>> -> Rc<RefCell<[u32]>> MUST fail closed on RefCell<[u32; 3]>"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "tests Task 2b coinductive active_rcfree + per-dyn_ty Fn isolation plus custom Drop and count-observed inner Rc fail-closed demotion"
)]
fn task2b_coinductive_per_dyn_ty_noop_drop_commits_clean_rc_dyn_and_fails_closed() {
    use mires_object::jir::semantic::VtableBody;

    #[derive(Clone, Copy)]
    enum Mode {
        CoinductivePerDynTyIsolation,
        FailInnerRcCountObservedDemotion,
    }

    let run = |mode: Mode| -> (bool, bool, bool) {
        let mut interns = Interns::new();
        let unit = TypeId(1);
        let u32_ty = TypeId(2);
        let usize_ty = TypeId(3);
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
        interns.types.insert(mk_desc(
            3,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            4,
            false,
            DropKind::None,
        ));

        let fn_trait_def = DefinitionId {
            crate_id: 2,
            local_hash: 8800,
        };
        let dyn_fn_clean = TypeId(10);
        let dyn_fn_drop = TypeId(11);
        for tid in [dyn_fn_clean, dyn_fn_drop] {
            interns.types.insert(TypeDescriptor {
                id: tid,
                name: None,
                kind: TypeKind::Dynamic {
                    principal: Some(fn_trait_def),
                    auto: vec![],
                },
                layout: LayoutFacts::unsized_layout(0, std::num::NonZeroU64::new(1).unwrap())
                    .with_drop(DropKind::Own),
                js: JsFacts {
                    is_indirect: true,
                    needs_clone: true,
                    ..JsFacts::plain(tid)
                },
            });
        }

        // Inner `Rc<u32>` captured inside `ClosClean` (makes `ClosClean` have non-null `drop_in_place`
        // solely due to `Rc<u32>`, with zero custom `Drop` impl!).
        let rc_inner = mk_rc_ty(&mut interns, 12, u32_ty);
        let ref_rc_inner = mk_ref(&mut interns, 13, rc_inner, false);
        let clos_clean = TypeId(14);
        let s_clos_clean = interns.intern_str("ClosClean");
        let s_cap = interns.intern_str("cap");
        interns.types.insert(mk_desc(
            14,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 7,
                    local_hash: 8814,
                },
                args: vec![],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_clos_clean,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_cap),
                        ty: rc_inner,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            4,
            true,
            DropKind::Structural,
        ));
        // Separate concrete closure `ClosCustomDrop` with a real custom `Drop` impl (`DropKind::Own`)
        // unsized ONLY to `dyn_fn_drop` (same `fn_trait_def`, distinct monomorphized `TypeId`!).
        let clos_drop = TypeId(15);
        let s_clos_drop = interns.intern_str("ClosCustomDrop");
        interns.types.insert(mk_desc(
            15,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 7,
                    local_hash: 8815,
                },
                args: vec![],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_clos_drop,
                    fields: IndexVec::new(),
                    meta: StructMeta::default(),
                },
            },
            4,
            true,
            DropKind::Own,
        ));

        let rc_clos_clean = mk_rc_ty(&mut interns, 16, clos_clean);
        let rc_clos_drop = mk_rc_ty(&mut interns, 17, clos_drop);
        let rc_dyn_clean = mk_rc_ty(&mut interns, 18, dyn_fn_clean);
        let rc_dyn_drop = mk_rc_ty(&mut interns, 19, dyn_fn_drop);
        let ref_rc_dyn_clean = mk_ref(&mut interns, 20, rc_dyn_clean, true);
        let ref_rc_dyn_drop = mk_ref(&mut interns, 21, rc_dyn_drop, true);
        let ref_clos_clean = mk_ref(&mut interns, 22, clos_clean, true);
        let ref_clos_drop = mk_ref(&mut interns, 23, clos_drop, true);

        let d_rc_inner_new = mk_direct_ref(&mut interns, "rc_inner_new", 101);
        let d_rc_inner_count = mk_direct_ref(&mut interns, "rc_inner_strong_count", 102);
        let d_rc_cc_new = mk_direct_ref(&mut interns, "rc_cc_new", 103);
        let d_rc_cd_new = mk_direct_ref(&mut interns, "rc_cd_new", 104);
        let d_rc_dyn_clean_drop = mk_direct_ref(&mut interns, "rc_dyn_clean_drop", 105);
        let d_rc_dyn_drop_drop = mk_direct_ref(&mut interns, "rc_dyn_drop_drop", 106);
        let d_dg_cc = mk_direct_ref(&mut interns, "dg_clos_clean", 107);
        let d_dg_cd = mk_direct_ref(&mut interns, "dg_clos_drop", 108);

        let entry_sig = mk_sig(vec![u32_ty, clos_drop], unit, false);
        let mut eb = FuncBuilder::new(mk_item_id(1), entry_sig.clone());
        let p_u = eb.param(u32_ty, O);
        let p_cd = eb.param(clos_drop, O);
        let e = FuncBuilder::ENTRY;
        let r_in = eb.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: d_rc_inner_new.item,
                    link_name: d_rc_inner_new.link_name,
                },
                semantic: CallSemantic::Standard(StandardOperation::RcNew),
                args: vec![p_u],
                track_caller: CallerLocation::None,
            },
            rc_inner,
            O,
        );
        if matches!(mode, Mode::FailInnerRcCountObservedDemotion) {
            let c_in = eb.cell(rc_inner, false, O);
            eb.effect(
                e,
                OpKind::CellStore {
                    cell: c_in,
                    v: r_in,
                },
                O,
            );
            let r_in_ref = eb.op(
                e,
                OpKind::BorrowView {
                    root: Root::Cell(c_in),
                    path: vec![],
                    mutable: false,
                },
                ref_rc_inner,
                O,
            );
            let _cnt = eb.op(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: d_rc_inner_count.item,
                        link_name: d_rc_inner_count.link_name,
                    },
                    semantic: CallSemantic::Standard(StandardOperation::RcStrongCount),
                    args: vec![r_in_ref],
                    track_caller: CallerLocation::None,
                },
                usize_ty,
                O,
            );
        }
        let cc_val = eb.op(
            e,
            OpKind::Aggregate {
                ty: clos_clean,
                variant: 0,
                active_field: None,
                fields: vec![r_in],
            },
            clos_clean,
            O,
        );
        let r_cc = eb.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: d_rc_cc_new.item,
                    link_name: d_rc_cc_new.link_name,
                },
                semantic: CallSemantic::Standard(StandardOperation::RcNew),
                args: vec![cc_val],
                track_caller: CallerLocation::None,
            },
            rc_clos_clean,
            O,
        );
        let r_dc = eb.op(
            e,
            OpKind::Cast {
                kind: CastKind::PointerCoercion,
                v: r_cc,
                from: rc_clos_clean,
                to: rc_dyn_clean,
            },
            rc_dyn_clean,
            O,
        );
        eb.effect(
            e,
            OpKind::Drop {
                root: Root::Value(r_dc),
                path: vec![],
                glue: DropGlue::Direct(d_rc_dyn_clean_drop),
            },
            O,
        );
        let r_cd = eb.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: d_rc_cd_new.item,
                    link_name: d_rc_cd_new.link_name,
                },
                semantic: CallSemantic::Standard(StandardOperation::RcNew),
                args: vec![p_cd],
                track_caller: CallerLocation::None,
            },
            rc_clos_drop,
            O,
        );
        let r_dd = eb.op(
            e,
            OpKind::Cast {
                kind: CastKind::PointerCoercion,
                v: r_cd,
                from: rc_clos_drop,
                to: rc_dyn_drop,
            },
            rc_dyn_drop,
            O,
        );
        eb.effect(
            e,
            OpKind::Drop {
                root: Root::Value(r_dd),
                path: vec![],
                glue: DropGlue::Direct(d_rc_dyn_drop_drop),
            },
            O,
        );
        eb.terminate(e, RTerm::Return(None));

        let mut dg_cc_b = FuncBuilder::new(d_dg_cc.item, mk_sig(vec![ref_clos_clean], unit, false));
        let _ = dg_cc_b.param(ref_clos_clean, O);
        dg_cc_b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));

        let mut dg_cd_b = FuncBuilder::new(d_dg_cd.item, mk_sig(vec![ref_clos_drop], unit, false));
        let _ = dg_cd_b.param(ref_clos_drop, O);
        dg_cd_b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));

        let mk_vt =
            |name: &str, hash: u64, concrete: TypeId, drop_ref: DirectItemRef, dg_name: &str| {
                LinkItem {
                    name: JsName::from(name),
                    kind: ItemKind::Vtable,
                    js: String::new(),
                    refs: BTreeSet::from([JsName::from(dg_name)]),
                    zombies: Vec::new(),
                    linkage: ItemLinkage::internal(),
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
                            Some(mk_item_id(hash)),
                        ),
                        Body::Vtable(VtableBody {
                            item: mk_item_id(hash),
                            concrete,
                            trait_ref: Some(fn_trait_def),
                            drop_in_place: Some(drop_ref),
                            size: 4,
                            align: std::num::NonZeroU64::new(4).unwrap(),
                            methods: vec![],
                        }),
                        crate::jir::origin::OriginTable::empty(mires_object::jir::StrId(0)),
                        std::sync::Arc::new(interns.clone()),
                    ),
                }
            };

        let mut entry_refs = vec![
            "rc_inner_new",
            "rc_cc_new",
            "rc_cd_new",
            "rc_dyn_clean_drop",
            "rc_dyn_drop_drop",
            "vt_cc",
            "vt_cd",
        ];
        if matches!(mode, Mode::FailInnerRcCountObservedDemotion) {
            entry_refs.push("rc_inner_strong_count");
        }
        let mut items = vec![
            mk_item(
                "entry",
                1,
                &interns,
                BodySemantic::Ordinary,
                entry_sig,
                entry_refs,
                true,
            ),
            mk_item(
                "rc_inner_new",
                101,
                &interns,
                BodySemantic::Standard(StandardOperation::RcNew),
                mk_sig(vec![u32_ty], rc_inner, false),
                vec![],
                false,
            ),
            mk_item(
                "rc_cc_new",
                103,
                &interns,
                BodySemantic::Standard(StandardOperation::RcNew),
                mk_sig(vec![clos_clean], rc_clos_clean, false),
                vec![],
                false,
            ),
            mk_item(
                "rc_cd_new",
                104,
                &interns,
                BodySemantic::Standard(StandardOperation::RcNew),
                mk_sig(vec![clos_drop], rc_clos_drop, false),
                vec![],
                false,
            ),
            mk_item(
                "rc_dyn_clean_drop",
                105,
                &interns,
                BodySemantic::DropGlue {
                    ty: rc_dyn_clean,
                    loop_bound: DropGlueLoop::General,
                },
                mk_sig(vec![ref_rc_dyn_clean], unit, false),
                vec![],
                false,
            ),
            mk_item(
                "rc_dyn_drop_drop",
                106,
                &interns,
                BodySemantic::DropGlue {
                    ty: rc_dyn_drop,
                    loop_bound: DropGlueLoop::General,
                },
                mk_sig(vec![ref_rc_dyn_drop], unit, false),
                vec![],
                false,
            ),
            mk_item(
                "dg_clos_clean",
                107,
                &interns,
                BodySemantic::DropGlue {
                    ty: clos_clean,
                    loop_bound: DropGlueLoop::General,
                },
                mk_sig(vec![ref_clos_clean], unit, false),
                vec![],
                false,
            ),
            mk_item(
                "dg_clos_drop",
                108,
                &interns,
                BodySemantic::DropGlue {
                    ty: clos_drop,
                    loop_bound: DropGlueLoop::General,
                },
                mk_sig(vec![ref_clos_drop], unit, false),
                vec![],
                false,
            ),
            mk_vt("vt_cc", 109, clos_clean, d_dg_cc, "dg_clos_clean"),
            mk_vt("vt_cd", 110, clos_drop, d_dg_cd, "dg_clos_drop"),
        ];
        if matches!(mode, Mode::FailInnerRcCountObservedDemotion) {
            items.push(mk_item(
                "rc_inner_strong_count",
                102,
                &interns,
                BodySemantic::Standard(StandardOperation::RcStrongCount),
                mk_sig(vec![ref_rc_inner], usize_ty, false),
                vec![],
                false,
            ));
        }

        let mut table = BTreeMap::new();
        let mut live = BTreeSet::new();
        for item in items {
            live.insert(item.name.clone());
            table.insert(item.name.clone(), item);
        }
        let mut funcs: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::new();
        funcs.insert(JsName::from("entry"), Ok(eb.finish()));
        funcs.insert(JsName::from("dg_clos_clean"), Ok(dg_cc_b.finish()));
        funcs.insert(JsName::from("dg_clos_drop"), Ok(dg_cd_b.finish()));
        let mk_stub = |item: ItemId, args: Vec<TypeId>, ret: TypeId| {
            let mut b = FuncBuilder::new(item, mk_sig(args.clone(), ret, false));
            for a in args {
                let _ = b.param(a, O);
            }
            if ret == unit {
                b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
            } else {
                b.terminate(FuncBuilder::ENTRY, RTerm::Unreachable);
            }
            b.finish()
        };
        funcs.insert(
            JsName::from("rc_inner_new"),
            Ok(mk_stub(d_rc_inner_new.item, vec![u32_ty], rc_inner)),
        );
        funcs.insert(
            JsName::from("rc_inner_strong_count"),
            Ok(mk_stub(d_rc_inner_count.item, vec![ref_rc_inner], usize_ty)),
        );
        funcs.insert(
            JsName::from("rc_cc_new"),
            Ok(mk_stub(d_rc_cc_new.item, vec![clos_clean], rc_clos_clean)),
        );
        funcs.insert(
            JsName::from("rc_cd_new"),
            Ok(mk_stub(d_rc_cd_new.item, vec![clos_drop], rc_clos_drop)),
        );
        funcs.insert(
            JsName::from("rc_dyn_clean_drop"),
            Ok(mk_stub(
                d_rc_dyn_clean_drop.item,
                vec![ref_rc_dyn_clean],
                unit,
            )),
        );
        funcs.insert(
            JsName::from("rc_dyn_drop_drop"),
            Ok(mk_stub(
                d_rc_dyn_drop_drop.item,
                vec![ref_rc_dyn_drop],
                unit,
            )),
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
        (
            outcome.committed_rcfree_types.contains(&rc_inner),
            outcome.committed_rcfree_types.contains(&rc_dyn_clean),
            outcome.committed_rcfree_types.contains(&rc_dyn_drop),
        )
    };

    let (inner_ok, dyn_clean_ok, dyn_drop_ok) = run(Mode::CoinductivePerDynTyIsolation);
    assert!(inner_ok, "Rc<u32> captured in ClosClean must commit rcfree");
    assert!(
        dyn_clean_ok,
        "Rc<dyn Fn(A)> with non-null drop_in_place holding only active rcfree Rc<u32> MUST commit rcfree even when sibling dyn Fn(B) has custom Drop"
    );
    assert!(
        !dyn_drop_ok,
        "SOUNDNESS: Rc<dyn Fn(B)> whose concrete vtable has custom Drop MUST be declined"
    );

    let (inner_demoted, dyn_clean_demoted, _) = run(Mode::FailInnerRcCountObservedDemotion);
    assert!(
        !inner_demoted,
        "SOUNDNESS: Rc::strong_count on inner Rc<u32> must demote it from rcfree"
    );
    assert!(
        !dyn_clean_demoted,
        "SOUNDNESS: demoting captured Rc<u32> out of active_rcfree MUST coinductively demote Rc<dyn Fn(A)> out of rcfree"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "tests Task 3: Option<&Ref<T>> GuardRefOption, DropGlue::Dynamic, and RCallee::Indirect constant FnDef positive + fail-closed cases"
)]
fn task3_refcell_guard_ref_option_dyn_drop_and_const_indirect_callee_positive_and_fail_closed() {
    use mires_jir_ssa::repr::Proj;
    use mires_object::jir::semantic::VtableBody;
    use mires_object::jir::types::{
        EnumBoundaryKind, EnumTagLayout, SigAbi, SigDescriptor, VariantDescriptor,
    };

    #[derive(Clone, Copy)]
    enum Mode {
        PositiveAll,
        FailGuardRefOptionEscape,
        FailDynDropConflictsSameCell,
        FailUnknownIndirectFnPtr,
    }

    let run = |mode: Mode| -> bool {
        let mut interns = Interns::new();
        let unit = TypeId(1);
        let u32_ty = TypeId(2);
        let i32_ty = TypeId(3);
        let s_none = interns.intern_str("None");
        let s_some = interns.intern_str("Some");
        let s_f0 = interns.intern_str("_0");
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
        interns.types.insert(mk_desc(
            3,
            TypeKind::Integer {
                signed: true,
                width: IntWidth::W32,
            },
            4,
            false,
            DropKind::None,
        ));

        // Audited cell A (`RefCell<u32>`) and disjoint cell B (`RefCell<i32>`).
        let (cell_a, guard_a, guard_a_mut) = mk_refcell_bundle(&mut interns, 20, u32_ty);
        let cell_a_ref = mk_ref(&mut interns, 23, cell_a, false);
        let guard_a_ref = mk_ref(&mut interns, 24, guard_a, false);
        let guard_a_mut_ref = mk_ref(&mut interns, 25, guard_a, true);
        let u32_ref = mk_ref(&mut interns, 26, u32_ty, false);

        let (cell_b, guard_b, _guard_b_mut) = mk_refcell_bundle(&mut interns, 30, i32_ty);
        let cell_b_ref = mk_ref(&mut interns, 33, cell_b, false);
        let guard_b_mut_ref = mk_ref(&mut interns, 34, guard_b, true);

        // `Option<&Ref<u32>>` (`EnumBoundaryKind::Option`, variant 0 = None, variant 1 = Some(&Ref<u32>)).
        let opt_ref_guard_a = TypeId(40);
        interns.types.insert(mk_desc(
            40,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 4000,
                },
                args: vec![guard_a_ref],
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
                                ty: guard_a_ref,
                                offset: 0,
                            }]),
                            logical_discr: 1,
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
            4,
            false,
            DropKind::None,
        ));

        // `Box<dyn TaskTrait>` for `DropGlue::Dynamic`.
        let task_trait = DefinitionId {
            crate_id: 7,
            local_hash: 5000,
        };
        let dyn_task = TypeId(50);
        interns.types.insert(TypeDescriptor {
            id: dyn_task,
            name: None,
            kind: TypeKind::Dynamic {
                principal: Some(task_trait),
                auto: vec![],
            },
            layout: LayoutFacts::unsized_layout(0, std::num::NonZeroU64::new(1).unwrap())
                .with_drop(DropKind::Own),
            js: JsFacts {
                is_indirect: true,
                needs_clone: true,
                ..JsFacts::plain(dyn_task)
            },
        });
        let box_dyn_task = TypeId(51);
        let s_box = interns.intern_str("Box");
        let s_task_impl = interns.intern_str("TaskImpl");
        interns.types.insert(mk_desc(
            51,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 3,
                    local_hash: 5001,
                },
                args: vec![dyn_task],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_box,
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
        ));
        let task_impl = TypeId(52);
        interns.types.insert(mk_desc(
            52,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 7,
                    local_hash: 5002,
                },
                args: vec![],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_task_impl,
                    fields: IndexVec::new(),
                    meta: StructMeta::default(),
                },
            },
            4,
            true,
            DropKind::Own,
        ));
        let ref_task_impl = mk_ref(&mut interns, 53, task_impl, true);
        let box_task_impl = TypeId(54);
        interns.types.insert(mk_desc(
            54,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 3,
                    local_hash: 5001,
                },
                args: vec![task_impl],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_box,
                    fields: IndexVec::new(),
                    meta: StructMeta {
                        candidate: StructCandidate::Box(HeapAllocator::Global),
                        ..StructMeta::default()
                    },
                },
            },
            4,
            false,
            DropKind::Own,
        ));

        let fn_sig_id = interns.intern_sig(SigDescriptor {
            inputs: vec![cell_b_ref],
            output: unit,
            abi: SigAbi::Rust,
            track_caller: false,
            unwind: false,
        });
        let fn_ptr_ty = TypeId(60);
        interns.types.insert(mk_desc(
            60,
            TypeKind::FnPtr { sig: fn_sig_id },
            4,
            false,
            DropKind::None,
        ));
        let d_helper_b = mk_direct_ref(&mut interns, "helper_borrows_b", 200);
        let fn_def_ty = TypeId(61);
        interns.types.insert(mk_desc(
            61,
            TypeKind::FnDef {
                def: d_helper_b.item.definition,
                sig: fn_sig_id,
                instance: Some(d_helper_b),
            },
            0,
            false,
            DropKind::None,
        ));

        let d_a_new = mk_direct_ref(&mut interns, "cell_a_new", 101);
        let d_a_borrow = mk_direct_ref(&mut interns, "cell_a_borrow", 102);
        let d_a_borrow_mut = mk_direct_ref(&mut interns, "cell_a_borrow_mut", 103);
        let d_a_deref = mk_direct_ref(&mut interns, "guard_a_deref", 104);
        let d_a_dg = mk_direct_ref(&mut interns, "guard_a_dg", 105);
        let d_b_borrow = mk_direct_ref(&mut interns, "cell_b_borrow", 106);
        let d_b_dg = mk_direct_ref(&mut interns, "guard_b_dg", 107);
        let d_task_drop = mk_direct_ref(&mut interns, "task_impl_drop", 108);
        let d_esc_opt = mk_direct_ref(&mut interns, "escape_opt_ref_guard", 109);

        let entry_sig = mk_sig(
            vec![u32_ty, cell_b_ref, box_task_impl, fn_ptr_ty],
            unit,
            false,
        );
        let mut eb = FuncBuilder::new(mk_item_id(1), entry_sig.clone());
        let p_u = eb.param(u32_ty, O);
        let p_b = eb.param(cell_b_ref, O);
        let p_box_impl = eb.param(box_task_impl, O);
        let p_unk_fn = eb.param(fn_ptr_ty, O);
        let e = FuncBuilder::ENTRY;
        let ca = eb.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: d_a_new.item,
                    link_name: d_a_new.link_name,
                },
                semantic: CallSemantic::Standard(StandardOperation::RefCellNew),
                args: vec![p_u],
                track_caller: CallerLocation::None,
            },
            cell_a,
            O,
        );
        let c_ca = eb.cell(cell_a, false, O);
        eb.effect(e, OpKind::CellStore { cell: c_ca, v: ca }, O);
        let ca_ref = eb.op(
            e,
            OpKind::BorrowView {
                root: Root::Cell(c_ca),
                path: vec![],
                mutable: false,
            },
            cell_a_ref,
            O,
        );
        let g = eb.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: d_a_borrow.item,
                    link_name: d_a_borrow.link_name,
                },
                semantic: CallSemantic::Standard(StandardOperation::RefCellBorrow),
                args: vec![ca_ref],
                track_caller: CallerLocation::None,
            },
            guard_a,
            O,
        );
        let c_g = eb.cell(guard_a, false, O);
        eb.effect(e, OpKind::CellStore { cell: c_g, v: g }, O);
        let g_ref = eb.op(
            e,
            OpKind::BorrowView {
                root: Root::Cell(c_g),
                path: vec![],
                mutable: false,
            },
            guard_a_ref,
            O,
        );
        // Task 3a: construct `Option<&Ref<u32>>` (`Some(g_ref)`), inspect discriminant, project `Some.0` -> `Ref::deref`.
        let opt_gr = eb.op(
            e,
            OpKind::Aggregate {
                ty: opt_ref_guard_a,
                variant: 1,
                active_field: None,
                fields: vec![g_ref],
            },
            opt_ref_guard_a,
            O,
        );
        let _discr = eb.op(e, OpKind::Discriminant(opt_gr), u32_ty, O);
        let inner_gr = eb.op(
            e,
            OpKind::Field {
                base: opt_gr,
                variant: Some(1),
                field: 0,
            },
            guard_a_ref,
            O,
        );
        let _val_ref = eb.op(
            e,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: d_a_deref.item,
                    link_name: d_a_deref.link_name,
                },
                semantic: CallSemantic::Standard(StandardOperation::RefCellRefDeref),
                args: vec![inner_gr],
                track_caller: CallerLocation::None,
            },
            u32_ref,
            O,
        );
        if matches!(mode, Mode::FailGuardRefOptionEscape) {
            eb.effect(
                e,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: d_esc_opt.item,
                        link_name: d_esc_opt.link_name,
                    },
                    semantic: CallSemantic::Ordinary,
                    args: vec![opt_gr],
                    track_caller: CallerLocation::None,
                },
                O,
            );
        }
        // Task 3b: unsize `Box<TaskImpl> -> Box<dyn TaskTrait>` and drop via `DropGlue::Dynamic`
        // WHILE `guard_a` is live!
        let box_dyn = eb.op(
            e,
            OpKind::Cast {
                kind: CastKind::PointerCoercion,
                v: p_box_impl,
                from: box_task_impl,
                to: box_dyn_task,
            },
            box_dyn_task,
            O,
        );
        eb.effect(
            e,
            OpKind::Drop {
                root: Root::Value(box_dyn),
                path: vec![Proj::Deref],
                glue: DropGlue::Dynamic,
            },
            O,
        );
        // Task 3c: `RCallee::Indirect` resolved locally to constant `FnDef` (`helper_borrows_b`)
        // vs unknown fn-pointer parameter `p_unk_fn`!
        let fn_target = if matches!(mode, Mode::FailUnknownIndirectFnPtr) {
            p_unk_fn
        } else {
            let fdef = eb.op(e, OpKind::Const(ConstTree::Unit), fn_def_ty, O);
            eb.op(
                e,
                OpKind::Cast {
                    kind: CastKind::PointerCoercion,
                    v: fdef,
                    from: fn_def_ty,
                    to: fn_ptr_ty,
                },
                fn_ptr_ty,
                O,
            )
        };
        eb.effect(
            e,
            OpKind::Call {
                callee: RCallee::Indirect {
                    function: fn_target,
                    signature: fn_ptr_ty,
                },
                semantic: CallSemantic::Ordinary,
                args: vec![p_b],
                track_caller: CallerLocation::None,
            },
            O,
        );
        // Release `guard_a`.
        eb.effect(
            e,
            OpKind::Drop {
                root: Root::Cell(c_g),
                path: vec![],
                glue: DropGlue::Direct(d_a_dg),
            },
            O,
        );
        eb.terminate(e, RTerm::Return(None));

        // `task_impl_drop`: borrows disjoint `cell_b` in positive mode, or conflicting `cell_a`
        // mutably in `FailDynDropConflictsSameCell`.
        let mut td_b = FuncBuilder::new(
            d_task_drop.item,
            mk_sig(vec![ref_task_impl, cell_b_ref, cell_a_ref], unit, false),
        );
        let _tp0 = td_b.param(ref_task_impl, O);
        let tp_b = td_b.param(cell_b_ref, O);
        let tp_a = td_b.param(cell_a_ref, O);
        let tde = FuncBuilder::ENTRY;
        if matches!(mode, Mode::FailDynDropConflictsSameCell) {
            let _gm = td_b.op(
                tde,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: d_a_borrow_mut.item,
                        link_name: d_a_borrow_mut.link_name,
                    },
                    semantic: CallSemantic::Standard(StandardOperation::RefCellBorrowMut),
                    args: vec![tp_a],
                    track_caller: CallerLocation::None,
                },
                guard_a_mut,
                O,
            );
        } else {
            let gb = td_b.op(
                tde,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: d_b_borrow.item,
                        link_name: d_b_borrow.link_name,
                    },
                    semantic: CallSemantic::Standard(StandardOperation::RefCellBorrow),
                    args: vec![tp_b],
                    track_caller: CallerLocation::None,
                },
                guard_b,
                O,
            );
            td_b.effect(
                tde,
                OpKind::Drop {
                    root: Root::Value(gb),
                    path: vec![],
                    glue: DropGlue::Direct(d_b_dg),
                },
                O,
            );
        }
        td_b.terminate(tde, RTerm::Return(None));

        // `helper_borrows_b`: borrows disjoint `cell_b`.
        let mut hb = FuncBuilder::new(d_helper_b.item, mk_sig(vec![cell_b_ref], unit, false));
        let hp_b = hb.param(cell_b_ref, O);
        let he = FuncBuilder::ENTRY;
        let gb = hb.op(
            he,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: d_b_borrow.item,
                    link_name: d_b_borrow.link_name,
                },
                semantic: CallSemantic::Standard(StandardOperation::RefCellBorrow),
                args: vec![hp_b],
                track_caller: CallerLocation::None,
            },
            guard_b,
            O,
        );
        hb.effect(
            he,
            OpKind::Drop {
                root: Root::Value(gb),
                path: vec![],
                glue: DropGlue::Direct(d_b_dg),
            },
            O,
        );
        hb.terminate(he, RTerm::Return(None));

        let mut esc_b =
            FuncBuilder::new(d_esc_opt.item, mk_sig(vec![opt_ref_guard_a], unit, false));
        let _ = esc_b.param(opt_ref_guard_a, O);
        esc_b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));

        let vt_task = LinkItem {
            name: JsName::from("vt_task"),
            kind: ItemKind::Vtable,
            js: String::new(),
            refs: BTreeSet::from([JsName::from("task_impl_drop")]),
            zombies: Vec::new(),
            linkage: ItemLinkage::internal(),
            debug_path: "vt_task".to_owned(),
            crate_name: "test".to_owned(),
            synthesized: None,
            map: Default::default(),
            dts: None,
            optimization: Default::default(),
            allocator_provider: AllocatorProvider::Default,
            jir: crate::item::LinkJir::from_decoded(
                crate::jir::summary::ItemSummary::synthetic_available(
                    JsName::from("vt_task"),
                    Some(mk_item_id(150)),
                ),
                Body::Vtable(VtableBody {
                    item: mk_item_id(150),
                    concrete: task_impl,
                    trait_ref: Some(task_trait),
                    drop_in_place: Some(d_task_drop),
                    size: 4,
                    align: std::num::NonZeroU64::new(4).unwrap(),
                    methods: vec![],
                }),
                crate::jir::origin::OriginTable::empty(mires_object::jir::StrId(0)),
                std::sync::Arc::new(interns.clone()),
            ),
        };

        let mut entry_refs = vec![
            "cell_a_new",
            "cell_a_borrow",
            "guard_a_deref",
            "guard_a_dg",
            "vt_task",
            "helper_borrows_b",
        ];
        if matches!(mode, Mode::FailGuardRefOptionEscape) {
            entry_refs.push("escape_opt_ref_guard");
        }
        let td_refs = if matches!(mode, Mode::FailDynDropConflictsSameCell) {
            vec!["cell_a_borrow_mut"]
        } else {
            vec!["cell_b_borrow", "guard_b_dg"]
        };
        let items = vec![
            mk_item(
                "entry",
                1,
                &interns,
                BodySemantic::Ordinary,
                entry_sig,
                entry_refs,
                true,
            ),
            mk_item(
                "cell_a_new",
                101,
                &interns,
                BodySemantic::Standard(StandardOperation::RefCellNew),
                mk_sig(vec![u32_ty], cell_a, false),
                vec![],
                false,
            ),
            mk_item(
                "cell_a_borrow",
                102,
                &interns,
                BodySemantic::Standard(StandardOperation::RefCellBorrow),
                mk_sig(vec![cell_a_ref], guard_a, false),
                vec![],
                false,
            ),
            mk_item(
                "cell_a_borrow_mut",
                103,
                &interns,
                BodySemantic::Standard(StandardOperation::RefCellBorrowMut),
                mk_sig(vec![cell_a_ref], guard_a_mut, false),
                vec![],
                false,
            ),
            mk_item(
                "guard_a_deref",
                104,
                &interns,
                BodySemantic::Standard(StandardOperation::RefCellRefDeref),
                mk_sig(vec![guard_a_ref], u32_ref, false),
                vec![],
                false,
            ),
            mk_item(
                "guard_a_dg",
                105,
                &interns,
                BodySemantic::DropGlue {
                    ty: guard_a,
                    loop_bound: DropGlueLoop::General,
                },
                mk_sig(vec![guard_a_mut_ref], unit, false),
                vec![],
                false,
            ),
            mk_item(
                "cell_b_borrow",
                106,
                &interns,
                BodySemantic::Standard(StandardOperation::RefCellBorrow),
                mk_sig(vec![cell_b_ref], guard_b, false),
                vec![],
                false,
            ),
            mk_item(
                "guard_b_dg",
                107,
                &interns,
                BodySemantic::DropGlue {
                    ty: guard_b,
                    loop_bound: DropGlueLoop::General,
                },
                mk_sig(vec![guard_b_mut_ref], unit, false),
                vec![],
                false,
            ),
            mk_item(
                "task_impl_drop",
                108,
                &interns,
                BodySemantic::DropGlue {
                    ty: task_impl,
                    loop_bound: DropGlueLoop::General,
                },
                mk_sig(vec![ref_task_impl, cell_b_ref, cell_a_ref], unit, false),
                td_refs,
                false,
            ),
            mk_item(
                "escape_opt_ref_guard",
                109,
                &interns,
                BodySemantic::Ordinary,
                mk_sig(vec![opt_ref_guard_a], unit, false),
                vec![],
                false,
            ),
            mk_item(
                "helper_borrows_b",
                200,
                &interns,
                BodySemantic::Ordinary,
                mk_sig(vec![cell_b_ref], unit, false),
                vec!["cell_b_borrow", "guard_b_dg"],
                false,
            ),
            vt_task,
        ];

        let mut table = BTreeMap::new();
        let mut live = BTreeSet::new();
        for item in items {
            live.insert(item.name.clone());
            table.insert(item.name.clone(), item);
        }
        let mut funcs: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::new();
        funcs.insert(JsName::from("entry"), Ok(eb.finish()));
        funcs.insert(JsName::from("task_impl_drop"), Ok(td_b.finish()));
        funcs.insert(JsName::from("helper_borrows_b"), Ok(hb.finish()));
        funcs.insert(JsName::from("escape_opt_ref_guard"), Ok(esc_b.finish()));
        let mk_stub = |item: ItemId, args: Vec<TypeId>, ret: TypeId| {
            let mut b = FuncBuilder::new(item, mk_sig(args.clone(), ret, false));
            for a in args {
                let _ = b.param(a, O);
            }
            if ret == unit {
                b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
            } else {
                b.terminate(FuncBuilder::ENTRY, RTerm::Unreachable);
            }
            b.finish()
        };
        funcs.insert(
            JsName::from("cell_a_new"),
            Ok(mk_stub(d_a_new.item, vec![u32_ty], cell_a)),
        );
        funcs.insert(
            JsName::from("cell_a_borrow"),
            Ok(mk_stub(d_a_borrow.item, vec![cell_a_ref], guard_a)),
        );
        funcs.insert(
            JsName::from("cell_a_borrow_mut"),
            Ok(mk_stub(d_a_borrow_mut.item, vec![cell_a_ref], guard_a_mut)),
        );
        funcs.insert(
            JsName::from("guard_a_deref"),
            Ok(mk_stub(d_a_deref.item, vec![guard_a_ref], u32_ref)),
        );
        funcs.insert(
            JsName::from("guard_a_dg"),
            Ok(mk_stub(d_a_dg.item, vec![guard_a_mut_ref], unit)),
        );
        funcs.insert(
            JsName::from("cell_b_borrow"),
            Ok(mk_stub(d_b_borrow.item, vec![cell_b_ref], guard_b)),
        );
        funcs.insert(
            JsName::from("guard_b_dg"),
            Ok(mk_stub(d_b_dg.item, vec![guard_b_mut_ref], unit)),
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
        outcome.committed_rc_cell_types.contains(&cell_a)
    };

    assert!(
        run(Mode::PositiveAll),
        "RefCell<A> with local Option<&Ref<A>>, disjoint DropGlue::Dynamic, and disjoint const RCallee::Indirect MUST commit"
    );
    assert!(
        !run(Mode::FailGuardRefOptionEscape),
        "SOUNDNESS: escaping Option<&Ref<A>> into a function call MUST fail closed"
    );
    assert!(
        !run(Mode::FailDynDropConflictsSameCell),
        "SOUNDNESS: DropGlue::Dynamic whose concrete drop_in_place mutably borrows RefCell<A> MUST fail closed"
    );
    assert!(
        !run(Mode::FailUnknownIndirectFnPtr),
        "SOUNDNESS: unknown RCallee::Indirect fn pointer parameter while holding RefCell<A> guard MUST fail closed"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "covers Wave 7B Task 1: refcount-unobserved Rc<[Rc<dyn Constraint>]> inside outer Rc<LayoutItem> positive & fail-closed matrix"
)]
fn wave7b_task1_refcount_unobserved_inner_rc_slice_dyn_commits_and_fails_closed() {
    use crate::analysis::heap::native_rc::NativeRcPlan;
    use crate::analysis::heap::{HeapPlanExt, RawAllocReach, TrackedSet};
    use mires_jir_ssa::repr::CallLikeThrowingOpKind;
    use mires_object::jir::semantic::VtableBody;
    use mires_object::jir::types::{EnumTagLayout, VariantDescriptor, WireEnumRepr};

    #[derive(Clone, Copy)]
    enum Case {
        PositiveNonNativeRcAndPtrEq,
        PositiveDynRawMapContamination,
        PositiveMultiBlockUnwindDynPtrEq,
        NegativeInnerStrongCount,
        NegativeInnerWeakUpgrade,
        NegativeInnerGetMut,
        NegativeInnerExported,
        NegativeDroppableDynVtable,
    }

    let run = |case: Case| -> bool {
        let mut interns = Interns::new();
        let unit = TypeId(1);
        let bool_ty = TypeId(2);
        let usize_ty = TypeId(3);
        let i32_ty = TypeId(4);
        let global_alloc = TypeId(5);
        let concrete_clean = TypeId(10);
        let concrete_drop = TypeId(11);
        let dyn_constraint = TypeId(12);
        let slice_rc_dyn = TypeId(18);
        let opt_rc_slice = TypeId(24);
        let layout_item = TypeId(25);
        let opt_slice_mut = TypeId(30);

        let trait_def = DefinitionId {
            crate_id: 99,
            local_hash: 500,
        };
        let s_constraints = interns.intern_str("constraints");
        let s_none = interns.intern_str("None");
        let s_some = interns.intern_str("Some");
        let s_ptr = interns.intern_str("ptr");
        let s_alloc = interns.intern_str("alloc");
        let s_strong = interns.intern_str("strong");
        let s_weak = interns.intern_str("weak");
        let s_value = interns.intern_str("value");
        let s_f0 = interns.intern_str("_0");
        let s_global = interns.intern_str("Global");
        let s_rc_inner = interns.intern_str("RcInner");
        let s_weak_name = interns.intern_str("Weak");
        let s_opt_name = interns.intern_str("Option");
        let s_layout_name = interns.intern_str("LayoutItem");
        let s_clean_name = interns.intern_str("CleanConstraint");
        let s_drop_name = interns.intern_str("DropConstraint");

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
                width: IntWidth::W32,
            },
            4,
            false,
            DropKind::None,
        ));
        interns.types.insert(mk_desc(
            4,
            TypeKind::Integer {
                signed: true,
                width: IntWidth::W32,
            },
            4,
            false,
            DropKind::None,
        ));
        interns.types.insert(mk_desc(
            5,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 5,
                },
                args: vec![],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_global,
                    fields: IndexVec::new(),
                    meta: StructMeta::default(),
                },
            },
            0,
            false,
            DropKind::None,
        ));
        interns.types.insert(mk_desc(
            10,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 99,
                    local_hash: 10,
                },
                args: vec![],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_clean_name,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Index(0),
                        ty: i32_ty,
                        offset: 0,
                    }]),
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
                def: DefinitionId {
                    crate_id: 99,
                    local_hash: 11,
                },
                args: vec![],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_drop_name,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Index(0),
                        ty: i32_ty,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            4,
            true,
            DropKind::Own,
        ));
        interns.types.insert(mk_desc(
            12,
            TypeKind::Dynamic {
                principal: Some(trait_def),
                auto: vec![],
            },
            0,
            false,
            DropKind::Own,
        ));

        let mk_weak_ty = |interns: &mut Interns, base_id: u128, pointee: TypeId| -> TypeId {
            let inner_ty = TypeId(base_id);
            let raw_inner_ty = TypeId(base_id + 1);
            let weak_ty = TypeId(base_id + 2);
            interns.types.insert(mk_desc(
                base_id,
                TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 2,
                        local_hash: base_id as u64,
                    },
                    args: vec![pointee],
                    abi: NominalAbi::C,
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
                                ty: pointee,
                                offset: 8,
                            },
                        ]),
                        meta: StructMeta::default(),
                    },
                },
                16,
                true,
                DropKind::Structural,
            ));
            interns.types.insert(mk_desc(
                base_id + 1,
                TypeKind::RawPointer {
                    pointee: inner_ty,
                    mutable: false,
                },
                8,
                false,
                DropKind::None,
            ));
            interns.types.insert(mk_desc(
                base_id + 2,
                TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 2,
                        local_hash: (base_id + 2) as u64,
                    },
                    args: vec![pointee, global_alloc],
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name: s_weak_name,
                        fields: IndexVec::from(vec![
                            FieldDescriptor {
                                key: FieldKey::Name(s_ptr),
                                ty: raw_inner_ty,
                                offset: 0,
                            },
                            FieldDescriptor {
                                key: FieldKey::Name(s_alloc),
                                ty: global_alloc,
                                offset: 8,
                            },
                        ]),
                        meta: StructMeta::default(),
                    },
                },
                8,
                true,
                DropKind::Own,
            ));
            weak_ty
        };

        let rc_dyn = mk_rc_ty(&mut interns, 13, dyn_constraint);
        let rc_dyn_ref = mk_ref(&mut interns, 14, rc_dyn, false);
        let weak_dyn = mk_weak_ty(&mut interns, 15, dyn_constraint); // 15, 16, 17 -> weak_dyn = 17
        let weak_dyn_ref = mk_ref(&mut interns, 33, weak_dyn, false);
        let weak_dyn_mut = mk_ref(&mut interns, 34, weak_dyn, true);

        interns.types.insert(mk_desc(
            18,
            TypeKind::Slice(rc_dyn),
            0,
            false,
            DropKind::Structural,
        ));
        let rc_slice = mk_rc_ty(&mut interns, 19, slice_rc_dyn);
        let rc_slice_ref = mk_ref(&mut interns, 20, rc_slice, false);
        let rc_slice_mut = mk_ref(&mut interns, 21, rc_slice, true);
        let weak_slice = mk_weak_ty(&mut interns, 35, slice_rc_dyn); // 35, 36, 37 -> weak_slice = 37
        let weak_slice_ref = mk_ref(&mut interns, 38, weak_slice, false);

        let mut opt_rc_slice_desc = mk_desc(
            24,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 702,
                },
                args: vec![rc_slice],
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
                                ty: rc_slice,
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
            8,
            false,
            DropKind::Structural,
        );
        opt_rc_slice_desc.js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
        interns.types.insert(opt_rc_slice_desc);

        interns.types.insert(mk_desc(
            25,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 99,
                    local_hash: 25,
                },
                args: vec![],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_layout_name,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_constraints),
                        ty: opt_rc_slice,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            8,
            true,
            DropKind::Structural,
        ));
        let item_ref = mk_ref(&mut interns, 26, layout_item, false);
        let rc_item = mk_rc_ty(&mut interns, 27, layout_item);
        let rc_item_ref = mk_ref(&mut interns, 28, rc_item, false);
        let rc_item_mut = mk_ref(&mut interns, 29, rc_item, true);
        interns.types.insert(mk_desc(
            30,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 703,
                },
                args: vec![slice_rc_dyn],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_opt_name,
                    fields: IndexVec::new(),
                    meta: StructMeta::default(),
                },
            },
            8,
            false,
            DropKind::None,
        ));
        let drop_ref = mk_ref(&mut interns, 32, concrete_drop, true);

        let d_new = mk_direct_ref(&mut interns, "rc_item_new", 101);
        let d_deref = mk_direct_ref(&mut interns, "rc_item_deref", 102);
        let d_dg = mk_direct_ref(&mut interns, "rc_item_dg", 103);
        let d_slice_ptr_eq = mk_direct_ref(&mut interns, "rc_slice_ptr_eq", 104);
        let d_slice_sc = mk_direct_ref(&mut interns, "rc_slice_strong_count", 105);
        let d_slice_get_mut = mk_direct_ref(&mut interns, "rc_slice_get_mut", 106);
        let d_slice_downgrade = mk_direct_ref(&mut interns, "rc_slice_downgrade", 107);
        let d_weak_slice_upgrade = mk_direct_ref(&mut interns, "weak_slice_upgrade", 108);
        let d_dyn_downgrade = mk_direct_ref(&mut interns, "rc_dyn_downgrade", 109);
        let d_weak_dyn_ptr_eq = mk_direct_ref(&mut interns, "weak_dyn_ptr_eq", 110);
        let d_weak_dyn_drop = mk_direct_ref(&mut interns, "weak_dyn_drop", 111);
        let d_dyn_ptr_eq_fn = mk_direct_ref(&mut interns, "dyn_ptr_eq_unwind", 112);
        let d_drop_concrete = mk_direct_ref(&mut interns, "drop_concrete", 113);

        // `helper_use`: creates `Rc<LayoutItem>`, calls `Rc::ptr_eq` on `Rc<[Rc<dyn Constraint>]>`,
        // and exercises the case-specific op.
        let helper_sig = mk_sig(
            vec![layout_item, rc_slice_ref, rc_slice_mut, rc_dyn_ref],
            unit,
            false,
        );
        let mut hb = FuncBuilder::new(mk_item_id(2), helper_sig.clone());
        let p_item = hb.param(layout_item, O);
        let p_sref = hb.param(rc_slice_ref, O);
        let p_smut = hb.param(rc_slice_mut, O);
        let p_dref = hb.param(rc_dyn_ref, O);
        let v_rc = hb.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: d_new.item,
                    link_name: d_new.link_name,
                },
                args: vec![p_item],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::RcNew),
            },
            rc_item,
            O,
        );
        let rc_cell = hb.cell(rc_item, false, O);
        hb.effect(
            FuncBuilder::ENTRY,
            OpKind::CellStore {
                cell: rc_cell,
                v: v_rc,
            },
            O,
        );
        let rc_ref_v = hb.op(
            FuncBuilder::ENTRY,
            OpKind::BorrowView {
                root: Root::Cell(rc_cell),
                path: vec![],
                mutable: false,
            },
            rc_item_ref,
            O,
        );
        let _ = hb.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: d_deref.item,
                    link_name: d_deref.link_name,
                },
                args: vec![rc_ref_v],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::RcDeref),
            },
            item_ref,
            O,
        );
        // `Rc::ptr_eq` on `Rc<[Rc<dyn Constraint>]>` (declines `rc_slice` from `rcfree` without
        // observing its refcount!).
        let _ = hb.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: d_slice_ptr_eq.item,
                    link_name: d_slice_ptr_eq.link_name,
                },
                args: vec![p_sref, p_sref],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::RcPtrEq),
            },
            bool_ty,
            O,
        );
        match case {
            Case::PositiveNonNativeRcAndPtrEq
            | Case::PositiveDynRawMapContamination
            | Case::NegativeInnerExported
            | Case::NegativeDroppableDynVtable => {}
            Case::PositiveMultiBlockUnwindDynPtrEq => {
                let _ = hb.op(
                    FuncBuilder::ENTRY,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: d_dyn_ptr_eq_fn.item,
                            link_name: d_dyn_ptr_eq_fn.link_name,
                        },
                        args: vec![p_dref, p_dref],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                    bool_ty,
                    O,
                );
            }
            Case::NegativeInnerStrongCount => {
                let _ = hb.op(
                    FuncBuilder::ENTRY,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: d_slice_sc.item,
                            link_name: d_slice_sc.link_name,
                        },
                        args: vec![p_sref],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Standard(StandardOperation::RcStrongCount),
                    },
                    usize_ty,
                    O,
                );
            }
            Case::NegativeInnerWeakUpgrade => {
                let w = hb.op(
                    FuncBuilder::ENTRY,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: d_slice_downgrade.item,
                            link_name: d_slice_downgrade.link_name,
                        },
                        args: vec![p_sref],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Standard(StandardOperation::NativeRcDowngrade),
                    },
                    weak_slice,
                    O,
                );
                let wc = hb.cell(weak_slice, false, O);
                hb.effect(FuncBuilder::ENTRY, OpKind::CellStore { cell: wc, v: w }, O);
                let wr = hb.op(
                    FuncBuilder::ENTRY,
                    OpKind::BorrowView {
                        root: Root::Cell(wc),
                        path: vec![],
                        mutable: false,
                    },
                    weak_slice_ref,
                    O,
                );
                let _ = hb.op(
                    FuncBuilder::ENTRY,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: d_weak_slice_upgrade.item,
                            link_name: d_weak_slice_upgrade.link_name,
                        },
                        args: vec![wr],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Standard(StandardOperation::NativeWeakUpgrade),
                    },
                    opt_rc_slice,
                    O,
                );
            }
            Case::NegativeInnerGetMut => {
                let _ = hb.op(
                    FuncBuilder::ENTRY,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: d_slice_get_mut.item,
                            link_name: d_slice_get_mut.link_name,
                        },
                        args: vec![p_smut],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Standard(StandardOperation::RcGetMut),
                    },
                    opt_slice_mut,
                    O,
                );
            }
        }
        hb.effect(
            FuncBuilder::ENTRY,
            OpKind::Drop {
                root: Root::Cell(rc_cell),
                path: vec![],
                glue: DropGlue::Direct(d_dg),
            },
            O,
        );
        hb.terminate(FuncBuilder::ENTRY, RTerm::Return(None));

        // Multi-block `RcPtrEqGlobal::rc_ptr_eq_global` under `--panic unwind`: downgrades both
        // `&Rc<dyn Constraint>` args via `invoke`, compares with `NativeWeakPtrEq`, and drops both
        // ephemeral `Weak` cells on both normal and cleanup paths.
        let mut dpq = FuncBuilder::new(
            d_dyn_ptr_eq_fn.item,
            mk_sig(vec![rc_dyn_ref, rc_dyn_ref], bool_ty, false),
        );
        let dp_a = dpq.param(rc_dyn_ref, O);
        let dp_b = dpq.param(rc_dyn_ref, O);
        let ca = dpq.cell(weak_dyn, false, O);
        let cb = dpq.cell(weak_dyn, false, O);
        let b1 = dpq.block();
        let b2 = dpq.block();
        let b_unwind_a = dpq.block();
        let b_unwind_ab = dpq.block();
        let wa = dpq.invoke_op(
            FuncBuilder::ENTRY,
            CallLikeThrowingOpKind::Call {
                callee: RCallee::Direct {
                    item: d_dyn_downgrade.item,
                    link_name: d_dyn_downgrade.link_name,
                },
                args: vec![dp_a],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::NativeRcDowngrade),
            },
            weak_dyn,
            O,
            BlockTarget {
                block: b1,
                args: vec![],
            },
            BlockTarget {
                block: b_unwind_a,
                args: vec![],
            },
        );
        dpq.effect(b1, OpKind::CellStore { cell: ca, v: wa }, O);
        let wb = dpq.invoke_op(
            b1,
            CallLikeThrowingOpKind::Call {
                callee: RCallee::Direct {
                    item: d_dyn_downgrade.item,
                    link_name: d_dyn_downgrade.link_name,
                },
                args: vec![dp_b],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::NativeRcDowngrade),
            },
            weak_dyn,
            O,
            BlockTarget {
                block: b2,
                args: vec![],
            },
            BlockTarget {
                block: b_unwind_ab,
                args: vec![],
            },
        );
        dpq.effect(b2, OpKind::CellStore { cell: cb, v: wb }, O);
        let ra = dpq.op(
            b2,
            OpKind::BorrowView {
                root: Root::Cell(ca),
                path: vec![],
                mutable: false,
            },
            weak_dyn_ref,
            O,
        );
        let rb = dpq.op(
            b2,
            OpKind::BorrowView {
                root: Root::Cell(cb),
                path: vec![],
                mutable: false,
            },
            weak_dyn_ref,
            O,
        );
        let eq_v = dpq.op(
            b2,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: d_weak_dyn_ptr_eq.item,
                    link_name: d_weak_dyn_ptr_eq.link_name,
                },
                args: vec![ra, rb],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::NativeWeakPtrEq),
            },
            bool_ty,
            O,
        );
        let ma = dpq.op(
            b2,
            OpKind::BorrowView {
                root: Root::Cell(ca),
                path: vec![],
                mutable: true,
            },
            weak_dyn_mut,
            O,
        );
        let mb = dpq.op(
            b2,
            OpKind::BorrowView {
                root: Root::Cell(cb),
                path: vec![],
                mutable: true,
            },
            weak_dyn_mut,
            O,
        );
        dpq.effect(
            b2,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: d_weak_dyn_drop.item,
                    link_name: d_weak_dyn_drop.link_name,
                },
                args: vec![mb],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::NativeWeakDrop),
            },
            O,
        );
        dpq.effect(
            b2,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: d_weak_dyn_drop.item,
                    link_name: d_weak_dyn_drop.link_name,
                },
                args: vec![ma],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::NativeWeakDrop),
            },
            O,
        );
        dpq.terminate(b2, RTerm::Return(Some(eq_v)));
        dpq.terminate(b_unwind_a, RTerm::Throw(None));
        let u_ma = dpq.op(
            b_unwind_ab,
            OpKind::BorrowView {
                root: Root::Cell(ca),
                path: vec![],
                mutable: true,
            },
            weak_dyn_mut,
            O,
        );
        dpq.effect(
            b_unwind_ab,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: d_weak_dyn_drop.item,
                    link_name: d_weak_dyn_drop.link_name,
                },
                args: vec![u_ma],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::NativeWeakDrop),
            },
            O,
        );
        dpq.terminate(b_unwind_ab, RTerm::Throw(None));

        let entry_sig = if matches!(case, Case::NegativeInnerExported) {
            mk_sig(vec![rc_slice], unit, false)
        } else {
            mk_sig(vec![], unit, false)
        };
        let mut eb = FuncBuilder::new(mk_item_id(1), entry_sig.clone());
        if matches!(case, Case::NegativeInnerExported) {
            let _ = eb.param(rc_slice, O);
        }
        eb.terminate(FuncBuilder::ENTRY, RTerm::Return(None));

        let mk_vt = |name: &str, idx: u64, concrete: TypeId, dg: Option<DirectItemRef>| {
            let vid = mk_item_id(idx);
            LinkItem {
                name: JsName::from(name),
                kind: ItemKind::Vtable,
                js: String::new(),
                refs: BTreeSet::new(),
                zombies: Vec::new(),
                linkage: ItemLinkage::internal(),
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
                        Some(vid),
                    ),
                    Body::Vtable(VtableBody {
                        item: vid,
                        concrete,
                        trait_ref: Some(trait_def),
                        drop_in_place: dg,
                        size: 4,
                        align: std::num::NonZeroU64::new(4).unwrap(),
                        methods: vec![],
                    }),
                    crate::jir::origin::OriginTable::empty(mires_object::jir::StrId(0)),
                    std::sync::Arc::new(interns.clone()),
                ),
            }
        };

        let mut helper_refs = vec![
            "rc_item_new",
            "rc_item_deref",
            "rc_item_dg",
            "rc_slice_ptr_eq",
        ];
        if matches!(case, Case::PositiveMultiBlockUnwindDynPtrEq) {
            helper_refs.push("dyn_ptr_eq_unwind");
        }
        if matches!(case, Case::NegativeInnerStrongCount) {
            helper_refs.push("rc_slice_strong_count");
        }
        if matches!(case, Case::NegativeInnerWeakUpgrade) {
            helper_refs.push("rc_slice_downgrade");
            helper_refs.push("weak_slice_upgrade");
        }
        if matches!(case, Case::NegativeInnerGetMut) {
            helper_refs.push("rc_slice_get_mut");
        }

        let mut items = vec![
            mk_item(
                "entry",
                1,
                &interns,
                BodySemantic::Ordinary,
                entry_sig,
                vec!["helper_use", "vt_clean"],
                true,
            ),
            mk_item(
                "helper_use",
                2,
                &interns,
                BodySemantic::Ordinary,
                helper_sig,
                helper_refs,
                false,
            ),
            mk_item(
                "rc_item_new",
                101,
                &interns,
                BodySemantic::Standard(StandardOperation::RcNew),
                mk_sig(vec![layout_item], rc_item, false),
                vec![],
                false,
            ),
            mk_item(
                "rc_item_deref",
                102,
                &interns,
                BodySemantic::Standard(StandardOperation::RcDeref),
                mk_sig(vec![rc_item_ref], item_ref, false),
                vec![],
                false,
            ),
            mk_item(
                "rc_item_dg",
                103,
                &interns,
                BodySemantic::DropGlue {
                    ty: rc_item,
                    loop_bound: DropGlueLoop::General,
                },
                mk_sig(vec![rc_item_mut], unit, false),
                vec![],
                false,
            ),
            mk_item(
                "rc_slice_ptr_eq",
                104,
                &interns,
                BodySemantic::Standard(StandardOperation::RcPtrEq),
                mk_sig(vec![rc_slice_ref, rc_slice_ref], bool_ty, false),
                vec![],
                false,
            ),
            mk_vt("vt_clean", 601, concrete_clean, None),
        ];

        let mut funcs: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::new();
        funcs.insert(JsName::from("entry"), Ok(eb.finish()));
        funcs.insert(JsName::from("helper_use"), Ok(hb.finish()));
        let mk_stub = |item: ItemId, args: Vec<TypeId>, ret: TypeId| {
            let mut b = FuncBuilder::new(item, mk_sig(args.clone(), ret, false));
            for a in args {
                let _ = b.param(a, O);
            }
            if ret == unit {
                b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
            } else {
                let c = b.op(FuncBuilder::ENTRY, OpKind::Const(ConstTree::Unit), ret, O);
                b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(c)));
            }
            b.finish()
        };
        funcs.insert(
            JsName::from("rc_item_new"),
            Ok(mk_stub(d_new.item, vec![layout_item], rc_item)),
        );
        funcs.insert(
            JsName::from("rc_item_deref"),
            Ok(mk_stub(d_deref.item, vec![rc_item_ref], item_ref)),
        );
        funcs.insert(
            JsName::from("rc_item_dg"),
            Ok(mk_stub(d_dg.item, vec![rc_item_mut], unit)),
        );
        // `rc_slice_ptr_eq` body reads `this.ptr` (like `mires_rc_ptr_eq`) to verify
        // `is_non_count_rc_hook_op(RcPtrEq)` does not falsely mark `rc_slice` count-observed.
        let mut peq_b = FuncBuilder::new(
            d_slice_ptr_eq.item,
            mk_sig(vec![rc_slice_ref, rc_slice_ref], bool_ty, false),
        );
        let peq_a = peq_b.param(rc_slice_ref, O);
        let _peq_b = peq_b.param(rc_slice_ref, O);
        let deref_a = peq_b.op(FuncBuilder::ENTRY, OpKind::Deref(peq_a), rc_slice, O);
        let _ptr_f = peq_b.op(
            FuncBuilder::ENTRY,
            OpKind::Field {
                base: deref_a,
                variant: None,
                field: 0,
            },
            usize_ty,
            O,
        );
        let ret_b = peq_b.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W8,
            }),
            bool_ty,
            O,
        );
        peq_b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(ret_b)));
        funcs.insert(JsName::from("rc_slice_ptr_eq"), Ok(peq_b.finish()));

        if matches!(case, Case::PositiveMultiBlockUnwindDynPtrEq) {
            items.push(mk_item(
                "dyn_ptr_eq_unwind",
                112,
                &interns,
                BodySemantic::Ordinary,
                mk_sig(vec![rc_dyn_ref, rc_dyn_ref], bool_ty, false),
                vec!["rc_dyn_downgrade", "weak_dyn_ptr_eq", "weak_dyn_drop"],
                false,
            ));
            items.push(mk_item(
                "rc_dyn_downgrade",
                109,
                &interns,
                BodySemantic::Standard(StandardOperation::NativeRcDowngrade),
                mk_sig(vec![rc_dyn_ref], weak_dyn, false),
                vec![],
                false,
            ));
            items.push(mk_item(
                "weak_dyn_ptr_eq",
                110,
                &interns,
                BodySemantic::Standard(StandardOperation::NativeWeakPtrEq),
                mk_sig(vec![weak_dyn_ref, weak_dyn_ref], bool_ty, false),
                vec![],
                false,
            ));
            items.push(mk_item(
                "weak_dyn_drop",
                111,
                &interns,
                BodySemantic::Standard(StandardOperation::NativeWeakDrop),
                mk_sig(vec![weak_dyn_mut], unit, false),
                vec![],
                false,
            ));
            funcs.insert(JsName::from("dyn_ptr_eq_unwind"), Ok(dpq.finish()));
            funcs.insert(
                JsName::from("rc_dyn_downgrade"),
                Ok(mk_stub(d_dyn_downgrade.item, vec![rc_dyn_ref], weak_dyn)),
            );
            funcs.insert(
                JsName::from("weak_dyn_ptr_eq"),
                Ok(mk_stub(
                    d_weak_dyn_ptr_eq.item,
                    vec![weak_dyn_ref, weak_dyn_ref],
                    bool_ty,
                )),
            );
            funcs.insert(
                JsName::from("weak_dyn_drop"),
                Ok(mk_stub(d_weak_dyn_drop.item, vec![weak_dyn_mut], unit)),
            );
        }
        if matches!(case, Case::NegativeInnerStrongCount) {
            items.push(mk_item(
                "rc_slice_strong_count",
                105,
                &interns,
                BodySemantic::Standard(StandardOperation::RcStrongCount),
                mk_sig(vec![rc_slice_ref], usize_ty, false),
                vec![],
                false,
            ));
            funcs.insert(
                JsName::from("rc_slice_strong_count"),
                Ok(mk_stub(d_slice_sc.item, vec![rc_slice_ref], usize_ty)),
            );
        }
        if matches!(case, Case::NegativeInnerWeakUpgrade) {
            items.push(mk_item(
                "rc_slice_downgrade",
                107,
                &interns,
                BodySemantic::Standard(StandardOperation::NativeRcDowngrade),
                mk_sig(vec![rc_slice_ref], weak_slice, false),
                vec![],
                false,
            ));
            items.push(mk_item(
                "weak_slice_upgrade",
                108,
                &interns,
                BodySemantic::Standard(StandardOperation::NativeWeakUpgrade),
                mk_sig(vec![weak_slice_ref], opt_rc_slice, false),
                vec![],
                false,
            ));
            funcs.insert(
                JsName::from("rc_slice_downgrade"),
                Ok(mk_stub(
                    d_slice_downgrade.item,
                    vec![rc_slice_ref],
                    weak_slice,
                )),
            );
            funcs.insert(
                JsName::from("weak_slice_upgrade"),
                Ok(mk_stub(
                    d_weak_slice_upgrade.item,
                    vec![weak_slice_ref],
                    opt_rc_slice,
                )),
            );
        }
        if matches!(case, Case::NegativeInnerGetMut) {
            items.push(mk_item(
                "rc_slice_get_mut",
                106,
                &interns,
                BodySemantic::Standard(StandardOperation::RcGetMut),
                mk_sig(vec![rc_slice_mut], opt_slice_mut, false),
                vec![],
                false,
            ));
            funcs.insert(
                JsName::from("rc_slice_get_mut"),
                Ok(mk_stub(
                    d_slice_get_mut.item,
                    vec![rc_slice_mut],
                    opt_slice_mut,
                )),
            );
        }
        if matches!(case, Case::NegativeDroppableDynVtable) {
            items.push(mk_vt("vt_drop", 602, concrete_drop, Some(d_drop_concrete)));
            items.push(mk_item(
                "drop_concrete",
                113,
                &interns,
                BodySemantic::DropGlue {
                    ty: concrete_drop,
                    loop_bound: DropGlueLoop::General,
                },
                mk_sig(vec![drop_ref], unit, false),
                vec![],
                false,
            ));
            funcs.insert(
                JsName::from("drop_concrete"),
                Ok(mk_stub(d_drop_concrete.item, vec![drop_ref], unit)),
            );
        }

        let mut table = BTreeMap::new();
        let mut live = BTreeSet::new();
        for item in items {
            live.insert(item.name.clone());
            table.insert(item.name.clone(), item);
        }

        let opts = Opts::for_profile(mires_object::opts::Profile::ReleaseSpeed);
        let drop_glue = DropGlueIndex::default();
        let mut heap = HeapPlan::default().with_raw_alloc_reach(RawAllocReach::General);
        match case {
            Case::PositiveNonNativeRcAndPtrEq
            | Case::NegativeInnerStrongCount
            | Case::NegativeInnerWeakUpgrade
            | Case::NegativeInnerGetMut
            | Case::NegativeInnerExported
            | Case::NegativeDroppableDynVtable => {}
            Case::PositiveDynRawMapContamination => {
                heap = heap.with_native_rc(true);
                heap.set_ext(HeapPlanExt {
                    noop_drop_dyn_tys: BTreeSet::new(),
                    native_rc: NativeRcPlan {
                        raw_map_handles: TrackedSet::from_parts(false, BTreeSet::from([rc_dyn])),
                        count_observed_handles: TrackedSet::from_parts(
                            false,
                            BTreeSet::from([rc_dyn]),
                        ),
                    },
                    ..HeapPlanExt::default()
                });
            }
            Case::PositiveMultiBlockUnwindDynPtrEq => {
                heap = heap.with_native_rc(true);
                heap.set_ext(HeapPlanExt {
                    noop_drop_dyn_tys: BTreeSet::new(),
                    native_rc: NativeRcPlan::conservative(),
                    ..HeapPlanExt::default()
                });
            }
        }
        let cx = ReprCx {
            opts: &opts,
            drop_glue: &drop_glue,
            heap: &heap,
        };
        let mut outcome = ReprOutcome::default();
        plan_and_commit(&table, &funcs, &live, &cx, true, &mut outcome);
        outcome.committed_rcfree_types.contains(&rc_item)
    };

    assert!(
        run(Case::PositiveNonNativeRcAndPtrEq),
        "Rc<LayoutItem> containing refcount-unobserved non-NativeRc Rc<[Rc<dyn Constraint>]> (with Rc::ptr_eq) MUST commit rcfree"
    );
    assert!(
        run(Case::PositiveDynRawMapContamination),
        "Rc<LayoutItem> MUST commit rcfree when Rc<dyn Constraint> only appears in NativeRcPlan.raw_map_handles via unrelated from_raw contamination"
    );
    assert!(
        run(Case::PositiveMultiBlockUnwindDynPtrEq),
        "Rc<LayoutItem> MUST commit rcfree when Rc<dyn Constraint> only uses multi-block unwind ephemeral rc_ptr_eq_global"
    );
    assert!(
        !run(Case::NegativeInnerStrongCount),
        "SOUNDNESS: Rc::strong_count on inner Rc<[Rc<dyn Constraint>]> MUST decline Rc<LayoutItem>"
    );
    assert!(
        !run(Case::NegativeInnerWeakUpgrade),
        "SOUNDNESS: Weak::upgrade on inner Rc<[Rc<dyn Constraint>]> MUST decline Rc<LayoutItem>"
    );
    assert!(
        !run(Case::NegativeInnerGetMut),
        "SOUNDNESS: Rc::get_mut on inner Rc<[Rc<dyn Constraint>]> MUST decline Rc<LayoutItem>"
    );
    assert!(
        !run(Case::NegativeInnerExported),
        "SOUNDNESS: exported inner Rc<[Rc<dyn Constraint>]> MUST decline Rc<LayoutItem>"
    );
    assert!(
        !run(Case::NegativeDroppableDynVtable),
        "SOUNDNESS: droppable dyn Constraint vtable MUST decline Rc<LayoutItem>"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "covers Wave 7B Task 2: NativeBody JS AST effect analysis (pure JS collections, drop_glue edges, dynamic callback fail-closed, Mutex throw poisoning) and HostBox BoxVal/BstrEq"
)]
fn wave7b_task2_native_body_collection_effects_and_hostbox_positive_and_fail_closed() {
    use mires_jir_ssa::repr::SwitchCase;
    use mires_jsast::jsast;
    use mires_object::jir::semantic::HostPayload;
    use mires_object::jir::types::{
        EnumTagLayout, SpecializedEnumRepr, VariantDescriptor, WireEnumRepr,
    };

    #[derive(Clone, Copy)]
    enum Mode {
        PositivePureNativeBodiesAndBoxVal,
        PositiveNativeBodyWithDisjointDropGlue,
        NegativeNativeBodyConflictingDirectDropGlue,
        NegativeNativeBodyConflictingBtClearDropGlue,
        NegativeNativeBodyDynamicParamCall,
        NegativeNativeBodyCallbackRtHelper,
        NegativeNativeBodyRawExpr,
        NegativeMutexAcrossThrowingNativeBody,
    }

    let run = |mode: Mode| -> bool {
        let use_mutex = matches!(mode, Mode::NegativeMutexAcrossThrowingNativeBody);
        let mut interns = Interns::new();
        let unit = TypeId(1);
        let u32_ty = TypeId(2);
        let bool_ty = TypeId(3);
        let host_box_ty = TypeId(25);
        let s_boxval = interns.intern_str("mires.host.boxval");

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
        interns
            .types
            .insert(mk_desc(3, TypeKind::Bool, 1, false, DropKind::None));
        interns
            .types
            .insert(mk_desc(25, TypeKind::Opaque, 8, false, DropKind::None));

        let (cell_a, guard_a, lock_ret_a) = if use_mutex {
            let s_ok = interns.intern_str("Ok");
            let s_err = interns.intern_str("Err");
            let s_f0 = interns.intern_str("_0");
            let s_pe = interns.intern_str("PoisonError");
            let cell = TypeId(10);
            interns.types.insert(mk_desc(
                10,
                TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 2,
                        local_hash: 801,
                    },
                    args: vec![u32_ty],
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name: mires_object::jir::StrId(0),
                        fields: IndexVec::new(),
                        meta: StructMeta {
                            candidate: StructCandidate::Mutex,
                            ..StructMeta::default()
                        },
                    },
                },
                8,
                true,
                DropKind::None,
            ));
            let guard = TypeId(11);
            interns.types.insert(mk_desc(
                11,
                TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 2,
                        local_hash: 810,
                    },
                    args: vec![u32_ty],
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name: mires_object::jir::StrId(0),
                        fields: IndexVec::new(),
                        meta: StructMeta {
                            candidate: StructCandidate::MutexGuard,
                            ..StructMeta::default()
                        },
                    },
                },
                8,
                true,
                DropKind::Structural,
            ));
            let poison = TypeId(12);
            interns.types.insert(mk_desc(
                12,
                TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 2,
                        local_hash: 811,
                    },
                    args: vec![guard],
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name: s_pe,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Name(s_f0),
                            ty: guard,
                            offset: 0,
                        }]),
                        meta: StructMeta::default(),
                    },
                },
                8,
                true,
                DropKind::Structural,
            ));
            let lock_res = TypeId(13);
            let mut res_d = mk_desc(
                13,
                TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: 2,
                        local_hash: 812,
                    },
                    args: vec![guard, poison],
                    abi: NominalAbi::Rust,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Enum {
                        variants: IndexVec::from(vec![
                            VariantDescriptor {
                                name: s_ok,
                                logical_discr: 0,
                                fields: IndexVec::from(vec![FieldDescriptor {
                                    key: FieldKey::Name(s_f0),
                                    ty: guard,
                                    offset: 0,
                                }]),
                            },
                            VariantDescriptor {
                                name: s_err,
                                logical_discr: 1,
                                fields: IndexVec::from(vec![FieldDescriptor {
                                    key: FieldKey::Name(s_f0),
                                    ty: poison,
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
            res_d.js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
            interns.types.insert(res_d);
            interns.types.set_specialized_enum_repr(
                lock_res,
                SpecializedEnumRepr::ErrBox {
                    ok_variant: VariantIdx(0),
                    ok_field: FieldIdx(0),
                    err_variant: VariantIdx(1),
                    err_field: FieldIdx(0),
                },
            );
            (cell, guard, lock_res)
        } else {
            let (cell, _ref_g, mut_g) = mk_refcell_bundle(&mut interns, 10, u32_ty);
            (cell, mut_g, mut_g)
        };
        let cell_a_ref = mk_ref(&mut interns, 16, cell_a, false);
        let guard_a_mut_ref = mk_ref(&mut interns, 17, guard_a, true);

        let (cell_b, guard_b, _) = mk_refcell_bundle(&mut interns, 20, bool_ty);
        let cell_b_ref = mk_ref(&mut interns, 26, cell_b, false);
        let guard_b_mut_ref = mk_ref(&mut interns, 27, guard_b, true);

        let d_a_new = mk_direct_ref(&mut interns, "cell_a_new", 101);
        let d_a_borrow = mk_direct_ref(&mut interns, "cell_a_borrow_mut", 102);
        let d_a_dg = mk_direct_ref(&mut interns, "guard_a_dg", 103);
        let d_b_borrow = mk_direct_ref(&mut interns, "cell_b_borrow", 104);
        let d_b_dg = mk_direct_ref(&mut interns, "guard_b_dg", 105);
        let d_native_col = mk_direct_ref(&mut interns, "native_col_op", 200);
        let d_drop_helper = mk_direct_ref(&mut interns, "col_drop_glue", 201);
        let d_bstr_eq = mk_direct_ref(&mut interns, "bstr_eq_op", 202);
        let d_str_contains = mk_direct_ref(&mut interns, "str_contains_op", 203);

        let entry_sig = mk_sig(vec![u32_ty, host_box_ty], unit, false);
        let mut eb = FuncBuilder::new(mk_item_id(1), entry_sig.clone());
        let p_u = eb.param(u32_ty, O);
        let p_box = eb.param(host_box_ty, O);
        let ca = eb.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: d_a_new.item,
                    link_name: d_a_new.link_name,
                },
                args: vec![p_u],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(if use_mutex {
                    StandardOperation::MutexNew
                } else {
                    StandardOperation::RefCellNew
                }),
            },
            cell_a,
            O,
        );
        let c_cell = eb.cell(cell_a, false, O);
        eb.effect(
            FuncBuilder::ENTRY,
            OpKind::CellStore {
                cell: c_cell,
                v: ca,
            },
            O,
        );
        let ca_ref = eb.op(
            FuncBuilder::ENTRY,
            OpKind::BorrowView {
                root: Root::Cell(c_cell),
                path: vec![],
                mutable: false,
            },
            cell_a_ref,
            O,
        );
        let g_cell = eb.cell(guard_a, false, O);
        if use_mutex {
            let lres = eb.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: d_a_borrow.item,
                        link_name: d_a_borrow.link_name,
                    },
                    args: vec![ca_ref],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::MutexLock),
                },
                lock_ret_a,
                O,
            );
            let discr = eb.op(FuncBuilder::ENTRY, OpKind::Discriminant(lres), u32_ty, O);
            let b_ok = eb.block();
            let b_err = eb.block();
            eb.terminate(
                FuncBuilder::ENTRY,
                RTerm::Switch {
                    scrut: discr,
                    scrut_ty: u32_ty,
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
            eb.terminate(b_err, RTerm::Unreachable);
            let g_val = eb.op(
                b_ok,
                OpKind::Field {
                    base: lres,
                    variant: Some(0),
                    field: 0,
                },
                guard_a,
                O,
            );
            eb.effect(
                b_ok,
                OpKind::CellStore {
                    cell: g_cell,
                    v: g_val,
                },
                O,
            );
            eb.effect(
                b_ok,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: d_native_col.item,
                        link_name: d_native_col.link_name,
                    },
                    args: vec![p_u],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                O,
            );
            eb.effect(
                b_ok,
                OpKind::Drop {
                    root: Root::Cell(g_cell),
                    path: vec![],
                    glue: DropGlue::Direct(d_a_dg),
                },
                O,
            );
            eb.terminate(b_ok, RTerm::Return(None));
        } else {
            let g_val = eb.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: d_a_borrow.item,
                        link_name: d_a_borrow.link_name,
                    },
                    args: vec![ca_ref],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::RefCellBorrowMut),
                },
                guard_a,
                O,
            );
            eb.effect(
                FuncBuilder::ENTRY,
                OpKind::CellStore {
                    cell: g_cell,
                    v: g_val,
                },
                O,
            );
            eb.effect(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: d_native_col.item,
                        link_name: d_native_col.link_name,
                    },
                    args: vec![p_u],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                O,
            );
            let _ = eb.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: d_bstr_eq.item,
                        link_name: d_bstr_eq.link_name,
                    },
                    args: vec![p_u, p_u],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::BstrEq),
                },
                bool_ty,
                O,
            );
            let _ = eb.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: d_str_contains.item,
                        link_name: d_str_contains.link_name,
                    },
                    args: vec![p_u, p_u],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::StrContains),
                },
                bool_ty,
                O,
            );
            let _ = eb.op(
                FuncBuilder::ENTRY,
                OpKind::Host {
                    payload: HostPayload::Marker {
                        def: DefinitionId {
                            crate_id: 2,
                            local_hash: 999,
                        },
                        section: s_boxval,
                        helpers: vec![],
                    },
                    args: vec![p_box],
                },
                u32_ty,
                O,
            );
            eb.effect(
                FuncBuilder::ENTRY,
                OpKind::Drop {
                    root: Root::Cell(g_cell),
                    path: vec![],
                    glue: DropGlue::Direct(d_a_dg),
                },
                O,
            );
            eb.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
        }

        let conflicting_drop = matches!(
            mode,
            Mode::NegativeNativeBodyConflictingDirectDropGlue
                | Mode::NegativeNativeBodyConflictingBtClearDropGlue
        );
        let mut dg_b = FuncBuilder::new(
            d_drop_helper.item,
            mk_sig(vec![cell_a_ref, cell_b_ref], unit, false),
        );
        let dg_a = dg_b.param(cell_a_ref, O);
        let dg_bb = dg_b.param(cell_b_ref, O);
        if conflicting_drop {
            let ga = dg_b.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: d_a_borrow.item,
                        link_name: d_a_borrow.link_name,
                    },
                    args: vec![dg_a],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::RefCellBorrowMut),
                },
                guard_a,
                O,
            );
            let gc = dg_b.cell(guard_a, false, O);
            dg_b.effect(FuncBuilder::ENTRY, OpKind::CellStore { cell: gc, v: ga }, O);
            dg_b.effect(
                FuncBuilder::ENTRY,
                OpKind::Drop {
                    root: Root::Cell(gc),
                    path: vec![],
                    glue: DropGlue::Direct(d_a_dg),
                },
                O,
            );
        } else {
            let gb = dg_b.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: d_b_borrow.item,
                        link_name: d_b_borrow.link_name,
                    },
                    args: vec![dg_bb],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::RefCellBorrow),
                },
                guard_b,
                O,
            );
            let gc = dg_b.cell(guard_b, false, O);
            dg_b.effect(FuncBuilder::ENTRY, OpKind::CellStore { cell: gc, v: gb }, O);
            dg_b.effect(
                FuncBuilder::ENTRY,
                OpKind::Drop {
                    root: Root::Cell(gc),
                    path: vec![],
                    glue: DropGlue::Direct(d_b_dg),
                },
                O,
            );
        }
        dg_b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));

        let native_body = match mode {
            Mode::PositivePureNativeBodiesAndBoxVal => NativeBody {
                parameters: vec!["$native0".to_owned()],
                statements: vec![
                    jsast::if_(
                        jsast::binary(jsast::BinOp::Gt, jsast::id("$native0"), jsast::num(100)),
                        vec![jsast::expr_stmt(jsast::method_call(
                            jsast::id("__rt"),
                            "_cap_overflow",
                            vec![],
                        ))],
                    ),
                    jsast::const_("$s", jsast::new(jsast::id("Set"), vec![])),
                    jsast::expr_stmt(jsast::method_call(
                        jsast::id("$s"),
                        "add",
                        vec![jsast::id("$native0")],
                    )),
                    jsast::const_("$it", jsast::method_call(jsast::id("$s"), "values", vec![])),
                    jsast::expr_stmt(jsast::method_call(jsast::id("$it"), "next", vec![])),
                    jsast::const_(
                        "$d",
                        jsast::method_call(jsast::id("Object"), "create", vec![jsast::null()]),
                    ),
                    jsast::expr_stmt(jsast::method_call(
                        jsast::member(
                            jsast::member(jsast::id("Object"), "prototype"),
                            "hasOwnProperty",
                        ),
                        "call",
                        vec![jsast::id("$d"), jsast::string("$b")],
                    )),
                    jsast::const_("$m2", jsast::new(jsast::id("Map"), vec![])),
                    jsast::expr_stmt(jsast::method_call(
                        jsast::id("$s"),
                        "forEach",
                        vec![jsast::arrow_block(
                            vec!["$v".to_owned()],
                            vec![jsast::expr_stmt(jsast::method_call(
                                jsast::id("$m2"),
                                "set",
                                vec![jsast::id("$v"), jsast::num(1)],
                            ))],
                        )],
                    )),
                    jsast::expr_stmt(jsast::method_call(
                        jsast::id("__rt"),
                        "bt_clear",
                        vec![jsast::id("$m2"), jsast::null(), jsast::null()],
                    )),
                    jsast::ret_void(),
                ],
            },
            Mode::PositiveNativeBodyWithDisjointDropGlue
            | Mode::NegativeNativeBodyConflictingDirectDropGlue => NativeBody {
                parameters: vec!["$native0".to_owned()],
                statements: vec![
                    jsast::expr_stmt(jsast::call(
                        jsast::id("col_drop_glue"),
                        vec![jsast::id("$native0")],
                    )),
                    jsast::ret_void(),
                ],
            },
            Mode::NegativeNativeBodyConflictingBtClearDropGlue => NativeBody {
                parameters: vec!["$native0".to_owned()],
                statements: vec![
                    jsast::expr_stmt(jsast::method_call(
                        jsast::id("__rt"),
                        "bt_clear",
                        vec![
                            jsast::id("$native0"),
                            jsast::null(),
                            jsast::arrow_block(
                                vec!["$v".to_owned()],
                                vec![jsast::expr_stmt(jsast::call(
                                    jsast::id("col_drop_glue"),
                                    vec![jsast::id("$v")],
                                ))],
                            ),
                        ],
                    )),
                    jsast::ret_void(),
                ],
            },
            Mode::NegativeNativeBodyDynamicParamCall => NativeBody {
                parameters: vec!["$native0".to_owned(), "$native1".to_owned()],
                statements: vec![
                    jsast::expr_stmt(jsast::call(
                        jsast::id("$native1"),
                        vec![jsast::id("$native0")],
                    )),
                    jsast::ret_void(),
                ],
            },
            Mode::NegativeNativeBodyCallbackRtHelper => NativeBody {
                parameters: vec!["$native0".to_owned()],
                statements: vec![
                    jsast::expr_stmt(jsast::method_call(
                        jsast::id("__rt"),
                        "box_ref",
                        vec![jsast::id("$native0"), jsast::null()],
                    )),
                    jsast::ret_void(),
                ],
            },
            Mode::NegativeNativeBodyRawExpr => NativeBody {
                parameters: vec!["$native0".to_owned()],
                statements: vec![
                    jsast::expr_stmt(jsast::Expr::Raw("mystery()".to_owned())),
                    jsast::ret_void(),
                ],
            },
            Mode::NegativeMutexAcrossThrowingNativeBody => NativeBody {
                parameters: vec!["$native0".to_owned()],
                statements: vec![
                    jsast::if_(
                        jsast::binary(jsast::BinOp::Gt, jsast::id("$native0"), jsast::num(100)),
                        vec![jsast::expr_stmt(jsast::method_call(
                            jsast::id("__rt"),
                            "_cap_overflow",
                            vec![],
                        ))],
                    ),
                    jsast::ret_void(),
                ],
            },
        };

        let items = vec![
            mk_item(
                "entry",
                1,
                &interns,
                BodySemantic::Ordinary,
                entry_sig,
                vec![
                    "cell_a_new",
                    "cell_a_borrow_mut",
                    "guard_a_dg",
                    "native_col_op",
                    "bstr_eq_op",
                    "str_contains_op",
                ],
                true,
            ),
            mk_item(
                "cell_a_new",
                101,
                &interns,
                BodySemantic::Standard(if use_mutex {
                    StandardOperation::MutexNew
                } else {
                    StandardOperation::RefCellNew
                }),
                mk_sig(vec![u32_ty], cell_a, false),
                vec![],
                false,
            ),
            mk_item(
                "cell_a_borrow_mut",
                102,
                &interns,
                BodySemantic::Standard(if use_mutex {
                    StandardOperation::MutexLock
                } else {
                    StandardOperation::RefCellBorrowMut
                }),
                mk_sig(vec![cell_a_ref], lock_ret_a, false),
                vec![],
                false,
            ),
            mk_item(
                "guard_a_dg",
                103,
                &interns,
                BodySemantic::DropGlue {
                    ty: guard_a,
                    loop_bound: DropGlueLoop::General,
                },
                mk_sig(vec![guard_a_mut_ref], unit, false),
                vec![],
                false,
            ),
            mk_item(
                "cell_b_borrow",
                104,
                &interns,
                BodySemantic::Standard(StandardOperation::RefCellBorrow),
                mk_sig(vec![cell_b_ref], guard_b, false),
                vec![],
                false,
            ),
            mk_item(
                "guard_b_dg",
                105,
                &interns,
                BodySemantic::DropGlue {
                    ty: guard_b,
                    loop_bound: DropGlueLoop::General,
                },
                mk_sig(vec![guard_b_mut_ref], unit, false),
                vec![],
                false,
            ),
            mk_item(
                "native_col_op",
                200,
                &interns,
                BodySemantic::Ordinary,
                mk_sig(vec![u32_ty], unit, false),
                vec![],
                false,
            ),
            mk_item(
                "col_drop_glue",
                201,
                &interns,
                BodySemantic::Ordinary,
                mk_sig(vec![cell_a_ref, cell_b_ref], unit, false),
                if conflicting_drop {
                    vec!["cell_a_borrow_mut", "guard_a_dg"]
                } else {
                    vec!["cell_b_borrow", "guard_b_dg"]
                },
                false,
            ),
            mk_item(
                "bstr_eq_op",
                202,
                &interns,
                BodySemantic::Standard(StandardOperation::BstrEq),
                mk_sig(vec![u32_ty, u32_ty], bool_ty, false),
                vec![],
                false,
            ),
            mk_item(
                "str_contains_op",
                203,
                &interns,
                BodySemantic::Standard(StandardOperation::StrContains),
                mk_sig(vec![u32_ty, u32_ty], bool_ty, false),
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
        let mk_stub = |item: ItemId, args: Vec<TypeId>, ret: TypeId| {
            let mut b = FuncBuilder::new(item, mk_sig(args.clone(), ret, false));
            for a in args {
                let _ = b.param(a, O);
            }
            if ret == unit {
                b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
            } else {
                b.terminate(FuncBuilder::ENTRY, RTerm::Unreachable);
            }
            b.finish()
        };
        let mut funcs: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::new();
        funcs.insert(JsName::from("entry"), Ok(eb.finish()));
        funcs.insert(JsName::from("col_drop_glue"), Ok(dg_b.finish()));
        funcs.insert(
            JsName::from("cell_a_new"),
            Ok(mk_stub(d_a_new.item, vec![u32_ty], cell_a)),
        );
        funcs.insert(
            JsName::from("cell_a_borrow_mut"),
            Ok(mk_stub(d_a_borrow.item, vec![cell_a_ref], lock_ret_a)),
        );
        funcs.insert(
            JsName::from("guard_a_dg"),
            Ok(mk_stub(d_a_dg.item, vec![guard_a_mut_ref], unit)),
        );
        funcs.insert(
            JsName::from("cell_b_borrow"),
            Ok(mk_stub(d_b_borrow.item, vec![cell_b_ref], guard_b)),
        );
        funcs.insert(
            JsName::from("guard_b_dg"),
            Ok(mk_stub(d_b_dg.item, vec![guard_b_mut_ref], unit)),
        );
        funcs.insert(
            JsName::from("bstr_eq_op"),
            Ok(mk_stub(d_bstr_eq.item, vec![u32_ty, u32_ty], bool_ty)),
        );
        funcs.insert(
            JsName::from("str_contains_op"),
            Ok(mk_stub(d_str_contains.item, vec![u32_ty, u32_ty], bool_ty)),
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
        outcome
            .bodies
            .insert(JsName::from("native_col_op"), native_body);
        plan_and_commit(&table, &funcs, &live, &cx, true, &mut outcome);
        outcome.committed_rc_cell_types.contains(&cell_a)
    };

    assert!(
        run(Mode::PositivePureNativeBodiesAndBoxVal),
        "RefCell borrowed across pure committed NativeBody collection ops, BstrEq, StrContains, and HostBox::BoxVal MUST commit"
    );
    assert!(
        run(Mode::PositiveNativeBodyWithDisjointDropGlue),
        "RefCell borrowed across NativeBody calling a disjoint drop_glue MUST commit"
    );
    assert!(
        !run(Mode::NegativeNativeBodyConflictingDirectDropGlue),
        "SOUNDNESS: NativeBody directly calling a RefCell-conflicting drop_glue MUST fail closed"
    );
    assert!(
        !run(Mode::NegativeNativeBodyConflictingBtClearDropGlue),
        "SOUNDNESS: NativeBody passing a RefCell-conflicting drop_glue arrow to __rt.bt_clear MUST fail closed"
    );
    assert!(
        !run(Mode::NegativeNativeBodyDynamicParamCall),
        "SOUNDNESS: NativeBody invoking a dynamic parameter callback MUST fail closed"
    );
    assert!(
        !run(Mode::NegativeNativeBodyCallbackRtHelper),
        "SOUNDNESS: NativeBody invoking callback runtime helper __rt.box_ref MUST fail closed"
    );
    assert!(
        !run(Mode::NegativeNativeBodyRawExpr),
        "SOUNDNESS: NativeBody containing Expr::Raw MUST fail closed"
    );
    assert!(
        !run(Mode::NegativeMutexAcrossThrowingNativeBody),
        "SOUNDNESS: Mutex locked exclusively across a throwing NativeBody (__rt._cap_overflow) MUST fail closed for unwind poisoning"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "covers Wave 7B Task 3: LocalKey.inner static resolution and closed-world CellFnPtrIndex positive & fail-closed matrix"
)]
fn wave7b_task3_local_key_and_closed_world_fn_ptr_positive_and_fail_closed() {
    use mires_jir_ssa::repr::SwitchCase;
    use mires_object::jir::semantic::{GlobalReference, StaticBody, StaticRef};
    use mires_object::jir::types::{
        EnumTagLayout, SigAbi, SigDescriptor, VariantDescriptor, WireEnumRepr,
    };

    #[derive(Clone, Copy)]
    enum Mode {
        PositiveLocalKeyAndClosedWorldHooks,
        NegativeReentrantHookConflictsSameCell,
        NegativeFnPtrTransmuteTaint,
        NegativeFnPtrExportedBoundary,
        NegativeUnrecognizedConstAtBareFnPtr,
    }

    let run = |mode: Mode| -> bool {
        let mut interns = Interns::new();
        let unit = TypeId(1);
        let u32_ty = TypeId(2);
        let u64_ty = TypeId(3);
        let fn_local_b_ty = TypeId(30);
        let local_key_b_ty = TypeId(31);
        let hook_fn_ty = TypeId(33);
        let hook_closure_ty = TypeId(34);
        let unused_hook_fn_ty = TypeId(35);
        let opt_unused_hook_ty = TypeId(36);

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
        interns.types.insert(mk_desc(
            3,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W64,
            },
            8,
            false,
            DropKind::None,
        ));

        let (cell_a, guard_a, guard_a_mut) = mk_refcell_bundle(&mut interns, 10, u32_ty);
        let cell_a_ref = mk_ref(&mut interns, 15, cell_a, false);
        let guard_a_mut_ref = mk_ref(&mut interns, 16, guard_a, true);
        let guard_a_mut_mut_ref = mk_ref(&mut interns, 17, guard_a_mut, true);

        let (cell_b, guard_b, _) = mk_refcell_bundle(&mut interns, 20, u64_ty);
        let cell_b_ref = mk_ref(&mut interns, 25, cell_b, false);
        let guard_b_mut_ref = mk_ref(&mut interns, 26, guard_b, true);

        let s_inner = interns.intern_str("inner");
        let s_local_key = interns.intern_str("LocalKey");
        let s_none = interns.intern_str("None");
        let s_some = interns.intern_str("Some");
        let s_f0 = interns.intern_str("_0");
        let sig_local_b = interns.intern_sig(SigDescriptor {
            abi: SigAbi::Rust,
            inputs: vec![],
            output: cell_b_ref,
            track_caller: false,
            unwind: false,
        });
        let sig_hook = interns.intern_sig(SigDescriptor {
            abi: SigAbi::Rust,
            inputs: vec![u32_ty],
            output: u32_ty,
            track_caller: false,
            unwind: false,
        });
        let sig_unused_hook = interns.intern_sig(SigDescriptor {
            abi: SigAbi::Rust,
            inputs: vec![u64_ty],
            output: u64_ty,
            track_caller: false,
            unwind: false,
        });

        let d_a_new = mk_direct_ref(&mut interns, "cell_a_new", 101);
        let d_a_borrow = mk_direct_ref(&mut interns, "cell_a_borrow", 102);
        let d_a_borrow_mut = mk_direct_ref(&mut interns, "cell_a_borrow_mut", 103);
        let d_a_dg = mk_direct_ref(&mut interns, "guard_a_dg", 104);
        let d_a_mut_dg = mk_direct_ref(&mut interns, "guard_a_mut_dg", 107);
        let d_b_borrow = mk_direct_ref(&mut interns, "cell_b_borrow", 105);
        let d_b_dg = mk_direct_ref(&mut interns, "guard_b_dg", 106);
        let d_get_b = mk_direct_ref(&mut interns, "local_b_get", 200);
        let d_hook_shim = mk_direct_ref(&mut interns, "hook_closure_shim", 201);
        let d_local_key_with = mk_direct_ref(&mut interns, "local_key_b_with", 202);
        let d_call_hooks = mk_direct_ref(&mut interns, "call_options_hooks", 203);
        let s_local_b_static = interns.intern_str("LOCAL_B_KEY");

        interns.types.insert(mk_desc(
            30,
            TypeKind::FnPtr { sig: sig_local_b },
            8,
            false,
            DropKind::None,
        ));
        interns.types.insert(mk_desc(
            31,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 920,
                },
                args: vec![cell_b],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_local_key,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_inner),
                        ty: fn_local_b_ty,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            8,
            true,
            DropKind::None,
        ));
        let local_key_b_ref = mk_ref(&mut interns, 32, local_key_b_ty, false);
        interns.types.insert(mk_desc(
            33,
            TypeKind::FnPtr { sig: sig_hook },
            8,
            false,
            DropKind::None,
        ));
        interns.types.insert(mk_desc(
            34,
            TypeKind::Closure {
                def: DefinitionId {
                    crate_id: 99,
                    local_hash: 201,
                },
                upvars: vec![],
                fn_pointer_shim: Some(d_hook_shim),
            },
            0,
            false,
            DropKind::None,
        ));
        interns.types.insert(mk_desc(
            35,
            TypeKind::FnPtr {
                sig: sig_unused_hook,
            },
            8,
            false,
            DropKind::None,
        ));
        let mut opt_unused_desc = mk_desc(
            36,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 936,
                },
                args: vec![unused_hook_fn_ty],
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
                                ty: unused_hook_fn_ty,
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
            8,
            false,
            DropKind::None,
        );
        opt_unused_desc.js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
        interns.types.insert(opt_unused_desc);

        // `static LOCAL_B_KEY: LocalKey<RefCell<B>> = LocalKey { inner: local_b_get };`
        let local_b_static = LinkItem {
            name: JsName::from("LOCAL_B_KEY"),
            kind: ItemKind::Static,
            js: String::new(),
            refs: BTreeSet::new(), // Intentionally empty to also verify static ConstTree reachability!
            zombies: Vec::new(),
            linkage: ItemLinkage::internal(),
            debug_path: "LOCAL_B_KEY".to_owned(),
            crate_name: "test".to_owned(),
            synthesized: None,
            map: Default::default(),
            dts: None,
            optimization: Default::default(),
            allocator_provider: AllocatorProvider::Default,
            jir: crate::item::LinkJir::from_decoded(
                crate::jir::summary::ItemSummary::synthetic_available(
                    JsName::from("LOCAL_B_KEY"),
                    Some(mk_item_id(300)),
                ),
                Body::Static(StaticBody {
                    item: mk_item_id(300),
                    ty: local_key_b_ty,
                    mutable: false,
                    init: ConstTree::Aggregate(vec![ConstTree::Global {
                        target: GlobalReference::Function(d_get_b),
                        offset: 0,
                    }]),
                }),
                crate::jir::origin::OriginTable::empty(mires_object::jir::StrId(0)),
                std::sync::Arc::new(interns.clone()),
            ),
        };

        // `local_key_b_with(&'static LocalKey<RefCell<B>>)`: invokes `(self.inner)()` via
        // `RCallee::Indirect` (resolved via `CellFnPtrIndex`) and borrows `RefCell<B>`.
        let mut lkw = FuncBuilder::new(
            d_local_key_with.item,
            mk_sig(vec![local_key_b_ref], unit, false),
        );
        let p_key = lkw.param(local_key_b_ref, O);
        let key_val = lkw.op(FuncBuilder::ENTRY, OpKind::Deref(p_key), local_key_b_ty, O);
        let inner_fn = lkw.op(
            FuncBuilder::ENTRY,
            OpKind::Field {
                base: key_val,
                variant: None,
                field: 0,
            },
            fn_local_b_ty,
            O,
        );
        let cb_ref = lkw.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Indirect {
                    function: inner_fn,
                    signature: fn_local_b_ty,
                },
                args: vec![],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            cell_b_ref,
            O,
        );
        let gb = lkw.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: d_b_borrow.item,
                    link_name: d_b_borrow.link_name,
                },
                args: vec![cb_ref],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::RefCellBorrow),
            },
            guard_b,
            O,
        );
        let gbc = lkw.cell(guard_b, false, O);
        lkw.effect(
            FuncBuilder::ENTRY,
            OpKind::CellStore { cell: gbc, v: gb },
            O,
        );
        lkw.effect(
            FuncBuilder::ENTRY,
            OpKind::Drop {
                root: Root::Cell(gbc),
                path: vec![],
                glue: DropGlue::Direct(d_b_dg),
            },
            O,
        );
        lkw.terminate(FuncBuilder::ENTRY, RTerm::Return(None));

        // `call_options_hooks(hook: fn(u32) -> u32, unused: Option<fn(u64) -> u64>, x, y)`
        let mut ch = FuncBuilder::new(
            d_call_hooks.item,
            mk_sig(
                vec![hook_fn_ty, opt_unused_hook_ty, u32_ty, u64_ty],
                u32_ty,
                false,
            ),
        );
        let p_hook = ch.param(hook_fn_ty, O);
        let p_opt_unused = ch.param(opt_unused_hook_ty, O);
        let p_x = ch.param(u32_ty, O);
        let p_y = ch.param(u64_ty, O);
        let r1 = ch.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Indirect {
                    function: p_hook,
                    signature: hook_fn_ty,
                },
                args: vec![p_x],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            u32_ty,
            O,
        );
        let discr = ch.op(
            FuncBuilder::ENTRY,
            OpKind::Discriminant(p_opt_unused),
            u32_ty,
            O,
        );
        let b_some = ch.block();
        let b_none = ch.block();
        ch.terminate(
            FuncBuilder::ENTRY,
            RTerm::Switch {
                scrut: discr,
                scrut_ty: u32_ty,
                cases: vec![SwitchCase {
                    value: 1,
                    target: BlockTarget {
                        block: b_some,
                        args: vec![],
                    },
                }],
                default: BlockTarget {
                    block: b_none,
                    args: vec![],
                },
            },
        );
        let p_unused = ch.op(
            b_some,
            OpKind::Field {
                base: p_opt_unused,
                variant: Some(1),
                field: 0,
            },
            unused_hook_fn_ty,
            O,
        );
        let _r2 = ch.op(
            b_some,
            OpKind::Call {
                callee: RCallee::Indirect {
                    function: p_unused,
                    signature: unused_hook_fn_ty,
                },
                args: vec![p_y],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            u64_ty,
            O,
        );
        ch.terminate(b_some, RTerm::Return(Some(r1)));
        ch.terminate(b_none, RTerm::Return(Some(r1)));

        // `hook_closure_shim`: either pure/non-reentrant OR re-borrows `RefCell<A>` mutably!
        let mut hsb = FuncBuilder::new(d_hook_shim.item, mk_sig(vec![u32_ty], u32_ty, false));
        let hs_x = hsb.param(u32_ty, O);
        if matches!(mode, Mode::NegativeReentrantHookConflictsSameCell) {
            let fake_ref = hsb.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Unit),
                cell_a_ref,
                O,
            );
            let ga_mut = hsb.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: d_a_borrow_mut.item,
                        link_name: d_a_borrow_mut.link_name,
                    },
                    args: vec![fake_ref],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Standard(StandardOperation::RefCellBorrowMut),
                },
                guard_a_mut,
                O,
            );
            let gc = hsb.cell(guard_a_mut, false, O);
            hsb.effect(
                FuncBuilder::ENTRY,
                OpKind::CellStore {
                    cell: gc,
                    v: ga_mut,
                },
                O,
            );
            hsb.effect(
                FuncBuilder::ENTRY,
                OpKind::Drop {
                    root: Root::Cell(gc),
                    path: vec![],
                    glue: DropGlue::Direct(d_a_mut_dg),
                },
                O,
            );
        }
        hsb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(hs_x)));

        let entry_sig = if matches!(mode, Mode::NegativeFnPtrExportedBoundary) {
            mk_sig(vec![u32_ty, u64_ty, hook_fn_ty], unit, false)
        } else {
            mk_sig(vec![u32_ty, u64_ty], unit, false)
        };
        let mut eb = FuncBuilder::new(mk_item_id(1), entry_sig.clone());
        let p_u32 = eb.param(u32_ty, O);
        let p_u64 = eb.param(u64_ty, O);
        let exported_hook = if matches!(mode, Mode::NegativeFnPtrExportedBoundary) {
            Some(eb.param(hook_fn_ty, O))
        } else {
            None
        };
        let ca = eb.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: d_a_new.item,
                    link_name: d_a_new.link_name,
                },
                args: vec![p_u32],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::RefCellNew),
            },
            cell_a,
            O,
        );
        let c_cell = eb.cell(cell_a, false, O);
        eb.effect(
            FuncBuilder::ENTRY,
            OpKind::CellStore {
                cell: c_cell,
                v: ca,
            },
            O,
        );
        let ca_ref = eb.op(
            FuncBuilder::ENTRY,
            OpKind::BorrowView {
                root: Root::Cell(c_cell),
                path: vec![],
                mutable: false,
            },
            cell_a_ref,
            O,
        );
        let ga = eb.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: d_a_borrow.item,
                    link_name: d_a_borrow.link_name,
                },
                args: vec![ca_ref],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Standard(StandardOperation::RefCellBorrow),
            },
            guard_a,
            O,
        );
        let g_cell = eb.cell(guard_a, false, O);
        eb.effect(
            FuncBuilder::ENTRY,
            OpKind::CellStore {
                cell: g_cell,
                v: ga,
            },
            O,
        );
        let static_ref = eb.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Global {
                target: GlobalReference::Static(StaticRef {
                    definition: mk_item_id(300).definition,
                    link_name: s_local_b_static,
                }),
                offset: 0,
            }),
            local_key_b_ref,
            O,
        );
        // Exercise Tier-A local static-field resolution directly: `(*&LOCAL_B_KEY).inner()`.
        let deref_static = eb.op(
            FuncBuilder::ENTRY,
            OpKind::Deref(static_ref),
            local_key_b_ty,
            O,
        );
        let static_inner_fn = eb.op(
            FuncBuilder::ENTRY,
            OpKind::Field {
                base: deref_static,
                variant: None,
                field: 0,
            },
            fn_local_b_ty,
            O,
        );
        let _direct_cb = eb.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Indirect {
                    function: static_inner_fn,
                    signature: fn_local_b_ty,
                },
                args: vec![],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            cell_b_ref,
            O,
        );
        // Exercise Tier-B `CellFnPtrIndex` through non-inlined `local_key_b_with`.
        eb.effect(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: d_local_key_with.item,
                    link_name: d_local_key_with.link_name,
                },
                args: vec![static_ref],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            O,
        );
        let hook_fn_val = if let Some(eh) = exported_hook {
            eh
        } else if matches!(mode, Mode::NegativeFnPtrTransmuteTaint) {
            let raw_int = eb.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Scalar {
                    bits: 42,
                    width: IntWidth::W64,
                }),
                u64_ty,
                O,
            );
            eb.op(
                FuncBuilder::ENTRY,
                OpKind::Cast {
                    kind: CastKind::Transmute,
                    v: raw_int,
                    from: u64_ty,
                    to: hook_fn_ty,
                },
                hook_fn_ty,
                O,
            )
        } else {
            let cl_val = eb.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Unit),
                hook_closure_ty,
                O,
            );
            eb.op(
                FuncBuilder::ENTRY,
                OpKind::Cast {
                    kind: CastKind::PointerCoercion,
                    v: cl_val,
                    from: hook_closure_ty,
                    to: hook_fn_ty,
                },
                hook_fn_ty,
                O,
            )
        };
        let opt_unused_val = if matches!(mode, Mode::NegativeUnrecognizedConstAtBareFnPtr) {
            let bogus_fn = eb.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Unit),
                unused_hook_fn_ty,
                O,
            );
            eb.op(
                FuncBuilder::ENTRY,
                OpKind::Aggregate {
                    ty: opt_unused_hook_ty,
                    variant: 1,
                    fields: vec![bogus_fn],
                    active_field: None,
                },
                opt_unused_hook_ty,
                O,
            )
        } else {
            eb.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Variant {
                    variant: VariantIdx(0),
                    fields: vec![],
                }),
                opt_unused_hook_ty,
                O,
            )
        };
        let _ = eb.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: d_call_hooks.item,
                    link_name: d_call_hooks.link_name,
                },
                args: vec![hook_fn_val, opt_unused_val, p_u32, p_u64],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            u32_ty,
            O,
        );
        eb.effect(
            FuncBuilder::ENTRY,
            OpKind::Drop {
                root: Root::Cell(g_cell),
                path: vec![],
                glue: DropGlue::Direct(d_a_dg),
            },
            O,
        );
        eb.terminate(FuncBuilder::ENTRY, RTerm::Return(None));

        let items = vec![
            mk_item(
                "entry",
                1,
                &interns,
                BodySemantic::Ordinary,
                entry_sig,
                vec![
                    "cell_a_new",
                    "cell_a_borrow",
                    "guard_a_dg",
                    "LOCAL_B_KEY",
                    "local_key_b_with",
                    "call_options_hooks",
                    "hook_closure_shim",
                ],
                true,
            ),
            local_b_static,
            mk_item(
                "local_key_b_with",
                202,
                &interns,
                BodySemantic::Ordinary,
                mk_sig(vec![local_key_b_ref], unit, false),
                vec!["cell_b_borrow", "guard_b_dg"],
                false,
            ),
            mk_item(
                "call_options_hooks",
                203,
                &interns,
                BodySemantic::Ordinary,
                mk_sig(
                    vec![hook_fn_ty, opt_unused_hook_ty, u32_ty, u64_ty],
                    u32_ty,
                    false,
                ),
                vec![],
                false,
            ),
            mk_item(
                "local_b_get",
                200,
                &interns,
                BodySemantic::Ordinary,
                mk_sig(vec![], cell_b_ref, false),
                vec![],
                false,
            ),
            mk_item(
                "hook_closure_shim",
                201,
                &interns,
                BodySemantic::Ordinary,
                mk_sig(vec![u32_ty], u32_ty, false),
                if matches!(mode, Mode::NegativeReentrantHookConflictsSameCell) {
                    vec!["cell_a_borrow_mut", "guard_a_mut_dg"]
                } else {
                    vec![]
                },
                false,
            ),
            mk_item(
                "cell_a_new",
                101,
                &interns,
                BodySemantic::Standard(StandardOperation::RefCellNew),
                mk_sig(vec![u32_ty], cell_a, false),
                vec![],
                false,
            ),
            mk_item(
                "cell_a_borrow",
                102,
                &interns,
                BodySemantic::Standard(StandardOperation::RefCellBorrow),
                mk_sig(vec![cell_a_ref], guard_a, false),
                vec![],
                false,
            ),
            mk_item(
                "cell_a_borrow_mut",
                103,
                &interns,
                BodySemantic::Standard(StandardOperation::RefCellBorrowMut),
                mk_sig(vec![cell_a_ref], guard_a_mut, false),
                vec![],
                false,
            ),
            mk_item(
                "guard_a_dg",
                104,
                &interns,
                BodySemantic::DropGlue {
                    ty: guard_a,
                    loop_bound: DropGlueLoop::General,
                },
                mk_sig(vec![guard_a_mut_ref], unit, false),
                vec![],
                false,
            ),
            mk_item(
                "guard_a_mut_dg",
                107,
                &interns,
                BodySemantic::DropGlue {
                    ty: guard_a_mut,
                    loop_bound: DropGlueLoop::General,
                },
                mk_sig(vec![guard_a_mut_mut_ref], unit, false),
                vec![],
                false,
            ),
            mk_item(
                "cell_b_borrow",
                105,
                &interns,
                BodySemantic::Standard(StandardOperation::RefCellBorrow),
                mk_sig(vec![cell_b_ref], guard_b, false),
                vec![],
                false,
            ),
            mk_item(
                "guard_b_dg",
                106,
                &interns,
                BodySemantic::DropGlue {
                    ty: guard_b,
                    loop_bound: DropGlueLoop::General,
                },
                mk_sig(vec![guard_b_mut_ref], unit, false),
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
        let mk_stub = |item: ItemId, args: Vec<TypeId>, ret: TypeId| {
            let mut b = FuncBuilder::new(item, mk_sig(args.clone(), ret, false));
            for a in args {
                let _ = b.param(a, O);
            }
            if ret == unit {
                b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
            } else {
                let c = b.op(FuncBuilder::ENTRY, OpKind::Const(ConstTree::Unit), ret, O);
                b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(c)));
            }
            b.finish()
        };
        let mut funcs: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::new();
        funcs.insert(JsName::from("entry"), Ok(eb.finish()));
        funcs.insert(JsName::from("local_key_b_with"), Ok(lkw.finish()));
        funcs.insert(JsName::from("call_options_hooks"), Ok(ch.finish()));
        funcs.insert(JsName::from("hook_closure_shim"), Ok(hsb.finish()));
        funcs.insert(
            JsName::from("local_b_get"),
            Ok(mk_stub(d_get_b.item, vec![], cell_b_ref)),
        );
        funcs.insert(
            JsName::from("cell_a_new"),
            Ok(mk_stub(d_a_new.item, vec![u32_ty], cell_a)),
        );
        funcs.insert(
            JsName::from("cell_a_borrow"),
            Ok(mk_stub(d_a_borrow.item, vec![cell_a_ref], guard_a)),
        );
        funcs.insert(
            JsName::from("cell_a_borrow_mut"),
            Ok(mk_stub(d_a_borrow_mut.item, vec![cell_a_ref], guard_a_mut)),
        );
        funcs.insert(
            JsName::from("guard_a_dg"),
            Ok(mk_stub(d_a_dg.item, vec![guard_a_mut_ref], unit)),
        );
        funcs.insert(
            JsName::from("guard_a_mut_dg"),
            Ok(mk_stub(d_a_mut_dg.item, vec![guard_a_mut_mut_ref], unit)),
        );
        funcs.insert(
            JsName::from("cell_b_borrow"),
            Ok(mk_stub(d_b_borrow.item, vec![cell_b_ref], guard_b)),
        );
        funcs.insert(
            JsName::from("guard_b_dg"),
            Ok(mk_stub(d_b_dg.item, vec![guard_b_mut_ref], unit)),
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
        outcome.committed_rc_cell_types.contains(&cell_a)
    };

    assert!(
        run(Mode::PositiveLocalKeyAndClosedWorldHooks),
        "RefCell<A> borrowed across LocalKey<RefCell<B>>::with, populated non-reentrant fn hook, and uninhabited fn hook MUST commit"
    );
    assert!(
        !run(Mode::NegativeReentrantHookConflictsSameCell),
        "SOUNDNESS: closed-world fn hook that mutably re-borrows RefCell<A> MUST fail closed"
    );
    assert!(
        !run(Mode::NegativeFnPtrTransmuteTaint),
        "SOUNDNESS: FnPtr signature tainted by CastKind::Transmute MUST fail closed"
    );
    assert!(
        !run(Mode::NegativeFnPtrExportedBoundary),
        "SOUNDNESS: FnPtr signature crossing an exported boundary MUST fail closed"
    );
    assert!(
        !run(Mode::NegativeUnrecognizedConstAtBareFnPtr),
        "SOUNDNESS: unrecognized ConstTree::Unit at a bare FnPtr slot MUST fail closed"
    );
}
