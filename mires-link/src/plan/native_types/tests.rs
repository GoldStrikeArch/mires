use super::audit::*;
use super::*;
use crate::analysis::heap::HeapPlan;
use crate::item::Linkage as ItemLinkage;
use crate::jir::semantic::{DropGlueLoop, FnBody};
use crate::lower::js::host::DropGlueIndex;
use crate::opts::Opts;
use mires_jir_ssa::repr::{FuncBuilder, Proj, RTerm, Root};
use mires_object::index_vec::IndexVec;
use mires_object::jir::origin::{CallerLocation, OriginId};
use mires_object::jir::semantic::{
    AbiSignature, BinaryOp, Body, CastKind, DefinitionId, GlobalReference, InlineHint, ItemId,
    Signature,
};
use mires_object::jir::types::{
    EnumMeta, FieldDescriptor, FieldIdx, FieldKey, HeapAllocator, IntFacts, IntWidth, JsFacts,
    JsShape, LayoutFacts, NominalAbi, PinnedBoundary, PointerForm, StructBoundaryKind,
    StructCandidate, StructMeta, TypeDescriptor, TypeWalk, VariantDescriptor, VariantIdx,
};
use mires_object::object::ItemKind;

const O: OriginId = OriginId(0);

fn mk_desc(id: u128, kind: TypeKind, size: u64, is_indirect: bool) -> TypeDescriptor {
    let tid = TypeId(id);
    let shape = if let TypeKind::Integer { signed, width } = kind {
        JsShape::Int(IntFacts { signed, width })
    } else {
        JsShape::Plain
    };
    TypeDescriptor {
        id: tid,
        name: None,
        kind,
        layout: LayoutFacts::sized(size, std::num::NonZeroU64::new(size.max(1)).unwrap()),
        js: JsFacts {
            is_indirect,
            needs_clone: is_indirect,
            shape,
            ..JsFacts::plain(tid)
        },
    }
}

fn mk_option(interns: &mut Interns, id: u128, payload: TypeId) -> TypeId {
    let none_name = interns.intern_str("None");
    let some_name = interns.intern_str("Some");
    let f0 = interns.intern_str("_0");
    let mut opt = mk_desc(
        id,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: id as u64,
            },
            args: vec![payload],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Enum {
                variants: IndexVec::from(vec![
                    VariantDescriptor {
                        name: none_name,
                        fields: IndexVec::new(),
                        logical_discr: 0,
                    },
                    VariantDescriptor {
                        name: some_name,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Name(f0),
                            ty: payload,
                            offset: 0,
                        }]),
                        logical_discr: 1,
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
    );
    opt.js.shape = JsShape::Enum(mires_object::jir::types::WireEnumRepr::Tag { fieldless: false });
    interns.types.insert(opt);
    interns.types.set_specialized_enum_repr(
        TypeId(id),
        mires_object::jir::types::SpecializedEnumRepr::NullNiche {
            none_variant: VariantIdx(0),
            some_variant: VariantIdx(1),
        },
    );
    TypeId(id)
}

fn mk_ref(interns: &mut Interns, id: u128, pointee: TypeId, mutable: bool) -> TypeId {
    let mut r = mk_desc(id, TypeKind::Reference { pointee, mutable }, 4, false);
    r.js.shape = JsShape::Pointer(PointerForm::Slot);
    interns.types.insert(r);
    TypeId(id)
}

fn mk_sig(arguments: Vec<TypeId>, result: TypeId) -> Signature {
    Signature {
        abi: AbiSignature {
            parameters: u16::try_from(arguments.len()).unwrap(),
            spread: None,
            caller_location: false,
            inline: InlineHint::None,
        },
        arguments,
        result,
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
                Some(ItemId {
                    definition: DefinitionId {
                        crate_id: 1,
                        local_hash: id_hash,
                    },
                    instantiation: u128::from(id_hash),
                }),
            ),
            Body::Function(FnBody {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id: 1,
                        local_hash: id_hash,
                    },
                    instantiation: u128::from(id_hash),
                },
                locals: IndexVec::new(),
                blocks: IndexVec::new(),
                semantic,
                signature: sig,
            }),
            crate::jir::origin::OriginTable::empty(crate::jir::interns::StrId(0)),
            std::sync::Arc::new(interns.clone()),
        ),
    }
}

struct MapPlanFixture {
    interns: Interns,
    unit: TypeId,
    usize_ty: TypeId,
    str_ty: TypeId,
    u64_ty: TypeId,
    map_ty: TypeId,
    map_ref: TypeId,
    map_mut_ref: TypeId,
    iter_ty: TypeId,
    iter_ref: TypeId,
    iter_mut_ref: TypeId,
    opt_u64: TypeId,
    opt_kv_ref: TypeId,
    size_hint_ty: TypeId,
}

fn build_plan_fixture() -> MapPlanFixture {
    let mut interns = Interns::new();
    let unit = TypeId(1);
    let usize_ty = TypeId(2);
    let str_ty = TypeId(10);
    let u64_ty = TypeId(11);
    interns
        .types
        .insert(mk_desc(1, TypeKind::Tuple(Vec::new()), 0, false));
    interns.types.insert(mk_desc(
        2,
        TypeKind::Integer {
            signed: false,
            width: mires_object::jir::types::IntWidth::W32,
        },
        4,
        false,
    ));
    let mut s_desc = mk_desc(
        10,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 100,
            },
            args: Vec::new(),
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
    );
    s_desc.layout.drop = mires_object::jir::types::DropKind::Structural;
    interns.types.insert(s_desc);
    interns.types.insert(mk_desc(
        11,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W64,
        },
        8,
        false,
    ));
    let str_ref = mk_ref(&mut interns, 12, str_ty, false);
    let u64_ref = mk_ref(&mut interns, 13, u64_ty, false);

    let map_ty = TypeId(15);
    let map_desc = mk_desc(
        15,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 150,
            },
            args: vec![str_ty, u64_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: mires_object::jir::StrId(0),
                fields: IndexVec::new(),
                meta: StructMeta {
                    candidate: StructCandidate::BTreeMap(HeapAllocator::Global),
                    ..StructMeta::default()
                },
            },
        },
        24,
        true,
    );
    interns.types.insert(map_desc);
    let map_ref = mk_ref(&mut interns, 16, map_ty, false);
    let map_mut_ref = mk_ref(&mut interns, 17, map_ty, true);

    let iter_ty = TypeId(20);
    interns.types.insert(mk_desc(
        20,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 200,
            },
            args: vec![str_ty, u64_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: mires_object::jir::StrId(0),
                fields: IndexVec::new(),
                meta: StructMeta::default(),
            },
        },
        16,
        true,
    ));
    let iter_ref = mk_ref(&mut interns, 21, iter_ty, false);
    let iter_mut_ref = mk_ref(&mut interns, 22, iter_ty, true);

    let kv_ref = TypeId(30);
    interns.types.insert(mk_desc(
        30,
        TypeKind::Tuple(vec![str_ref, u64_ref]),
        8,
        true,
    ));
    let opt_u64 = mk_option(&mut interns, 40, u64_ty);
    let opt_kv_ref = mk_option(&mut interns, 41, kv_ref);
    let opt_usize = mk_option(&mut interns, 42, usize_ty);
    let size_hint_ty = TypeId(43);
    interns.types.insert(mk_desc(
        43,
        TypeKind::Tuple(vec![usize_ty, opt_usize]),
        8,
        true,
    ));

    MapPlanFixture {
        interns,
        unit,
        usize_ty,
        str_ty,
        u64_ty,
        map_ty,
        map_ref,
        map_mut_ref,
        iter_ty,
        iter_ref,
        iter_mut_ref,
        opt_u64,
        opt_kv_ref,
        size_hint_ty,
    }
}

struct TestProgram {
    table: BTreeMap<JsName, LinkItem>,
    funcs: BTreeMap<JsName, Result<Func, Decline>>,
    live: BTreeSet<JsName>,
}

fn build_base_program(f: &MapPlanFixture, extra_root_ref: Option<&str>) -> TestProgram {
    let mut root_refs = vec![
        "m_new",
        "m_insert",
        "m_iter",
        "it_next",
        "it_size_hint",
        "it_len",
        "m_clone",
        "m_drop",
    ];
    if let Some(extra) = extra_root_ref {
        root_refs.push(extra);
    }
    let root_sig = mk_sig(vec![], f.unit);
    let mut root_b = FuncBuilder::new(
        ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 1,
            },
            instantiation: 1,
        },
        root_sig.clone(),
    );
    root_b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));

    let items = vec![
        mk_item(
            "entry",
            1,
            &f.interns,
            BodySemantic::Ordinary,
            root_sig,
            root_refs,
            true,
        ),
        mk_item(
            "m_new",
            2,
            &f.interns,
            BodySemantic::Standard(StandardOperation::BTreeMapNew),
            mk_sig(vec![], f.map_ty),
            vec![],
            false,
        ),
        mk_item(
            "m_insert",
            3,
            &f.interns,
            BodySemantic::Standard(StandardOperation::BTreeMapInsert),
            mk_sig(vec![f.map_mut_ref, f.str_ty, f.u64_ty], f.opt_u64),
            vec![],
            false,
        ),
        mk_item(
            "m_iter",
            4,
            &f.interns,
            BodySemantic::Standard(StandardOperation::BTreeMapIter),
            mk_sig(vec![f.map_ref], f.iter_ty),
            vec![],
            false,
        ),
        mk_item(
            "it_next",
            5,
            &f.interns,
            BodySemantic::Standard(StandardOperation::BTreeMapIterNext),
            mk_sig(vec![f.iter_mut_ref], f.opt_kv_ref),
            vec![],
            false,
        ),
        mk_item(
            "it_size_hint",
            6,
            &f.interns,
            BodySemantic::Standard(StandardOperation::BTreeMapIterSizeHint),
            mk_sig(vec![f.iter_ref], f.size_hint_ty),
            vec![],
            false,
        ),
        mk_item(
            "it_len",
            7,
            &f.interns,
            BodySemantic::Standard(StandardOperation::BTreeMapIterLen),
            mk_sig(vec![f.iter_ref], f.usize_ty),
            vec![],
            false,
        ),
        mk_item(
            "m_clone",
            8,
            &f.interns,
            BodySemantic::Standard(StandardOperation::BTreeMapClone),
            mk_sig(vec![f.map_ref], f.map_ty),
            vec![],
            false,
        ),
        mk_item(
            "m_drop",
            9,
            &f.interns,
            BodySemantic::DropGlue {
                ty: f.map_ty,
                loop_bound: DropGlueLoop::General,
            },
            mk_sig(vec![f.map_mut_ref], f.unit),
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
    let mut funcs = BTreeMap::new();
    funcs.insert(JsName::new("entry".to_owned()), Ok(root_b.finish()));
    TestProgram { table, funcs, live }
}

#[test]
fn ordered_btree_map_commits_under_bstr_and_declines_under_utf16_or_fat_str() {
    let f = build_plan_fixture();
    let prog = build_base_program(&f, None);
    let drop_glue = DropGlueIndex::default();

    let heap = HeapPlan::default()
        .with_native_string(true)
        .with_fat_str(false);
    let opts_bstr = Opts::default();
    let cx_ok = ReprCx {
        opts: &opts_bstr,
        drop_glue: &drop_glue,
        heap: &heap,
    };
    let out_ok = plan_and_commit(&prog.table, &prog.funcs, &prog.live, &cx_ok);
    assert!(
        out_ok.has_native_map(),
        "ordered BTreeMap<String, u64> must commit under bstr"
    );
    assert!(
        out_ok.committed_hybrid_btrees.contains(&f.map_ty),
        "ordered BTreeMap<String, u64> must commit as Hybrid Managed B-Tree"
    );
    for name in [
        "m_new",
        "m_insert",
        "m_drop",
        "m_iter",
        "it_next",
        "it_size_hint",
        "it_len",
        "m_clone",
    ] {
        assert!(
            out_ok.bodies.contains_key(&JsName::new(name.to_owned())),
            "expected Hybrid B-Tree native body for {name}"
        );
        assert!(
            !out_ok
                .ssa_bodies
                .contains_key(&JsName::new(name.to_owned())),
            "ordered Hybrid B-Tree must not emit unordered JsMap SSA body for {name}"
        );
    }
    let print_body = |name: &str| {
        let body = &out_ok.bodies[&JsName::new(name.to_owned())];
        mires_jsast::jsast::stmt_to_string(&mires_jsast::jsast::function(
            name,
            body.parameters.clone(),
            body.statements.clone(),
        ))
    };
    let insert_js = print_body("m_insert");
    assert!(
        insert_js.contains("__rt.bt_set(") && insert_js.contains("$native1"),
        "ordered OwnedString Hybrid B-Tree insert must call __rt.bt_set with preserved orig_k:\n{insert_js}"
    );
    let iter_js = print_body("m_iter");
    assert!(
        iter_js.contains("__rt.bt_iter(")
            && !iter_js.contains("Array.from")
            && !iter_js.contains(".sort("),
        "ordered Hybrid B-Tree iter must use lazy __rt.bt_iter (never Map+sort):\n{iter_js}"
    );
    let next_js = print_body("it_next");
    assert!(
        next_js.contains("__rt.bt_next("),
        "ordered Hybrid B-Tree iter next must use __rt.bt_next:\n{next_js}"
    );
    let clone_js = print_body("m_clone");
    assert!(
        clone_js.contains("__rt.bt_clone("),
        "ordered Hybrid B-Tree clone must use __rt.bt_clone:\n{clone_js}"
    );
    assert!(
        out_ok.noop_drop_glues.contains("m_drop"),
        "drop-free ordered Hybrid B-Tree drop must register in noop_drop_glues"
    );

    // 2. Under fat_str = true: declines cleanly!
    let heap_fat = HeapPlan::default()
        .with_native_string(false)
        .with_fat_str(true);
    let cx_fat = ReprCx {
        opts: &opts_bstr,
        drop_glue: &drop_glue,
        heap: &heap_fat,
    };
    let out_fat = plan_and_commit(&prog.table, &prog.funcs, &prog.live, &cx_fat);
    assert!(!out_fat.has_native_map());
    assert!(out_fat.bodies.is_empty());
}

#[test]
fn unsupported_op_on_btree_map_iter_disqualifies_owning_map() {
    let f = build_plan_fixture();
    let drop_glue = DropGlueIndex::default();
    let heap = HeapPlan::default().with_native_string(true);
    let opts = Opts::default();
    let cx = ReprCx {
        opts: &opts,
        drop_glue: &drop_glue,
        heap: &heap,
    };

    let run_case = |label: &str, bad_sig: Signature, build_bad: &dyn Fn(&mut FuncBuilder)| {
        let mut prog = build_base_program(&f, Some("bad_iter_user"));
        let bad_item = mk_item(
            "bad_iter_user",
            99,
            &f.interns,
            BodySemantic::Ordinary,
            bad_sig.clone(),
            vec![],
            false,
        );
        let mut b = FuncBuilder::new(bad_item.jir.body().unwrap().item(), bad_sig);
        build_bad(&mut b);
        prog.live.insert(bad_item.name.clone());
        prog.table.insert(bad_item.name.clone(), bad_item);
        prog.funcs
            .insert(JsName::new("bad_iter_user".to_owned()), Ok(b.finish()));

        let out = plan_and_commit(&prog.table, &prog.funcs, &prog.live, &cx);
        assert!(
            !out.has_native_map() && out.bodies.is_empty(),
            "case `{label}` must disqualify owning BTreeMap and rewrite 0 items"
        );
    };

    // 1. Field read on Iter
    run_case("field_on_iter", mk_sig(vec![f.iter_ref], f.unit), &|b| {
        let p = b.param(f.iter_ref, O);
        let _ = b.op(
            FuncBuilder::ENTRY,
            OpKind::Field {
                base: p,
                variant: None,
                field: 0,
            },
            f.usize_ty,
            O,
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
    });

    // 2. OpKind::Repeat on Iter (bulk repeat not supported for native iterators)
    run_case("repeat_iter", mk_sig(vec![f.iter_ty], f.unit), &|b| {
        let p = b.param(f.iter_ty, O);
        let _ = b.op(
            FuncBuilder::ENTRY,
            OpKind::Repeat { v: p, count: 2 },
            f.unit,
            O,
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
    });

    // 3. Aggregate constructing baseline Iter (e.g. from CustomAlloc BTreeMap::iter or IterMut::iter)
    run_case("aggregate_iter", mk_sig(vec![], f.iter_ty), &|b| {
        let it = b.op(
            FuncBuilder::ENTRY,
            OpKind::Aggregate {
                ty: f.iter_ty,
                variant: 0,
                active_field: None,
                fields: vec![],
            },
            f.iter_ty,
            O,
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(it)));
    });

    // 4. Direct StoreThrough on &mut Iter (non-member overwrite)
    run_case(
        "store_through_iter",
        mk_sig(vec![f.iter_mut_ref, f.iter_ty], f.unit),
        &|b| {
            let ptr = b.param(f.iter_mut_ref, O);
            let v = b.param(f.iter_ty, O);
            b.effect(FuncBuilder::ENTRY, OpKind::StoreThrough { ptr, v }, O);
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
        },
    );

    // 5. RawView on Iter
    run_case("raw_view_iter", mk_sig(vec![f.iter_ty], f.unit), &|b| {
        let p = b.param(f.iter_ty, O);
        let _ = b.op(
            FuncBuilder::ENTRY,
            OpKind::RawView {
                root: Root::Value(p),
                path: vec![],
                mutable: false,
            },
            f.iter_ref,
            O,
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
    });

    // 6. Control: indirect call with Iter
    let mut f_sig = mk_sig(vec![f.iter_ref], f.unit);
    f_sig.abi.parameters = 1;
    run_case("indirect_call_iter", f_sig, &|b| {
        let p = b.param(f.iter_ref, O);
        let fn_val = b.op(
            FuncBuilder::ENTRY,
            OpKind::Const(mires_object::jir::semantic::ConstTree::Unit),
            f.unit,
            O,
        );
        b.effect(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Indirect {
                    function: fn_val,
                    signature: f.iter_ref,
                },
                args: vec![p],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            O,
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
    });
    // 7. Direct non-member StoreThrough on &mut BTreeMap
    run_case(
        "store_through_map",
        mk_sig(vec![f.map_mut_ref, f.map_ty], f.unit),
        &|b| {
            let ptr = b.param(f.map_mut_ref, O);
            let v = b.param(f.map_ty, O);
            b.effect(FuncBuilder::ENTRY, OpKind::StoreThrough { ptr, v }, O);
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
        },
    );

    // 8. Multi-store Cell<BTreeMap> (count > 1)
    run_case(
        "multistore_cell_map",
        mk_sig(vec![f.map_ty, f.map_ty], f.unit),
        &|b| {
            let m0 = b.param(f.map_ty, O);
            let m1 = b.param(f.map_ty, O);
            let cell = b.cell(f.map_ty, false, O);
            b.effect(FuncBuilder::ENTRY, OpKind::CellStore { cell, v: m0 }, O);
            b.effect(FuncBuilder::ENTRY, OpKind::CellStore { cell, v: m1 }, O);
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
        },
    );

    // 9. Direct field read on &BTreeMap
    run_case("field_on_map", mk_sig(vec![f.map_ref], f.unit), &|b| {
        let mp = b.param(f.map_ref, O);
        let _ = b.op(
            FuncBuilder::ENTRY,
            OpKind::Field {
                base: mp,
                variant: None,
                field: 0,
            },
            f.usize_ty,
            O,
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
    });
}

#[test]
fn audit_type_memo_iter_maps_and_contains_match_unmemoized_walks() {
    let mut f = build_plan_fixture();
    let f_next = f.interns.intern_str("next");
    let f_it = f.interns.intern_str("it");
    let s_node = f.interns.intern_str("Node");
    let s_wrap = f.interns.intern_str("Wrap");
    let s_phantom = f.interns.intern_str("PhantomIter");

    // Cyclic non-iter struct: `Node { next: *const Node }`
    let node_ty = TypeId(100);
    let node_ptr = TypeId(101);
    f.interns.types.insert(mk_desc(
        101,
        TypeKind::RawPointer {
            pointee: node_ty,
            mutable: false,
        },
        4,
        false,
    ));
    f.interns.types.insert(mk_desc(
        100,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 1000,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_node,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Name(f_next),
                    ty: node_ptr,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
        },
        4,
        true,
    ));

    // By-value wrapper containing `iter_ty`
    let by_val_wrap = TypeId(102);
    f.interns.types.insert(mk_desc(
        102,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 1002,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_wrap,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Name(f_it),
                    ty: f.iter_ty,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
        },
        16,
        true,
    ));

    // ZST phantom carrying `iter_ty` only in `Adt::args` (WithAdtArgs finds it, ByValue does not)
    let phantom_iter = TypeId(103);
    let mut phantom_desc = mk_desc(
        103,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 1003,
            },
            args: vec![f.iter_ty],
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
    phantom_desc.layout = LayoutFacts::zst();
    f.interns.types.insert(phantom_desc);

    // Pair `(Node, ByValWrap)`: first branch is false, second branch is true.
    let pair_ty = TypeId(104);
    f.interns.types.insert(mk_desc(
        104,
        TypeKind::Tuple(vec![node_ty, by_val_wrap]),
        20,
        true,
    ));

    let active_iters = BTreeMap::from([(f.iter_ty, BTreeSet::from([f.map_ty]))]);
    let table = &f.interns.types;
    let mut memo = AuditTypeMemo::default();

    // `contains_iter_map` must match unmemoized `TypeWalk::ByValue` across repeated/mixed queries.
    for ty in [
        pair_ty,
        node_ty,
        f.iter_ref,
        phantom_iter,
        by_val_wrap,
        pair_ty,
        node_ty,
    ] {
        let mut expected = false;
        table.visit_types(ty, TypeWalk::ByValue, &mut |cur| {
            if active_iters.contains_key(&table.peeled(cur)) {
                expected = true;
            }
        });
        assert_eq!(
            memo.contains_iter_map(table, ty, &active_iters),
            expected,
            "contains_iter_map mismatch for {ty:?}"
        );
    }

    // `collect_iter_maps_by_value` must NOT follow pointers or `Adt::args`.
    let mut by_val_out = BTreeSet::new();
    memo.collect_iter_maps_by_value(table, node_ty, &active_iters, &mut by_val_out);
    memo.collect_iter_maps_by_value(table, f.iter_ref, &active_iters, &mut by_val_out);
    memo.collect_iter_maps_by_value(table, phantom_iter, &active_iters, &mut by_val_out);
    assert!(by_val_out.is_empty());
    memo.collect_iter_maps_by_value(table, pair_ty, &active_iters, &mut by_val_out);
    assert_eq!(by_val_out, BTreeSet::from([f.map_ty]));

    // `collect_iter_maps_with_adt_args` matches `TypeTable::visit_types(WithAdtArgs)` including ZST `Adt::args`.
    let mut with_args_out = BTreeSet::new();
    memo.collect_iter_maps_with_adt_args(table, node_ty, &active_iters, &mut with_args_out);
    assert!(with_args_out.is_empty());
    memo.collect_iter_maps_with_adt_args(table, phantom_iter, &active_iters, &mut with_args_out);
    assert_eq!(with_args_out, BTreeSet::from([f.map_ty]));
}

struct ItemPathSpec<'a> {
    name: &'a str,
    crate_id: u64,
    id_hash: u64,
    debug_path: &'a str,
    path_id: mires_object::jir::StrId,
    semantic: BodySemantic,
    sig: Signature,
    refs: Vec<&'a str>,
    root: bool,
}

fn mk_item_with_path(interns: &Interns, spec: ItemPathSpec<'_>) -> LinkItem {
    let ItemPathSpec {
        name,
        crate_id,
        id_hash,
        debug_path,
        path_id,
        semantic,
        sig,
        refs,
        root,
    } = spec;
    let mut item = mk_item(name, id_hash, interns, semantic, sig.clone(), refs, root);
    item.debug_path = debug_path.to_owned();
    let item_id = ItemId {
        definition: DefinitionId {
            crate_id,
            local_hash: id_hash,
        },
        instantiation: u128::from(id_hash),
    };
    item.jir = crate::item::LinkJir::from_decoded(
        crate::jir::summary::ItemSummary::synthetic_available(JsName::from(name), Some(item_id)),
        Body::Function(FnBody {
            item: item_id,
            locals: IndexVec::new(),
            blocks: IndexVec::new(),
            semantic,
            signature: sig,
        }),
        crate::jir::origin::OriginTable::empty(path_id),
        std::sync::Arc::new(interns.clone()),
    );
    item
}

#[test]
fn indirect_call_tier_a_and_tier_b_audit_and_fail_closed() {
    let mut f = build_plan_fixture();
    let helper_link = f.interns.intern_str("audited_helper");
    let disp_link = f.interns.intern_str("tier_b_dispatch");
    let helper_item_id = ItemId {
        definition: DefinitionId {
            crate_id: 1,
            local_hash: 500,
        },
        instantiation: 500,
    };
    let helper_ref = mires_object::jir::semantic::DirectItemRef {
        item: helper_item_id,
        link_name: helper_link,
    };
    let fn_def_ty = TypeId(200);
    let fn_ptr_ty = TypeId(201);
    let mut fn_def_desc = mk_desc(
        200,
        TypeKind::FnDef {
            def: helper_item_id.definition,
            instance: Some(helper_ref),
            sig: mires_object::jir::SigId(0),
        },
        0,
        false,
    );
    fn_def_desc.layout = LayoutFacts::zst();
    f.interns.types.insert(fn_def_desc);
    f.interns.types.insert(mk_desc(
        201,
        TypeKind::FnPtr {
            sig: mires_object::jir::SigId(0),
        },
        4,
        false,
    ));

    let drop_glue = DropGlueIndex::default();
    let heap = HeapPlan::default().with_native_string(true);
    let opts = Opts::default();
    let cx = ReprCx {
        opts: &opts,
        drop_glue: &drop_glue,
        heap: &heap,
    };

    let add_helper = |prog: &mut TestProgram| {
        let sig = mk_sig(vec![f.iter_ref], f.unit);
        let item = mk_item(
            "audited_helper",
            500,
            &f.interns,
            BodySemantic::Ordinary,
            sig.clone(),
            vec![],
            false,
        );
        let mut b = FuncBuilder::new(helper_item_id, sig);
        let _ = b.param(f.iter_ref, O);
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
        prog.live.insert(item.name.clone());
        prog.table.insert(item.name.clone(), item);
        prog.funcs
            .insert(JsName::new("audited_helper".to_owned()), Ok(b.finish()));
    };

    // 1. Tier A: local constant target `Global(Function(audited_helper))` via `Copy` -> COMMITS!
    {
        let mut prog = build_base_program(&f, Some("tier_a_caller"));
        add_helper(&mut prog);
        let sig = mk_sig(vec![f.iter_ref], f.unit);
        let item = mk_item(
            "tier_a_caller",
            501,
            &f.interns,
            BodySemantic::Ordinary,
            sig.clone(),
            vec!["audited_helper"],
            false,
        );
        let mut b = FuncBuilder::new(item.jir.body().unwrap().item(), sig);
        let p = b.param(f.iter_ref, O);
        let fn_c = b.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Global {
                target: GlobalReference::Function(helper_ref),
                offset: 0,
            }),
            fn_ptr_ty,
            O,
        );
        let fn_cp = b.op(FuncBuilder::ENTRY, OpKind::Copy(fn_c), fn_ptr_ty, O);
        b.effect(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Indirect {
                    function: fn_cp,
                    signature: fn_ptr_ty,
                },
                args: vec![p],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            O,
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
        prog.live.insert(item.name.clone());
        prog.table.insert(item.name.clone(), item);
        prog.funcs
            .insert(JsName::new("tier_a_caller".to_owned()), Ok(b.finish()));

        let out = plan_and_commit(&prog.table, &prog.funcs, &prog.live, &cx);
        assert!(
            out.has_native_map(),
            "Tier-A indirect call to local constant audited function must commit BTreeMap"
        );
    }

    // 2. Tier B: closed-world `FnPtr` reified only from `FnDef(audited_helper)` and dispatched
    //    through an opaque parameter -> COMMITS; adding a `Transmute` to `fn_ptr_ty` FAILS CLOSED!
    for taint_with_transmute in [false, true] {
        let mut prog = build_base_program(&f, Some("tier_b_reifier"));
        add_helper(&mut prog);
        let disp_id = ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 503,
            },
            instantiation: 503,
        };
        let disp_sig = mk_sig(vec![fn_ptr_ty, f.iter_ref], f.unit);
        let disp_item = mk_item(
            "tier_b_dispatch",
            503,
            &f.interns,
            BodySemantic::Ordinary,
            disp_sig.clone(),
            vec![],
            false,
        );
        let mut db = FuncBuilder::new(disp_id, disp_sig);
        let fp_param = db.param(fn_ptr_ty, O);
        let it_param = db.param(f.iter_ref, O);
        db.effect(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Indirect {
                    function: fp_param,
                    signature: fn_ptr_ty,
                },
                args: vec![it_param],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            O,
        );
        db.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
        prog.live.insert(disp_item.name.clone());
        prog.table.insert(disp_item.name.clone(), disp_item);
        prog.funcs
            .insert(JsName::new("tier_b_dispatch".to_owned()), Ok(db.finish()));

        let reifier_sig = mk_sig(vec![f.iter_ref], f.unit);
        let reifier_item = mk_item(
            "tier_b_reifier",
            502,
            &f.interns,
            BodySemantic::Ordinary,
            reifier_sig.clone(),
            vec!["audited_helper", "tier_b_dispatch"],
            false,
        );
        let mut rb = FuncBuilder::new(reifier_item.jir.body().unwrap().item(), reifier_sig);
        let it_p = rb.param(f.iter_ref, O);
        let zst_fn = rb.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Unit),
            fn_def_ty,
            O,
        );
        let fp = rb.op(
            FuncBuilder::ENTRY,
            OpKind::Cast {
                kind: CastKind::PointerCoercion,
                v: zst_fn,
                from: fn_def_ty,
                to: fn_ptr_ty,
            },
            fn_ptr_ty,
            O,
        );
        let call_fp = if taint_with_transmute {
            let raw = rb.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Scalar {
                    bits: 0,
                    width: IntWidth::W32,
                }),
                f.usize_ty,
                O,
            );
            rb.op(
                FuncBuilder::ENTRY,
                OpKind::Cast {
                    kind: CastKind::Transmute,
                    v: raw,
                    from: f.usize_ty,
                    to: fn_ptr_ty,
                },
                fn_ptr_ty,
                O,
            )
        } else {
            fp
        };
        rb.effect(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: disp_id,
                    link_name: disp_link,
                },
                args: vec![call_fp, it_p],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            O,
        );
        rb.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
        prog.live.insert(reifier_item.name.clone());
        prog.table.insert(reifier_item.name.clone(), reifier_item);
        prog.funcs
            .insert(JsName::new("tier_b_reifier".to_owned()), Ok(rb.finish()));

        let out = plan_and_commit(&prog.table, &prog.funcs, &prog.live, &cx);
        if taint_with_transmute {
            assert!(
                !out.has_native_map(),
                "Tier-B FnPtr tainted by Transmute must fail closed"
            );
        } else {
            assert!(
                out.has_native_map(),
                "Tier-B closed-world audited FnPtr must commit BTreeMap"
            );
        }
    }
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "full end-to-end fixture testing HashMap<u32, Rc<[u16]>> post-rc_cell drop refinement and transparent-Drop soundness"
)]
fn post_rc_cell_drop_refinement_eliminates_map_drop_loop_for_rcfree_values() {
    let mut interns = Interns::new();
    let unit = TypeId(1);
    let u32_ty = TypeId(2);
    let u16_ty = TypeId(3);
    let slice_u16 = TypeId(4);
    let vec_u16 = TypeId(5);
    let rc_u16 = TypeId(6);
    let rc_u16_mut = TypeId(7);
    let opt_rc_u16 = TypeId(8);
    let rs_ty = TypeId(9);
    let map_ty = TypeId(10);
    let map_mut = TypeId(11);
    let custom_drop_wrap = TypeId(12);

    let rs_name = interns.intern_str("RandomState");
    let k0_name = interns.intern_str("k0");
    let hm_name = interns.intern_str("HashMap");
    let p_new = "std::collections::HashMap::new";
    let p_ins = "std::collections::HashMap::insert";
    let p_clr = "std::collections::HashMap::clear";
    let p_drp = "<std::collections::HashMap as core::ops::Drop>::drop";
    let p_dg = "core::ptr::drop_in_place";
    let p_rc_fv = "alloc::rc::Rc::from";
    let id_new = interns.intern_str(p_new);
    let id_ins = interns.intern_str(p_ins);
    let id_clr = interns.intern_str(p_clr);
    let id_drp = interns.intern_str(p_drp);
    let id_dg = interns.intern_str(p_dg);
    let id_rc_fv = interns.intern_str(p_rc_fv);

    interns
        .types
        .insert(mk_desc(1, TypeKind::Tuple(vec![]), 0, false));
    interns.types.insert(mk_desc(
        2,
        TypeKind::Integer {
            signed: false,
            width: mires_object::jir::types::IntWidth::W32,
        },
        4,
        false,
    ));
    interns.types.insert(mk_desc(
        3,
        TypeKind::Integer {
            signed: false,
            width: mires_object::jir::types::IntWidth::W16,
        },
        2,
        false,
    ));
    let mut sl = mk_desc(4, TypeKind::Slice(u16_ty), 0, true);
    sl.layout = LayoutFacts::unknown(false);
    interns.types.insert(sl);

    let mut vec_d = mk_desc(
        5,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 5,
            },
            args: vec![u16_ty],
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
    );
    vec_d.layout = vec_d
        .layout
        .with_drop(mires_object::jir::types::DropKind::Own);
    interns.types.insert(vec_d);

    let mut rc_d = mk_desc(
        6,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 6,
            },
            args: vec![slice_u16],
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
        8,
        true,
    );
    rc_d.layout = rc_d
        .layout
        .with_drop(mires_object::jir::types::DropKind::Own);
    interns.types.insert(rc_d);
    let _ = mk_ref(&mut interns, 7, rc_u16, true);
    let _ = mk_option(&mut interns, 8, rc_u16);

    // `#[repr(transparent)] struct CustomDropRc(Rc<[u16]>)` with its own `impl Drop`.
    let mut wrap_d = mk_desc(
        12,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 3,
                local_hash: 12,
            },
            args: vec![],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: mires_object::jir::StrId(0),
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Index(0),
                    ty: rc_u16,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
        },
        8,
        true,
    );
    wrap_d.layout = wrap_d
        .layout
        .with_drop(mires_object::jir::types::DropKind::Own);
    wrap_d.js.peeled = rc_u16;
    wrap_d.js.transparent = Some(mires_object::jir::types::TransparentField {
        field: FieldIdx(0),
        ty: rc_u16,
    });
    interns.types.insert(wrap_d);

    let std_crate = 7u64;
    interns.types.insert(mk_desc(
        9,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: std_crate,
                local_hash: 9,
            },
            args: vec![],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: rs_name,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Name(k0_name),
                    ty: u32_ty,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
        },
        4,
        true,
    ));
    let mut hm_d = mk_desc(
        10,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: std_crate,
                local_hash: 10,
            },
            args: vec![u32_ty, rc_u16, rs_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: hm_name,
                fields: IndexVec::new(),
                meta: StructMeta {
                    boundary_kind: StructBoundaryKind::StdHashMap,
                    ..StructMeta::default()
                },
            },
        },
        16,
        true,
    );
    hm_d.layout = hm_d
        .layout
        .with_drop(mires_object::jir::types::DropKind::Own);
    interns.types.insert(hm_d);
    let _ = mk_ref(&mut interns, 11, map_ty, true);

    let mk_dref = |interns: &mut Interns, name: &str, crate_id: u64, h: u64| {
        mires_object::jir::semantic::DirectItemRef {
            item: ItemId {
                definition: DefinitionId {
                    crate_id,
                    local_hash: h,
                },
                instantiation: u128::from(h),
            },
            link_name: interns.intern_str(name),
        }
    };
    let r_hm_new = mk_dref(&mut interns, "hm_new", std_crate, 101);
    let r_hm_ins = mk_dref(&mut interns, "hm_insert", std_crate, 102);
    let r_hm_clr = mk_dref(&mut interns, "hm_clear", std_crate, 103);
    let r_hm_drp = mk_dref(&mut interns, "hm_drop", std_crate, 104);
    let r_hm_dg = mk_dref(&mut interns, "hm_dg", std_crate, 105);
    let r_rc_fv = mk_dref(&mut interns, "rc_fv", 2, 201);

    let entry_sig = mk_sig(vec![vec_u16, u32_ty], unit);
    let mut eb = FuncBuilder::new(
        ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 1,
            },
            instantiation: 1,
        },
        entry_sig.clone(),
    );
    let p_vec = eb.param(vec_u16, O);
    let p_key = eb.param(u32_ty, O);
    let m = eb.op(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: r_hm_new.item,
                link_name: r_hm_new.link_name,
            },
            args: vec![],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        },
        map_ty,
        O,
    );
    let rc_v = eb.op(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: r_rc_fv.item,
                link_name: r_rc_fv.link_name,
            },
            args: vec![p_vec],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Standard(StandardOperation::RcFromVec),
        },
        rc_u16,
        O,
    );
    let m_ref = eb.op(
        FuncBuilder::ENTRY,
        OpKind::BorrowView {
            root: Root::Value(m),
            path: vec![],
            mutable: true,
        },
        map_mut,
        O,
    );
    let _old = eb.op(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: r_hm_ins.item,
                link_name: r_hm_ins.link_name,
            },
            args: vec![m_ref, p_key, rc_v],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        },
        opt_rc_u16,
        O,
    );
    eb.effect(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: r_hm_clr.item,
                link_name: r_hm_clr.link_name,
            },
            args: vec![m_ref],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        },
        O,
    );
    eb.effect(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: r_hm_drp.item,
                link_name: r_hm_drp.link_name,
            },
            args: vec![m_ref],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        },
        O,
    );
    eb.effect(
        FuncBuilder::ENTRY,
        OpKind::Drop {
            root: Root::Value(m),
            path: vec![],
            glue: DropGlue::Direct(r_hm_dg),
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
                "hm_new",
                "hm_insert",
                "hm_clear",
                "hm_drop",
                "hm_dg",
                "rc_fv",
                "rc_dg",
            ],
            true,
        ),
        mk_item_with_path(
            &interns,
            ItemPathSpec {
                name: "hm_new",
                crate_id: std_crate,
                id_hash: 101,
                debug_path: p_new,
                path_id: id_new,
                semantic: BodySemantic::Ordinary,
                sig: mk_sig(vec![], map_ty),
                refs: vec![],
                root: false,
            },
        ),
        mk_item_with_path(
            &interns,
            ItemPathSpec {
                name: "hm_insert",
                crate_id: std_crate,
                id_hash: 102,
                debug_path: p_ins,
                path_id: id_ins,
                semantic: BodySemantic::Ordinary,
                sig: mk_sig(vec![map_mut, u32_ty, rc_u16], opt_rc_u16),
                refs: vec![],
                root: false,
            },
        ),
        mk_item_with_path(
            &interns,
            ItemPathSpec {
                name: "hm_clear",
                crate_id: std_crate,
                id_hash: 103,
                debug_path: p_clr,
                path_id: id_clr,
                semantic: BodySemantic::Ordinary,
                sig: mk_sig(vec![map_mut], unit),
                refs: vec![],
                root: false,
            },
        ),
        mk_item_with_path(
            &interns,
            ItemPathSpec {
                name: "hm_drop",
                crate_id: std_crate,
                id_hash: 104,
                debug_path: p_drp,
                path_id: id_drp,
                semantic: BodySemantic::Ordinary,
                sig: mk_sig(vec![map_mut], unit),
                refs: vec![],
                root: false,
            },
        ),
        mk_item_with_path(
            &interns,
            ItemPathSpec {
                name: "hm_dg",
                crate_id: std_crate,
                id_hash: 105,
                debug_path: p_dg,
                path_id: id_dg,
                semantic: BodySemantic::DropGlue {
                    ty: map_ty,
                    loop_bound: DropGlueLoop::General,
                },
                sig: mk_sig(vec![map_mut], unit),
                refs: vec![],
                root: false,
            },
        ),
        mk_item_with_path(
            &interns,
            ItemPathSpec {
                name: "rc_fv",
                crate_id: 2,
                id_hash: 201,
                debug_path: p_rc_fv,
                path_id: id_rc_fv,
                semantic: BodySemantic::Standard(StandardOperation::RcFromVec),
                sig: mk_sig(vec![vec_u16], rc_u16),
                refs: vec![],
                root: false,
            },
        ),
        mk_item_with_path(
            &interns,
            ItemPathSpec {
                name: "rc_dg",
                crate_id: 2,
                id_hash: 202,
                debug_path: p_dg,
                path_id: id_dg,
                semantic: BodySemantic::DropGlue {
                    ty: rc_u16,
                    loop_bound: DropGlueLoop::General,
                },
                sig: mk_sig(vec![rc_u16_mut], unit),
                refs: vec![],
                root: false,
            },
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

    let mut drop_glue = DropGlueIndex::default();
    drop_glue.insert(rc_u16, "rc_dg".to_owned());
    let heap = HeapPlan::default().with_native_vec(true);
    let opts = Opts::for_profile(mires_object::opts::Profile::ReleaseSpeed);
    let cx = ReprCx {
        opts: &opts,
        drop_glue: &drop_glue,
        heap: &heap,
    };
    let out = plan_and_commit(&table, &funcs, &live, &cx);

    assert!(
        out.committed_rcfree_types.contains(&rc_u16),
        "Rc<[u16]> must commit to rcfree"
    );
    assert!(out.has_native_map(), "HashMap<u32, Rc<[u16]>> must commit");
    for name in ["hm_clear", "hm_drop", "hm_dg"] {
        assert!(
            out.ssa_bodies.contains_key(name),
            "post-rc_cell drop refinement must promote {name} to SSA body"
        );
        assert!(
            !out.bodies.contains_key(name),
            "post-rc_cell drop refinement must remove stale NativeBody for {name}"
        );
    }
    assert!(
        out.noop_drop_glues.contains("hm_drop") && out.noop_drop_glues.contains("hm_dg"),
        "refined HashMap Drop and DropGlue must be seeded into noop_drop_glues"
    );

    // Soundness guard: a `#[repr(transparent)]` newtype with its own `impl Drop` wrapping an
    // rcfree `Rc<[u16]>` must NOT be classified as trivially nonthrowing.
    let fake_map = mk_desc(
        13,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: std_crate,
                local_hash: 13,
            },
            args: vec![u32_ty, custom_drop_wrap, rs_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: hm_name,
                fields: IndexVec::new(),
                meta: StructMeta {
                    boundary_kind: StructBoundaryKind::StdHashMap,
                    ..StructMeta::default()
                },
            },
        },
        16,
        true,
    );
    interns.types.insert(fake_map);
    assert_eq!(
        map::required_value_drop_ty_with_rcfree(
            &interns.types,
            &interns,
            NativeCollectionKind::StdHashMap,
            TypeId(13),
            &out.committed_rcfree_types,
        ),
        Ok(Some(custom_drop_wrap)),
        "transparent wrapper with custom impl Drop must still require drop glue"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "tests local get_mut unboxed_values admission vs escaping get_mut fail-closed boxing"
)]
fn local_get_mut_allows_unboxed_values_and_escaping_get_mut_stays_boxed() {
    let mut interns = Interns::new();
    let unit = TypeId(1);
    let u32_ty = TypeId(2);
    let u32_mut = TypeId(3);
    let opt_u32_mut = TypeId(4);
    let str_ty = TypeId(5);
    let str_ref = TypeId(6);
    let str_ref_ref = TypeId(7);
    let rs_ty = TypeId(8);
    let map_ty = TypeId(9);
    let map_mut = TypeId(10);
    let bool_ty = TypeId(11);

    let rs_name = interns.intern_str("RandomState");
    let k0_name = interns.intern_str("k0");
    let hm_name = interns.intern_str("HashMap");
    let p_new = "std::collections::HashMap::new";
    let p_gm = "std::collections::HashMap::get_mut";
    let p_drp = "<std::collections::HashMap as core::ops::Drop>::drop";
    let id_new = interns.intern_str(p_new);
    let id_gm = interns.intern_str(p_gm);
    let id_drp = interns.intern_str(p_drp);

    interns
        .types
        .insert(mk_desc(1, TypeKind::Tuple(vec![]), 0, false));
    interns.types.insert(mk_desc(
        2,
        TypeKind::Integer {
            signed: false,
            width: mires_object::jir::types::IntWidth::W32,
        },
        4,
        false,
    ));
    let _ = mk_ref(&mut interns, 3, u32_ty, true);
    let _ = mk_option(&mut interns, 4, u32_mut);
    let mut str_d = mk_desc(5, TypeKind::Str, 0, true);
    str_d.layout = LayoutFacts::unknown(false);
    interns.types.insert(str_d);
    let _ = mk_ref(&mut interns, 6, str_ty, false);
    let _ = mk_ref(&mut interns, 7, str_ref, false);
    interns.types.insert(mk_desc(11, TypeKind::Bool, 1, false));

    let std_crate = 7u64;
    interns.types.insert(mk_desc(
        8,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: std_crate,
                local_hash: 8,
            },
            args: vec![],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: rs_name,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Name(k0_name),
                    ty: u32_ty,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
        },
        4,
        true,
    ));
    let hm_d = mk_desc(
        9,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: std_crate,
                local_hash: 9,
            },
            args: vec![str_ref, u32_ty, rs_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: hm_name,
                fields: IndexVec::new(),
                meta: StructMeta {
                    boundary_kind: StructBoundaryKind::StdHashMap,
                    ..StructMeta::default()
                },
            },
        },
        16,
        true,
    );
    interns.types.insert(hm_d);
    let _ = mk_ref(&mut interns, 10, map_ty, true);

    let mk_dref = |interns: &mut Interns, name: &str, crate_id: u64, h: u64| {
        mires_object::jir::semantic::DirectItemRef {
            item: ItemId {
                definition: DefinitionId {
                    crate_id,
                    local_hash: h,
                },
                instantiation: u128::from(h),
            },
            link_name: interns.intern_str(name),
        }
    };
    let r_new = mk_dref(&mut interns, "hm_new", std_crate, 101);
    let r_gm = mk_dref(&mut interns, "hm_get_mut", std_crate, 102);
    let r_drp = mk_dref(&mut interns, "hm_drop", std_crate, 103);
    let r_sink = mk_dref(&mut interns, "escape_sink", 1, 200);

    let run = |escape_ref: bool| -> ReprOutcome {
        let entry_sig = mk_sig(vec![str_ref_ref], unit);
        let mut eb = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 1,
                },
                instantiation: 1,
            },
            entry_sig.clone(),
        );
        let k_ref = eb.param(str_ref_ref, O);
        let m = eb.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: r_new.item,
                    link_name: r_new.link_name,
                },
                args: vec![],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            map_ty,
            O,
        );
        let m_ref = eb.op(
            FuncBuilder::ENTRY,
            OpKind::BorrowView {
                root: Root::Value(m),
                path: vec![],
                mutable: true,
            },
            map_mut,
            O,
        );
        let opt = eb.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: r_gm.item,
                    link_name: r_gm.link_name,
                },
                args: vec![m_ref, k_ref],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            opt_u32_mut,
            O,
        );
        let discr = eb.op(FuncBuilder::ENTRY, OpKind::Discriminant(opt), u32_ty, O);
        let bb_some = eb.block();
        let bb_end = eb.block();
        eb.terminate(
            FuncBuilder::ENTRY,
            RTerm::Switch {
                scrut: discr,
                scrut_ty: u32_ty,
                cases: vec![mires_jir_ssa::repr::SwitchCase {
                    value: 1,
                    target: mires_jir_ssa::repr::BlockTarget::bare(bb_some),
                }],
                default: mires_jir_ssa::repr::BlockTarget::bare(bb_end),
            },
        );
        let r_val = eb.op(
            bb_some,
            OpKind::Field {
                base: opt,
                variant: Some(1),
                field: 0,
            },
            u32_mut,
            O,
        );
        if escape_ref {
            eb.effect(
                bb_some,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: r_sink.item,
                        link_name: r_sink.link_name,
                    },
                    args: vec![r_val],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                O,
            );
        } else {
            let cur = eb.op(bb_some, OpKind::Deref(r_val), u32_ty, O);
            let one = eb.op(
                bb_some,
                OpKind::Const(ConstTree::Scalar {
                    bits: 1,
                    width: IntWidth::W32,
                }),
                u32_ty,
                O,
            );
            let next = eb.op(
                bb_some,
                OpKind::Binary {
                    op: mires_object::jir::semantic::BinaryOp::Add,
                    l: cur,
                    r: one,
                    ty: u32_ty,
                },
                u32_ty,
                O,
            );
            eb.effect(
                bb_some,
                OpKind::StoreThrough {
                    ptr: r_val,
                    v: next,
                },
                O,
            );
        }
        eb.terminate(
            bb_some,
            RTerm::Goto(mires_jir_ssa::repr::BlockTarget::bare(bb_end)),
        );
        eb.effect(
            bb_end,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: r_drp.item,
                    link_name: r_drp.link_name,
                },
                args: vec![m_ref],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            O,
        );
        eb.terminate(bb_end, RTerm::Return(None));

        let sink_sig = mk_sig(vec![u32_mut], unit);
        let mut sb = FuncBuilder::new(r_sink.item, sink_sig.clone());
        let _ = sb.param(u32_mut, O);
        sb.terminate(FuncBuilder::ENTRY, RTerm::Return(None));

        let mut refs = vec!["hm_new", "hm_get_mut", "hm_drop"];
        if escape_ref {
            refs.push("escape_sink");
        }
        let mut items = vec![
            mk_item(
                "entry",
                1,
                &interns,
                BodySemantic::Ordinary,
                entry_sig,
                refs,
                true,
            ),
            mk_item_with_path(
                &interns,
                ItemPathSpec {
                    name: "hm_new",
                    crate_id: std_crate,
                    id_hash: 101,
                    debug_path: p_new,
                    path_id: id_new,
                    semantic: BodySemantic::Ordinary,
                    sig: mk_sig(vec![], map_ty),
                    refs: vec![],
                    root: false,
                },
            ),
            mk_item_with_path(
                &interns,
                ItemPathSpec {
                    name: "hm_get_mut",
                    crate_id: std_crate,
                    id_hash: 102,
                    debug_path: p_gm,
                    path_id: id_gm,
                    semantic: BodySemantic::Ordinary,
                    sig: mk_sig(vec![map_mut, str_ref_ref], opt_u32_mut),
                    refs: vec![],
                    root: false,
                },
            ),
            mk_item_with_path(
                &interns,
                ItemPathSpec {
                    name: "hm_drop",
                    crate_id: std_crate,
                    id_hash: 103,
                    debug_path: p_drp,
                    path_id: id_drp,
                    semantic: BodySemantic::Ordinary,
                    sig: mk_sig(vec![map_mut], unit),
                    refs: vec![],
                    root: false,
                },
            ),
        ];
        let mut funcs: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::new();
        funcs.insert(JsName::new("entry".to_owned()), Ok(eb.finish()));
        if escape_ref {
            items.push(mk_item(
                "escape_sink",
                200,
                &interns,
                BodySemantic::Ordinary,
                sink_sig,
                vec![],
                false,
            ));
            funcs.insert(JsName::new("escape_sink".to_owned()), Ok(sb.finish()));
        }
        let mut table = BTreeMap::new();
        let mut live = BTreeSet::new();
        for item in items {
            live.insert(item.name.clone());
            table.insert(item.name.clone(), item);
        }
        let drop_glue = DropGlueIndex::default();
        let heap = HeapPlan::default();
        let opts = Opts::for_profile(mires_object::opts::Profile::ReleaseSpeed);
        let cx = ReprCx {
            opts: &opts,
            drop_glue: &drop_glue,
            heap: &heap,
        };
        plan_and_commit(&table, &funcs, &live, &cx)
    };

    let _ = bool_ty;
    let out_local = run(false);
    assert!(out_local.has_native_map());
    let gm_ssa_local = &out_local.ssa_bodies["hm_get_mut"];
    let is_unboxed = |f: &VerifiedFunc<PreAbi>| {
        f.blocks.iter().any(|b| {
            b.plain_ops
                .iter()
                .any(|op| matches!(&op.kind, OpKind::NativeMap(nm) if nm.meta.unboxed_values()))
        })
    };
    assert!(
        is_unboxed(gm_ssa_local),
        "local-only get_mut on Tier-2 JsMap with non-undefined direct V must enable unboxed_values"
    );

    let out_escape = run(true);
    assert!(out_escape.has_native_map());
    let gm_ssa_escape = &out_escape.ssa_bodies["hm_get_mut"];
    assert!(
        !is_unboxed(gm_ssa_escape),
        "escaping get_mut reference must fail closed to boxed [v] values"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "tests RandomState::{new, default} authentication, 0-use Invoke deletion, discarded hasher replacement, and live preservation"
)]
fn dead_and_discarded_random_state_ctors_eliminated_while_live_preserved() {
    let mut interns = Interns::new();
    let unit = TypeId(1);
    let u32_ty = TypeId(2);
    let rs_ty = TypeId(3);
    let map_ty = TypeId(4);

    let rs_name = interns.intern_str("RandomState");
    let k0_name = interns.intern_str("k0");
    let k1_name = interns.intern_str("k1");
    let hm_name = interns.intern_str("HashMap");
    let p_rs_new = "mires_std::collections::hash_map::RandomState::new";
    let p_with_hasher = "mires_std::collections::hash_map::HashMap::with_hasher";
    let id_rs_new = interns.intern_str(p_rs_new);
    let id_with_hasher = interns.intern_str(p_with_hasher);

    let std_crate = 7u64;
    interns
        .types
        .insert(mk_desc(1, TypeKind::Tuple(vec![]), 0, false));
    interns.types.insert(mk_desc(
        2,
        TypeKind::Integer {
            signed: false,
            width: mires_object::jir::types::IntWidth::W32,
        },
        4,
        false,
    ));
    interns.types.insert(mk_desc(
        3,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: std_crate,
                local_hash: 3,
            },
            args: vec![],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: rs_name,
                fields: IndexVec::from(vec![
                    FieldDescriptor {
                        key: FieldKey::Name(k0_name),
                        ty: u32_ty,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: FieldKey::Name(k1_name),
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
    let hm_d = mk_desc(
        4,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: std_crate,
                local_hash: 4,
            },
            args: vec![u32_ty, u32_ty, rs_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: hm_name,
                fields: IndexVec::new(),
                meta: StructMeta {
                    boundary_kind: StructBoundaryKind::StdHashMap,
                    ..StructMeta::default()
                },
            },
        },
        16,
        true,
    );
    interns.types.insert(hm_d);

    let rs_item_id = ItemId {
        definition: DefinitionId {
            crate_id: std_crate,
            local_hash: 100,
        },
        instantiation: 100,
    };
    let rs_link = interns.intern_str("rs_new");
    let wh_item_id = ItemId {
        definition: DefinitionId {
            crate_id: std_crate,
            local_hash: 101,
        },
        instantiation: 101,
    };
    let wh_link = interns.intern_str("hm_with_hasher");

    // 1. Caller with: (a) dead 0-use Invoke to rs_new, and (b) rs_new -> CellStore -> CellLoad
    //    -> hm_with_hasher(arg 0).
    let dead_caller_sig = mk_sig(vec![], map_ty);
    let dead_caller_id = ItemId {
        definition: DefinitionId {
            crate_id: 1,
            local_hash: 200,
        },
        instantiation: 200,
    };
    let mut db = FuncBuilder::new(dead_caller_id, dead_caller_sig.clone());
    let bb_norm = db.block();
    let bb_unw = db.block();
    let _dead_rs = db.invoke_op(
        FuncBuilder::ENTRY,
        mires_jir_ssa::repr::CallLikeThrowingOpKind::Call {
            callee: RCallee::Direct {
                item: rs_item_id,
                link_name: rs_link,
            },
            args: vec![],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        },
        rs_ty,
        O,
        mires_jir_ssa::repr::BlockTarget::bare(bb_norm),
        mires_jir_ssa::repr::BlockTarget::bare(bb_unw),
    );
    db.terminate(bb_unw, RTerm::Unreachable);
    let rs_val = db.op(
        bb_norm,
        OpKind::Call {
            callee: RCallee::Direct {
                item: rs_item_id,
                link_name: rs_link,
            },
            args: vec![],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        },
        rs_ty,
        O,
    );
    let cell = db.cell(rs_ty, false, O);
    db.effect(bb_norm, OpKind::CellAlloc(cell), O);
    db.effect(bb_norm, OpKind::CellStore { cell, v: rs_val }, O);
    let loaded = db.op(bb_norm, OpKind::CellLoad(cell), rs_ty, O);
    let map_val = db.op(
        bb_norm,
        OpKind::Call {
            callee: RCallee::Direct {
                item: wh_item_id,
                link_name: wh_link,
            },
            args: vec![loaded],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        },
        map_ty,
        O,
    );
    db.terminate(bb_norm, RTerm::Return(Some(map_val)));
    let dead_caller_vf = db
        .finish()
        .into_verified::<PreAbi>(&interns.types)
        .expect("valid dead_caller");

    // 2. Live caller returning RandomState directly: must NOT be eliminated!
    let live_caller_sig = mk_sig(vec![], rs_ty);
    let live_caller_id = ItemId {
        definition: DefinitionId {
            crate_id: 1,
            local_hash: 201,
        },
        instantiation: 201,
    };
    let mut lb = FuncBuilder::new(live_caller_id, live_caller_sig.clone());
    let live_rs = lb.op(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: rs_item_id,
                link_name: rs_link,
            },
            args: vec![],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        },
        rs_ty,
        O,
    );
    lb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(live_rs)));
    let live_caller_vf = lb
        .finish()
        .into_verified::<PreAbi>(&interns.types)
        .expect("valid live_caller");

    let rs_item = mk_item_with_path(
        &interns,
        ItemPathSpec {
            name: "rs_new",
            crate_id: std_crate,
            id_hash: 100,
            debug_path: p_rs_new,
            path_id: id_rs_new,
            semantic: BodySemantic::Ordinary,
            sig: mk_sig(vec![], rs_ty),
            refs: vec![],
            root: false,
        },
    );
    let mut fake_zombie_rs = mk_item_with_path(
        &interns,
        ItemPathSpec {
            name: "rs_new_zombie",
            crate_id: std_crate,
            id_hash: 102,
            debug_path: p_rs_new,
            path_id: id_rs_new,
            semantic: BodySemantic::Ordinary,
            sig: mk_sig(vec![], rs_ty),
            refs: vec![],
            root: false,
        },
    );
    fake_zombie_rs.zombies.push(crate::item::Zombie {
        loc: String::new(),
        message: "diag".to_owned(),
    });
    let wrong_crate_rs = mk_item_with_path(
        &interns,
        ItemPathSpec {
            name: "rs_new_wrong_crate",
            crate_id: 999,
            id_hash: 103,
            debug_path: p_rs_new,
            path_id: id_rs_new,
            semantic: BodySemantic::Ordinary,
            sig: mk_sig(vec![], rs_ty),
            refs: vec![],
            root: false,
        },
    );
    let wh_item = mk_item_with_path(
        &interns,
        ItemPathSpec {
            name: "hm_with_hasher",
            crate_id: std_crate,
            id_hash: 101,
            debug_path: p_with_hasher,
            path_id: id_with_hasher,
            semantic: BodySemantic::Ordinary,
            sig: mk_sig(vec![rs_ty], map_ty),
            refs: vec![],
            root: false,
        },
    );
    let dead_caller_item = mk_item(
        "dead_caller",
        200,
        &interns,
        BodySemantic::Ordinary,
        dead_caller_sig,
        vec!["rs_new", "hm_with_hasher"],
        true,
    );
    let live_caller_item = mk_item(
        "live_caller",
        201,
        &interns,
        BodySemantic::Ordinary,
        live_caller_sig,
        vec!["rs_new"],
        true,
    );

    let mut table = BTreeMap::new();
    let mut live = BTreeSet::new();
    for item in [
        rs_item,
        fake_zombie_rs,
        wrong_crate_rs,
        wh_item,
        dead_caller_item,
        live_caller_item,
    ] {
        live.insert(item.name.clone());
        table.insert(item.name.clone(), item);
    }

    let auth = authenticate_random_state_ctors(&table, &live);
    assert!(auth.contains("rs_new"));
    assert!(
        !auth.contains("rs_new_zombie"),
        "RandomState::new with diagnostics must not be authenticated"
    );
    assert!(
        !auth.contains("rs_new_wrong_crate"),
        "RandomState::new from foreign crate must not be authenticated"
    );

    let mut funcs: BTreeMap<JsName, Result<VerifiedFunc<PreAbi>, Decline>> = BTreeMap::new();
    funcs.insert(JsName::new("dead_caller".to_owned()), Ok(dead_caller_vf));
    funcs.insert(JsName::new("live_caller".to_owned()), Ok(live_caller_vf));
    let discarding = BTreeMap::from([(JsName::new("hm_with_hasher".to_owned()), 0usize)]);

    let modified = eliminate_dead_random_state_calls(&table, &mut funcs, &auth, &discarding);
    assert_eq!(
        modified,
        BTreeSet::from([JsName::new("dead_caller".to_owned())]),
        "only dead_caller should be rewritten; live_caller must remain intact"
    );

    let dead_after = funcs["dead_caller"].as_ref().unwrap();
    let has_rs_call = |f: &VerifiedFunc<PreAbi>| {
        f.blocks.iter().any(|b| {
            b.all_ops().any(|op| {
                matches!(
                    &op.kind,
                    OpKind::Call {
                        callee: RCallee::Direct { link_name, .. },
                        ..
                    } if interns.str(*link_name) == Some("rs_new")
                )
            })
        })
    };
    assert!(
        !has_rs_call(dead_after),
        "both 0-use Invoke and discarded-hasher rs_new calls must be eliminated"
    );
    assert!(
        !dead_after.has_invoke(),
        "0-use Invoke to rs_new must become Goto(normal)"
    );
    let has_zero_agg = dead_after.blocks.iter().any(|b| {
        b.plain_ops.iter().any(|op| {
            matches!(
                &op.kind,
                OpKind::Const(ConstTree::Aggregate(fields))
                    if fields == &[
                        ConstTree::Scalar { bits: 0, width: IntWidth::W32 },
                        ConstTree::Scalar { bits: 0, width: IntWidth::W32 },
                    ]
            )
        })
    });
    assert!(
        has_zero_agg,
        "discarded-hasher rs_new call must be replaced with zero-initialized ConstTree::Aggregate"
    );
    let live_after = funcs["live_caller"].as_ref().unwrap();
    assert!(
        has_rs_call(live_after),
        "live RandomState::new returning to caller must never be eliminated"
    );
    let _ = unit;
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "synthetic JIR fixture sets up two HashMaps, Iter, transparent Keys/Values, and 3 audit scenarios"
)]
fn shared_iter_and_transparent_keys_values_commit_and_fail_closed_on_declined_sibling() {
    let mut interns = Interns::default();
    let unit = TypeId(1);
    let u32_ty = TypeId(2);
    let u32_ref = TypeId(3);
    let pair_ref = TypeId(4);
    let opt_pair_ref = TypeId(5);
    let opt_u32_ref = TypeId(6);
    let s1_ty = TypeId(7);
    let s2_ty = TypeId(8);
    let map1_ty = TypeId(9);
    let map1_ref = TypeId(10);
    let map2_ty = TypeId(11);
    let map2_ref = TypeId(12);
    let iter_ty = TypeId(13);
    let iter_mut = TypeId(14);
    let keys_ty = TypeId(15);
    let keys_mut = TypeId(16);
    let values_ty = TypeId(17);
    let values_mut = TypeId(18);
    let map2_raw = TypeId(19);

    let std_crate = 7u64;
    let hm_name = interns.intern_str("HashMap");
    let iter_name = interns.intern_str("Iter");
    let keys_name = interns.intern_str("Keys");
    let values_name = interns.intern_str("Values");
    let rs_name = interns.intern_str("RandomState");

    let p_new1 = "std::collections::hash_map::HashMap::new";
    let p_iter1 = "std::collections::hash_map::HashMap::iter";
    let p_keys1 = "std::collections::hash_map::HashMap::keys";
    let p_values1 = "std::collections::hash_map::HashMap::values";
    let p_iter_next = "<std::collections::hash_map::Iter as core::iter::Iterator>::next";
    let p_keys_next = "<std::collections::hash_map::Keys as core::iter::Iterator>::next";
    let p_values_next = "<std::collections::hash_map::Values as core::iter::Iterator>::next";
    let id_new1 = interns.intern_str(p_new1);
    let id_iter1 = interns.intern_str(p_iter1);
    let id_keys1 = interns.intern_str(p_keys1);
    let id_values1 = interns.intern_str(p_values1);
    let id_iter_next = interns.intern_str(p_iter_next);
    let id_keys_next = interns.intern_str(p_keys_next);
    let id_values_next = interns.intern_str(p_values_next);

    interns
        .types
        .insert(mk_desc(1, TypeKind::Tuple(vec![]), 0, false));
    interns.types.insert(mk_desc(
        2,
        TypeKind::Integer {
            signed: false,
            width: mires_object::jir::types::IntWidth::W32,
        },
        4,
        false,
    ));
    let _ = mk_ref(&mut interns, 3, u32_ty, false);
    interns
        .types
        .insert(mk_desc(4, TypeKind::Tuple(vec![u32_ref, u32_ref]), 8, true));
    let _ = mk_option(&mut interns, 5, pair_ref);
    let _ = mk_option(&mut interns, 6, u32_ref);
    for (id, hash) in [(7u128, 7u64), (8u128, 8u64)] {
        interns.types.insert(mk_desc(
            id,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: std_crate,
                    local_hash: hash,
                },
                args: vec![],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: rs_name,
                    fields: IndexVec::new(),
                    meta: StructMeta::default(),
                },
            },
            0,
            false,
        ));
    }
    for (id, hasher_ty, hash) in [(9u128, s1_ty, 9u64), (11u128, s2_ty, 11u64)] {
        let hm_d = mk_desc(
            id,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: std_crate,
                    local_hash: hash,
                },
                args: vec![u32_ty, u32_ty, hasher_ty],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: hm_name,
                    fields: IndexVec::new(),
                    meta: StructMeta {
                        boundary_kind: StructBoundaryKind::StdHashMap,
                        ..StructMeta::default()
                    },
                },
            },
            16,
            true,
        );
        interns.types.insert(hm_d);
    }
    let _ = mk_ref(&mut interns, 10, map1_ty, false);
    let _ = mk_ref(&mut interns, 12, map2_ty, false);
    interns.types.insert(mk_desc(
        19,
        TypeKind::RawPointer {
            mutable: false,
            pointee: map2_ty,
        },
        4,
        false,
    ));
    interns.types.insert(mk_desc(
        13,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: std_crate,
                local_hash: 13,
            },
            args: vec![u32_ty, u32_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: iter_name,
                fields: IndexVec::new(),
                meta: StructMeta::default(),
            },
        },
        8,
        true,
    ));
    let _ = mk_ref(&mut interns, 14, iter_ty, true);
    // `Keys` and `Values` transparently wrap `Iter` (exact mirror of `mires-std`!).
    for (id, name, hash) in [(15u128, keys_name, 15u64), (17u128, values_name, 17u64)] {
        let mut d = mk_desc(
            id,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: std_crate,
                    local_hash: hash,
                },
                args: vec![u32_ty, u32_ty],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Transparent,
                        ty: iter_ty,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            8,
            true,
        );
        d.js.transparent = Some(mires_object::jir::types::TransparentField {
            field: FieldIdx(0),
            ty: iter_ty,
        });
        d.js.peeled = iter_ty;
        interns.types.insert(d);
    }
    let _ = mk_ref(&mut interns, 16, keys_ty, true);
    let _ = mk_ref(&mut interns, 18, values_ty, true);

    let mk_dref =
        |interns: &mut Interns, name: &str, h: u64| mires_object::jir::semantic::DirectItemRef {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: std_crate,
                    local_hash: h,
                },
                instantiation: u128::from(h),
            },
            link_name: interns.intern_str(name),
        };
    let r_new1 = mk_dref(&mut interns, "hm1_new", 101);
    let r_iter1 = mk_dref(&mut interns, "hm1_iter", 102);
    let r_keys1 = mk_dref(&mut interns, "hm1_keys", 103);
    let r_values1 = mk_dref(&mut interns, "hm1_values", 104);
    let r_new2 = mk_dref(&mut interns, "hm2_new", 105);
    let r_iter2 = mk_dref(&mut interns, "hm2_iter", 106);
    let r_iter_next = mk_dref(&mut interns, "iter_next", 107);
    let r_keys_next = mk_dref(&mut interns, "keys_next", 108);
    let r_values_next = mk_dref(&mut interns, "values_next", 109);

    #[derive(Clone, Copy)]
    enum Mode {
        BothClean,
        SiblingDeclined,
        SiblingDead,
    }

    let run = |mode: Mode| -> ReprOutcome {
        let entry_sig = mk_sig(vec![], unit);
        let mut eb = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 1,
                },
                instantiation: 1,
            },
            entry_sig.clone(),
        );
        let call = |eb: &mut FuncBuilder,
                    dref: mires_object::jir::semantic::DirectItemRef,
                    args: Vec<ValueId>,
                    res_ty: TypeId| {
            eb.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: dref.item,
                        link_name: dref.link_name,
                    },
                    args,
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                res_ty,
                O,
            )
        };
        let m1 = call(&mut eb, r_new1, vec![], map1_ty);
        let m1_r = eb.op(
            FuncBuilder::ENTRY,
            OpKind::BorrowView {
                root: Root::Value(m1),
                path: vec![],
                mutable: false,
            },
            map1_ref,
            O,
        );
        let it1 = call(&mut eb, r_iter1, vec![m1_r], iter_ty);
        let it1_r = eb.op(
            FuncBuilder::ENTRY,
            OpKind::BorrowView {
                root: Root::Value(it1),
                path: vec![],
                mutable: true,
            },
            iter_mut,
            O,
        );
        let _ = call(&mut eb, r_iter_next, vec![it1_r], opt_pair_ref);
        let k1 = call(&mut eb, r_keys1, vec![m1_r], keys_ty);
        let k1_r = eb.op(
            FuncBuilder::ENTRY,
            OpKind::BorrowView {
                root: Root::Value(k1),
                path: vec![],
                mutable: true,
            },
            keys_mut,
            O,
        );
        let _ = call(&mut eb, r_keys_next, vec![k1_r], opt_u32_ref);
        let v1 = call(&mut eb, r_values1, vec![m1_r], values_ty);
        let v1_r = eb.op(
            FuncBuilder::ENTRY,
            OpKind::BorrowView {
                root: Root::Value(v1),
                path: vec![],
                mutable: true,
            },
            values_mut,
            O,
        );
        let _ = call(&mut eb, r_values_next, vec![v1_r], opt_u32_ref);

        let mut refs = vec![
            "hm1_new",
            "hm1_iter",
            "hm1_keys",
            "hm1_values",
            "iter_next",
            "keys_next",
            "values_next",
        ];
        if !matches!(mode, Mode::SiblingDead) {
            let m2 = call(&mut eb, r_new2, vec![], map2_ty);
            let m2_r = eb.op(
                FuncBuilder::ENTRY,
                OpKind::BorrowView {
                    root: Root::Value(m2),
                    path: vec![],
                    mutable: false,
                },
                map2_ref,
                O,
            );
            let it2 = call(&mut eb, r_iter2, vec![m2_r], iter_ty);
            let it2_r = eb.op(
                FuncBuilder::ENTRY,
                OpKind::BorrowView {
                    root: Root::Value(it2),
                    path: vec![],
                    mutable: true,
                },
                iter_mut,
                O,
            );
            let _ = call(&mut eb, r_iter_next, vec![it2_r], opt_pair_ref);
            if matches!(mode, Mode::SiblingDeclined) {
                let _raw = eb.op(
                    FuncBuilder::ENTRY,
                    OpKind::RawView {
                        root: Root::Value(m2),
                        path: vec![],
                        mutable: false,
                    },
                    map2_raw,
                    O,
                );
            }
            refs.push("hm2_new");
            refs.push("hm2_iter");
        }
        eb.terminate(FuncBuilder::ENTRY, RTerm::Return(None));

        let items = vec![
            mk_item(
                "entry",
                1,
                &interns,
                BodySemantic::Ordinary,
                entry_sig,
                refs,
                true,
            ),
            mk_item_with_path(
                &interns,
                ItemPathSpec {
                    name: "hm1_new",
                    crate_id: std_crate,
                    id_hash: 101,
                    debug_path: p_new1,
                    path_id: id_new1,
                    semantic: BodySemantic::Ordinary,
                    sig: mk_sig(vec![], map1_ty),
                    refs: vec![],
                    root: false,
                },
            ),
            mk_item_with_path(
                &interns,
                ItemPathSpec {
                    name: "hm1_iter",
                    crate_id: std_crate,
                    id_hash: 102,
                    debug_path: p_iter1,
                    path_id: id_iter1,
                    semantic: BodySemantic::Ordinary,
                    sig: mk_sig(vec![map1_ref], iter_ty),
                    refs: vec![],
                    root: false,
                },
            ),
            mk_item_with_path(
                &interns,
                ItemPathSpec {
                    name: "hm1_keys",
                    crate_id: std_crate,
                    id_hash: 103,
                    debug_path: p_keys1,
                    path_id: id_keys1,
                    semantic: BodySemantic::Ordinary,
                    sig: mk_sig(vec![map1_ref], keys_ty),
                    refs: vec![],
                    root: false,
                },
            ),
            mk_item_with_path(
                &interns,
                ItemPathSpec {
                    name: "hm1_values",
                    crate_id: std_crate,
                    id_hash: 104,
                    debug_path: p_values1,
                    path_id: id_values1,
                    semantic: BodySemantic::Ordinary,
                    sig: mk_sig(vec![map1_ref], values_ty),
                    refs: vec![],
                    root: false,
                },
            ),
            mk_item_with_path(
                &interns,
                ItemPathSpec {
                    name: "hm2_new",
                    crate_id: std_crate,
                    id_hash: 105,
                    debug_path: p_new1,
                    path_id: id_new1,
                    semantic: BodySemantic::Ordinary,
                    sig: mk_sig(vec![], map2_ty),
                    refs: vec![],
                    root: false,
                },
            ),
            mk_item_with_path(
                &interns,
                ItemPathSpec {
                    name: "hm2_iter",
                    crate_id: std_crate,
                    id_hash: 106,
                    debug_path: p_iter1,
                    path_id: id_iter1,
                    semantic: BodySemantic::Ordinary,
                    sig: mk_sig(vec![map2_ref], iter_ty),
                    refs: vec![],
                    root: false,
                },
            ),
            mk_item_with_path(
                &interns,
                ItemPathSpec {
                    name: "iter_next",
                    crate_id: std_crate,
                    id_hash: 107,
                    debug_path: p_iter_next,
                    path_id: id_iter_next,
                    semantic: BodySemantic::Ordinary,
                    sig: mk_sig(vec![iter_mut], opt_pair_ref),
                    refs: vec![],
                    root: false,
                },
            ),
            mk_item_with_path(
                &interns,
                ItemPathSpec {
                    name: "keys_next",
                    crate_id: std_crate,
                    id_hash: 108,
                    debug_path: p_keys_next,
                    path_id: id_keys_next,
                    semantic: BodySemantic::Ordinary,
                    sig: mk_sig(vec![keys_mut], opt_u32_ref),
                    refs: vec![],
                    root: false,
                },
            ),
            mk_item_with_path(
                &interns,
                ItemPathSpec {
                    name: "values_next",
                    crate_id: std_crate,
                    id_hash: 109,
                    debug_path: p_values_next,
                    path_id: id_values_next,
                    semantic: BodySemantic::Ordinary,
                    sig: mk_sig(vec![values_mut], opt_u32_ref),
                    refs: vec![],
                    root: false,
                },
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
        let drop_glue = DropGlueIndex::default();
        let heap = HeapPlan::default();
        let opts = Opts::default();
        let cx = ReprCx {
            opts: &opts,
            heap: &heap,
            drop_glue: &drop_glue,
        };
        plan_and_commit(&table, &funcs, &live, &cx)
    };

    let both = run(Mode::BothClean);
    assert!(
        both.committed_native_types.contains(&map1_ty)
            && both.committed_native_types.contains(&map2_ty),
        "both maps sharing Iter + transparent Keys/Values must commit: {:?}",
        both.block.decisions
    );
    assert!(
        both.bodies.contains_key("iter_next")
            && both.bodies.contains_key("keys_next")
            && both.bodies.contains_key("values_next"),
        "Iter, Keys, and Values next() must all rewrite cleanly"
    );

    let declined = run(Mode::SiblingDeclined);
    assert!(
        !declined.committed_native_types.contains(&map1_ty)
            && !declined.committed_native_types.contains(&map2_ty),
        "reachable declined sibling sharing Iter must fail closed for both maps"
    );

    let dead = run(Mode::SiblingDead);
    assert!(
        dead.committed_native_types.contains(&map1_ty)
            && !dead.committed_native_types.contains(&map2_ty),
        "dead/unreachable sibling must not poison active map sharing Iter: {:?}",
        dead.block.decisions
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "synthetic JIR fixture sets up BTreeMap, Entry/VacantEntry/OccupiedEntry, and alloc_elems"
)]
fn btreemap_entry_insert_entry_and_alloc_elems_cast_commit() {
    let mut interns = Interns::default();
    let unit = TypeId(1);
    let u32_ty = TypeId(2);
    let u32_mut = TypeId(3);
    let u8_ty = TypeId(4);
    let raw_u8 = TypeId(5);
    let map_ty = TypeId(6);
    let map_mut = TypeId(7);
    let vac_ty = TypeId(8);
    let occ_ty = TypeId(9);
    let occ_mut = TypeId(10);
    let entry_ty = TypeId(11);
    let holder_ty = TypeId(12);
    let raw_holder = TypeId(13);

    let alloc_crate = 5u64;
    let bt_name = interns.intern_str("BTreeMap");
    let vac_name = interns.intern_str("VacantEntry");
    let occ_name = interns.intern_str("OccupiedEntry");
    let v_vac_name = interns.intern_str("Vacant");
    let v_occ_name = interns.intern_str("Occupied");
    let holder_name = interns.intern_str("Holder");
    let f_map_name = interns.intern_str("map");
    let f_tag_name = interns.intern_str("tag");

    let p_entry = "alloc::collections::btree::map::BTreeMap::entry";
    let p_vac_ins = "alloc::collections::btree::map::entry::VacantEntry::insert_entry";
    let p_occ_gm = "alloc::collections::btree::map::entry::OccupiedEntry::get_mut";
    let p_alloc_elems = "alloc::alloc::alloc_elems";
    let id_entry = interns.intern_str(p_entry);
    let id_vac_ins = interns.intern_str(p_vac_ins);
    let id_occ_gm = interns.intern_str(p_occ_gm);
    let id_alloc_elems = interns.intern_str(p_alloc_elems);

    interns
        .types
        .insert(mk_desc(1, TypeKind::Tuple(vec![]), 0, false));
    interns.types.insert(mk_desc(
        2,
        TypeKind::Integer {
            signed: false,
            width: mires_object::jir::types::IntWidth::W32,
        },
        4,
        false,
    ));
    let _ = mk_ref(&mut interns, 3, u32_ty, true);
    let mut u8_d = mk_desc(
        4,
        TypeKind::Integer {
            signed: false,
            width: mires_object::jir::types::IntWidth::W8,
        },
        1,
        false,
    );
    u8_d.js.byte_element = true;
    interns.types.insert(u8_d);
    interns.types.insert(mk_desc(
        5,
        TypeKind::RawPointer {
            mutable: true,
            pointee: u8_ty,
        },
        4,
        false,
    ));

    let bt_d = mk_desc(
        6,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: alloc_crate,
                local_hash: 6,
            },
            args: vec![u32_ty, u32_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: bt_name,
                fields: IndexVec::new(),
                meta: StructMeta {
                    candidate: StructCandidate::BTreeMap(HeapAllocator::Global),
                    ..StructMeta::default()
                },
            },
        },
        16,
        true,
    );
    interns.types.insert(bt_d);
    let _ = mk_ref(&mut interns, 7, map_ty, true);

    interns.types.insert(mk_desc(
        8,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: alloc_crate,
                local_hash: 8,
            },
            args: vec![u32_ty, u32_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: vac_name,
                fields: IndexVec::new(),
                meta: StructMeta::default(),
            },
        },
        12,
        true,
    ));
    interns.types.insert(mk_desc(
        9,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: alloc_crate,
                local_hash: 9,
            },
            args: vec![u32_ty, u32_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: occ_name,
                fields: IndexVec::new(),
                meta: StructMeta::default(),
            },
        },
        12,
        true,
    ));
    let _ = mk_ref(&mut interns, 10, occ_ty, true);

    // Mirror `alloc::collections::btree::map::Entry` variant order (`Vacant = 0, Occupied = 1`).
    let mut entry_d = mk_desc(
        11,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: alloc_crate,
                local_hash: 11,
            },
            args: vec![u32_ty, u32_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Enum {
                variants: IndexVec::from(vec![
                    VariantDescriptor {
                        name: v_vac_name,
                        logical_discr: 0,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Index(0),
                            ty: vac_ty,
                            offset: 4,
                        }]),
                    },
                    VariantDescriptor {
                        name: v_occ_name,
                        logical_discr: 1,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Index(0),
                            ty: occ_ty,
                            offset: 4,
                        }]),
                    },
                ]),
                tag_layout: mires_object::jir::types::EnumTagLayout::None,
                result_ok_variant: None,
                tag_key: Some(f_tag_name),
                meta: EnumMeta::default(),
            },
        },
        16,
        true,
    );
    entry_d.js.shape =
        JsShape::Enum(mires_object::jir::types::WireEnumRepr::Tag { fieldless: false });
    interns.types.insert(entry_d);

    interns.types.insert(mk_desc(
        12,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 12,
            },
            args: vec![],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: holder_name,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Name(f_map_name),
                    ty: map_ty,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
        },
        16,
        true,
    ));
    interns.types.insert(mk_desc(
        13,
        TypeKind::RawPointer {
            mutable: true,
            pointee: holder_ty,
        },
        4,
        false,
    ));

    let mk_dref =
        |interns: &mut Interns, name: &str, h: u64| mires_object::jir::semantic::DirectItemRef {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: alloc_crate,
                    local_hash: h,
                },
                instantiation: u128::from(h),
            },
            link_name: interns.intern_str(name),
        };
    let r_new = mk_dref(&mut interns, "bt_new", 201);
    let r_entry = mk_dref(&mut interns, "bt_entry", 202);
    let r_vac_ins = mk_dref(&mut interns, "bt_vac_ins", 203);
    let r_occ_gm = mk_dref(&mut interns, "bt_occ_gm", 204);
    let r_alloc_elems = mk_dref(&mut interns, "alloc_elems", 205);

    // `alloc::alloc::alloc_elems` casting `*mut u8 -> *mut Holder` must NOT disqualify BTreeMap.
    let alloc_sig = mk_sig(vec![raw_u8], raw_holder);
    let mut ab = FuncBuilder::new(r_alloc_elems.item, alloc_sig.clone());
    let p_u8 = ab.param(raw_u8, O);
    let p_h = ab.op(
        FuncBuilder::ENTRY,
        OpKind::Cast {
            kind: mires_object::jir::semantic::CastKind::PtrToPtr,
            v: p_u8,
            from: raw_u8,
            to: raw_holder,
        },
        raw_holder,
        O,
    );
    ab.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(p_h)));

    let entry_sig = mk_sig(vec![raw_u8], unit);
    let mut eb = FuncBuilder::new(
        ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 1,
            },
            instantiation: 1,
        },
        entry_sig.clone(),
    );
    let raw_arg = eb.param(raw_u8, O);
    let _h_ptr = eb.op(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: r_alloc_elems.item,
                link_name: r_alloc_elems.link_name,
            },
            args: vec![raw_arg],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        },
        raw_holder,
        O,
    );
    let m = eb.op(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: r_new.item,
                link_name: r_new.link_name,
            },
            args: vec![],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Standard(StandardOperation::BTreeMapNew),
        },
        map_ty,
        O,
    );
    let m_ref = eb.op(
        FuncBuilder::ENTRY,
        OpKind::BorrowView {
            root: Root::Value(m),
            path: vec![],
            mutable: true,
        },
        map_mut,
        O,
    );
    let k0 = eb.op(
        FuncBuilder::ENTRY,
        OpKind::Const(ConstTree::Scalar {
            bits: 7,
            width: IntWidth::W32,
        }),
        u32_ty,
        O,
    );
    let v0 = eb.op(
        FuncBuilder::ENTRY,
        OpKind::Const(ConstTree::Scalar {
            bits: 42,
            width: IntWidth::W32,
        }),
        u32_ty,
        O,
    );
    let ent = eb.op(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: r_entry.item,
                link_name: r_entry.link_name,
            },
            args: vec![m_ref, k0],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        },
        entry_ty,
        O,
    );
    let vac = eb.op(
        FuncBuilder::ENTRY,
        OpKind::Field {
            base: ent,
            variant: Some(0),
            field: 0,
        },
        vac_ty,
        O,
    );
    let occ = eb.op(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: r_vac_ins.item,
                link_name: r_vac_ins.link_name,
            },
            args: vec![vac, v0],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        },
        occ_ty,
        O,
    );
    let occ_r = eb.op(
        FuncBuilder::ENTRY,
        OpKind::BorrowView {
            root: Root::Value(occ),
            path: vec![],
            mutable: true,
        },
        occ_mut,
        O,
    );
    let _gm = eb.op(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: r_occ_gm.item,
                link_name: r_occ_gm.link_name,
            },
            args: vec![occ_r],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        },
        u32_mut,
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
                "alloc_elems",
                "bt_new",
                "bt_entry",
                "bt_vac_ins",
                "bt_occ_gm",
            ],
            true,
        ),
        mk_item_with_path(
            &interns,
            ItemPathSpec {
                name: "alloc_elems",
                crate_id: alloc_crate,
                id_hash: 205,
                debug_path: p_alloc_elems,
                path_id: id_alloc_elems,
                semantic: BodySemantic::Ordinary,
                sig: alloc_sig,
                refs: vec![],
                root: false,
            },
        ),
        mk_item(
            "bt_new",
            201,
            &interns,
            BodySemantic::Standard(StandardOperation::BTreeMapNew),
            mk_sig(vec![], map_ty),
            vec![],
            false,
        ),
        mk_item_with_path(
            &interns,
            ItemPathSpec {
                name: "bt_entry",
                crate_id: alloc_crate,
                id_hash: 202,
                debug_path: p_entry,
                path_id: id_entry,
                semantic: BodySemantic::Ordinary,
                sig: mk_sig(vec![map_mut, u32_ty], entry_ty),
                refs: vec![],
                root: false,
            },
        ),
        mk_item_with_path(
            &interns,
            ItemPathSpec {
                name: "bt_vac_ins",
                crate_id: alloc_crate,
                id_hash: 203,
                debug_path: p_vac_ins,
                path_id: id_vac_ins,
                semantic: BodySemantic::Ordinary,
                sig: mk_sig(vec![vac_ty, u32_ty], occ_ty),
                refs: vec![],
                root: false,
            },
        ),
        mk_item_with_path(
            &interns,
            ItemPathSpec {
                name: "bt_occ_gm",
                crate_id: alloc_crate,
                id_hash: 204,
                debug_path: p_occ_gm,
                path_id: id_occ_gm,
                semantic: BodySemantic::Ordinary,
                sig: mk_sig(vec![occ_mut], u32_mut),
                refs: vec![],
                root: false,
            },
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
    funcs.insert(JsName::new("alloc_elems".to_owned()), Ok(ab.finish()));
    let drop_glue = DropGlueIndex::default();
    let heap = HeapPlan::default();
    let opts = Opts::default();
    let cx = ReprCx {
        opts: &opts,
        heap: &heap,
        drop_glue: &drop_glue,
    };
    let outcome = plan_and_commit(&table, &funcs, &live, &cx);
    assert!(
        outcome.committed_native_types.contains(&map_ty),
        "BTreeMap with entry()/insert_entry() + alloc_elems cast must commit: {:?}",
        outcome.block.decisions
    );
    assert!(
        outcome.bodies.contains_key("bt_entry")
            && outcome.bodies.contains_key("bt_vac_ins")
            && outcome.bodies.contains_key("bt_occ_gm"),
        "BTreeMap entry/VacantEntry/OccupiedEntry items must all rewrite"
    );
    assert!(
        matches!(
            outcome.map_inline_ops.get("bt_entry"),
            Some(MapInlineOp::Entry(meta)) if meta.vac_variant == 0 && meta.occ_variant == 1
        ),
        "BTreeMap::entry must register MapInlineOp::Entry with Vacant=0, Occupied=1: {:?}",
        outcome.map_inline_ops
    );
    assert!(
        matches!(
            outcome.map_inline_ops.get("bt_vac_ins"),
            Some(MapInlineOp::EntryAux {
                op: HashAuxOp::VacantInsertEntry,
                ..
            })
        ),
        "BTreeMap VacantEntry::insert_entry must register EntryAux"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "synthetic JIR fixture tests Box<HashMap>/Vec<HashMap> alloc_elems/mires_box_new positive and adversarial fail-closed casts plus BTreeMap remove_kv"
)]
fn alloc_elems_mires_box_new_direct_map_and_btreemap_remove_kv_with_fail_closed() {
    let mut interns = Interns::default();
    let unit = TypeId(1);
    let u32_ty = TypeId(2);
    let u8_ty = TypeId(3);
    let raw_u8 = TypeId(4);
    let raw_u32 = TypeId(5);
    let rs_ty = TypeId(6);
    let hm_ty = TypeId(7);
    let raw_hm = TypeId(8);
    let box_hm = TypeId(9);
    let bt_ty = TypeId(10);
    let bt_mut = TypeId(11);
    let vac_ty = TypeId(12);
    let occ_ty = TypeId(13);
    let raw_occ = TypeId(14);
    let entry_ty = TypeId(15);
    let kv_ty = TypeId(16);
    let opt_bt = TypeId(17);
    let raw_opt_bt = TypeId(18);

    let std_crate = 4u64;
    let alloc_crate = 5u64;
    let rs_name = interns.intern_str("RandomState");
    let hm_name = interns.intern_str("HashMap");
    let box_name = interns.intern_str("Box");
    let bt_name = interns.intern_str("BTreeMap");
    let vac_name = interns.intern_str("VacantEntry");
    let occ_name = interns.intern_str("OccupiedEntry");
    let v_vac_name = interns.intern_str("Vacant");
    let v_occ_name = interns.intern_str("Occupied");
    let v_none_name = interns.intern_str("None");
    let v_some_name = interns.intern_str("Some");
    let f_tag_name = interns.intern_str("tag");
    let f_ptr_name = interns.intern_str("ptr");
    let wvm_sym = interns.intern_str("write_via_move");

    interns
        .types
        .insert(mk_desc(1, TypeKind::Tuple(vec![]), 0, false));
    interns.types.insert(mk_desc(
        2,
        TypeKind::Integer {
            signed: false,
            width: mires_object::jir::types::IntWidth::W32,
        },
        4,
        false,
    ));
    let mut u8_d = mk_desc(
        3,
        TypeKind::Integer {
            signed: false,
            width: mires_object::jir::types::IntWidth::W8,
        },
        1,
        false,
    );
    u8_d.js.byte_element = true;
    interns.types.insert(u8_d);
    interns.types.insert(mk_desc(
        4,
        TypeKind::RawPointer {
            mutable: true,
            pointee: u8_ty,
        },
        4,
        false,
    ));
    interns.types.insert(mk_desc(
        5,
        TypeKind::RawPointer {
            mutable: true,
            pointee: u32_ty,
        },
        4,
        false,
    ));
    interns.types.insert(mk_desc(
        6,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: std_crate,
                local_hash: 6,
            },
            args: vec![],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: rs_name,
                fields: IndexVec::new(),
                meta: StructMeta::default(),
            },
        },
        16,
        false,
    ));
    let mut hm_d = mk_desc(
        7,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: std_crate,
                local_hash: 7,
            },
            args: vec![u32_ty, u32_ty, rs_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: hm_name,
                fields: IndexVec::new(),
                meta: StructMeta {
                    boundary_kind: StructBoundaryKind::StdHashMap,
                    ..StructMeta::default()
                },
            },
        },
        24,
        true,
    );
    hm_d.layout = LayoutFacts::sized(24, std::num::NonZeroU64::new(8).unwrap());
    interns.types.insert(hm_d);
    interns.types.insert(mk_desc(
        8,
        TypeKind::RawPointer {
            mutable: true,
            pointee: hm_ty,
        },
        4,
        false,
    ));
    let mut box_hm_d = mk_desc(
        9,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: alloc_crate,
                local_hash: 9,
            },
            args: vec![hm_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: box_name,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Name(f_ptr_name),
                    ty: raw_hm,
                    offset: 0,
                }]),
                meta: StructMeta {
                    candidate: StructCandidate::Box(HeapAllocator::Global),
                    ..StructMeta::default()
                },
            },
        },
        4,
        false,
    );
    box_hm_d.js.peeled = raw_hm;
    box_hm_d.js.transparent = Some(mires_object::jir::types::TransparentField {
        field: FieldIdx(0),
        ty: raw_hm,
    });
    interns.types.insert(box_hm_d);

    let mut bt_d = mk_desc(
        10,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: alloc_crate,
                local_hash: 10,
            },
            args: vec![u32_ty, u32_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: bt_name,
                fields: IndexVec::new(),
                meta: StructMeta {
                    candidate: StructCandidate::BTreeMap(HeapAllocator::Global),
                    ..StructMeta::default()
                },
            },
        },
        16,
        true,
    );
    bt_d.layout = LayoutFacts::sized(16, std::num::NonZeroU64::new(8).unwrap());
    interns.types.insert(bt_d);
    let _ = mk_ref(&mut interns, 11, bt_ty, true);
    interns.types.insert(mk_desc(
        12,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: alloc_crate,
                local_hash: 12,
            },
            args: vec![u32_ty, u32_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: vac_name,
                fields: IndexVec::new(),
                meta: StructMeta::default(),
            },
        },
        12,
        true,
    ));
    interns.types.insert(mk_desc(
        13,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: alloc_crate,
                local_hash: 13,
            },
            args: vec![u32_ty, u32_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: occ_name,
                fields: IndexVec::new(),
                meta: StructMeta::default(),
            },
        },
        12,
        true,
    ));
    interns.types.insert(mk_desc(
        14,
        TypeKind::RawPointer {
            mutable: true,
            pointee: occ_ty,
        },
        4,
        false,
    ));
    let mut entry_d = mk_desc(
        15,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: alloc_crate,
                local_hash: 15,
            },
            args: vec![u32_ty, u32_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Enum {
                variants: IndexVec::from(vec![
                    VariantDescriptor {
                        name: v_vac_name,
                        logical_discr: 0,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Index(0),
                            ty: vac_ty,
                            offset: 4,
                        }]),
                    },
                    VariantDescriptor {
                        name: v_occ_name,
                        logical_discr: 1,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Index(0),
                            ty: occ_ty,
                            offset: 4,
                        }]),
                    },
                ]),
                tag_layout: mires_object::jir::types::EnumTagLayout::None,
                result_ok_variant: None,
                tag_key: Some(f_tag_name),
                meta: EnumMeta::default(),
            },
        },
        16,
        true,
    );
    entry_d.js.shape =
        JsShape::Enum(mires_object::jir::types::WireEnumRepr::Tag { fieldless: false });
    interns.types.insert(entry_d);
    interns
        .types
        .insert(mk_desc(16, TypeKind::Tuple(vec![u32_ty, u32_ty]), 8, true));
    let mut opt_bt_d = mk_desc(
        17,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 17,
            },
            args: vec![bt_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Enum {
                variants: IndexVec::from(vec![
                    VariantDescriptor {
                        name: v_none_name,
                        logical_discr: 0,
                        fields: IndexVec::new(),
                    },
                    VariantDescriptor {
                        name: v_some_name,
                        logical_discr: 1,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Index(0),
                            ty: bt_ty,
                            offset: 4,
                        }]),
                    },
                ]),
                tag_layout: mires_object::jir::types::EnumTagLayout::None,
                result_ok_variant: None,
                tag_key: Some(f_tag_name),
                meta: EnumMeta::default(),
            },
        },
        20,
        true,
    );
    opt_bt_d.layout = LayoutFacts::sized(20, std::num::NonZeroU64::new(8).unwrap());
    opt_bt_d.js.shape =
        JsShape::Enum(mires_object::jir::types::WireEnumRepr::Tag { fieldless: false });
    interns.types.insert(opt_bt_d);
    interns.types.insert(mk_desc(
        18,
        TypeKind::RawPointer {
            mutable: true,
            pointee: opt_bt,
        },
        4,
        false,
    ));

    let mk_dref = |interns: &mut Interns, crate_id: u64, name: &str, h: u64| {
        mires_object::jir::semantic::DirectItemRef {
            item: ItemId {
                definition: DefinitionId {
                    crate_id,
                    local_hash: h,
                },
                instantiation: u128::from(h),
            },
            link_name: interns.intern_str(name),
        }
    };

    let p_hm_new = "std::collections::hash::map::HashMap::new";
    let p_bt_entry = "alloc::collections::btree::map::BTreeMap::entry";
    let p_bt_rem_kv = "alloc::collections::btree::map::entry::OccupiedEntry::remove_kv";
    let p_alloc_hm = "<alloc::alloc::Global as alloc::alloc::ManagedAlloc<HashMap>>::alloc_elems";
    let p_alloc_opt_bt =
        "<alloc::alloc::Global as alloc::alloc::ManagedAlloc<Option<BTreeMap>>>::alloc_elems";
    let p_box_new_hook = "alloc::alloc::mires_box_new";
    let p_box_new = "alloc::boxed::Box::new";
    let p_box_drop = "<alloc::boxed::Box<HashMap, alloc::alloc::Global> as core::ops::Drop>::drop";
    let p_user_cast = "app::bad_cast";
    let p_evil_trait = "<alloc::alloc::Global as app::EvilAlloc>::cast";
    let p_btree_node_cast = "alloc::collections::btree::node::LeafNode::cast_raw";

    let id_hm_new = interns.intern_str(p_hm_new);
    let id_bt_entry = interns.intern_str(p_bt_entry);
    let id_bt_rem_kv = interns.intern_str(p_bt_rem_kv);
    let id_alloc_hm = interns.intern_str(p_alloc_hm);
    let id_alloc_opt_bt = interns.intern_str(p_alloc_opt_bt);
    let id_box_new_hook = interns.intern_str(p_box_new_hook);
    let id_box_new = interns.intern_str(p_box_new);
    let id_box_drop = interns.intern_str(p_box_drop);
    let id_user_cast = interns.intern_str(p_user_cast);
    let id_evil_trait = interns.intern_str(p_evil_trait);
    let id_btree_node_cast = interns.intern_str(p_btree_node_cast);

    let r_hm_new = mk_dref(&mut interns, std_crate, "hm_new", 301);
    let r_bt_new = mk_dref(&mut interns, alloc_crate, "bt_new", 302);
    let r_bt_entry = mk_dref(&mut interns, alloc_crate, "bt_entry", 303);
    let r_bt_rem_kv = mk_dref(&mut interns, alloc_crate, "bt_rem_kv", 304);
    let r_alloc_hm = mk_dref(&mut interns, alloc_crate, "alloc_elems_hm", 305);
    let r_alloc_opt_bt = mk_dref(&mut interns, alloc_crate, "alloc_elems_opt_bt", 306);
    let r_box_new_hook = mk_dref(&mut interns, alloc_crate, "mires_box_new_hm", 307);
    let r_box_new = mk_dref(&mut interns, alloc_crate, "box_new_hm", 308);
    let r_box_drop = mk_dref(&mut interns, alloc_crate, "box_drop_hm", 309);
    let r_adv = mk_dref(&mut interns, 1, "adv_cast", 310);

    let mk_cast_fn = |item_id: ItemId, from_ty: TypeId, to_ty: TypeId| {
        let sig = mk_sig(vec![from_ty], to_ty);
        let mut b = FuncBuilder::new(item_id, sig.clone());
        let p = b.param(from_ty, O);
        let c = b.op(
            FuncBuilder::ENTRY,
            OpKind::Cast {
                kind: mires_object::jir::semantic::CastKind::PtrToPtr,
                v: p,
                from: from_ty,
                to: to_ty,
            },
            to_ty,
            O,
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(c)));
        (sig, b.finish())
    };

    // 1. Positive `alloc_elems` casting `*mut u8 -> *mut HashMap` and `*mut u8 -> *mut Option<BTreeMap>`.
    let (sig_alloc_hm, fn_alloc_hm) = mk_cast_fn(r_alloc_hm.item, raw_u8, raw_hm);
    let (sig_alloc_opt_bt, fn_alloc_opt_bt) = mk_cast_fn(r_alloc_opt_bt.item, raw_u8, raw_opt_bt);
    // 2. Positive `mires_box_new::<HashMap>` casting `*mut u8 -> *mut HashMap` + `write_via_move`
    //    (under `BlkRegistered`, `StandardOperation::BoxNew` is intercepted inline; we also test
    //    pure cast-only `mires_box_new` with `TypedHeapMode::Off` below).
    let sig_box_hook = mk_sig(vec![hm_ty], raw_hm);
    let mut bh = FuncBuilder::new(r_box_new_hook.item, sig_box_hook.clone());
    let bh_x = bh.param(hm_ty, O);
    let bh_raw = bh.op(
        FuncBuilder::ENTRY,
        OpKind::Const(ConstTree::Address(8)),
        raw_u8,
        O,
    );
    let bh_ptr = bh.op(
        FuncBuilder::ENTRY,
        OpKind::Cast {
            kind: mires_object::jir::semantic::CastKind::PtrToPtr,
            v: bh_raw,
            from: raw_u8,
            to: raw_hm,
        },
        raw_hm,
        O,
    );
    bh.effect(
        FuncBuilder::ENTRY,
        OpKind::Intrinsic {
            name: wvm_sym,
            args: vec![bh_ptr, bh_x],
            types: vec![hm_ty],
            fallback: None,
            track_caller: CallerLocation::None,
        },
        O,
    );
    bh.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(bh_ptr)));
    let fn_box_hook_wvm = bh.finish();

    // 3. `Box::new::<HashMap>` calling `mires_box_new` and transmuting `*mut HashMap -> Box<HashMap>`.
    let sig_box_new = mk_sig(vec![hm_ty], box_hm);
    let mut bn = FuncBuilder::new(r_box_new.item, sig_box_new.clone());
    let bn_x = bn.param(hm_ty, O);
    let bn_p = bn.op(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: r_box_new_hook.item,
                link_name: r_box_new_hook.link_name,
            },
            args: vec![bn_x],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Standard(StandardOperation::BoxNew),
        },
        raw_hm,
        O,
    );
    let bn_b = bn.op(
        FuncBuilder::ENTRY,
        OpKind::Cast {
            kind: mires_object::jir::semantic::CastKind::Transmute,
            v: bn_p,
            from: raw_hm,
            to: box_hm,
        },
        box_hm,
        O,
    );
    bn.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(bn_b)));
    let fn_box_new = bn.finish();

    // 4. `<Box<HashMap, Global> as Drop>::drop` casting `*mut HashMap -> *mut u8`.
    let (sig_box_drop, fn_box_drop) = mk_cast_fn(r_box_drop.item, raw_hm, raw_u8);

    let entry_sig = mk_sig(vec![raw_u8, raw_u32], unit);
    let mut eb = FuncBuilder::new(
        ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 1,
            },
            instantiation: 1,
        },
        entry_sig.clone(),
    );
    let p_u8 = eb.param(raw_u8, O);
    let _p_u32 = eb.param(raw_u32, O);
    let hm = eb.op(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: r_hm_new.item,
                link_name: r_hm_new.link_name,
            },
            args: vec![],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        },
        hm_ty,
        O,
    );
    let _hm_box = eb.op(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: r_box_new.item,
                link_name: r_box_new.link_name,
            },
            args: vec![hm],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        },
        box_hm,
        O,
    );
    let hm_ptr = eb.op(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: r_alloc_hm.item,
                link_name: r_alloc_hm.link_name,
            },
            args: vec![p_u8],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        },
        raw_hm,
        O,
    );
    let _drop_u8 = eb.op(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: r_box_drop.item,
                link_name: r_box_drop.link_name,
            },
            args: vec![hm_ptr],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        },
        raw_u8,
        O,
    );
    let _opt_bt_ptr = eb.op(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: r_alloc_opt_bt.item,
                link_name: r_alloc_opt_bt.link_name,
            },
            args: vec![p_u8],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        },
        raw_opt_bt,
        O,
    );
    let bt = eb.op(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: r_bt_new.item,
                link_name: r_bt_new.link_name,
            },
            args: vec![],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Standard(StandardOperation::BTreeMapNew),
        },
        bt_ty,
        O,
    );
    let bt_r = eb.op(
        FuncBuilder::ENTRY,
        OpKind::BorrowView {
            root: Root::Value(bt),
            path: vec![],
            mutable: true,
        },
        bt_mut,
        O,
    );
    let k0 = eb.op(
        FuncBuilder::ENTRY,
        OpKind::Const(ConstTree::Scalar {
            bits: 5,
            width: IntWidth::W32,
        }),
        u32_ty,
        O,
    );
    let ent = eb.op(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: r_bt_entry.item,
                link_name: r_bt_entry.link_name,
            },
            args: vec![bt_r, k0],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        },
        entry_ty,
        O,
    );
    let occ = eb.op(
        FuncBuilder::ENTRY,
        OpKind::Field {
            base: ent,
            variant: Some(1),
            field: 0,
        },
        occ_ty,
        O,
    );
    let _kv = eb.op(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: r_bt_rem_kv.item,
                link_name: r_bt_rem_kv.link_name,
            },
            args: vec![occ],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        },
        kv_ty,
        O,
    );
    eb.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
    let fn_entry = eb.finish();

    let base_items = || -> Vec<LinkItem> {
        vec![
            mk_item(
                "entry",
                1,
                &interns,
                BodySemantic::Ordinary,
                entry_sig.clone(),
                vec![
                    "hm_new",
                    "box_new_hm",
                    "alloc_elems_hm",
                    "box_drop_hm",
                    "alloc_elems_opt_bt",
                    "bt_new",
                    "bt_entry",
                    "bt_rem_kv",
                ],
                true,
            ),
            mk_item_with_path(
                &interns,
                ItemPathSpec {
                    name: "hm_new",
                    crate_id: std_crate,
                    id_hash: 301,
                    debug_path: p_hm_new,
                    path_id: id_hm_new,
                    semantic: BodySemantic::Ordinary,
                    sig: mk_sig(vec![], hm_ty),
                    refs: vec![],
                    root: false,
                },
            ),
            mk_item(
                "bt_new",
                302,
                &interns,
                BodySemantic::Standard(StandardOperation::BTreeMapNew),
                mk_sig(vec![], bt_ty),
                vec![],
                false,
            ),
            mk_item_with_path(
                &interns,
                ItemPathSpec {
                    name: "bt_entry",
                    crate_id: alloc_crate,
                    id_hash: 303,
                    debug_path: p_bt_entry,
                    path_id: id_bt_entry,
                    semantic: BodySemantic::Ordinary,
                    sig: mk_sig(vec![bt_mut, u32_ty], entry_ty),
                    refs: vec![],
                    root: false,
                },
            ),
            mk_item_with_path(
                &interns,
                ItemPathSpec {
                    name: "bt_rem_kv",
                    crate_id: alloc_crate,
                    id_hash: 304,
                    debug_path: p_bt_rem_kv,
                    path_id: id_bt_rem_kv,
                    semantic: BodySemantic::Ordinary,
                    sig: mk_sig(vec![occ_ty], kv_ty),
                    refs: vec![],
                    root: false,
                },
            ),
            mk_item_with_path(
                &interns,
                ItemPathSpec {
                    name: "alloc_elems_hm",
                    crate_id: alloc_crate,
                    id_hash: 305,
                    debug_path: p_alloc_hm,
                    path_id: id_alloc_hm,
                    semantic: BodySemantic::Ordinary,
                    sig: sig_alloc_hm.clone(),
                    refs: vec![],
                    root: false,
                },
            ),
            mk_item_with_path(
                &interns,
                ItemPathSpec {
                    name: "alloc_elems_opt_bt",
                    crate_id: alloc_crate,
                    id_hash: 306,
                    debug_path: p_alloc_opt_bt,
                    path_id: id_alloc_opt_bt,
                    semantic: BodySemantic::Ordinary,
                    sig: sig_alloc_opt_bt.clone(),
                    refs: vec![],
                    root: false,
                },
            ),
            mk_item_with_path(
                &interns,
                ItemPathSpec {
                    name: "mires_box_new_hm",
                    crate_id: alloc_crate,
                    id_hash: 307,
                    debug_path: p_box_new_hook,
                    path_id: id_box_new_hook,
                    semantic: BodySemantic::Standard(StandardOperation::BoxNew),
                    sig: sig_box_hook.clone(),
                    refs: vec![],
                    root: false,
                },
            ),
            mk_item_with_path(
                &interns,
                ItemPathSpec {
                    name: "box_new_hm",
                    crate_id: alloc_crate,
                    id_hash: 308,
                    debug_path: p_box_new,
                    path_id: id_box_new,
                    semantic: BodySemantic::Ordinary,
                    sig: sig_box_new.clone(),
                    refs: vec!["mires_box_new_hm"],
                    root: false,
                },
            ),
            mk_item_with_path(
                &interns,
                ItemPathSpec {
                    name: "box_drop_hm",
                    crate_id: alloc_crate,
                    id_hash: 309,
                    debug_path: p_box_drop,
                    path_id: id_box_drop,
                    semantic: BodySemantic::Ordinary,
                    sig: sig_box_drop.clone(),
                    refs: vec![],
                    root: false,
                },
            ),
        ]
    };

    let drop_glue = DropGlueIndex::default();
    let opts = Opts::default();
    let heap_blk = HeapPlan::default()
        .with_typed_heap_mode(crate::analysis::heap::TypedHeapMode::BlkRegistered)
        .with_raw_alloc_reach(crate::analysis::heap::RawAllocReach::General);

    let run_case = |extra: Option<(LinkItem, Func)>, heap: &HeapPlan| {
        let mut table = BTreeMap::new();
        let mut live = BTreeSet::new();
        for mut item in base_items() {
            if item.name.as_str() == "entry" {
                if let Some((ref adv, _)) = extra {
                    item.refs.insert(adv.name.clone());
                }
            }
            live.insert(item.name.clone());
            table.insert(item.name.clone(), item);
        }
        let mut funcs: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::new();
        funcs.insert(JsName::new("entry".to_owned()), Ok(fn_entry.clone()));
        funcs.insert(
            JsName::new("alloc_elems_hm".to_owned()),
            Ok(fn_alloc_hm.clone()),
        );
        funcs.insert(
            JsName::new("alloc_elems_opt_bt".to_owned()),
            Ok(fn_alloc_opt_bt.clone()),
        );
        funcs.insert(
            JsName::new("mires_box_new_hm".to_owned()),
            Ok(fn_box_hook_wvm.clone()),
        );
        funcs.insert(JsName::new("box_new_hm".to_owned()), Ok(fn_box_new.clone()));
        funcs.insert(
            JsName::new("box_drop_hm".to_owned()),
            Ok(fn_box_drop.clone()),
        );
        if let Some((adv_item, adv_fn)) = extra {
            live.insert(adv_item.name.clone());
            funcs.insert(adv_item.name.clone(), Ok(adv_fn));
            table.insert(adv_item.name.clone(), adv_item);
        }
        let cx = ReprCx {
            opts: &opts,
            heap,
            drop_glue: &drop_glue,
        };
        plan_and_commit(&table, &funcs, &live, &cx)
    };

    // Positive: Box<HashMap> + Vec<HashMap> (trait-qualified alloc_elems) + Option<BTreeMap> +
    // OccupiedEntry::remove_kv all commit under BlkRegistered.
    let pos = run_case(None, &heap_blk);
    assert!(
        pos.committed_native_types.contains(&hm_ty),
        "Box<HashMap> + alloc_elems<HashMap> must commit: {:?}",
        pos.block.decisions
    );
    assert!(
        pos.committed_native_types.contains(&bt_ty),
        "BTreeMap with alloc_elems<Option<BTreeMap>> + OccupiedEntry::remove_kv must commit: {:?}",
        pos.block.decisions
    );
    assert!(
        matches!(
            pos.map_inline_ops.get("bt_rem_kv"),
            Some(MapInlineOp::EntryAux {
                op: HashAuxOp::OccupiedRemoveEntry,
                ..
            })
        ),
        "BTreeMap OccupiedEntry::remove_kv must lower as OccupiedRemoveEntry: {:?}",
        pos.map_inline_ops
    );

    // Positive: pure cast-only `mires_box_new::<HashMap>` also passes `is_alloc_u8_container_ptr_cast`
    // even under `TypedHeapMode::Off` when the cast itself is audited directly.
    let mut cast_only_hook_fn = mk_cast_fn(r_box_new_hook.item, raw_u8, raw_hm).1;
    cast_only_hook_fn.sig = mk_sig(vec![raw_u8], raw_hm);
    {
        let mut table = BTreeMap::new();
        let mut live = BTreeSet::new();
        for item in base_items() {
            if item.name.as_str() == "mires_box_new_hm" {
                let mut hook = mk_item_with_path(
                    &interns,
                    ItemPathSpec {
                        name: "mires_box_new_hm",
                        crate_id: alloc_crate,
                        id_hash: 307,
                        debug_path: p_box_new_hook,
                        path_id: id_box_new_hook,
                        semantic: BodySemantic::Ordinary,
                        sig: mk_sig(vec![raw_u8], raw_hm),
                        refs: vec![],
                        root: false,
                    },
                );
                hook.crate_name = "app".to_owned();
                live.insert(hook.name.clone());
                table.insert(hook.name.clone(), hook);
                continue;
            }
            live.insert(item.name.clone());
            table.insert(item.name.clone(), item);
        }
        let mut funcs: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::new();
        funcs.insert(JsName::new("entry".to_owned()), Ok(fn_entry.clone()));
        funcs.insert(
            JsName::new("alloc_elems_hm".to_owned()),
            Ok(fn_alloc_hm.clone()),
        );
        funcs.insert(
            JsName::new("alloc_elems_opt_bt".to_owned()),
            Ok(fn_alloc_opt_bt.clone()),
        );
        funcs.insert(
            JsName::new("mires_box_new_hm".to_owned()),
            Ok(cast_only_hook_fn),
        );
        funcs.insert(JsName::new("box_new_hm".to_owned()), Ok(fn_box_new.clone()));
        funcs.insert(
            JsName::new("box_drop_hm".to_owned()),
            Ok(fn_box_drop.clone()),
        );
        let heap_off = HeapPlan::default();
        let cx = ReprCx {
            opts: &opts,
            heap: &heap_off,
            drop_glue: &drop_glue,
        };
        let out_off = plan_and_commit(&table, &funcs, &live, &cx);
        assert!(
            out_off.committed_native_types.contains(&hm_ty),
            "mires_box_new *mut u8 -> *mut HashMap cast must pass is_alloc_u8_container_ptr_cast: {:?}",
            out_off.block.decisions
        );
    }

    // Adversarial 1: user function casting `*mut u8 -> *mut HashMap` must fail closed.
    let (sig_adv_hm, fn_adv_hm) = mk_cast_fn(r_adv.item, raw_u8, raw_hm);
    let adv_user = mk_item_with_path(
        &interns,
        ItemPathSpec {
            name: "adv_cast",
            crate_id: 1,
            id_hash: 310,
            debug_path: p_user_cast,
            path_id: id_user_cast,
            semantic: BodySemantic::Ordinary,
            sig: sig_adv_hm.clone(),
            refs: vec![],
            root: false,
        },
    );
    let out_user = run_case(Some((adv_user, fn_adv_hm.clone())), &heap_blk);
    assert!(
        !out_user.committed_native_types.contains(&hm_ty),
        "user *mut u8 -> *mut HashMap cast must disqualify HashMap"
    );

    // Adversarial 2: user trait impl for `alloc::alloc::Global` must fail closed.
    let adv_trait = mk_item_with_path(
        &interns,
        ItemPathSpec {
            name: "adv_cast",
            crate_id: 1,
            id_hash: 310,
            debug_path: p_evil_trait,
            path_id: id_evil_trait,
            semantic: BodySemantic::Ordinary,
            sig: sig_adv_hm,
            refs: vec![],
            root: false,
        },
    );
    let out_trait = run_case(Some((adv_trait, fn_adv_hm)), &heap_blk);
    assert!(
        !out_trait.committed_native_types.contains(&hm_ty),
        "<alloc::alloc::Global as app::EvilAlloc>::cast must disqualify HashMap"
    );

    // Adversarial 3: map-internal `btree::node` raw byte cast must fail closed.
    let (sig_adv_bt, fn_adv_bt) = mk_cast_fn(r_adv.item, raw_u8, raw_opt_bt);
    let adv_node = mk_item_with_path(
        &interns,
        ItemPathSpec {
            name: "adv_cast",
            crate_id: alloc_crate,
            id_hash: 310,
            debug_path: p_btree_node_cast,
            path_id: id_btree_node_cast,
            semantic: BodySemantic::Ordinary,
            sig: sig_adv_bt,
            refs: vec![],
            root: false,
        },
    );
    let out_node = run_case(Some((adv_node, fn_adv_bt)), &heap_blk);
    assert!(
        !out_node.committed_native_types.contains(&bt_ty),
        "btree::node raw byte cast must disqualify BTreeMap"
    );

    // Adversarial 4: non-u8 punning cast (`*mut u32 -> *mut HashMap`) even inside `alloc_elems`
    // must fail closed.
    let (sig_adv_pun, fn_adv_pun) = mk_cast_fn(r_adv.item, raw_u32, raw_hm);
    let adv_pun = mk_item_with_path(
        &interns,
        ItemPathSpec {
            name: "adv_cast",
            crate_id: alloc_crate,
            id_hash: 310,
            debug_path: p_alloc_hm,
            path_id: id_alloc_hm,
            semantic: BodySemantic::Ordinary,
            sig: sig_adv_pun,
            refs: vec![],
            root: false,
        },
    );
    let out_pun = run_case(Some((adv_pun, fn_adv_pun)), &heap_blk);
    assert!(
        !out_pun.committed_native_types.contains(&hm_ty),
        "non-u8 *mut u32 -> *mut HashMap cast in alloc_elems must disqualify HashMap"
    );

    // Adversarial 5: casting `*mut u8 -> *mut OccupiedEntry` (active aux iterator/entry) even
    // inside `alloc_elems` must fail closed.
    let (sig_adv_iter, fn_adv_iter) = mk_cast_fn(r_adv.item, raw_u8, raw_occ);
    let adv_iter = mk_item_with_path(
        &interns,
        ItemPathSpec {
            name: "adv_cast",
            crate_id: alloc_crate,
            id_hash: 310,
            debug_path: p_alloc_opt_bt,
            path_id: id_alloc_opt_bt,
            semantic: BodySemantic::Ordinary,
            sig: sig_adv_iter,
            refs: vec![],
            root: false,
        },
    );
    let out_iter = run_case(Some((adv_iter, fn_adv_iter)), &heap_blk);
    assert!(
        !out_iter.committed_native_types.contains(&bt_ty),
        "*mut u8 -> *mut OccupiedEntry cast in alloc_elems must disqualify BTreeMap"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "eight-case positive and adversarial audit fixture for null-check ptr casts, alloc_elems NonNull casts, and identity [Proj::Deref] RawViews"
)]
fn null_check_ptr_cast_alloc_elems_non_null_and_identity_raw_view_audit() {
    #[derive(Clone, Copy, Debug)]
    enum Case {
        Valid,
        NullCheckCompareAgainstOne,
        NullCheckAddrEscapes,
        NonIdentityRawViewEmptyPath,
        NonIdentityRawViewFieldPath,
        IdentityRawViewEscapes,
        IdentityRawViewBytePuns,
        IdentityRawViewOnDirectMap,
    }

    const O: OriginId = OriginId(0);
    let mut interns = Interns::default();
    let unit = TypeId(1);
    let u32_ty = TypeId(2);
    let u8_ty = TypeId(3);
    let bool_ty = TypeId(4);
    let raw_u8 = TypeId(5);
    let rs_ty = TypeId(6);
    let hm_ty = TypeId(7);
    let raw_hm = TypeId(8);
    let nn_hm = TypeId(9);
    let ref_hm = TypeId(10);
    let wrap_ty = TypeId(11);
    let ref_wrap = TypeId(12);
    let raw_wrap = TypeId(13);
    let nn_wrap = TypeId(14);

    let std_crate = 4u64;
    let alloc_crate = 5u64;
    let rs_name = interns.intern_str("RandomState");
    let hm_name = interns.intern_str("HashMap");
    let nn_name = interns.intern_str("NonNull");
    let wrap_name = interns.intern_str("ArcInner");
    let f_ptr = interns.intern_str("pointer");
    let f_data = interns.intern_str("data");
    let f_strong = interns.intern_str("strong");

    interns
        .types
        .insert(mk_desc(1, TypeKind::Tuple(vec![]), 0, false));
    interns.types.insert(mk_desc(
        2,
        TypeKind::Integer {
            signed: false,
            width: mires_object::jir::types::IntWidth::W32,
        },
        4,
        false,
    ));
    let mut u8_d = mk_desc(
        3,
        TypeKind::Integer {
            signed: false,
            width: mires_object::jir::types::IntWidth::W8,
        },
        1,
        false,
    );
    u8_d.js.byte_element = true;
    interns.types.insert(u8_d);
    interns.types.insert(mk_desc(4, TypeKind::Bool, 1, false));
    interns.types.insert(mk_desc(
        5,
        TypeKind::RawPointer {
            mutable: true,
            pointee: u8_ty,
        },
        4,
        false,
    ));
    interns.types.insert(mk_desc(
        6,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: std_crate,
                local_hash: 6,
            },
            args: vec![],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: rs_name,
                fields: IndexVec::new(),
                meta: StructMeta::default(),
            },
        },
        16,
        false,
    ));
    let mut hm_d = mk_desc(
        7,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: std_crate,
                local_hash: 7,
            },
            args: vec![u32_ty, u32_ty, rs_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: hm_name,
                fields: IndexVec::new(),
                meta: StructMeta {
                    boundary_kind: StructBoundaryKind::StdHashMap,
                    ..StructMeta::default()
                },
            },
        },
        24,
        true,
    );
    hm_d.layout = LayoutFacts::sized(24, std::num::NonZeroU64::new(8).unwrap());
    interns.types.insert(hm_d);
    interns.types.insert(mk_desc(
        8,
        TypeKind::RawPointer {
            mutable: true,
            pointee: hm_ty,
        },
        4,
        false,
    ));
    let mut nn_hm_d = mk_desc(
        9,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: alloc_crate,
                local_hash: 9,
            },
            args: vec![hm_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: nn_name,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Name(f_ptr),
                    ty: raw_hm,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
        },
        4,
        false,
    );
    nn_hm_d.js.peeled = raw_hm;
    nn_hm_d.js.transparent = Some(mires_object::jir::types::TransparentField {
        field: FieldIdx(0),
        ty: raw_hm,
    });
    interns.types.insert(nn_hm_d);
    let _ = mk_ref(&mut interns, 10, hm_ty, true);
    interns.types.insert(mk_desc(
        11,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: alloc_crate,
                local_hash: 11,
            },
            args: vec![hm_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: wrap_name,
                fields: IndexVec::from(vec![
                    FieldDescriptor {
                        key: FieldKey::Name(f_data),
                        ty: hm_ty,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: FieldKey::Name(f_strong),
                        ty: u32_ty,
                        offset: 24,
                    },
                ]),
                meta: StructMeta::default(),
            },
        },
        32,
        true,
    ));
    let _ = mk_ref(&mut interns, 12, wrap_ty, true);
    interns.types.insert(mk_desc(
        13,
        TypeKind::RawPointer {
            mutable: true,
            pointee: wrap_ty,
        },
        4,
        false,
    ));
    let mut nn_wrap_d = mk_desc(
        14,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: alloc_crate,
                local_hash: 14,
            },
            args: vec![wrap_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: nn_name,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Name(f_ptr),
                    ty: raw_wrap,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
        },
        4,
        false,
    );
    nn_wrap_d.js.peeled = raw_wrap;
    nn_wrap_d.js.transparent = Some(mires_object::jir::types::TransparentField {
        field: FieldIdx(0),
        ty: raw_wrap,
    });
    interns.types.insert(nn_wrap_d);

    let mk_dref = |interns: &mut Interns, crate_id: u64, name: &str, h: u64| {
        mires_object::jir::semantic::DirectItemRef {
            item: ItemId {
                definition: DefinitionId {
                    crate_id,
                    local_hash: h,
                },
                instantiation: u128::from(h),
            },
            link_name: interns.intern_str(name),
        }
    };

    let p_hm_new = "std::collections::hash::map::HashMap::new";
    let p_alloc_hm = "<alloc::alloc::Global as alloc::alloc::ManagedAlloc<HashMap>>::alloc_elems";
    let p_arc_new = "alloc::sync::Arc::new";
    let p_probe = "app::probe";
    let id_hm_new = interns.intern_str(p_hm_new);
    let id_alloc_hm = interns.intern_str(p_alloc_hm);
    let id_arc_new = interns.intern_str(p_arc_new);
    let id_probe = interns.intern_str(p_probe);

    let r_hm_new = mk_dref(&mut interns, std_crate, "hm_new", 401);
    let r_alloc_hm = mk_dref(&mut interns, alloc_crate, "alloc_elems_hm", 402);
    let r_arc_new = mk_dref(&mut interns, alloc_crate, "arc_new_wrap", 403);
    let r_probe = mk_dref(&mut interns, 1, "probe", 404);

    // `alloc_elems::<HashMap>`: casts `*mut u8 -> *mut HashMap`, null-checks
    // `Transmute(*mut HashMap -> usize) == 0`, and casts `*mut HashMap -> NonNull<HashMap>`.
    let sig_alloc_hm = mk_sig(vec![raw_u8], nn_hm);
    let mut ab = FuncBuilder::new(r_alloc_hm.item, sig_alloc_hm.clone());
    let ap_u8 = ab.param(raw_u8, O);
    let ap = ab.op(
        FuncBuilder::ENTRY,
        OpKind::Cast {
            kind: CastKind::PtrToPtr,
            v: ap_u8,
            from: raw_u8,
            to: raw_hm,
        },
        raw_hm,
        O,
    );
    let a_addr = ab.op(
        FuncBuilder::ENTRY,
        OpKind::Cast {
            kind: CastKind::Transmute,
            v: ap,
            from: raw_hm,
            to: u32_ty,
        },
        u32_ty,
        O,
    );
    let a_zero = ab.op(
        FuncBuilder::ENTRY,
        OpKind::Const(ConstTree::Scalar {
            bits: 0,
            width: IntWidth::W32,
        }),
        u32_ty,
        O,
    );
    let _a_is_null = ab.op(
        FuncBuilder::ENTRY,
        OpKind::Binary {
            op: BinaryOp::Eq,
            l: a_addr,
            r: a_zero,
            ty: u32_ty,
        },
        bool_ty,
        O,
    );
    let a_nn = ab.op(
        FuncBuilder::ENTRY,
        OpKind::Cast {
            kind: CastKind::Transmute,
            v: ap,
            from: raw_hm,
            to: nn_hm,
        },
        nn_hm,
        O,
    );
    ab.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(a_nn)));
    let fn_alloc_hm = ab.finish();

    // `Arc::new`-shaped helper on `ArcInner<HashMap>`: identity `[Proj::Deref]` `RawView`
    // feeding ONLY null-check `Transmute -> usize == 0` and `Transmute -> NonNull<ArcInner>`,
    // plus `PointerExposeProvenance(*mut ArcInner -> usize) != 0`.
    let sig_arc_new = mk_sig(vec![ref_wrap], nn_wrap);
    let mut arc_b = FuncBuilder::new(r_arc_new.item, sig_arc_new.clone());
    let arc_r = arc_b.param(ref_wrap, O);
    let arc_raw = arc_b.op(
        FuncBuilder::ENTRY,
        OpKind::RawView {
            root: Root::Value(arc_r),
            path: vec![Proj::Deref],
            mutable: true,
        },
        raw_wrap,
        O,
    );
    let arc_addr = arc_b.op(
        FuncBuilder::ENTRY,
        OpKind::Cast {
            kind: CastKind::Transmute,
            v: arc_raw,
            from: raw_wrap,
            to: u32_ty,
        },
        u32_ty,
        O,
    );
    let arc_zero = arc_b.op(
        FuncBuilder::ENTRY,
        OpKind::Const(ConstTree::Scalar {
            bits: 0,
            width: IntWidth::W32,
        }),
        u32_ty,
        O,
    );
    let _arc_is_null = arc_b.op(
        FuncBuilder::ENTRY,
        OpKind::Binary {
            op: BinaryOp::Eq,
            l: arc_addr,
            r: arc_zero,
            ty: u32_ty,
        },
        bool_ty,
        O,
    );
    let arc_nn = arc_b.op(
        FuncBuilder::ENTRY,
        OpKind::Cast {
            kind: CastKind::Transmute,
            v: arc_raw,
            from: raw_wrap,
            to: nn_wrap,
        },
        nn_wrap,
        O,
    );
    let arc_exp = arc_b.op(
        FuncBuilder::ENTRY,
        OpKind::Cast {
            kind: CastKind::PointerExposeProvenance,
            v: arc_nn,
            from: nn_wrap,
            to: u32_ty,
        },
        u32_ty,
        O,
    );
    let _arc_non_null = arc_b.op(
        FuncBuilder::ENTRY,
        OpKind::Binary {
            op: BinaryOp::Ne,
            l: arc_exp,
            r: arc_zero,
            ty: u32_ty,
        },
        bool_ty,
        O,
    );
    arc_b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(arc_nn)));
    let fn_arc_new = arc_b.finish();

    let run = |case: Case| -> ReprOutcome {
        let entry_sig = mk_sig(vec![raw_u8], unit);
        let mut eb = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 1,
                },
                instantiation: 1,
            },
            entry_sig.clone(),
        );
        let p_raw_u8 = eb.param(raw_u8, O);
        let hm = eb.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: r_hm_new.item,
                    link_name: r_hm_new.link_name,
                },
                args: vec![],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            hm_ty,
            O,
        );
        let one = eb.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            u32_ty,
            O,
        );
        let wrap = eb.op(
            FuncBuilder::ENTRY,
            OpKind::Aggregate {
                ty: wrap_ty,
                variant: 0,
                active_field: None,
                fields: vec![hm, one],
            },
            wrap_ty,
            O,
        );
        let wrap_ref = eb.op(
            FuncBuilder::ENTRY,
            OpKind::BorrowView {
                root: Root::Value(wrap),
                path: vec![],
                mutable: true,
            },
            ref_wrap,
            O,
        );
        let _nn_hm = eb.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: r_alloc_hm.item,
                    link_name: r_alloc_hm.link_name,
                },
                args: vec![p_raw_u8],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            nn_hm,
            O,
        );
        let _nn_wrap = eb.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: r_arc_new.item,
                    link_name: r_arc_new.link_name,
                },
                args: vec![wrap_ref],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            nn_wrap,
            O,
        );

        let mut entry_refs = vec!["hm_new", "alloc_elems_hm", "arc_new_wrap"];
        let extra: Option<(Signature, Func)> = match case {
            Case::Valid => None,
            Case::NullCheckCompareAgainstOne => {
                let sig = mk_sig(vec![ref_wrap], bool_ty);
                let mut pb = FuncBuilder::new(r_probe.item, sig.clone());
                let r = pb.param(ref_wrap, O);
                let addr = pb.op(
                    FuncBuilder::ENTRY,
                    OpKind::Cast {
                        kind: CastKind::Transmute,
                        v: r,
                        from: ref_wrap,
                        to: u32_ty,
                    },
                    u32_ty,
                    O,
                );
                let c1 = pb.op(
                    FuncBuilder::ENTRY,
                    OpKind::Const(ConstTree::Scalar {
                        bits: 1,
                        width: IntWidth::W32,
                    }),
                    u32_ty,
                    O,
                );
                let cmp = pb.op(
                    FuncBuilder::ENTRY,
                    OpKind::Binary {
                        op: BinaryOp::Eq,
                        l: addr,
                        r: c1,
                        ty: u32_ty,
                    },
                    bool_ty,
                    O,
                );
                pb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(cmp)));
                Some((sig, pb.finish()))
            }
            Case::NullCheckAddrEscapes => {
                let sig = mk_sig(vec![ref_wrap], u32_ty);
                let mut pb = FuncBuilder::new(r_probe.item, sig.clone());
                let r = pb.param(ref_wrap, O);
                let addr = pb.op(
                    FuncBuilder::ENTRY,
                    OpKind::Cast {
                        kind: CastKind::Transmute,
                        v: r,
                        from: ref_wrap,
                        to: u32_ty,
                    },
                    u32_ty,
                    O,
                );
                pb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(addr)));
                Some((sig, pb.finish()))
            }
            Case::NonIdentityRawViewEmptyPath => {
                let sig = mk_sig(vec![wrap_ty], nn_wrap);
                let mut pb = FuncBuilder::new(r_probe.item, sig.clone());
                let w = pb.param(wrap_ty, O);
                let raw = pb.op(
                    FuncBuilder::ENTRY,
                    OpKind::RawView {
                        root: Root::Value(w),
                        path: vec![],
                        mutable: true,
                    },
                    raw_wrap,
                    O,
                );
                let nn = pb.op(
                    FuncBuilder::ENTRY,
                    OpKind::Cast {
                        kind: CastKind::Transmute,
                        v: raw,
                        from: raw_wrap,
                        to: nn_wrap,
                    },
                    nn_wrap,
                    O,
                );
                pb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(nn)));
                Some((sig, pb.finish()))
            }
            Case::NonIdentityRawViewFieldPath => {
                let sig = mk_sig(vec![ref_wrap], nn_hm);
                let mut pb = FuncBuilder::new(r_probe.item, sig.clone());
                let r = pb.param(ref_wrap, O);
                let raw = pb.op(
                    FuncBuilder::ENTRY,
                    OpKind::RawView {
                        root: Root::Value(r),
                        path: vec![
                            Proj::Deref,
                            Proj::Field {
                                field: 0,
                                ty: hm_ty,
                            },
                        ],
                        mutable: true,
                    },
                    raw_hm,
                    O,
                );
                let nn = pb.op(
                    FuncBuilder::ENTRY,
                    OpKind::Cast {
                        kind: CastKind::Transmute,
                        v: raw,
                        from: raw_hm,
                        to: nn_hm,
                    },
                    nn_hm,
                    O,
                );
                pb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(nn)));
                Some((sig, pb.finish()))
            }
            Case::IdentityRawViewEscapes => {
                let sig = mk_sig(vec![ref_wrap], raw_wrap);
                let mut pb = FuncBuilder::new(r_probe.item, sig.clone());
                let r = pb.param(ref_wrap, O);
                let raw = pb.op(
                    FuncBuilder::ENTRY,
                    OpKind::RawView {
                        root: Root::Value(r),
                        path: vec![Proj::Deref],
                        mutable: true,
                    },
                    raw_wrap,
                    O,
                );
                pb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(raw)));
                Some((sig, pb.finish()))
            }
            Case::IdentityRawViewBytePuns => {
                let sig = mk_sig(vec![ref_wrap], raw_u8);
                let mut pb = FuncBuilder::new(r_probe.item, sig.clone());
                let r = pb.param(ref_wrap, O);
                let raw = pb.op(
                    FuncBuilder::ENTRY,
                    OpKind::RawView {
                        root: Root::Value(r),
                        path: vec![Proj::Deref],
                        mutable: true,
                    },
                    raw_wrap,
                    O,
                );
                let bytes = pb.op(
                    FuncBuilder::ENTRY,
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: raw,
                        from: raw_wrap,
                        to: raw_u8,
                    },
                    raw_u8,
                    O,
                );
                pb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(bytes)));
                Some((sig, pb.finish()))
            }
            Case::IdentityRawViewOnDirectMap => {
                let sig = mk_sig(vec![ref_hm], nn_hm);
                let mut pb = FuncBuilder::new(r_probe.item, sig.clone());
                let r = pb.param(ref_hm, O);
                let raw = pb.op(
                    FuncBuilder::ENTRY,
                    OpKind::RawView {
                        root: Root::Value(r),
                        path: vec![Proj::Deref],
                        mutable: true,
                    },
                    raw_hm,
                    O,
                );
                let nn = pb.op(
                    FuncBuilder::ENTRY,
                    OpKind::Cast {
                        kind: CastKind::Transmute,
                        v: raw,
                        from: raw_hm,
                        to: nn_hm,
                    },
                    nn_hm,
                    O,
                );
                pb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(nn)));
                Some((sig, pb.finish()))
            }
        };

        if extra.is_some() {
            entry_refs.push("probe");
        }
        eb.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
        let fn_entry = eb.finish();

        let mut table = BTreeMap::new();
        let mut live = BTreeSet::new();
        let mut funcs: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::new();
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
            mk_item_with_path(
                &interns,
                ItemPathSpec {
                    name: "hm_new",
                    crate_id: std_crate,
                    id_hash: 401,
                    debug_path: p_hm_new,
                    path_id: id_hm_new,
                    semantic: BodySemantic::Ordinary,
                    sig: mk_sig(vec![], hm_ty),
                    refs: vec![],
                    root: false,
                },
            ),
            mk_item_with_path(
                &interns,
                ItemPathSpec {
                    name: "alloc_elems_hm",
                    crate_id: alloc_crate,
                    id_hash: 402,
                    debug_path: p_alloc_hm,
                    path_id: id_alloc_hm,
                    semantic: BodySemantic::Ordinary,
                    sig: sig_alloc_hm.clone(),
                    refs: vec![],
                    root: false,
                },
            ),
            mk_item_with_path(
                &interns,
                ItemPathSpec {
                    name: "arc_new_wrap",
                    crate_id: alloc_crate,
                    id_hash: 403,
                    debug_path: p_arc_new,
                    path_id: id_arc_new,
                    semantic: BodySemantic::Ordinary,
                    sig: sig_arc_new.clone(),
                    refs: vec![],
                    root: false,
                },
            ),
        ];
        for item in items {
            live.insert(item.name.clone());
            table.insert(item.name.clone(), item);
        }
        funcs.insert(JsName::new("entry".to_owned()), Ok(fn_entry));
        funcs.insert(
            JsName::new("alloc_elems_hm".to_owned()),
            Ok(fn_alloc_hm.clone()),
        );
        funcs.insert(
            JsName::new("arc_new_wrap".to_owned()),
            Ok(fn_arc_new.clone()),
        );
        if let Some((sig, f)) = extra {
            let probe_item = mk_item_with_path(
                &interns,
                ItemPathSpec {
                    name: "probe",
                    crate_id: 1,
                    id_hash: 404,
                    debug_path: p_probe,
                    path_id: id_probe,
                    semantic: BodySemantic::Ordinary,
                    sig,
                    refs: vec![],
                    root: false,
                },
            );
            live.insert(probe_item.name.clone());
            table.insert(probe_item.name.clone(), probe_item);
            funcs.insert(JsName::new("probe".to_owned()), Ok(f));
        }

        let drop_glue = DropGlueIndex::default();
        let opts = Opts::default();
        let heap = HeapPlan::default()
            .with_typed_heap_mode(crate::analysis::heap::TypedHeapMode::BlkRegistered)
            .with_raw_alloc_reach(crate::analysis::heap::RawAllocReach::General);
        let cx = ReprCx {
            opts: &opts,
            heap: &heap,
            drop_glue: &drop_glue,
        };
        plan_and_commit(&table, &funcs, &live, &cx)
    };

    let ok = run(Case::Valid);
    assert!(
        ok.committed_native_types.contains(&hm_ty),
        "pure null-check ptr casts, alloc_elems *mut T -> NonNull<T>, and identity [Proj::Deref] RawView -> NonNull<ArcInner<T>> must allow HashMap to commit: {:?}",
        ok.block.decisions
    );

    for bad in [
        Case::NullCheckCompareAgainstOne,
        Case::NullCheckAddrEscapes,
        Case::NonIdentityRawViewEmptyPath,
        Case::NonIdentityRawViewFieldPath,
        Case::IdentityRawViewEscapes,
        Case::IdentityRawViewBytePuns,
        Case::IdentityRawViewOnDirectMap,
    ] {
        let out = run(bad);
        assert!(
            !out.committed_native_types.contains(&hm_ty),
            "adversarial case {bad:?} MUST disqualify HashMap"
        );
    }
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies constant-folded dead branch casts, map-free sibling-field RawView, and container ptr_offset_from with fail-closed adversarial cases"
)]
fn native_map_dead_branch_cast_map_free_field_raw_view_and_ptr_offset_from() {
    #[derive(Clone, Copy, Debug)]
    enum Case {
        /// Dead constant-false ZST branch with `Transmute(usize -> *mut Wrap)`,
        /// sibling-field `RawView` through `RcInner -> Cell<u32> -> UnsafeCell<u32>`, and
        /// `ptr_offset_from_unsigned` on `*const Wrap` all allow `HashMap` to commit.
        ValidAllThree,
        /// Same ZST branch gated on `Const(true)` (live!) -> MUST fail closed.
        LiveZstBranchCastDisqualifies,
        /// `RawView` projecting to a scalar field of a `Union` sharing storage with `Wrap`
        /// -> MUST fail closed.
        UnionSiblingFieldRawViewDisqualifies,
        /// `RawView` projecting into a field of `HashMap` itself -> MUST fail closed.
        DirectMapFieldRawViewDisqualifies,
        /// `RawView` projecting to a sibling field whose type contains `HashMap` -> MUST fail closed.
        MapContainingSiblingFieldRawViewDisqualifies,
        /// `ptr_offset_from_unsigned` on `*const HashMap` directly -> MUST fail closed.
        DirectMapPtrOffsetFromDisqualifies,
    }

    let mut interns = Interns::new();
    let unit = TypeId(1);
    let bool_ty = TypeId(2);
    let u32_ty = TypeId(3);
    let rs_ty = TypeId(4);
    let hm_ty = TypeId(5);
    let raw_hm = TypeId(6);
    let uc_u32 = TypeId(7);
    let cell_u32 = TypeId(8);
    let raw_uc_u32 = TypeId(9);
    let rc_inner_ty = TypeId(10);
    let raw_rc_inner = TypeId(11);
    let union_ty = TypeId(12);
    let raw_union = TypeId(13);
    let raw_u32 = TypeId(14);
    let outer_ty = TypeId(15);
    let raw_outer = TypeId(16);

    let std_crate = 10u64;
    let alloc_crate = 11u64;
    let core_crate = 12u64;

    let rs_name = interns.intern_str("RandomState");
    let hm_name = interns.intern_str("HashMap");
    let uc_name = interns.intern_str("UnsafeCell");
    let cell_name = interns.intern_str("Cell");
    let rc_inner_name = interns.intern_str("RcInner");
    let union_name = interns.intern_str("BadUnion");
    let outer_name = interns.intern_str("Outer");
    let f_value = interns.intern_str("value");
    let f_strong = interns.intern_str("strong");
    let f_weak = interns.intern_str("weak");
    let f_data = interns.intern_str("data");
    let f_len = interns.intern_str("len");
    let f_flag = interns.intern_str("flag");
    let f_wrap = interns.intern_str("wrap");

    interns
        .types
        .insert(mk_desc(1, TypeKind::Tuple(vec![]), 0, false));
    interns.types.insert(mk_desc(2, TypeKind::Bool, 1, false));
    interns.types.insert(mk_desc(
        3,
        TypeKind::Integer {
            signed: false,
            width: mires_object::jir::types::IntWidth::W32,
        },
        4,
        false,
    ));
    interns.types.insert(mk_desc(
        4,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: std_crate,
                local_hash: 4,
            },
            args: vec![],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: rs_name,
                fields: IndexVec::new(),
                meta: StructMeta::default(),
            },
        },
        16,
        false,
    ));
    let mut hm_d = mk_desc(
        5,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: std_crate,
                local_hash: 5,
            },
            args: vec![u32_ty, u32_ty, rs_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: hm_name,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Name(f_len),
                    ty: u32_ty,
                    offset: 0,
                }]),
                meta: StructMeta {
                    boundary_kind: StructBoundaryKind::StdHashMap,
                    ..StructMeta::default()
                },
            },
        },
        24,
        true,
    );
    hm_d.layout = LayoutFacts::sized(24, std::num::NonZeroU64::new(8).unwrap());
    interns.types.insert(hm_d);
    interns.types.insert(mk_desc(
        6,
        TypeKind::RawPointer {
            mutable: false,
            pointee: hm_ty,
        },
        4,
        false,
    ));
    let mut uc_d = mk_desc(
        7,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: core_crate,
                local_hash: 7,
            },
            args: vec![u32_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: uc_name,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Name(f_value),
                    ty: u32_ty,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
        },
        4,
        false,
    );
    uc_d.js.peeled = u32_ty;
    uc_d.js.transparent = Some(mires_object::jir::types::TransparentField {
        field: FieldIdx(0),
        ty: u32_ty,
    });
    interns.types.insert(uc_d);
    let mut cell_d = mk_desc(
        8,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: core_crate,
                local_hash: 8,
            },
            args: vec![u32_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: cell_name,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Name(f_value),
                    ty: uc_u32,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
        },
        4,
        false,
    );
    cell_d.js.peeled = u32_ty;
    cell_d.js.transparent = Some(mires_object::jir::types::TransparentField {
        field: FieldIdx(0),
        ty: uc_u32,
    });
    interns.types.insert(cell_d);
    interns.types.insert(mk_desc(
        9,
        TypeKind::RawPointer {
            mutable: false,
            pointee: uc_u32,
        },
        4,
        false,
    ));
    interns.types.insert(mk_desc(
        10,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: alloc_crate,
                local_hash: 10,
            },
            args: vec![hm_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: rc_inner_name,
                fields: IndexVec::from(vec![
                    FieldDescriptor {
                        key: FieldKey::Name(f_strong),
                        ty: cell_u32,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: FieldKey::Name(f_weak),
                        ty: cell_u32,
                        offset: 4,
                    },
                    FieldDescriptor {
                        key: FieldKey::Name(f_data),
                        ty: hm_ty,
                        offset: 8,
                    },
                ]),
                meta: StructMeta::default(),
            },
        },
        32,
        true,
    ));
    interns.types.insert(mk_desc(
        11,
        TypeKind::RawPointer {
            mutable: false,
            pointee: rc_inner_ty,
        },
        4,
        false,
    ));
    interns.types.insert(mk_desc(
        12,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 12,
            },
            args: vec![hm_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Union {
                name: union_name,
                fields: IndexVec::from(vec![
                    FieldDescriptor {
                        key: FieldKey::Name(f_flag),
                        ty: u32_ty,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: FieldKey::Name(f_data),
                        ty: hm_ty,
                        offset: 0,
                    },
                ]),
                opaque: false,
            },
        },
        24,
        true,
    ));
    interns.types.insert(mk_desc(
        13,
        TypeKind::RawPointer {
            mutable: false,
            pointee: union_ty,
        },
        4,
        false,
    ));
    interns.types.insert(mk_desc(
        14,
        TypeKind::RawPointer {
            mutable: false,
            pointee: u32_ty,
        },
        4,
        false,
    ));
    interns.types.insert(mk_desc(
        15,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 15,
            },
            args: vec![hm_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: outer_name,
                fields: IndexVec::from(vec![
                    FieldDescriptor {
                        key: FieldKey::Name(f_wrap),
                        ty: rc_inner_ty,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: FieldKey::Name(f_flag),
                        ty: u32_ty,
                        offset: 32,
                    },
                ]),
                meta: StructMeta::default(),
            },
        },
        40,
        true,
    ));
    interns.types.insert(mk_desc(
        16,
        TypeKind::RawPointer {
            mutable: false,
            pointee: outer_ty,
        },
        4,
        false,
    ));

    let intr_offset_from_unsigned = interns.intern_str("ptr_offset_from_unsigned");
    let p_hm_new = "std::collections::hash::map::HashMap::new";
    let p_probe = "app::probe";
    let id_hm_new = interns.intern_str(p_hm_new);
    let id_probe = interns.intern_str(p_probe);

    let r_hm_new = mires_object::jir::semantic::DirectItemRef {
        item: ItemId {
            definition: DefinitionId {
                crate_id: std_crate,
                local_hash: 501,
            },
            instantiation: 501,
        },
        link_name: interns.intern_str("hm_new"),
    };
    let r_probe = mires_object::jir::semantic::DirectItemRef {
        item: ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 502,
            },
            instantiation: 502,
        },
        link_name: interns.intern_str("probe"),
    };

    let run = |case: Case| -> ReprOutcome {
        let entry_sig = mk_sig(vec![], unit);
        let mut eb = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 1,
                },
                instantiation: 1,
            },
            entry_sig.clone(),
        );
        let _hm = eb.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: r_hm_new.item,
                    link_name: r_hm_new.link_name,
                },
                args: vec![],
                semantic: CallSemantic::Ordinary,
                track_caller: CallerLocation::None,
            },
            hm_ty,
            O,
        );
        eb.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
        let fn_entry = eb.finish();

        let (probe_sig, probe_fn) = match case {
            Case::ValidAllThree | Case::LiveZstBranchCastDisqualifies => {
                let sig = mk_sig(vec![raw_rc_inner, raw_rc_inner], u32_ty);
                let mut pb = FuncBuilder::new(r_probe.item, sig.clone());
                let p0 = pb.param(raw_rc_inner, O);
                let p1 = pb.param(raw_rc_inner, O);
                let cond = pb.op(
                    FuncBuilder::ENTRY,
                    OpKind::Const(ConstTree::Scalar {
                        bits: u128::from(matches!(case, Case::LiveZstBranchCastDisqualifies)),
                        width: IntWidth::W8,
                    }),
                    bool_ty,
                    O,
                );
                let dead_bb = pb.block();
                let live_bb = pb.block();
                pb.terminate(
                    FuncBuilder::ENTRY,
                    RTerm::Switch {
                        scrut: cond,
                        scrut_ty: bool_ty,
                        cases: vec![mires_jir_ssa::repr::SwitchCase::bare(0, live_bb)],
                        default: mires_jir_ssa::repr::BlockTarget::bare(dead_bb),
                    },
                );
                let align = pb.op(
                    dead_bb,
                    OpKind::Const(ConstTree::Scalar {
                        bits: 8,
                        width: IntWidth::W32,
                    }),
                    u32_ty,
                    O,
                );
                let _dangling = pb.op(
                    dead_bb,
                    OpKind::Cast {
                        kind: CastKind::Transmute,
                        v: align,
                        from: u32_ty,
                        to: raw_rc_inner,
                    },
                    raw_rc_inner,
                    O,
                );
                pb.terminate(
                    dead_bb,
                    RTerm::Goto(mires_jir_ssa::repr::BlockTarget::bare(live_bb)),
                );

                // Sibling-field RawView through `RcInner -> Cell<u32> -> UnsafeCell<u32>`.
                let _weak_ptr = pb.op(
                    live_bb,
                    OpKind::RawView {
                        root: Root::Value(p0),
                        path: vec![
                            Proj::Deref,
                            Proj::Field {
                                field: 1,
                                ty: cell_u32,
                            },
                            Proj::Field {
                                field: 0,
                                ty: uc_u32,
                            },
                        ],
                        mutable: false,
                    },
                    raw_uc_u32,
                    O,
                );
                // `ptr_offset_from_unsigned` on `*const RcInner<HashMap>`.
                let dist = pb.op(
                    live_bb,
                    OpKind::Intrinsic {
                        name: intr_offset_from_unsigned,
                        types: vec![rc_inner_ty],
                        args: vec![p0, p1],
                        fallback: None,
                        track_caller: CallerLocation::None,
                    },
                    u32_ty,
                    O,
                );
                pb.terminate(live_bb, RTerm::Return(Some(dist)));
                (sig, pb.finish())
            }
            Case::UnionSiblingFieldRawViewDisqualifies => {
                let sig = mk_sig(vec![raw_union], raw_u32);
                let mut pb = FuncBuilder::new(r_probe.item, sig.clone());
                let p0 = pb.param(raw_union, O);
                let raw = pb.op(
                    FuncBuilder::ENTRY,
                    OpKind::RawView {
                        root: Root::Value(p0),
                        path: vec![
                            Proj::Deref,
                            Proj::Field {
                                field: 0,
                                ty: u32_ty,
                            },
                        ],
                        mutable: false,
                    },
                    raw_u32,
                    O,
                );
                pb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(raw)));
                (sig, pb.finish())
            }
            Case::DirectMapFieldRawViewDisqualifies => {
                let sig = mk_sig(vec![raw_hm], raw_u32);
                let mut pb = FuncBuilder::new(r_probe.item, sig.clone());
                let p0 = pb.param(raw_hm, O);
                let raw = pb.op(
                    FuncBuilder::ENTRY,
                    OpKind::RawView {
                        root: Root::Value(p0),
                        path: vec![
                            Proj::Deref,
                            Proj::Field {
                                field: 0,
                                ty: u32_ty,
                            },
                        ],
                        mutable: false,
                    },
                    raw_u32,
                    O,
                );
                pb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(raw)));
                (sig, pb.finish())
            }
            Case::MapContainingSiblingFieldRawViewDisqualifies => {
                let sig = mk_sig(vec![raw_outer], raw_rc_inner);
                let mut pb = FuncBuilder::new(r_probe.item, sig.clone());
                let p0 = pb.param(raw_outer, O);
                let raw = pb.op(
                    FuncBuilder::ENTRY,
                    OpKind::RawView {
                        root: Root::Value(p0),
                        path: vec![
                            Proj::Deref,
                            Proj::Field {
                                field: 0,
                                ty: rc_inner_ty,
                            },
                        ],
                        mutable: false,
                    },
                    raw_rc_inner,
                    O,
                );
                pb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(raw)));
                (sig, pb.finish())
            }
            Case::DirectMapPtrOffsetFromDisqualifies => {
                let sig = mk_sig(vec![raw_hm, raw_hm], u32_ty);
                let mut pb = FuncBuilder::new(r_probe.item, sig.clone());
                let p0 = pb.param(raw_hm, O);
                let p1 = pb.param(raw_hm, O);
                let dist = pb.op(
                    FuncBuilder::ENTRY,
                    OpKind::Intrinsic {
                        name: intr_offset_from_unsigned,
                        types: vec![hm_ty],
                        args: vec![p0, p1],
                        fallback: None,
                        track_caller: CallerLocation::None,
                    },
                    u32_ty,
                    O,
                );
                pb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(dist)));
                (sig, pb.finish())
            }
        };

        let mut table = BTreeMap::new();
        let mut live = BTreeSet::new();
        let mut funcs: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::new();
        for item in [
            mk_item(
                "entry",
                1,
                &interns,
                BodySemantic::Ordinary,
                entry_sig,
                vec!["hm_new", "probe"],
                true,
            ),
            mk_item_with_path(
                &interns,
                ItemPathSpec {
                    name: "hm_new",
                    crate_id: std_crate,
                    id_hash: 501,
                    debug_path: p_hm_new,
                    path_id: id_hm_new,
                    semantic: BodySemantic::Ordinary,
                    sig: mk_sig(vec![], hm_ty),
                    refs: vec![],
                    root: false,
                },
            ),
            mk_item_with_path(
                &interns,
                ItemPathSpec {
                    name: "probe",
                    crate_id: 1,
                    id_hash: 502,
                    debug_path: p_probe,
                    path_id: id_probe,
                    semantic: BodySemantic::Ordinary,
                    sig: probe_sig,
                    refs: vec![],
                    root: false,
                },
            ),
        ] {
            live.insert(item.name.clone());
            table.insert(item.name.clone(), item);
        }
        funcs.insert(JsName::new("entry".to_owned()), Ok(fn_entry));
        funcs.insert(JsName::new("probe".to_owned()), Ok(probe_fn));

        let drop_glue = DropGlueIndex::default();
        let opts = Opts::default();
        let heap = HeapPlan::default();
        let cx = ReprCx {
            opts: &opts,
            heap: &heap,
            drop_glue: &drop_glue,
        };
        plan_and_commit(&table, &funcs, &live, &cx)
    };

    let ok = run(Case::ValidAllThree);
    assert!(
        ok.committed_native_types.contains(&hm_ty),
        "dead-branch ZST cast, map-free sibling-field RawView, and container ptr_offset_from_unsigned must allow HashMap to commit: {:?}",
        ok.block.decisions
    );

    for bad in [
        Case::LiveZstBranchCastDisqualifies,
        Case::UnionSiblingFieldRawViewDisqualifies,
        Case::DirectMapFieldRawViewDisqualifies,
        Case::MapContainingSiblingFieldRawViewDisqualifies,
        Case::DirectMapPtrOffsetFromDisqualifies,
    ] {
        let out = run(bad);
        assert!(
            !out.committed_native_types.contains(&hm_ty),
            "adversarial case {bad:?} MUST disqualify HashMap"
        );
    }
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "comprehensive positive and adversarial fixture for stdlib map audit rules"
)]
fn native_map_stdlib_weak_mutex_refcell_drain_and_copy_audit_rules() {
    use mires_object::jir::semantic::{BinaryOp, CastKind, ConstTree, VtableBody};
    use mires_object::jir::types::{
        EnumTagLayout, FieldDescriptor, FieldKey, IntWidth, NominalAbi, TransparentField,
        VariantDescriptor,
    };
    use std::num::NonZeroU64;

    #[derive(Clone, Copy, Debug)]
    enum Case {
        ValidAll,
        UnauditedVtableArcCoercion,
        ZstSentinelCompareAgainstOne,
        DeallocCastToUserFunc,
        MutexRawPtrEscapes,
        RefCellAggregateToUserStruct,
        DirectMapCopyDisqualifies,
        OptionDirectMapCopyDisqualifies,
        DeadDirectMapSliceIndexRawViewDisqualifies,
    }

    let mut interns = Interns::new();
    let std_crate = 7100u64;
    let alloc_crate = 7101u64;
    let core_crate = 7102u64;

    let unit = TypeId(1);
    let u32_ty = TypeId(2);
    let u8_ty = TypeId(3);
    let bool_ty = TypeId(4);
    let rs_ty = TypeId(40);
    let hm_ty = TypeId(5);
    let raw_hm = TypeId(6);
    let ref_hm = TypeId(7);
    let uc_hm = TypeId(8);
    let raw_uc_hm = TypeId(9);
    let nn_hm = TypeId(10);
    let mutex_hm = TypeId(11);
    let ref_mutex_hm = TypeId(12);
    let refcell_hm = TypeId(13);
    let ref_refcell_hm = TypeId(14);
    let refcell_ref_hm = TypeId(15);
    let user_ref_hm = TypeId(16);
    let rc_inner_ty = TypeId(17);
    let raw_rc_inner = TypeId(18);
    let raw_u8 = TypeId(19);
    let nn_u8 = TypeId(20);
    let raw_unit = TypeId(21);
    let slice_rc_inner = TypeId(22);
    let ref_slice_rc_inner = TypeId(23);
    let slice_hm = TypeId(24);
    let ref_slice_hm = TypeId(25);
    let mu_rc_inner = TypeId(26);
    let raw_mu_rc_inner = TypeId(27);
    let opt_hm = TypeId(28);
    let raw_opt_hm = TypeId(29);
    let dyn_trait = TypeId(30);
    let arc_inner_dyn = TypeId(31);
    let nn_rc_inner = TypeId(32);
    let nn_arc_inner_dyn = TypeId(33);
    let arc_concrete = TypeId(34);
    let arc_dyn = TypeId(35);
    let global_ty = TypeId(36);
    let ref_global = TypeId(37);
    let layout_ty = TypeId(38);

    let trait_def = DefinitionId {
        crate_id: 1,
        local_hash: 999,
    };
    let s_rs = interns.intern_str("RandomState");
    let s_hm = interns.intern_str("HashMap");
    let s_uc = interns.intern_str("UnsafeCell");
    let s_nn = interns.intern_str("NonNull");
    let s_mutex = interns.intern_str("Mutex");
    let s_refcell = interns.intern_str("RefCell");
    let s_ref = interns.intern_str("Ref");
    let s_user_ref = interns.intern_str("UserRef");
    let s_rc_inner = interns.intern_str("RcInner");
    let s_mu = interns.intern_str("MaybeUninit");
    let s_arc = interns.intern_str("Arc");
    let s_global = interns.intern_str("Global");
    let s_layout = interns.intern_str("Layout");
    let f_value = interns.intern_str("value");
    let f_data = interns.intern_str("data");
    let f_flag = interns.intern_str("flag");
    let f_ptr = interns.intern_str("ptr");
    let f_borrow = interns.intern_str("borrow");
    let f_uninit = interns.intern_str("uninit");
    let v_none = interns.intern_str("None");
    let v_some = interns.intern_str("Some");

    interns
        .types
        .insert(mk_desc(1, TypeKind::Tuple(vec![]), 0, false));
    interns.types.insert(mk_desc(
        2,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        4,
        false,
    ));
    let mut u8_desc = mk_desc(
        3,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W8,
        },
        1,
        false,
    );
    u8_desc.js.byte_element = true;
    interns.types.insert(u8_desc);
    interns.types.insert(mk_desc(4, TypeKind::Bool, 1, false));

    interns.types.insert(mk_desc(
        40,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: std_crate,
                local_hash: 99,
            },
            args: vec![],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_rs,
                fields: IndexVec::new(),
                meta: StructMeta::default(),
            },
        },
        16,
        false,
    ));

    // TypeId(5): std::collections::HashMap<u32, u32, RandomState>
    interns.types.insert(mk_desc(
        5,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: std_crate,
                local_hash: 100,
            },
            args: vec![u32_ty, u32_ty, rs_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_hm,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Index(0),
                    ty: u32_ty,
                    offset: 0,
                }]),
                meta: StructMeta {
                    boundary_kind: StructBoundaryKind::StdHashMap,
                    ..StructMeta::default()
                },
            },
        },
        24,
        true,
    ));
    interns.types.insert(mk_desc(
        6,
        TypeKind::RawPointer {
            mutable: true,
            pointee: hm_ty,
        },
        4,
        false,
    ));
    interns.types.insert(mk_desc(
        7,
        TypeKind::Reference {
            mutable: false,
            pointee: hm_ty,
        },
        4,
        false,
    ));

    // TypeId(8): UnsafeCell<HashMap> (transparent -> hm_ty)
    let mut uc_desc = mk_desc(
        8,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: core_crate,
                local_hash: 101,
            },
            args: vec![hm_ty],
            abi: NominalAbi::Transparent,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_uc,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Transparent,
                    ty: hm_ty,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
        },
        24,
        true,
    );
    uc_desc.js.transparent = Some(TransparentField {
        field: FieldIdx(0),
        ty: hm_ty,
    });
    uc_desc.js.peeled = hm_ty;
    interns.types.insert(uc_desc);
    interns.types.insert(mk_desc(
        9,
        TypeKind::RawPointer {
            mutable: false,
            pointee: uc_hm,
        },
        4,
        false,
    ));

    // TypeId(10): NonNull<HashMap> (transparent -> raw_hm)
    let mut nn_hm_desc = mk_desc(
        10,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: core_crate,
                local_hash: 102,
            },
            args: vec![hm_ty],
            abi: NominalAbi::Transparent,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_nn,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Transparent,
                    ty: raw_hm,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
        },
        4,
        false,
    );
    nn_hm_desc.js.transparent = Some(TransparentField {
        field: FieldIdx(0),
        ty: raw_hm,
    });
    nn_hm_desc.js.peeled = raw_hm;
    interns.types.insert(nn_hm_desc);

    // TypeId(11): Mutex<HashMap> { flag: u32, data: UnsafeCell<HashMap> }
    interns.types.insert(mk_desc(
        11,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: std_crate,
                local_hash: 103,
            },
            args: vec![hm_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_mutex,
                fields: IndexVec::from(vec![
                    FieldDescriptor {
                        key: FieldKey::Name(f_flag),
                        ty: u32_ty,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: FieldKey::Name(f_data),
                        ty: uc_hm,
                        offset: 4,
                    },
                ]),
                meta: StructMeta {
                    candidate: StructCandidate::Mutex,
                    ..StructMeta::default()
                },
            },
        },
        28,
        true,
    ));
    interns.types.insert(mk_desc(
        12,
        TypeKind::Reference {
            mutable: false,
            pointee: mutex_hm,
        },
        4,
        false,
    ));

    // TypeId(13): RefCell<HashMap> { borrow: u32, value: UnsafeCell<HashMap> }
    interns.types.insert(mk_desc(
        13,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: core_crate,
                local_hash: 104,
            },
            args: vec![hm_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_refcell,
                fields: IndexVec::from(vec![
                    FieldDescriptor {
                        key: FieldKey::Name(f_borrow),
                        ty: u32_ty,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: FieldKey::Name(f_value),
                        ty: uc_hm,
                        offset: 4,
                    },
                ]),
                meta: StructMeta {
                    candidate: StructCandidate::RefCell,
                    ..StructMeta::default()
                },
            },
        },
        28,
        true,
    ));
    interns.types.insert(mk_desc(
        14,
        TypeKind::Reference {
            mutable: false,
            pointee: refcell_hm,
        },
        4,
        false,
    ));

    // TypeId(15): core::cell::Ref<HashMap> (StructCandidate::RefCellRef)
    interns.types.insert(mk_desc(
        15,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: core_crate,
                local_hash: 105,
            },
            args: vec![hm_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_ref,
                fields: IndexVec::from(vec![
                    FieldDescriptor {
                        key: FieldKey::Name(f_value),
                        ty: nn_hm,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: FieldKey::Name(f_borrow),
                        ty: u32_ty,
                        offset: 4,
                    },
                ]),
                meta: StructMeta {
                    candidate: StructCandidate::RefCellRef,
                    ..StructMeta::default()
                },
            },
        },
        8,
        true,
    ));

    // TypeId(16): UserRef<HashMap> (StructCandidate::None — adversarial)
    interns.types.insert(mk_desc(
        16,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 106,
            },
            args: vec![hm_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_user_ref,
                fields: IndexVec::from(vec![
                    FieldDescriptor {
                        key: FieldKey::Name(f_value),
                        ty: nn_hm,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: FieldKey::Name(f_borrow),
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

    // TypeId(17): RcInner<HashMap> { flag: u32, value: HashMap }
    let rc_inner_def = DefinitionId {
        crate_id: alloc_crate,
        local_hash: 107,
    };
    interns.types.insert(mk_desc(
        17,
        TypeKind::Adt {
            def: rc_inner_def,
            args: vec![hm_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_rc_inner,
                fields: IndexVec::from(vec![
                    FieldDescriptor {
                        key: FieldKey::Name(f_flag),
                        ty: u32_ty,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: FieldKey::Name(f_value),
                        ty: hm_ty,
                        offset: 4,
                    },
                ]),
                meta: StructMeta::default(),
            },
        },
        28,
        true,
    ));
    interns.types.insert(mk_desc(
        18,
        TypeKind::RawPointer {
            mutable: true,
            pointee: rc_inner_ty,
        },
        4,
        false,
    ));
    interns.types.insert(mk_desc(
        19,
        TypeKind::RawPointer {
            mutable: true,
            pointee: u8_ty,
        },
        4,
        false,
    ));
    // TypeId(20): NonNull<u8> (transparent -> raw_u8)
    let mut nn_u8_desc = mk_desc(
        20,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: core_crate,
                local_hash: 102,
            },
            args: vec![u8_ty],
            abi: NominalAbi::Transparent,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_nn,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Transparent,
                    ty: raw_u8,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
        },
        4,
        false,
    );
    nn_u8_desc.js.transparent = Some(TransparentField {
        field: FieldIdx(0),
        ty: raw_u8,
    });
    nn_u8_desc.js.peeled = raw_u8;
    interns.types.insert(nn_u8_desc);
    interns.types.insert(mk_desc(
        21,
        TypeKind::RawPointer {
            mutable: false,
            pointee: unit,
        },
        4,
        false,
    ));
    interns
        .types
        .insert(mk_desc(22, TypeKind::Slice(rc_inner_ty), 0, true));
    interns.types.insert(mk_desc(
        23,
        TypeKind::Reference {
            mutable: true,
            pointee: slice_rc_inner,
        },
        8,
        false,
    ));
    interns
        .types
        .insert(mk_desc(24, TypeKind::Slice(hm_ty), 0, true));
    interns.types.insert(mk_desc(
        25,
        TypeKind::Reference {
            mutable: true,
            pointee: slice_hm,
        },
        8,
        false,
    ));

    // TypeId(26): MaybeUninit<RcInner<HashMap>> (transparent union -> rc_inner_ty)
    let mut mu_desc = mk_desc(
        26,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: core_crate,
                local_hash: 108,
            },
            args: vec![rc_inner_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Union {
                name: s_mu,
                fields: IndexVec::from(vec![
                    FieldDescriptor {
                        key: FieldKey::Name(f_uninit),
                        ty: unit,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: FieldKey::Name(f_value),
                        ty: rc_inner_ty,
                        offset: 0,
                    },
                ]),
                opaque: false,
            },
        },
        28,
        true,
    );
    mu_desc.js.crosses_transparent_union = true;
    mu_desc.js.transparent = Some(TransparentField {
        field: FieldIdx(1),
        ty: rc_inner_ty,
    });
    mu_desc.js.peeled = rc_inner_ty;
    interns.types.insert(mu_desc);
    interns.types.insert(mk_desc(
        27,
        TypeKind::RawPointer {
            mutable: true,
            pointee: mu_rc_inner,
        },
        4,
        false,
    ));

    // TypeId(28): Option<HashMap> (2-variant enum whose Some payload is a direct HashMap)
    interns.types.insert(mk_desc(
        28,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: core_crate,
                local_hash: 109,
            },
            args: vec![hm_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Enum {
                variants: IndexVec::from(vec![
                    VariantDescriptor {
                        name: v_none,
                        logical_discr: 0,
                        fields: IndexVec::new(),
                    },
                    VariantDescriptor {
                        name: v_some,
                        logical_discr: 1,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Index(0),
                            ty: hm_ty,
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
        24,
        true,
    ));
    interns.types.insert(mk_desc(
        29,
        TypeKind::RawPointer {
            mutable: true,
            pointee: opt_hm,
        },
        4,
        false,
    ));

    // TypeId(30..35): `dyn Trait`, `ArcInner<dyn Trait>`, `Arc<HashMap>` -> `Arc<dyn Trait>`
    interns.types.insert(mk_desc(
        30,
        TypeKind::Dynamic {
            principal: Some(trait_def),
            auto: vec![],
        },
        0,
        true,
    ));
    interns.types.insert(mk_desc(
        31,
        TypeKind::Adt {
            def: rc_inner_def,
            args: vec![dyn_trait],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_rc_inner,
                fields: IndexVec::from(vec![
                    FieldDescriptor {
                        key: FieldKey::Name(f_flag),
                        ty: u32_ty,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: FieldKey::Name(f_value),
                        ty: dyn_trait,
                        offset: 4,
                    },
                ]),
                meta: StructMeta::default(),
            },
        },
        0,
        true,
    ));
    let raw_arc_inner_dyn = TypeId(39);
    interns.types.insert(mk_desc(
        39,
        TypeKind::RawPointer {
            mutable: true,
            pointee: arc_inner_dyn,
        },
        8,
        false,
    ));
    let mut nn_rc_desc = mk_desc(
        32,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: core_crate,
                local_hash: 102,
            },
            args: vec![rc_inner_ty],
            abi: NominalAbi::Transparent,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_nn,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Transparent,
                    ty: raw_rc_inner,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
        },
        4,
        false,
    );
    nn_rc_desc.js.transparent = Some(TransparentField {
        field: FieldIdx(0),
        ty: raw_rc_inner,
    });
    nn_rc_desc.js.peeled = raw_rc_inner;
    interns.types.insert(nn_rc_desc);

    let mut nn_arc_dyn_desc = mk_desc(
        33,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: core_crate,
                local_hash: 102,
            },
            args: vec![arc_inner_dyn],
            abi: NominalAbi::Transparent,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_nn,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Transparent,
                    ty: raw_arc_inner_dyn,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
        },
        8,
        false,
    );
    nn_arc_dyn_desc.js.transparent = Some(TransparentField {
        field: FieldIdx(0),
        ty: raw_arc_inner_dyn,
    });
    nn_arc_dyn_desc.js.peeled = raw_arc_inner_dyn;
    interns.types.insert(nn_arc_dyn_desc);

    let arc_def = DefinitionId {
        crate_id: alloc_crate,
        local_hash: 110,
    };
    interns.types.insert(mk_desc(
        34,
        TypeKind::Adt {
            def: arc_def,
            args: vec![hm_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_arc,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Name(f_ptr),
                    ty: nn_rc_inner,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
        },
        4,
        true,
    ));
    interns.types.insert(mk_desc(
        35,
        TypeKind::Adt {
            def: arc_def,
            args: vec![dyn_trait],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_arc,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Name(f_ptr),
                    ty: nn_arc_inner_dyn,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
        },
        8,
        true,
    ));

    interns.types.insert(mk_desc(
        36,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: alloc_crate,
                local_hash: 111,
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
    ));
    interns.types.insert(mk_desc(
        37,
        TypeKind::Reference {
            mutable: false,
            pointee: global_ty,
        },
        4,
        false,
    ));
    interns.types.insert(mk_desc(
        38,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: core_crate,
                local_hash: 112,
            },
            args: vec![],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_layout,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Index(0),
                    ty: u32_ty,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
        },
        4,
        false,
    ));

    let intr_size_of_val = interns.intern_str("size_of_val");
    let intr_copy = interns.intern_str("copy");
    let intr_copy_nonoverlapping = interns.intern_str("copy_nonoverlapping");
    let p_hm_new = "std::collections::hash::map::HashMap::new";
    let p_probe = "app::probe";
    let p_dealloc_managed =
        "<alloc::alloc::Global as alloc::alloc::ManagedDealloc>::deallocate_managed";
    let p_evil_dealloc = "app::evil_dealloc";
    let p_drop_rc_inner = "core::ptr::drop_in_place<RcInner>";
    let id_hm_new = interns.intern_str(p_hm_new);
    let id_probe = interns.intern_str(p_probe);
    let id_dealloc_managed = interns.intern_str(p_dealloc_managed);
    let id_evil_dealloc = interns.intern_str(p_evil_dealloc);
    let id_drop_rc_inner = interns.intern_str(p_drop_rc_inner);
    let id_vtable = interns.intern_str("vtable::hm_trait");

    let r_hm_new = mires_object::jir::semantic::DirectItemRef {
        item: ItemId {
            definition: DefinitionId {
                crate_id: std_crate,
                local_hash: 601,
            },
            instantiation: 601,
        },
        link_name: interns.intern_str("hm_new"),
    };
    let r_probe = mires_object::jir::semantic::DirectItemRef {
        item: ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 602,
            },
            instantiation: 602,
        },
        link_name: interns.intern_str("probe"),
    };
    let r_dealloc_managed = mires_object::jir::semantic::DirectItemRef {
        item: ItemId {
            definition: DefinitionId {
                crate_id: alloc_crate,
                local_hash: 603,
            },
            instantiation: 603,
        },
        link_name: interns.intern_str("dealloc_managed"),
    };
    let r_evil_dealloc = mires_object::jir::semantic::DirectItemRef {
        item: ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 604,
            },
            instantiation: 604,
        },
        link_name: interns.intern_str("evil_dealloc"),
    };
    let r_drop_rc_inner = mires_object::jir::semantic::DirectItemRef {
        item: ItemId {
            definition: DefinitionId {
                crate_id: core_crate,
                local_hash: 605,
            },
            instantiation: 605,
        },
        link_name: interns.intern_str("drop_rc_inner"),
    };

    let run = |case: Case| -> ReprOutcome {
        let entry_sig = mk_sig(vec![], unit);
        let mut eb = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 1,
                },
                instantiation: 1,
            },
            entry_sig.clone(),
        );
        let _hm = eb.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: r_hm_new.item,
                    link_name: r_hm_new.link_name,
                },
                args: vec![],
                semantic: CallSemantic::Ordinary,
                track_caller: CallerLocation::None,
            },
            hm_ty,
            O,
        );
        eb.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
        let fn_entry = eb.finish();

        let drop_sig = mk_sig(vec![raw_rc_inner], unit);
        let mut db = FuncBuilder::new(r_drop_rc_inner.item, drop_sig.clone());
        let _dp = db.param(raw_rc_inner, O);
        db.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
        let fn_drop_rc_inner = db.finish();

        let dealloc_sig = mk_sig(vec![ref_global, nn_u8, layout_ty], unit);
        let mut dmb = FuncBuilder::new(r_dealloc_managed.item, dealloc_sig.clone());
        let _a0 = dmb.param(ref_global, O);
        let _a1 = dmb.param(nn_u8, O);
        let _a2 = dmb.param(layout_ty, O);
        dmb.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
        let fn_dealloc_managed = dmb.finish();

        let mut evb = FuncBuilder::new(r_evil_dealloc.item, dealloc_sig.clone());
        let _e0 = evb.param(ref_global, O);
        let _e1 = evb.param(nn_u8, O);
        let _e2 = evb.param(layout_ty, O);
        evb.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
        let fn_evil_dealloc = evb.finish();

        let mut probe_refs = vec!["dealloc_managed", "drop_rc_inner"];
        let (probe_sig, probe_fn) = match case {
            Case::ValidAll | Case::UnauditedVtableArcCoercion => {
                let sig = mk_sig(
                    vec![
                        arc_concrete,
                        raw_rc_inner,
                        ref_global,
                        layout_ty,
                        ref_mutex_hm,
                        ref_refcell_hm,
                        ref_slice_rc_inner,
                        u32_ty,
                    ],
                    ref_hm,
                );
                let mut pb = FuncBuilder::new(r_probe.item, sig.clone());
                let p_arc = pb.param(arc_concrete, O);
                let p_rc = pb.param(raw_rc_inner, O);
                let p_glob = pb.param(ref_global, O);
                let p_lay = pb.param(layout_ty, O);
                let p_mtx = pb.param(ref_mutex_hm, O);
                let p_rcell = pb.param(ref_refcell_hm, O);
                let p_slice = pb.param(ref_slice_rc_inner, O);
                let p_idx = pb.param(u32_ty, O);

                // 1. CoerceUnsized `Arc<HashMap> -> Arc<dyn Trait>`
                let _arc_d = pb.op(
                    FuncBuilder::ENTRY,
                    OpKind::Cast {
                        kind: CastKind::PointerCoercion,
                        v: p_arc,
                        from: arc_concrete,
                        to: arc_dyn,
                    },
                    arc_dyn,
                    O,
                );
                // 2. Weak::upgrade ZST sentinel check (`*mut RcInner -> *const () -> u32 == u32::MAX`)
                let zst_p = pb.op(
                    FuncBuilder::ENTRY,
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: p_rc,
                        from: raw_rc_inner,
                        to: raw_unit,
                    },
                    raw_unit,
                    O,
                );
                let zst_addr = pb.op(
                    FuncBuilder::ENTRY,
                    OpKind::Cast {
                        kind: CastKind::PointerExposeProvenance,
                        v: zst_p,
                        from: raw_unit,
                        to: u32_ty,
                    },
                    u32_ty,
                    O,
                );
                let c_max = pb.op(
                    FuncBuilder::ENTRY,
                    OpKind::Const(ConstTree::Scalar {
                        bits: u128::from(u32::MAX),
                        width: IntWidth::W32,
                    }),
                    u32_ty,
                    O,
                );
                let _is_dangling = pb.op(
                    FuncBuilder::ENTRY,
                    OpKind::Binary {
                        op: BinaryOp::Eq,
                        l: zst_addr,
                        r: c_max,
                        ty: u32_ty,
                    },
                    bool_ty,
                    O,
                );
                // 3. Weak::drop `size_of_val` + `*mut RcInner -> *mut u8 -> NonNull<u8>` into `deallocate_managed`
                let _sz = pb.op(
                    FuncBuilder::ENTRY,
                    OpKind::Intrinsic {
                        name: intr_size_of_val,
                        types: vec![rc_inner_ty],
                        args: vec![p_rc],
                        fallback: None,
                        track_caller: CallerLocation::None,
                    },
                    u32_ty,
                    O,
                );
                let rc_u8 = pb.op(
                    FuncBuilder::ENTRY,
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: p_rc,
                        from: raw_rc_inner,
                        to: raw_u8,
                    },
                    raw_u8,
                    O,
                );
                let rc_nn = pb.op(
                    FuncBuilder::ENTRY,
                    OpKind::Cast {
                        kind: CastKind::Transmute,
                        v: rc_u8,
                        from: raw_u8,
                        to: nn_u8,
                    },
                    nn_u8,
                    O,
                );
                pb.effect(
                    FuncBuilder::ENTRY,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: r_dealloc_managed.item,
                            link_name: r_dealloc_managed.link_name,
                        },
                        args: vec![p_glob, rc_nn, p_lay],
                        semantic: CallSemantic::Ordinary,
                        track_caller: CallerLocation::None,
                    },
                    O,
                );
                // 4. MutexGuard::deref on direct `Mutex<HashMap>` -> `&HashMap`
                let mtx_raw = pb.op(
                    FuncBuilder::ENTRY,
                    OpKind::RawView {
                        root: Root::Value(p_mtx),
                        path: vec![
                            Proj::Deref,
                            Proj::Field {
                                field: 1,
                                ty: uc_hm,
                            },
                        ],
                        mutable: false,
                    },
                    raw_uc_hm,
                    O,
                );
                let mtx_cast = pb.op(
                    FuncBuilder::ENTRY,
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: mtx_raw,
                        from: raw_uc_hm,
                        to: raw_hm,
                    },
                    raw_hm,
                    O,
                );
                let hm_ref = pb.op(
                    FuncBuilder::ENTRY,
                    OpKind::BorrowView {
                        root: Root::Value(mtx_cast),
                        path: vec![Proj::Deref],
                        mutable: false,
                    },
                    ref_hm,
                    O,
                );
                // 5. RefCell::borrow on direct `RefCell<HashMap>` -> `Ref<'_, HashMap>`
                let rc_raw = pb.op(
                    FuncBuilder::ENTRY,
                    OpKind::RawView {
                        root: Root::Value(p_rcell),
                        path: vec![
                            Proj::Deref,
                            Proj::Field {
                                field: 1,
                                ty: uc_hm,
                            },
                        ],
                        mutable: false,
                    },
                    raw_uc_hm,
                    O,
                );
                let rc_nn_hm = pb.op(
                    FuncBuilder::ENTRY,
                    OpKind::Cast {
                        kind: CastKind::Transmute,
                        v: rc_raw,
                        from: raw_uc_hm,
                        to: nn_hm,
                    },
                    nn_hm,
                    O,
                );
                let _guard = pb.op(
                    FuncBuilder::ENTRY,
                    OpKind::Aggregate {
                        ty: refcell_ref_hm,
                        variant: 0,
                        active_field: None,
                        fields: vec![rc_nn_hm, p_idx],
                    },
                    refcell_ref_hm,
                    O,
                );
                // 6. Drain::drop + IntoIter::drop slice-index `RawView`s
                let elem_ptr = pb.op(
                    FuncBuilder::ENTRY,
                    OpKind::RawView {
                        root: Root::Value(p_slice),
                        path: vec![Proj::Deref, Proj::Index(p_idx)],
                        mutable: true,
                    },
                    raw_rc_inner,
                    O,
                );
                pb.effect(
                    FuncBuilder::ENTRY,
                    OpKind::Drop {
                        root: Root::Value(elem_ptr),
                        path: vec![Proj::Deref],
                        glue: DropGlue::Direct(r_drop_rc_inner),
                    },
                    O,
                );
                let _dead_elem_ptr = pb.op(
                    FuncBuilder::ENTRY,
                    OpKind::RawView {
                        root: Root::Value(p_slice),
                        path: vec![Proj::Deref, Proj::Index(p_idx)],
                        mutable: true,
                    },
                    raw_rc_inner,
                    O,
                );
                // 7. `copy` + `slice::swap_unchecked` `MaybeUninit<RcInner>` -> `copy_nonoverlapping`
                let c_one = pb.op(
                    FuncBuilder::ENTRY,
                    OpKind::Const(ConstTree::Scalar {
                        bits: 1,
                        width: IntWidth::W32,
                    }),
                    u32_ty,
                    O,
                );
                pb.effect(
                    FuncBuilder::ENTRY,
                    OpKind::Intrinsic {
                        name: intr_copy,
                        types: vec![rc_inner_ty],
                        args: vec![p_rc, p_rc, c_one],
                        fallback: None,
                        track_caller: CallerLocation::None,
                    },
                    O,
                );
                let tmp_cell = pb.cell(mu_rc_inner, true, O);
                let tmp_raw = pb.op(
                    FuncBuilder::ENTRY,
                    OpKind::RawView {
                        root: Root::Cell(tmp_cell),
                        path: vec![],
                        mutable: true,
                    },
                    raw_mu_rc_inner,
                    O,
                );
                let tmp_cast = pb.op(
                    FuncBuilder::ENTRY,
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: tmp_raw,
                        from: raw_mu_rc_inner,
                        to: raw_rc_inner,
                    },
                    raw_rc_inner,
                    O,
                );
                pb.effect(
                    FuncBuilder::ENTRY,
                    OpKind::Intrinsic {
                        name: intr_copy_nonoverlapping,
                        types: vec![rc_inner_ty],
                        args: vec![p_rc, tmp_cast, c_one],
                        fallback: None,
                        track_caller: CallerLocation::None,
                    },
                    O,
                );
                pb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(hm_ref)));
                (sig, pb.finish())
            }
            Case::ZstSentinelCompareAgainstOne => {
                let sig = mk_sig(vec![raw_rc_inner], bool_ty);
                let mut pb = FuncBuilder::new(r_probe.item, sig.clone());
                let p_rc = pb.param(raw_rc_inner, O);
                let zst_p = pb.op(
                    FuncBuilder::ENTRY,
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: p_rc,
                        from: raw_rc_inner,
                        to: raw_unit,
                    },
                    raw_unit,
                    O,
                );
                let zst_addr = pb.op(
                    FuncBuilder::ENTRY,
                    OpKind::Cast {
                        kind: CastKind::PointerExposeProvenance,
                        v: zst_p,
                        from: raw_unit,
                        to: u32_ty,
                    },
                    u32_ty,
                    O,
                );
                let c_one = pb.op(
                    FuncBuilder::ENTRY,
                    OpKind::Const(ConstTree::Scalar {
                        bits: 1,
                        width: IntWidth::W32,
                    }),
                    u32_ty,
                    O,
                );
                let cmp = pb.op(
                    FuncBuilder::ENTRY,
                    OpKind::Binary {
                        op: BinaryOp::Eq,
                        l: zst_addr,
                        r: c_one,
                        ty: u32_ty,
                    },
                    bool_ty,
                    O,
                );
                pb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(cmp)));
                (sig, pb.finish())
            }
            Case::DeallocCastToUserFunc => {
                probe_refs.push("evil_dealloc");
                let sig = mk_sig(vec![raw_rc_inner, ref_global, layout_ty], unit);
                let mut pb = FuncBuilder::new(r_probe.item, sig.clone());
                let p_rc = pb.param(raw_rc_inner, O);
                let p_glob = pb.param(ref_global, O);
                let p_lay = pb.param(layout_ty, O);
                let rc_u8 = pb.op(
                    FuncBuilder::ENTRY,
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: p_rc,
                        from: raw_rc_inner,
                        to: raw_u8,
                    },
                    raw_u8,
                    O,
                );
                let rc_nn = pb.op(
                    FuncBuilder::ENTRY,
                    OpKind::Cast {
                        kind: CastKind::Transmute,
                        v: rc_u8,
                        from: raw_u8,
                        to: nn_u8,
                    },
                    nn_u8,
                    O,
                );
                pb.effect(
                    FuncBuilder::ENTRY,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: r_evil_dealloc.item,
                            link_name: r_evil_dealloc.link_name,
                        },
                        args: vec![p_glob, rc_nn, p_lay],
                        semantic: CallSemantic::Ordinary,
                        track_caller: CallerLocation::None,
                    },
                    O,
                );
                pb.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
                (sig, pb.finish())
            }
            Case::MutexRawPtrEscapes => {
                let sig = mk_sig(vec![ref_mutex_hm], raw_hm);
                let mut pb = FuncBuilder::new(r_probe.item, sig.clone());
                let p_mtx = pb.param(ref_mutex_hm, O);
                let mtx_raw = pb.op(
                    FuncBuilder::ENTRY,
                    OpKind::RawView {
                        root: Root::Value(p_mtx),
                        path: vec![
                            Proj::Deref,
                            Proj::Field {
                                field: 1,
                                ty: uc_hm,
                            },
                        ],
                        mutable: false,
                    },
                    raw_uc_hm,
                    O,
                );
                let mtx_cast = pb.op(
                    FuncBuilder::ENTRY,
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: mtx_raw,
                        from: raw_uc_hm,
                        to: raw_hm,
                    },
                    raw_hm,
                    O,
                );
                pb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(mtx_cast)));
                (sig, pb.finish())
            }
            Case::RefCellAggregateToUserStruct => {
                let sig = mk_sig(vec![ref_refcell_hm, u32_ty], user_ref_hm);
                let mut pb = FuncBuilder::new(r_probe.item, sig.clone());
                let p_rcell = pb.param(ref_refcell_hm, O);
                let p_idx = pb.param(u32_ty, O);
                let rc_raw = pb.op(
                    FuncBuilder::ENTRY,
                    OpKind::RawView {
                        root: Root::Value(p_rcell),
                        path: vec![
                            Proj::Deref,
                            Proj::Field {
                                field: 1,
                                ty: uc_hm,
                            },
                        ],
                        mutable: false,
                    },
                    raw_uc_hm,
                    O,
                );
                let rc_nn_hm = pb.op(
                    FuncBuilder::ENTRY,
                    OpKind::Cast {
                        kind: CastKind::Transmute,
                        v: rc_raw,
                        from: raw_uc_hm,
                        to: nn_hm,
                    },
                    nn_hm,
                    O,
                );
                let guard = pb.op(
                    FuncBuilder::ENTRY,
                    OpKind::Aggregate {
                        ty: user_ref_hm,
                        variant: 0,
                        active_field: None,
                        fields: vec![rc_nn_hm, p_idx],
                    },
                    user_ref_hm,
                    O,
                );
                pb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(guard)));
                (sig, pb.finish())
            }
            Case::DirectMapCopyDisqualifies => {
                let sig = mk_sig(vec![raw_hm, raw_hm, u32_ty], unit);
                let mut pb = FuncBuilder::new(r_probe.item, sig.clone());
                let p0 = pb.param(raw_hm, O);
                let p1 = pb.param(raw_hm, O);
                let n = pb.param(u32_ty, O);
                pb.effect(
                    FuncBuilder::ENTRY,
                    OpKind::Intrinsic {
                        name: intr_copy,
                        types: vec![hm_ty],
                        args: vec![p0, p1, n],
                        fallback: None,
                        track_caller: CallerLocation::None,
                    },
                    O,
                );
                pb.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
                (sig, pb.finish())
            }
            Case::OptionDirectMapCopyDisqualifies => {
                let sig = mk_sig(vec![raw_opt_hm, raw_opt_hm, u32_ty], unit);
                let mut pb = FuncBuilder::new(r_probe.item, sig.clone());
                let p0 = pb.param(raw_opt_hm, O);
                let p1 = pb.param(raw_opt_hm, O);
                let n = pb.param(u32_ty, O);
                pb.effect(
                    FuncBuilder::ENTRY,
                    OpKind::Intrinsic {
                        name: intr_copy,
                        types: vec![opt_hm],
                        args: vec![p0, p1, n],
                        fallback: None,
                        track_caller: CallerLocation::None,
                    },
                    O,
                );
                pb.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
                (sig, pb.finish())
            }
            Case::DeadDirectMapSliceIndexRawViewDisqualifies => {
                let sig = mk_sig(vec![ref_slice_hm, u32_ty], unit);
                let mut pb = FuncBuilder::new(r_probe.item, sig.clone());
                let p_slice = pb.param(ref_slice_hm, O);
                let p_idx = pb.param(u32_ty, O);
                let _dead = pb.op(
                    FuncBuilder::ENTRY,
                    OpKind::RawView {
                        root: Root::Value(p_slice),
                        path: vec![Proj::Deref, Proj::Index(p_idx)],
                        mutable: true,
                    },
                    raw_hm,
                    O,
                );
                pb.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
                (sig, pb.finish())
            }
        };

        let mut table = BTreeMap::new();
        let mut live = BTreeSet::new();
        let mut funcs: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::new();
        let mut entry_refs = vec!["hm_new", "probe"];
        if !matches!(case, Case::UnauditedVtableArcCoercion) {
            entry_refs.push("vtable_hm_trait");
        }
        for item in [
            mk_item(
                "entry",
                1,
                &interns,
                BodySemantic::Ordinary,
                entry_sig,
                entry_refs,
                true,
            ),
            mk_item_with_path(
                &interns,
                ItemPathSpec {
                    name: "hm_new",
                    crate_id: std_crate,
                    id_hash: 601,
                    debug_path: p_hm_new,
                    path_id: id_hm_new,
                    semantic: BodySemantic::Ordinary,
                    sig: mk_sig(vec![], hm_ty),
                    refs: vec![],
                    root: false,
                },
            ),
            mk_item_with_path(
                &interns,
                ItemPathSpec {
                    name: "probe",
                    crate_id: 1,
                    id_hash: 602,
                    debug_path: p_probe,
                    path_id: id_probe,
                    semantic: BodySemantic::Ordinary,
                    sig: probe_sig,
                    refs: probe_refs,
                    root: false,
                },
            ),
            mk_item_with_path(
                &interns,
                ItemPathSpec {
                    name: "dealloc_managed",
                    crate_id: alloc_crate,
                    id_hash: 603,
                    debug_path: p_dealloc_managed,
                    path_id: id_dealloc_managed,
                    semantic: BodySemantic::Ordinary,
                    sig: dealloc_sig.clone(),
                    refs: vec![],
                    root: false,
                },
            ),
            mk_item_with_path(
                &interns,
                ItemPathSpec {
                    name: "evil_dealloc",
                    crate_id: 1,
                    id_hash: 604,
                    debug_path: p_evil_dealloc,
                    path_id: id_evil_dealloc,
                    semantic: BodySemantic::Ordinary,
                    sig: dealloc_sig,
                    refs: vec![],
                    root: false,
                },
            ),
            mk_item_with_path(
                &interns,
                ItemPathSpec {
                    name: "drop_rc_inner",
                    crate_id: core_crate,
                    id_hash: 605,
                    debug_path: p_drop_rc_inner,
                    path_id: id_drop_rc_inner,
                    semantic: BodySemantic::Ordinary,
                    sig: drop_sig,
                    refs: vec![],
                    root: false,
                },
            ),
        ] {
            live.insert(item.name.clone());
            table.insert(item.name.clone(), item);
        }
        if !matches!(case, Case::UnauditedVtableArcCoercion) {
            let vt_id = ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 606,
                },
                instantiation: 606,
            };
            let mut vt_item = mk_item(
                "vtable_hm_trait",
                606,
                &interns,
                BodySemantic::Ordinary,
                mk_sig(vec![], unit),
                vec![],
                false,
            );
            vt_item.kind = crate::item::ItemKind::Vtable;
            vt_item.jir = crate::item::LinkJir::from_decoded(
                crate::jir::summary::ItemSummary::synthetic_available(
                    JsName::from("vtable_hm_trait"),
                    Some(vt_id),
                ),
                Body::Vtable(VtableBody {
                    item: vt_id,
                    concrete: hm_ty,
                    trait_ref: Some(trait_def),
                    drop_in_place: None,
                    size: 24,
                    align: NonZeroU64::new(8).expect("non-zero"),
                    methods: vec![],
                }),
                crate::jir::origin::OriginTable::empty(id_vtable),
                std::sync::Arc::new(interns.clone()),
            );
            live.insert(vt_item.name.clone());
            table.insert(vt_item.name.clone(), vt_item);
        }
        funcs.insert(JsName::new("entry".to_owned()), Ok(fn_entry));
        funcs.insert(JsName::new("probe".to_owned()), Ok(probe_fn));
        funcs.insert(
            JsName::new("drop_rc_inner".to_owned()),
            Ok(fn_drop_rc_inner),
        );
        funcs.insert(
            JsName::new("dealloc_managed".to_owned()),
            Ok(fn_dealloc_managed),
        );
        funcs.insert(JsName::new("evil_dealloc".to_owned()), Ok(fn_evil_dealloc));

        let drop_glue = DropGlueIndex::default();
        let opts = Opts::default();
        let heap = HeapPlan::default();
        let cx = ReprCx {
            opts: &opts,
            heap: &heap,
            drop_glue: &drop_glue,
        };
        plan_and_commit(&table, &funcs, &live, &cx)
    };

    let ok = run(Case::ValidAll);
    assert!(
        ok.committed_native_types.contains(&hm_ty),
        "valid stdlib CoerceUnsized, Weak sentinel/dealloc, Mutex/RefCell guards, Drain/IntoIter slice RawView, and container copy must allow HashMap to commit: {:?}",
        ok.block.decisions
    );

    for bad in [
        Case::UnauditedVtableArcCoercion,
        Case::ZstSentinelCompareAgainstOne,
        Case::DeallocCastToUserFunc,
        Case::MutexRawPtrEscapes,
        Case::RefCellAggregateToUserStruct,
        Case::DirectMapCopyDisqualifies,
        Case::OptionDirectMapCopyDisqualifies,
        Case::DeadDirectMapSliceIndexRawViewDisqualifies,
    ] {
        let out = run(bad);
        assert!(
            !out.committed_native_types.contains(&hm_ty),
            "adversarial case {bad:?} MUST disqualify HashMap"
        );
    }
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "builds synthetic HashMap and HostHashMap fixtures to test assert_inhabited and HostHashMap iterators"
)]
fn assert_inhabited_allows_native_map_and_host_hashmap_keys_values_tier_and_boxing() {
    use crate::jir::types::IntWidth;
    use mires_jir_ssa::repr::NativeMapKind;

    let mut interns = Interns::new();
    let std_crate: u64 = 10;
    let mires_crate: u64 = 11;
    let s_rs = interns.intern_str("RandomState");
    let s_hm = interns.intern_str("HashMap");
    let s_host_hm = interns.intern_str("HostHashMap");
    let s_keys = interns.intern_str("Keys");
    let s_values_mut = interns.intern_str("ValuesMut");
    let s_assert_inhabited = interns.intern_str("assert_inhabited");
    let s_unknown_intr = interns.intern_str("unknown_stateful_intrinsic");
    let s_new = interns.intern_str("hm_new");
    let s_keys_fn = interns.intern_str("host_keys");
    let s_vmut_fn = interns.intern_str("host_values_mut");
    let p_new = interns.intern_str("std::collections::hash::map::HashMap::new");
    let p_host_new = interns.intern_str("mires::collections::map::HostHashMap::new");
    let p_host_keys = interns.intern_str("mires::collections::map::HostHashMap::keys");
    let p_host_vmut = interns.intern_str("mires::collections::map::HostHashMap::values_mut");

    let unit = TypeId(1);
    let u32_ty = TypeId(2);
    let rs_ty = TypeId(3);
    let hm_ty = TypeId(4);
    let host_hm_ty = TypeId(5);
    let ref_host_hm = TypeId(6);
    let mut_host_hm = TypeId(7);
    let host_keys_ty = TypeId(8);
    let host_vmut_ty = TypeId(9);

    interns
        .types
        .insert(mk_desc(1, TypeKind::Tuple(Vec::new()), 0, false));
    interns.types.insert(mk_desc(
        2,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        4,
        false,
    ));
    interns.types.insert(mk_desc(
        3,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: std_crate,
                local_hash: 3,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_rs,
                fields: IndexVec::new(),
                meta: StructMeta::default(),
            },
        },
        16,
        false,
    ));
    interns.types.insert(mk_desc(
        4,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: std_crate,
                local_hash: 4,
            },
            args: vec![u32_ty, u32_ty, rs_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_hm,
                fields: IndexVec::new(),
                meta: StructMeta {
                    boundary_kind: StructBoundaryKind::StdHashMap,
                    ..StructMeta::default()
                },
            },
        },
        24,
        true,
    ));
    interns.types.insert(mk_desc(
        5,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: mires_crate,
                local_hash: 5,
            },
            args: vec![u32_ty, u32_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_host_hm,
                fields: IndexVec::new(),
                meta: StructMeta {
                    boundary_kind: StructBoundaryKind::HostHashMap,
                    ..StructMeta::default()
                },
            },
        },
        4,
        true,
    ));
    interns.types.insert(mk_desc(
        6,
        TypeKind::Reference {
            mutable: false,
            pointee: host_hm_ty,
        },
        4,
        false,
    ));
    interns.types.insert(mk_desc(
        7,
        TypeKind::Reference {
            mutable: true,
            pointee: host_hm_ty,
        },
        4,
        false,
    ));
    interns.types.insert(mk_desc(
        8,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: mires_crate,
                local_hash: 8,
            },
            args: vec![u32_ty, u32_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_keys,
                fields: IndexVec::new(),
                meta: StructMeta::default(),
            },
        },
        16,
        true,
    ));
    interns.types.insert(mk_desc(
        9,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: mires_crate,
                local_hash: 9,
            },
            args: vec![u32_ty, u32_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_values_mut,
                fields: IndexVec::new(),
                meta: StructMeta::default(),
            },
        },
        16,
        true,
    ));

    // Part 1: `assert_inhabited` (0-arg no-op intrinsic) must NOT disqualify HashMap, whereas
    // an unknown intrinsic taking HashMap MUST disqualify it.
    let run_intrinsic = |use_unknown: bool| {
        let id_entry = ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 701,
            },
            instantiation: 701,
        };
        let id_new = ItemId {
            definition: DefinitionId {
                crate_id: std_crate,
                local_hash: 702,
            },
            instantiation: 702,
        };
        let mut eb = FuncBuilder::new(id_entry, mk_sig(vec![], unit));
        let m = eb.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: id_new,
                    link_name: s_new,
                },
                args: Vec::new(),
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            hm_ty,
            OriginId(0),
        );
        if use_unknown {
            let _ = eb.op(
                FuncBuilder::ENTRY,
                OpKind::Intrinsic {
                    name: s_unknown_intr,
                    types: vec![hm_ty],
                    args: vec![m],
                    track_caller: CallerLocation::None,
                    fallback: None,
                },
                unit,
                OriginId(0),
            );
        } else {
            let _ = eb.op(
                FuncBuilder::ENTRY,
                OpKind::Intrinsic {
                    name: s_assert_inhabited,
                    types: vec![hm_ty],
                    args: Vec::new(),
                    track_caller: CallerLocation::None,
                    fallback: None,
                },
                unit,
                OriginId(0),
            );
            let _ = m;
        }
        let u = eb.op(
            FuncBuilder::ENTRY,
            OpKind::Aggregate {
                ty: unit,
                variant: 0,
                active_field: None,
                fields: Vec::new(),
            },
            unit,
            OriginId(0),
        );
        eb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(u)));

        let mut table = BTreeMap::new();
        let mut live = BTreeSet::new();
        let item_entry = mk_item(
            "entry",
            701,
            &interns,
            BodySemantic::Ordinary,
            mk_sig(vec![], unit),
            vec!["hm_new"],
            true,
        );
        let item_new = mk_item_with_path(
            &interns,
            ItemPathSpec {
                name: "hm_new",
                crate_id: std_crate,
                id_hash: 702,
                debug_path: "std::collections::hash::map::HashMap::new",
                path_id: p_new,
                semantic: BodySemantic::Ordinary,
                sig: mk_sig(vec![], hm_ty),
                refs: vec![],
                root: false,
            },
        );
        for it in [item_entry, item_new] {
            live.insert(it.name.clone());
            table.insert(it.name.clone(), it);
        }
        let mut funcs = BTreeMap::new();
        funcs.insert(JsName::new("entry".to_owned()), Ok(eb.finish()));
        let drop_glue = DropGlueIndex::default();
        let opts = Opts::default();
        let heap = HeapPlan::default();
        let cx = ReprCx {
            opts: &opts,
            heap: &heap,
            drop_glue: &drop_glue,
        };
        plan_and_commit(&table, &funcs, &live, &cx)
    };

    assert!(
        run_intrinsic(false).committed_native_types.contains(&hm_ty),
        "assert_inhabited zero-arg intrinsic must NOT disqualify native HashMap"
    );
    assert!(
        !run_intrinsic(true).committed_native_types.contains(&hm_ty),
        "unknown intrinsic consuming HashMap MUST disqualify native HashMap"
    );

    // Part 2: `HostHashMap::keys()` commits as Tier-2 JS `Map` (preserving insertion order)
    // with `unboxed_values == true`, while adding `values_mut()` disables `unboxed_values`.
    let run_host_map = |with_values_mut: bool| {
        let id_entry = ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 710,
            },
            instantiation: 710,
        };
        let id_hnew = ItemId {
            definition: DefinitionId {
                crate_id: mires_crate,
                local_hash: 711,
            },
            instantiation: 711,
        };
        let id_hkeys = ItemId {
            definition: DefinitionId {
                crate_id: mires_crate,
                local_hash: 712,
            },
            instantiation: 712,
        };
        let id_hvmut = ItemId {
            definition: DefinitionId {
                crate_id: mires_crate,
                local_hash: 713,
            },
            instantiation: 713,
        };

        let mut eb = FuncBuilder::new(id_entry, mk_sig(vec![], unit));
        let cell = eb.cell(host_hm_ty, false, OriginId(0));
        eb.effect(FuncBuilder::ENTRY, OpKind::CellAlloc(cell), OriginId(0));
        let m = eb.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: id_hnew,
                    link_name: s_new,
                },
                args: Vec::new(),
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            host_hm_ty,
            OriginId(0),
        );
        eb.effect(
            FuncBuilder::ENTRY,
            OpKind::CellStore { cell, v: m },
            OriginId(0),
        );
        let mref = eb.op(
            FuncBuilder::ENTRY,
            OpKind::BorrowView {
                root: Root::Cell(cell),
                path: Vec::new(),
                mutable: false,
            },
            ref_host_hm,
            OriginId(0),
        );
        let _k = eb.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: id_hkeys,
                    link_name: s_keys_fn,
                },
                args: vec![mref],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            host_keys_ty,
            OriginId(0),
        );
        if with_values_mut {
            let mmut = eb.op(
                FuncBuilder::ENTRY,
                OpKind::BorrowView {
                    root: Root::Cell(cell),
                    path: Vec::new(),
                    mutable: true,
                },
                mut_host_hm,
                OriginId(0),
            );
            let _vm = eb.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: id_hvmut,
                        link_name: s_vmut_fn,
                    },
                    args: vec![mmut],
                    track_caller: CallerLocation::None,
                    semantic: CallSemantic::Ordinary,
                },
                host_vmut_ty,
                OriginId(0),
            );
        }
        let u = eb.op(
            FuncBuilder::ENTRY,
            OpKind::Aggregate {
                ty: unit,
                variant: 0,
                active_field: None,
                fields: Vec::new(),
            },
            unit,
            OriginId(0),
        );
        eb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(u)));

        let mut refs = vec!["hm_new", "host_keys"];
        if with_values_mut {
            refs.push("host_values_mut");
        }
        let mut items = vec![
            mk_item(
                "entry",
                710,
                &interns,
                BodySemantic::Ordinary,
                mk_sig(vec![], unit),
                refs,
                true,
            ),
            mk_item_with_path(
                &interns,
                ItemPathSpec {
                    name: "hm_new",
                    crate_id: mires_crate,
                    id_hash: 711,
                    debug_path: "mires::collections::map::HostHashMap::new",
                    path_id: p_host_new,
                    semantic: BodySemantic::Ordinary,
                    sig: mk_sig(vec![], host_hm_ty),
                    refs: vec![],
                    root: false,
                },
            ),
            mk_item_with_path(
                &interns,
                ItemPathSpec {
                    name: "host_keys",
                    crate_id: mires_crate,
                    id_hash: 712,
                    debug_path: "mires::collections::map::HostHashMap::keys",
                    path_id: p_host_keys,
                    semantic: BodySemantic::Ordinary,
                    sig: mk_sig(vec![ref_host_hm], host_keys_ty),
                    refs: vec![],
                    root: false,
                },
            ),
        ];
        if with_values_mut {
            items.push(mk_item_with_path(
                &interns,
                ItemPathSpec {
                    name: "host_values_mut",
                    crate_id: mires_crate,
                    id_hash: 713,
                    debug_path: "mires::collections::map::HostHashMap::values_mut",
                    path_id: p_host_vmut,
                    semantic: BodySemantic::Ordinary,
                    sig: mk_sig(vec![mut_host_hm], host_vmut_ty),
                    refs: vec![],
                    root: false,
                },
            ));
        }
        let mut table = BTreeMap::new();
        let mut live = BTreeSet::new();
        for it in items {
            live.insert(it.name.clone());
            table.insert(it.name.clone(), it);
        }
        let mut funcs = BTreeMap::new();
        funcs.insert(JsName::new("entry".to_owned()), Ok(eb.finish()));
        let drop_glue = DropGlueIndex::default();
        let opts = Opts::default();
        let heap = HeapPlan::default();
        let cx = ReprCx {
            opts: &opts,
            heap: &heap,
            drop_glue: &drop_glue,
        };
        plan_and_commit(&table, &funcs, &live, &cx)
    };

    let find_new_meta = |out: &ReprOutcome| {
        let func = out
            .ssa_bodies
            .get(&JsName::new("hm_new".to_owned()))
            .expect("HostHashMap::new must emit SSA body");
        func.blocks
            .iter()
            .flat_map(|b| b.plain_ops.iter())
            .find_map(|op| {
                if let OpKind::NativeMap(m) = &op.kind {
                    Some(m.meta)
                } else {
                    None
                }
            })
            .expect("HostHashMap::new SSA body must contain NativeMap op")
    };

    let out_keys = run_host_map(false);
    assert!(
        out_keys.committed_native_types.contains(&host_hm_ty),
        "HostHashMap::keys must commit as native map: {:?}",
        out_keys.block.decisions
    );
    let keys_meta = find_new_meta(&out_keys);
    assert_eq!(
        keys_meta.kind(),
        NativeMapKind::JsMap,
        "HostHashMap with keys() must stay Tier-2 JS Map to preserve insertion order"
    );
    assert!(
        keys_meta.unboxed_values(),
        "HostHashMap with only read-only keys() should allow unboxed_values"
    );
    assert!(
        out_keys
            .bodies
            .contains_key(&JsName::new("host_keys".to_owned())),
        "HostHashMap::keys must emit a native body"
    );

    let out_vmut = run_host_map(true);
    assert!(
        out_vmut.committed_native_types.contains(&host_hm_ty),
        "HostHashMap with values_mut() must commit as native map"
    );
    let vmut_meta = find_new_meta(&out_vmut);
    assert!(
        !vmut_meta.unboxed_values(),
        "HostHashMap with values_mut() MUST disable unboxed_values"
    );

    // Post-Phase-O consistency: once `out_vmut` committed `unboxed_values = false`, a
    // post-O re-run (`plan_and_commit_post_o`) after `values_mut()` was inlined away MUST
    // stay pinned to `unboxed_values = false` instead of flipping to `true` and diverging
    // from already-inlined `OpKind::NativeMap` ops in callers.
    assert!(
        !out_vmut.is_compatible_post_o_upgrade(&out_keys),
        "post-O upgrade must reject unboxed_values drift (false -> true)"
    );
    let out_post_o = {
        let id_entry = ItemId {
            definition: DefinitionId {
                crate_id: mires_crate,
                local_hash: 710,
            },
            instantiation: 710,
        };
        let id_hnew = ItemId {
            definition: DefinitionId {
                crate_id: mires_crate,
                local_hash: 711,
            },
            instantiation: 711,
        };
        let mut eb = FuncBuilder::new(id_entry, mk_sig(vec![], unit));
        let v_hm = eb.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: id_hnew,
                    link_name: s_new,
                },
                args: vec![],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            host_hm_ty,
            OriginId(0),
        );
        let _ = eb.op(
            FuncBuilder::ENTRY,
            OpKind::NativeMap(Box::new(mires_jir_ssa::repr::NativeMapOp {
                meta: vmut_meta,
                action: mires_jir_ssa::repr::NativeMapAction::Len { map: v_hm },
            })),
            u32_ty,
            OriginId(0),
        );
        let u = eb.op(
            FuncBuilder::ENTRY,
            OpKind::Aggregate {
                ty: unit,
                variant: 0,
                active_field: None,
                fields: Vec::new(),
            },
            unit,
            OriginId(0),
        );
        eb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(u)));
        let items = vec![
            mk_item(
                "entry",
                710,
                &interns,
                BodySemantic::Ordinary,
                mk_sig(vec![], unit),
                vec!["hm_new"],
                true,
            ),
            mk_item_with_path(
                &interns,
                ItemPathSpec {
                    name: "hm_new",
                    crate_id: mires_crate,
                    id_hash: 711,
                    debug_path: "mires::collections::map::HostHashMap::new",
                    path_id: p_host_new,
                    semantic: BodySemantic::Ordinary,
                    sig: mk_sig(vec![], host_hm_ty),
                    refs: vec![],
                    root: false,
                },
            ),
            mk_item_with_path(
                &interns,
                ItemPathSpec {
                    name: "host_keys",
                    crate_id: mires_crate,
                    id_hash: 712,
                    debug_path: "mires::collections::map::HostHashMap::keys",
                    path_id: p_host_keys,
                    semantic: BodySemantic::Ordinary,
                    sig: mk_sig(vec![ref_host_hm], host_keys_ty),
                    refs: vec![],
                    root: false,
                },
            ),
            mk_item_with_path(
                &interns,
                ItemPathSpec {
                    name: "host_values_mut",
                    crate_id: mires_crate,
                    id_hash: 713,
                    debug_path: "mires::collections::map::HostHashMap::values_mut",
                    path_id: p_host_vmut,
                    semantic: BodySemantic::Ordinary,
                    sig: mk_sig(vec![mut_host_hm], host_vmut_ty),
                    refs: vec![],
                    root: false,
                },
            ),
        ];
        let mut table = BTreeMap::new();
        let mut live = BTreeSet::new();
        for it in items {
            live.insert(it.name.clone());
            table.insert(it.name.clone(), it);
        }
        let mut funcs = BTreeMap::new();
        funcs.insert(JsName::new("entry".to_owned()), Ok(eb.finish()));
        let drop_glue = DropGlueIndex::default();
        let opts = Opts::default();
        let heap = HeapPlan::default();
        let cx = ReprCx {
            opts: &opts,
            heap: &heap,
            drop_glue: &drop_glue,
        };
        // Even plain `plan_and_commit` (without locked configs) must honor baked caller meta.
        let out_baked = plan_and_commit(&table, &funcs, &live, &cx);
        assert!(
            !find_new_meta(&out_baked).unboxed_values(),
            "baked boxed NativeMapMeta in caller must keep unboxed_values = false"
        );
        plan_and_commit_post_o(&table, &funcs, &live, &cx, &out_vmut)
    };
    assert!(
        !find_new_meta(&out_post_o).unboxed_values(),
        "plan_and_commit_post_o must pin unboxed_values = false to prior ReprOutcome"
    );
    assert!(
        out_vmut.is_compatible_post_o_upgrade(&out_post_o),
        "pinned post-O ReprOutcome must satisfy is_compatible_post_o_upgrade"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "multi-scenario fixture verifying fail-closed audit rules for each OpKind"
)]
fn audit_func_fails_closed_on_previously_wildcarded_ops() {
    use mires_jir_ssa::repr::{
        NativeMapAction, NativeMapMeta, NativeMapOp, NativeMapStorage, SpillSlot,
    };

    let mut f = build_plan_fixture();
    let u8_ty = TypeId(50);
    let mut u8_desc = mk_desc(
        50,
        TypeKind::Integer {
            signed: false,
            width: mires_object::jir::types::IntWidth::W8,
        },
        1,
        false,
    );
    u8_desc.js.byte_element = true;
    f.interns.types.insert(u8_desc);

    let ptr_u8 = TypeId(51);
    let mut ptr_u8_desc = mk_desc(
        51,
        TypeKind::RawPointer {
            pointee: u8_ty,
            mutable: false,
        },
        4,
        false,
    );
    ptr_u8_desc.js.shape = JsShape::Pointer(PointerForm::Slot);
    f.interns.types.insert(ptr_u8_desc);

    let ptr_map = TypeId(52);
    let mut ptr_map_desc = mk_desc(
        52,
        TypeKind::RawPointer {
            pointee: f.map_ty,
            mutable: false,
        },
        4,
        false,
    );
    ptr_map_desc.js.shape = JsShape::Pointer(PointerForm::Slot);
    f.interns.types.insert(ptr_map_desc);

    let slice_map = TypeId(53);
    let mut slice_map_desc = mk_desc(53, TypeKind::Slice(f.map_ty), 0, true);
    slice_map_desc.layout = LayoutFacts::unsized_layout(0, std::num::NonZeroU64::new(8).unwrap());
    f.interns.types.insert(slice_map_desc);
    let ref_slice_map = mk_ref(&mut f.interns, 54, slice_map, false);

    let container_ty = TypeId(55);
    let f_map_name = f.interns.intern_str("m");
    f.interns.types.insert(mk_desc(
        55,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 550,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: f_map_name,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Name(f_map_name),
                    ty: f.map_ty,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
        },
        24,
        true,
    ));
    let ptr_container = TypeId(56);
    let mut ptr_container_desc = mk_desc(
        56,
        TypeKind::RawPointer {
            pointee: container_ty,
            mutable: false,
        },
        4,
        false,
    );
    ptr_container_desc.js.shape = JsShape::Pointer(PointerForm::Slot);
    f.interns.types.insert(ptr_container_desc);

    let opt_map = mk_option(&mut f.interns, 57, f.map_ty);
    let u64_mut_ref = mk_ref(&mut f.interns, 58, f.u64_ty, true);

    let other_map_ty = TypeId(59);
    let other_map_desc = mk_desc(
        59,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 590,
            },
            args: vec![f.str_ty, f.u64_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: mires_object::jir::StrId(0),
                fields: IndexVec::new(),
                meta: StructMeta {
                    candidate: StructCandidate::BTreeMap(HeapAllocator::Global),
                    ..StructMeta::default()
                },
            },
        },
        24,
        true,
    );
    f.interns.types.insert(other_map_desc);

    let active_maps = BTreeSet::from([f.map_ty, other_map_ty]);
    let active_iters = BTreeMap::from([(f.iter_ty, BTreeSet::from([f.map_ty]))]);
    let table = BTreeMap::new();
    let supported = BTreeMap::new();
    let audited_vtables = BTreeSet::new();
    let virtual_audit = VirtualTraitAudit::default();
    let forwarding_shims = ForwardingShimIndex::default();
    let fn_ptr_audit = FnPtrAudit::default();
    let item_id = ItemId {
        definition: DefinitionId {
            crate_id: 1,
            local_hash: 999,
        },
        instantiation: 999,
    };

    let run_audit = |func: &Func| -> TypeAudit {
        let mut memo = AuditTypeMemo::default();
        let mut audit = TypeAudit::default();
        let is_audited_fn = |_: &str| false;
        let lookup_func = |_: &str| None;
        let pure_ptr_helpers = BTreeMap::new();
        let safe_pure_cast_helpers = BTreeSet::new();
        let safe_raw_view_helpers = BTreeSet::new();
        let excluded_replaced = BTreeMap::new();
        let shared = SharedFuncAudit {
            table: &table,
            core_crate_id: None,
            supported_map_items: &supported,
            excluded_replaced_bodies: &excluded_replaced,
            active_maps: &active_maps,
            active_iter_types: &active_iters,
            audited_vtables: &audited_vtables,
            virtual_audit: &virtual_audit,
            fn_ptr_audit: &fn_ptr_audit,
            forwarding_shims: &forwarding_shims,
            pure_ptr_helpers: &pure_ptr_helpers,
            safe_pure_cast_helpers: &safe_pure_cast_helpers,
            safe_raw_view_helpers: &safe_raw_view_helpers,
            is_audited_fn: &is_audited_fn,
            lookup_func: &lookup_func,
        };
        NativeTypeAuditor::new(
            "test_fn",
            &shared,
            func,
            &f.interns,
            AuditItemRole::default(),
            &mut memo,
            &mut audit,
        )
        .audit();
        audit
    };

    // 1. SpillRead producing a candidate map must fail closed.
    {
        let mut b = FuncBuilder::new(item_id, mk_sig(vec![], f.map_ty));
        let m = b.op(
            FuncBuilder::ENTRY,
            OpKind::SpillRead(SpillSlot::new(1).unwrap()),
            f.map_ty,
            O,
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(m)));
        let audit = run_audit(&b.finish());
        assert!(
            audit.disqualified_maps.contains(&f.map_ty),
            "SpillRead at candidate map type must disqualify map"
        );
    }

    // 2. SpillWrite consuming a candidate map must fail closed.
    {
        let mut b = FuncBuilder::new(item_id, mk_sig(vec![f.map_ty], f.unit));
        let m = b.param(f.map_ty, O);
        b.effect(
            FuncBuilder::ENTRY,
            OpKind::SpillWrite {
                index: SpillSlot::new(1).unwrap(),
                v: m,
            },
            O,
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
        let audit = run_audit(&b.finish());
        assert!(
            audit.disqualified_maps.contains(&f.map_ty),
            "SpillWrite of candidate map must disqualify map"
        );
    }

    // 3. BinaryOp::Offset on `*const Map` must disqualify, while `*const ContainerWithMap` stays legal.
    {
        let mut b = FuncBuilder::new(item_id, mk_sig(vec![ptr_map, f.usize_ty], ptr_map));
        let p = b.param(ptr_map, O);
        let off = b.param(f.usize_ty, O);
        let q = b.op(
            FuncBuilder::ENTRY,
            OpKind::Binary {
                op: BinaryOp::Offset,
                l: p,
                r: off,
                ty: ptr_map,
            },
            ptr_map,
            O,
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(q)));
        let audit = run_audit(&b.finish());
        assert!(
            audit.disqualified_maps.contains(&f.map_ty),
            "BinaryOp::Offset on direct *const Map must disqualify map"
        );

        let mut b_ok = FuncBuilder::new(
            item_id,
            mk_sig(vec![ptr_container, f.usize_ty], ptr_container),
        );
        let pc = b_ok.param(ptr_container, O);
        let off2 = b_ok.param(f.usize_ty, O);
        let qc = b_ok.op(
            FuncBuilder::ENTRY,
            OpKind::Binary {
                op: BinaryOp::Offset,
                l: pc,
                r: off2,
                ty: ptr_container,
            },
            ptr_container,
            O,
        );
        b_ok.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(qc)));
        let audit_ok = run_audit(&b_ok.finish());
        assert!(
            !audit_ok.disqualified_maps.contains(&f.map_ty),
            "BinaryOp::Offset on container pointer holding Map should remain legal"
        );
    }

    // 4. Discriminant on direct Map / SetDiscriminant on active Iter must disqualify,
    //    while Discriminant on Option<Map> remains legal.
    {
        let mut b = FuncBuilder::new(item_id, mk_sig(vec![f.map_ty], f.usize_ty));
        let m = b.param(f.map_ty, O);
        let d = b.op(FuncBuilder::ENTRY, OpKind::Discriminant(m), f.usize_ty, O);
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(d)));
        assert!(
            run_audit(&b.finish()).disqualified_maps.contains(&f.map_ty),
            "Discriminant on direct Map must disqualify map"
        );

        let mut b_it = FuncBuilder::new(item_id, mk_sig(vec![f.iter_ty], f.unit));
        let it = b_it.param(f.iter_ty, O);
        b_it.effect(
            FuncBuilder::ENTRY,
            OpKind::SetDiscriminant {
                base: it,
                variant: 0,
            },
            O,
        );
        b_it.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
        assert!(
            run_audit(&b_it.finish())
                .disqualified_maps
                .contains(&f.map_ty),
            "SetDiscriminant on active iterator must disqualify owning map"
        );

        let mut b_opt = FuncBuilder::new(item_id, mk_sig(vec![opt_map], f.usize_ty));
        let om = b_opt.param(opt_map, O);
        let d_opt = b_opt.op(FuncBuilder::ENTRY, OpKind::Discriminant(om), f.usize_ty, O);
        b_opt.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(d_opt)));
        assert!(
            !run_audit(&b_opt.finish())
                .disqualified_maps
                .contains(&f.map_ty),
            "Discriminant on Option<Map> should remain legal"
        );
    }

    // 5. SliceView punning `*const u8 -> &[Map]` must disqualify, while `*const Map -> &[Map]` stays legal.
    {
        let mut b_bad = FuncBuilder::new(item_id, mk_sig(vec![ptr_u8, f.usize_ty], ref_slice_map));
        let p = b_bad.param(ptr_u8, O);
        let len = b_bad.param(f.usize_ty, O);
        let sv = b_bad.op(
            FuncBuilder::ENTRY,
            OpKind::SliceView { ptr: p, len },
            ref_slice_map,
            O,
        );
        b_bad.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(sv)));
        assert!(
            run_audit(&b_bad.finish())
                .disqualified_maps
                .contains(&f.map_ty),
            "SliceView punning *const u8 -> &[Map] must disqualify map"
        );

        let mut b_ok = FuncBuilder::new(item_id, mk_sig(vec![ptr_map, f.usize_ty], ref_slice_map));
        let p2 = b_ok.param(ptr_map, O);
        let len2 = b_ok.param(f.usize_ty, O);
        let sv2 = b_ok.op(
            FuncBuilder::ENTRY,
            OpKind::SliceView { ptr: p2, len: len2 },
            ref_slice_map,
            O,
        );
        b_ok.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(sv2)));
        assert!(
            !run_audit(&b_ok.finish())
                .disqualified_maps
                .contains(&f.map_ty),
            "SliceView matching *const Map -> &[Map] should remain legal"
        );
    }

    // 6. OpKind::NativeMap: boxed JsMap preserves !unboxed_values across pass-2 re-planning,
    //    escaping SlotReadRef(mutable) sets maps_with_mut_handle, and receiver mismatch fails closed.
    let boxed_meta = NativeMapMeta {
        map_ty: f.map_ty,
        key_ty: f.str_ty,
        storage: NativeMapStorage::JsMap {
            val_ty: f.u64_ty,
            unboxed_values: false,
            preserve_key: false,
            is_btree_str: true,
        },
        checks_hash_capacity: false,
    };
    {
        let mut b = FuncBuilder::new(item_id, mk_sig(vec![f.map_ref], f.usize_ty));
        let m = b.param(f.map_ref, O);
        let len = b.op(
            FuncBuilder::ENTRY,
            OpKind::NativeMap(Box::new(NativeMapOp {
                meta: boxed_meta,
                action: NativeMapAction::Len { map: m },
            })),
            f.usize_ty,
            O,
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(len)));
        let audit = run_audit(&b.finish());
        assert!(
            !audit.disqualified_maps.contains(&f.map_ty),
            "consistent NativeMap::Len must not disqualify map"
        );
        assert!(
            audit.maps_with_mut_handle.contains(&f.map_ty),
            "boxed Tier-2 NativeMap must preserve maps_with_mut_handle across pass-2 re-planning"
        );
    }
    {
        let mut b = FuncBuilder::new(item_id, mk_sig(vec![other_map_ty], f.usize_ty));
        let wrong_m = b.param(other_map_ty, O);
        let len = b.op(
            FuncBuilder::ENTRY,
            OpKind::NativeMap(Box::new(NativeMapOp {
                meta: boxed_meta,
                action: NativeMapAction::Len { map: wrong_m },
            })),
            f.usize_ty,
            O,
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(len)));
        let audit = run_audit(&b.finish());
        assert!(
            audit.disqualified_maps.contains(&f.map_ty)
                && audit.disqualified_maps.contains(&other_map_ty),
            "mismatched NativeMap receiver must disqualify both meta.map_ty and receiver map"
        );
    }
    {
        let unboxed_meta = NativeMapMeta {
            storage: NativeMapStorage::JsMap {
                val_ty: f.u64_ty,
                unboxed_values: true,
                preserve_key: false,
                is_btree_str: true,
            },
            ..boxed_meta
        };
        let mut b = FuncBuilder::new(item_id, mk_sig(vec![f.map_mut_ref, f.map_ty], u64_mut_ref));
        let m = b.param(f.map_mut_ref, O);
        let tok = b.param(f.map_ty, O);
        let r = b.op(
            FuncBuilder::ENTRY,
            OpKind::NativeMap(Box::new(NativeMapOp {
                meta: unboxed_meta,
                action: NativeMapAction::SlotReadRef {
                    map: m,
                    slot: tok,
                    mutable: true,
                },
            })),
            u64_mut_ref,
            O,
        );
        b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(r)));
        let audit = run_audit(&b.finish());
        assert!(
            !audit.disqualified_maps.contains(&f.map_ty),
            "escaping SlotReadRef(mutable) should not disqualify map"
        );
        assert!(
            audit.maps_with_mut_handle.contains(&f.map_ty),
            "escaping SlotReadRef(mutable) must force maps_with_mut_handle"
        );
    }
}

struct TransparentHostMapFixture {
    interns: Interns,
    u32_ty: TypeId,
    bool_ty: TypeId,
    host_hm_ty: TypeId,
    ref_host_hm: TypeId,
    s_new: mires_object::jir::StrId,
    p_host_new: mires_object::jir::StrId,
}

fn transparent_host_map_fixture() -> TransparentHostMapFixture {
    use mires_object::jir::types::{FieldIdx, TransparentField};

    let mut interns = Interns::default();
    let s_inner = interns.intern_str("HostMapInner");
    let s_host_hm = interns.intern_str("HostHashMap");
    let s_new = interns.intern_str("hm_new");
    let p_host_new = interns.intern_str("mires::collections::map::HostHashMap::new");

    let u32_ty = TypeId(2);
    let bool_ty = TypeId(3);
    let inner_ty = TypeId(4);
    let host_hm_ty = TypeId(5);
    let ref_host_hm = TypeId(6);
    let mires_crate = 77;

    interns.types.insert(mk_desc(
        2,
        TypeKind::Integer {
            signed: false,
            width: mires_object::jir::types::IntWidth::W32,
        },
        4,
        false,
    ));
    interns.types.insert(mk_desc(3, TypeKind::Bool, 1, false));
    interns.types.insert(mk_desc(
        4,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: mires_crate,
                local_hash: 4,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_inner,
                fields: IndexVec::new(),
                meta: StructMeta::default(),
            },
        },
        4,
        false,
    ));
    let mut host_hm_desc = mk_desc(
        5,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: mires_crate,
                local_hash: 5,
            },
            args: vec![u32_ty, u32_ty],
            abi: NominalAbi::Transparent,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_host_hm,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Transparent,
                    ty: inner_ty,
                    offset: 0,
                }]),
                meta: StructMeta {
                    boundary_kind: StructBoundaryKind::HostHashMap,
                    ..StructMeta::default()
                },
            },
        },
        4,
        true,
    );
    // Real `HostHashMap<K, V>` is `#[repr(transparent)]`, so `types.peeled(host_hm_ty)` strips
    // the wrapper to `inner_ty != host_hm_ty`, while `collection_kind_of` preserves `host_hm_ty`.
    host_hm_desc.js.transparent = Some(TransparentField {
        field: FieldIdx(0),
        ty: inner_ty,
    });
    host_hm_desc.js.peeled = inner_ty;
    interns.types.insert(host_hm_desc);
    interns.types.insert(mk_desc(
        6,
        TypeKind::Reference {
            mutable: false,
            pointee: host_hm_ty,
        },
        4,
        false,
    ));
    TransparentHostMapFixture {
        interns,
        u32_ty,
        bool_ty,
        host_hm_ty,
        ref_host_hm,
        s_new,
        p_host_new,
    }
}

#[test]
fn transparent_host_hash_map_inlined_slot_is_hit_survives_post_o_audit() {
    use mires_jir_ssa::repr::{Carrier, NativeMapAction, NativeMapKey, NativeMapOp};

    let TransparentHostMapFixture {
        interns,
        u32_ty,
        bool_ty,
        host_hm_ty,
        ref_host_hm,
        s_new,
        p_host_new,
    } = transparent_host_map_fixture();
    let mires_crate = 77;
    let id_entry = ItemId {
        definition: DefinitionId {
            crate_id: mires_crate,
            local_hash: 810,
        },
        instantiation: 810,
    };
    let id_hnew = ItemId {
        definition: DefinitionId {
            crate_id: mires_crate,
            local_hash: 811,
        },
        instantiation: 811,
    };
    let mut table = BTreeMap::new();
    let mut live = BTreeSet::new();
    for it in [
        mk_item(
            "entry",
            810,
            &interns,
            BodySemantic::Ordinary,
            mk_sig(vec![u32_ty], bool_ty),
            vec!["hm_new"],
            true,
        ),
        mk_item_with_path(
            &interns,
            ItemPathSpec {
                name: "hm_new",
                crate_id: mires_crate,
                id_hash: 811,
                debug_path: "mires::collections::map::HostHashMap::new",
                path_id: p_host_new,
                semantic: BodySemantic::Ordinary,
                sig: mk_sig(vec![], host_hm_ty),
                refs: vec![],
                root: false,
            },
        ),
    ] {
        live.insert(it.name.clone());
        table.insert(it.name.clone(), it);
    }
    let drop_glue = DropGlueIndex::default();
    let opts = Opts::default();
    let heap = HeapPlan::default();
    let cx = ReprCx {
        opts: &opts,
        heap: &heap,
        drop_glue: &drop_glue,
    };

    // Pass 1 (pre-Phase-O): `HostHashMap::new` commits as a native map with canonical unpeeled
    // `meta.map_ty == host_hm_ty`.
    let mut eb_pre = FuncBuilder::new(id_entry, mk_sig(vec![u32_ty], bool_ty));
    let _k_pre = eb_pre.param(u32_ty, OriginId(0));
    let _m_pre = eb_pre.op(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: id_hnew,
                link_name: s_new,
            },
            args: Vec::new(),
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        },
        host_hm_ty,
        OriginId(0),
    );
    let f_lit = eb_pre.op(
        FuncBuilder::ENTRY,
        OpKind::Const(ConstTree::Scalar {
            bits: 0,
            width: mires_object::jir::types::IntWidth::W8,
        }),
        bool_ty,
        OriginId(0),
    );
    eb_pre.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(f_lit)));
    let mut funcs_pre = BTreeMap::new();
    funcs_pre.insert(JsName::new("entry".to_owned()), Ok(eb_pre.finish()));
    let out_pre = plan_and_commit(&table, &funcs_pre, &live, &cx);
    assert!(
        out_pre.committed_native_types.contains(&host_hm_ty),
        "transparent HostHashMap must commit in pre-O pass"
    );
    let committed_meta = out_pre
        .ssa_bodies
        .get(&JsName::new("hm_new".to_owned()))
        .expect("hm_new SSA body")
        .blocks
        .iter()
        .flat_map(|b| b.plain_ops.iter())
        .find_map(|op| {
            if let OpKind::NativeMap(m) = &op.kind {
                Some(m.meta)
            } else {
                None
            }
        })
        .expect("hm_new NativeMapMeta");
    assert_eq!(
        committed_meta.map_ty, host_hm_ty,
        "NativeMapMeta.map_ty must keep unpeeled HostHashMap identity"
    );

    // Pass 2 (post-Phase-O): caller now contains an inlined `Probe` + `SlotIsHit` whose slot
    // operand has the unpeeled `host_hm_ty`. `audit_native_map` must not peel away the
    // transparent `HostHashMap` identity and falsely disqualify it.
    let run_post_o = |slot_is_mismatched: bool| {
        let mut eb = FuncBuilder::new(id_entry, mk_sig(vec![u32_ty], bool_ty));
        let k = eb.param(u32_ty, OriginId(0));
        let cell = eb.cell(host_hm_ty, false, OriginId(0));
        eb.effect(FuncBuilder::ENTRY, OpKind::CellAlloc(cell), OriginId(0));
        let v_hm = eb.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: id_hnew,
                    link_name: s_new,
                },
                args: Vec::new(),
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            host_hm_ty,
            OriginId(0),
        );
        eb.effect(
            FuncBuilder::ENTRY,
            OpKind::CellStore { cell, v: v_hm },
            OriginId(0),
        );
        let mref = eb.op(
            FuncBuilder::ENTRY,
            OpKind::BorrowView {
                root: Root::Cell(cell),
                path: Vec::new(),
                mutable: false,
            },
            ref_host_hm,
            OriginId(0),
        );
        let tok = eb.op_with_carrier(
            FuncBuilder::ENTRY,
            OpKind::NativeMap(Box::new(NativeMapOp {
                meta: committed_meta,
                action: NativeMapAction::Probe {
                    map: mref,
                    key: NativeMapKey::Direct {
                        val: k,
                        is_bool: false,
                    },
                },
            })),
            host_hm_ty,
            Carrier::NativeMap,
            OriginId(0),
        );
        let hit = eb.op(
            FuncBuilder::ENTRY,
            OpKind::NativeMap(Box::new(NativeMapOp {
                meta: committed_meta,
                action: NativeMapAction::SlotIsHit {
                    slot: if slot_is_mismatched { k } else { tok },
                },
            })),
            bool_ty,
            OriginId(0),
        );
        eb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(hit)));
        let mut funcs = BTreeMap::new();
        funcs.insert(JsName::new("entry".to_owned()), Ok(eb.finish()));
        plan_and_commit_post_o(&table, &funcs, &live, &cx, &out_pre)
    };

    let out_post_o = run_post_o(false);
    assert!(
        out_post_o.committed_native_types.contains(&host_hm_ty),
        "transparent HostHashMap with inlined Probe + SlotIsHit must stay committed in post-O pass"
    );
    assert!(
        out_pre.is_compatible_post_o_upgrade(&out_post_o),
        "transparent HostHashMap post-O pass must satisfy is_compatible_post_o_upgrade (so Utf16StrPlan stays enabled)"
    );

    let out_mismatch = run_post_o(true);
    assert!(
        !out_mismatch.committed_native_types.contains(&host_hm_ty),
        "mismatched SlotIsHit operand type must still fail closed and disqualify the map"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "constructs un-inlined Weak::drop, NonNull::cast, is_dangling, and adversarial callers"
)]
fn thin_lto_un_inlined_weak_drop_and_is_dangling_preserve_native_hashmap() {
    use mires_jir_ssa::repr::{BlockTarget, CallLikeThrowingOpKind};
    use mires_object::jir::semantic::{DirectItemRef, DropGlue};
    use mires_object::jir::types::TransparentField;

    #[derive(Clone, Copy)]
    enum Mode {
        ValidUnInlined,
        RogueCallerEscapesBytePtr,
        CustomAllocatorDeallocate,
        AddressTakenCastHelper,
    }

    let mut interns = Interns::new();
    let core_crate = 10;
    let alloc_crate = 11;
    let std_crate = 12;

    let unit = TypeId(1);
    let u32_ty = TypeId(2);
    let u8_ty = TypeId(3);
    let bool_ty = TypeId(4);
    let rs_ty = TypeId(5);
    let hm_ty = TypeId(6);
    let rc_inner_ty = TypeId(7);
    let raw_mut_rc = TypeId(8);
    let raw_const_rc = TypeId(9);
    let nn_rc = TypeId(10);
    let raw_u8 = TypeId(11);
    let nn_u8 = TypeId(12);
    let raw_unit = TypeId(13);
    let global_ty = TypeId(14);
    let ref_global = TypeId(15);
    let layout_ty = TypeId(16);

    let s_rs = interns.intern_str("RandomState");
    let s_hm = interns.intern_str("HashMap");
    let s_rc_inner = interns.intern_str("RcInner");
    let s_nn = interns.intern_str("NonNull");
    let s_global = interns.intern_str("Global");
    let s_layout = interns.intern_str("Layout");
    let f_strong = interns.intern_str("strong");
    let f_value = interns.intern_str("value");

    interns
        .types
        .insert(mk_desc(1, TypeKind::Tuple(vec![]), 0, false));
    interns.types.insert(mk_desc(
        2,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        4,
        false,
    ));
    let mut u8_desc = mk_desc(
        3,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W8,
        },
        1,
        false,
    );
    u8_desc.js.byte_element = true;
    interns.types.insert(u8_desc);
    interns.types.insert(mk_desc(4, TypeKind::Bool, 1, false));
    interns.types.insert(mk_desc(
        5,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: std_crate,
                local_hash: 99,
            },
            args: vec![],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_rs,
                fields: IndexVec::new(),
                meta: StructMeta::default(),
            },
        },
        16,
        false,
    ));
    interns.types.insert(mk_desc(
        6,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: std_crate,
                local_hash: 100,
            },
            args: vec![u32_ty, u32_ty, rs_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_hm,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Index(0),
                    ty: u32_ty,
                    offset: 0,
                }]),
                meta: StructMeta {
                    boundary_kind: StructBoundaryKind::StdHashMap,
                    ..StructMeta::default()
                },
            },
        },
        24,
        true,
    ));
    interns.types.insert(mk_desc(
        7,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: alloc_crate,
                local_hash: 101,
            },
            args: vec![hm_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_rc_inner,
                fields: IndexVec::from(vec![
                    FieldDescriptor {
                        key: FieldKey::Name(f_strong),
                        ty: u32_ty,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: FieldKey::Name(f_value),
                        ty: hm_ty,
                        offset: 4,
                    },
                ]),
                meta: StructMeta::default(),
            },
        },
        28,
        true,
    ));
    for (id, mutable, pointee) in [
        (8, true, rc_inner_ty),
        (9, false, rc_inner_ty),
        (11, true, u8_ty),
        (13, false, unit),
    ] {
        interns.types.insert(mk_desc(
            id,
            TypeKind::RawPointer { mutable, pointee },
            4,
            false,
        ));
    }
    for (id, hash, arg, inner) in [(10, 102, rc_inner_ty, raw_mut_rc), (12, 102, u8_ty, raw_u8)] {
        let mut nn = mk_desc(
            id,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: core_crate,
                    local_hash: hash,
                },
                args: vec![arg],
                abi: NominalAbi::Transparent,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_nn,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Transparent,
                        ty: inner,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            4,
            false,
        );
        nn.js.transparent = Some(TransparentField {
            field: FieldIdx(0),
            ty: inner,
        });
        nn.js.peeled = inner;
        interns.types.insert(nn);
    }
    interns.types.insert(mk_desc(
        14,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: alloc_crate,
                local_hash: 103,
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
    ));
    interns.types.insert(mk_desc(
        15,
        TypeKind::Reference {
            mutable: false,
            pointee: global_ty,
        },
        4,
        false,
    ));
    interns.types.insert(mk_desc(
        16,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: core_crate,
                local_hash: 104,
            },
            args: vec![],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_layout,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Index(0),
                    ty: u32_ty,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
        },
        4,
        false,
    ));

    let mk_ref = |interns: &mut Interns, crate_id: u64, h: u64, name: &str| DirectItemRef {
        item: ItemId {
            definition: DefinitionId {
                crate_id,
                local_hash: h,
            },
            instantiation: u128::from(h),
        },
        link_name: interns.intern_str(name),
    };
    let r_hm_new = mk_ref(&mut interns, std_crate, 701, "hm_new");
    let r_nn_as_ptr = mk_ref(&mut interns, core_crate, 702, "nn_as_ptr");
    let r_nn_cast_u8 = mk_ref(&mut interns, core_crate, 703, "nn_cast_u8");
    let r_ptr_cast_unit = mk_ref(&mut interns, core_crate, 704, "ptr_cast_unit");
    let r_unit_addr = mk_ref(&mut interns, core_crate, 705, "unit_addr");
    let r_is_dangling = mk_ref(&mut interns, alloc_crate, 706, "is_dangling");
    let r_weak_drop = mk_ref(&mut interns, alloc_crate, 707, "weak_drop");
    let r_dealloc_global = mk_ref(&mut interns, alloc_crate, 708, "dealloc_global");
    let r_dealloc_custom = mk_ref(&mut interns, alloc_crate, 709, "dealloc_custom");
    let r_rogue = mk_ref(&mut interns, 1, 710, "rogue_caller");

    let p_hm_new = "std::collections::hash::map::HashMap::new";
    let p_nn_as_ptr = "core::ptr::non_null::NonNull::as_ptr";
    let p_nn_cast_u8 = "core::ptr::non_null::NonNull::cast";
    let p_ptr_cast_unit = "core::ptr::const_ptr::cast";
    let p_unit_addr = "core::ptr::const_ptr::addr";
    let p_is_dangling = "alloc::rc::is_dangling";
    let p_weak_drop = "<alloc::rc::Weak<HashMap> as core::ops::Drop>::drop";
    let p_dealloc_global =
        "<&alloc::alloc::Global as alloc::alloc::ManagedDealloc>::deallocate_managed";
    let p_dealloc_std_global =
        "<&std::alloc::Global as alloc::alloc::ManagedDealloc>::deallocate_managed";
    let p_dealloc_custom = "<app::EvilAlloc as alloc::alloc::ManagedDealloc>::deallocate_managed";
    let p_rogue = "app::rogue_caller";

    let id_hm_new = interns.intern_str(p_hm_new);
    let id_nn_as_ptr = interns.intern_str(p_nn_as_ptr);
    let id_nn_cast_u8 = interns.intern_str(p_nn_cast_u8);
    let id_ptr_cast_unit = interns.intern_str(p_ptr_cast_unit);
    let id_unit_addr = interns.intern_str(p_unit_addr);
    let id_is_dangling = interns.intern_str(p_is_dangling);
    let id_weak_drop = interns.intern_str(p_weak_drop);
    let id_dealloc_global = interns.intern_str(p_dealloc_global);
    let id_dealloc_custom = interns.intern_str(p_dealloc_custom);
    let id_rogue = interns.intern_str(p_rogue);

    let run = |mode: Mode| -> ReprOutcome {
        let entry_sig = mk_sig(vec![], unit);
        let mut eb = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 1,
                },
                instantiation: 1,
            },
            entry_sig.clone(),
        );
        let _hm = eb.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: r_hm_new.item,
                    link_name: r_hm_new.link_name,
                },
                args: vec![],
                semantic: CallSemantic::Ordinary,
                track_caller: CallerLocation::None,
            },
            hm_ty,
            O,
        );
        eb.terminate(FuncBuilder::ENTRY, RTerm::Return(None));

        // Un-inlined `NonNull::<RcInner<HashMap>>::as_ptr` (`SamePointee`)
        let sig_as_ptr = mk_sig(vec![nn_rc], raw_mut_rc);
        let mut b_as_ptr = FuncBuilder::new(r_nn_as_ptr.item, sig_as_ptr.clone());
        let p = b_as_ptr.param(nn_rc, O);
        let raw = b_as_ptr.op(
            FuncBuilder::ENTRY,
            OpKind::Cast {
                kind: CastKind::Transmute,
                v: p,
                from: nn_rc,
                to: raw_mut_rc,
            },
            raw_mut_rc,
            O,
        );
        b_as_ptr.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(raw)));

        // Un-inlined `NonNull::<RcInner<HashMap>>::cast::<u8>` using `RTerm::Invoke` (`ToBytePtr`)
        let sig_cast_u8 = mk_sig(vec![nn_rc], nn_u8);
        let mut b_cast_u8 = FuncBuilder::new(r_nn_cast_u8.item, sig_cast_u8.clone());
        let p = b_cast_u8.param(nn_rc, O);
        let b_norm = b_cast_u8.block();
        let b_uw = b_cast_u8.block();
        let raw = b_cast_u8.invoke_op(
            FuncBuilder::ENTRY,
            CallLikeThrowingOpKind::Call {
                callee: RCallee::Direct {
                    item: r_nn_as_ptr.item,
                    link_name: r_nn_as_ptr.link_name,
                },
                args: vec![p],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            raw_mut_rc,
            O,
            BlockTarget::bare(b_norm),
            BlockTarget::bare(b_uw),
        );
        b_cast_u8.effect(
            b_uw,
            OpKind::Drop {
                root: Root::Value(p),
                path: vec![],
                glue: DropGlue::None,
            },
            O,
        );
        b_cast_u8.terminate(b_uw, RTerm::Throw(None));
        let u8p = b_cast_u8.op(
            b_norm,
            OpKind::Cast {
                kind: CastKind::PtrToPtr,
                v: raw,
                from: raw_mut_rc,
                to: raw_u8,
            },
            raw_u8,
            O,
        );
        let nn = b_cast_u8.op(
            b_norm,
            OpKind::Cast {
                kind: CastKind::Transmute,
                v: u8p,
                from: raw_u8,
                to: nn_u8,
            },
            nn_u8,
            O,
        );
        b_cast_u8.terminate(b_norm, RTerm::Return(Some(nn)));

        // Un-inlined `const_ptr::cast::<()>` (`ToZstPtr`), `const_ptr::<()>::addr` (`PtrToIntAddr`),
        // and `alloc::rc::is_dangling` (`SentinelPred`).
        let sig_cast_unit = mk_sig(vec![raw_const_rc], raw_unit);
        let mut b_cast_unit = FuncBuilder::new(r_ptr_cast_unit.item, sig_cast_unit.clone());
        let p = b_cast_unit.param(raw_const_rc, O);
        let zp = b_cast_unit.op(
            FuncBuilder::ENTRY,
            OpKind::Cast {
                kind: CastKind::PtrToPtr,
                v: p,
                from: raw_const_rc,
                to: raw_unit,
            },
            raw_unit,
            O,
        );
        b_cast_unit.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(zp)));

        let sig_unit_addr = mk_sig(vec![raw_unit], u32_ty);
        let mut b_unit_addr = FuncBuilder::new(r_unit_addr.item, sig_unit_addr.clone());
        let p = b_unit_addr.param(raw_unit, O);
        let a = b_unit_addr.op(
            FuncBuilder::ENTRY,
            OpKind::Cast {
                kind: CastKind::Transmute,
                v: p,
                from: raw_unit,
                to: u32_ty,
            },
            u32_ty,
            O,
        );
        b_unit_addr.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(a)));

        let sig_is_dangling = mk_sig(vec![raw_const_rc], bool_ty);
        let mut b_is_dangling = FuncBuilder::new(r_is_dangling.item, sig_is_dangling.clone());
        let p = b_is_dangling.param(raw_const_rc, O);
        let zp = b_is_dangling.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: r_ptr_cast_unit.item,
                    link_name: r_ptr_cast_unit.link_name,
                },
                args: vec![p],
                semantic: CallSemantic::Ordinary,
                track_caller: CallerLocation::None,
            },
            raw_unit,
            O,
        );
        let a = b_is_dangling.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: r_unit_addr.item,
                    link_name: r_unit_addr.link_name,
                },
                args: vec![zp],
                semantic: CallSemantic::Ordinary,
                track_caller: CallerLocation::None,
            },
            u32_ty,
            O,
        );
        let c_max = b_is_dangling.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Scalar {
                bits: u128::from(u32::MAX),
                width: IntWidth::W32,
            }),
            u32_ty,
            O,
        );
        let eq = b_is_dangling.op(
            FuncBuilder::ENTRY,
            OpKind::Binary {
                op: BinaryOp::Eq,
                l: a,
                r: c_max,
                ty: u32_ty,
            },
            bool_ty,
            O,
        );
        b_is_dangling.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(eq)));

        // Un-inlined `Weak::drop` calling `nn_as_ptr`, `is_dangling`, `nn_cast_u8`, and deallocator.
        let dealloc_ref = if matches!(mode, Mode::CustomAllocatorDeallocate) {
            r_dealloc_custom
        } else {
            r_dealloc_global
        };
        let sig_weak_drop = mk_sig(vec![nn_rc, ref_global, layout_ty], bool_ty);
        let mut b_weak_drop = FuncBuilder::new(r_weak_drop.item, sig_weak_drop.clone());
        let p_nn = b_weak_drop.param(nn_rc, O);
        let p_glob = b_weak_drop.param(ref_global, O);
        let p_lay = b_weak_drop.param(layout_ty, O);
        let p_raw = b_weak_drop.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: r_nn_as_ptr.item,
                    link_name: r_nn_as_ptr.link_name,
                },
                args: vec![p_nn],
                semantic: CallSemantic::Ordinary,
                track_caller: CallerLocation::None,
            },
            raw_mut_rc,
            O,
        );
        let p_const = b_weak_drop.op(
            FuncBuilder::ENTRY,
            OpKind::Cast {
                kind: CastKind::PtrToPtr,
                v: p_raw,
                from: raw_mut_rc,
                to: raw_const_rc,
            },
            raw_const_rc,
            O,
        );
        let dang = b_weak_drop.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: r_is_dangling.item,
                    link_name: r_is_dangling.link_name,
                },
                args: vec![p_const],
                semantic: CallSemantic::Ordinary,
                track_caller: CallerLocation::None,
            },
            bool_ty,
            O,
        );
        let p_u8 = b_weak_drop.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: r_nn_cast_u8.item,
                    link_name: r_nn_cast_u8.link_name,
                },
                args: vec![p_nn],
                semantic: CallSemantic::Ordinary,
                track_caller: CallerLocation::None,
            },
            nn_u8,
            O,
        );
        b_weak_drop.effect(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: dealloc_ref.item,
                    link_name: dealloc_ref.link_name,
                },
                args: vec![p_glob, p_u8, p_lay],
                semantic: CallSemantic::Ordinary,
                track_caller: CallerLocation::None,
            },
            O,
        );
        b_weak_drop.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(dang)));

        let sig_dealloc = mk_sig(vec![ref_global, nn_u8, layout_ty], unit);
        let mk_nop_dealloc = |id: ItemId| {
            let mut b = FuncBuilder::new(id, sig_dealloc.clone());
            let (_p0, _p1, _p2) = (
                b.param(ref_global, O),
                b.param(nn_u8, O),
                b.param(layout_ty, O),
            );
            b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
            b.finish()
        };

        let mut table = BTreeMap::new();
        let mut live = BTreeSet::new();
        let mut funcs: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::new();
        let mut entry_refs = vec!["hm_new", "weak_drop"];
        if matches!(
            mode,
            Mode::RogueCallerEscapesBytePtr | Mode::AddressTakenCastHelper
        ) {
            entry_refs.push("rogue_caller");
        }
        let dealloc_name = if matches!(mode, Mode::CustomAllocatorDeallocate) {
            "dealloc_custom"
        } else {
            "dealloc_global"
        };
        for item in [
            mk_item(
                "entry",
                1,
                &interns,
                BodySemantic::Ordinary,
                entry_sig,
                entry_refs,
                true,
            ),
            mk_item_with_path(
                &interns,
                ItemPathSpec {
                    name: "hm_new",
                    crate_id: std_crate,
                    id_hash: 701,
                    debug_path: p_hm_new,
                    path_id: id_hm_new,
                    semantic: BodySemantic::Ordinary,
                    sig: mk_sig(vec![], hm_ty),
                    refs: vec![],
                    root: false,
                },
            ),
            mk_item_with_path(
                &interns,
                ItemPathSpec {
                    name: "nn_as_ptr",
                    crate_id: core_crate,
                    id_hash: 702,
                    debug_path: p_nn_as_ptr,
                    path_id: id_nn_as_ptr,
                    semantic: BodySemantic::Ordinary,
                    sig: sig_as_ptr,
                    refs: vec![],
                    root: false,
                },
            ),
            mk_item_with_path(
                &interns,
                ItemPathSpec {
                    name: "nn_cast_u8",
                    crate_id: core_crate,
                    id_hash: 703,
                    debug_path: p_nn_cast_u8,
                    path_id: id_nn_cast_u8,
                    semantic: BodySemantic::Ordinary,
                    sig: sig_cast_u8,
                    refs: vec!["nn_as_ptr"],
                    root: false,
                },
            ),
            mk_item_with_path(
                &interns,
                ItemPathSpec {
                    name: "ptr_cast_unit",
                    crate_id: core_crate,
                    id_hash: 704,
                    debug_path: p_ptr_cast_unit,
                    path_id: id_ptr_cast_unit,
                    semantic: BodySemantic::Ordinary,
                    sig: sig_cast_unit,
                    refs: vec![],
                    root: false,
                },
            ),
            mk_item_with_path(
                &interns,
                ItemPathSpec {
                    name: "unit_addr",
                    crate_id: core_crate,
                    id_hash: 705,
                    debug_path: p_unit_addr,
                    path_id: id_unit_addr,
                    semantic: BodySemantic::Ordinary,
                    sig: sig_unit_addr,
                    refs: vec![],
                    root: false,
                },
            ),
            mk_item_with_path(
                &interns,
                ItemPathSpec {
                    name: "is_dangling",
                    crate_id: alloc_crate,
                    id_hash: 706,
                    debug_path: p_is_dangling,
                    path_id: id_is_dangling,
                    semantic: BodySemantic::Ordinary,
                    sig: sig_is_dangling,
                    refs: vec!["ptr_cast_unit", "unit_addr"],
                    root: false,
                },
            ),
            mk_item_with_path(
                &interns,
                ItemPathSpec {
                    name: "weak_drop",
                    crate_id: alloc_crate,
                    id_hash: 707,
                    debug_path: p_weak_drop,
                    path_id: id_weak_drop,
                    semantic: BodySemantic::Ordinary,
                    sig: sig_weak_drop,
                    refs: vec!["nn_as_ptr", "is_dangling", "nn_cast_u8", dealloc_name],
                    root: false,
                },
            ),
            mk_item_with_path(
                &interns,
                ItemPathSpec {
                    name: "dealloc_global",
                    crate_id: alloc_crate,
                    id_hash: 708,
                    debug_path: p_dealloc_global,
                    path_id: id_dealloc_global,
                    semantic: BodySemantic::Ordinary,
                    sig: sig_dealloc.clone(),
                    refs: vec![],
                    root: false,
                },
            ),
            mk_item_with_path(
                &interns,
                ItemPathSpec {
                    name: "dealloc_custom",
                    crate_id: alloc_crate,
                    id_hash: 709,
                    debug_path: p_dealloc_custom,
                    path_id: id_dealloc_custom,
                    semantic: BodySemantic::Ordinary,
                    sig: sig_dealloc.clone(),
                    refs: vec![],
                    root: false,
                },
            ),
        ] {
            live.insert(item.name.clone());
            table.insert(item.name.clone(), item);
        }

        funcs.insert(JsName::new("entry".to_owned()), Ok(eb.finish()));
        funcs.insert(JsName::new("nn_as_ptr".to_owned()), Ok(b_as_ptr.finish()));
        funcs.insert(JsName::new("nn_cast_u8".to_owned()), Ok(b_cast_u8.finish()));
        funcs.insert(
            JsName::new("ptr_cast_unit".to_owned()),
            Ok(b_cast_unit.finish()),
        );
        funcs.insert(
            JsName::new("unit_addr".to_owned()),
            Ok(b_unit_addr.finish()),
        );
        funcs.insert(
            JsName::new("is_dangling".to_owned()),
            Ok(b_is_dangling.finish()),
        );
        funcs.insert(
            JsName::new("weak_drop".to_owned()),
            Ok(b_weak_drop.finish()),
        );
        funcs.insert(
            JsName::new("dealloc_global".to_owned()),
            Ok(mk_nop_dealloc(r_dealloc_global.item)),
        );
        funcs.insert(
            JsName::new("dealloc_custom".to_owned()),
            Ok(mk_nop_dealloc(r_dealloc_custom.item)),
        );

        if matches!(
            mode,
            Mode::RogueCallerEscapesBytePtr | Mode::AddressTakenCastHelper
        ) {
            let (rogue_sig, rogue_fn) = match mode {
                Mode::RogueCallerEscapesBytePtr => {
                    let sig = mk_sig(vec![nn_rc], nn_u8);
                    let mut rb = FuncBuilder::new(r_rogue.item, sig.clone());
                    let p = rb.param(nn_rc, O);
                    let escaped = rb.op(
                        FuncBuilder::ENTRY,
                        OpKind::Call {
                            callee: RCallee::Direct {
                                item: r_nn_cast_u8.item,
                                link_name: r_nn_cast_u8.link_name,
                            },
                            args: vec![p],
                            semantic: CallSemantic::Ordinary,
                            track_caller: CallerLocation::None,
                        },
                        nn_u8,
                        O,
                    );
                    rb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(escaped)));
                    (sig, rb.finish())
                }
                Mode::AddressTakenCastHelper => {
                    let sig = mk_sig(vec![], unit);
                    let mut rb = FuncBuilder::new(r_rogue.item, sig.clone());
                    let _fp = rb.op(
                        FuncBuilder::ENTRY,
                        OpKind::Const(ConstTree::Global {
                            target: GlobalReference::Function(r_nn_cast_u8),
                            offset: 0,
                        }),
                        u32_ty,
                        O,
                    );
                    rb.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
                    (sig, rb.finish())
                }
                Mode::ValidUnInlined | Mode::CustomAllocatorDeallocate => unreachable!(),
            };
            let rogue_item = mk_item_with_path(
                &interns,
                ItemPathSpec {
                    name: "rogue_caller",
                    crate_id: 1,
                    id_hash: 710,
                    debug_path: p_rogue,
                    path_id: id_rogue,
                    semantic: BodySemantic::Ordinary,
                    sig: rogue_sig,
                    refs: vec!["nn_cast_u8"],
                    root: false,
                },
            );
            live.insert(rogue_item.name.clone());
            table.insert(rogue_item.name.clone(), rogue_item);
            funcs.insert(JsName::new("rogue_caller".to_owned()), Ok(rogue_fn));
        }

        let drop_glue = DropGlueIndex::default();
        let opts = Opts::default();
        let heap = HeapPlan::default();
        let cx = ReprCx {
            opts: &opts,
            heap: &heap,
            drop_glue: &drop_glue,
        };
        plan_and_commit(&table, &funcs, &live, &cx)
    };

    assert!(
        run(Mode::ValidUnInlined)
            .committed_native_types
            .contains(&hm_ty),
        "un-inlined Weak::drop + NonNull::cast::<u8> + is_dangling must preserve native HashMap in pre-Phase-O ThinLTO"
    );
    assert!(
        !run(Mode::RogueCallerEscapesBytePtr)
            .committed_native_types
            .contains(&hm_ty),
        "a second caller escaping NonNull::cast::<u8> must fail closed and disqualify HashMap"
    );
    assert!(
        !run(Mode::CustomAllocatorDeallocate)
            .committed_native_types
            .contains(&hm_ty),
        "custom allocator ManagedDealloc::deallocate_managed must fail closed and disqualify HashMap"
    );
    assert!(
        !run(Mode::AddressTakenCastHelper)
            .committed_native_types
            .contains(&hm_ty),
        "taking the address of NonNull::cast::<u8> must fail closed and disqualify HashMap"
    );
    // Regression: rustc with `std` emits `<&std::alloc::Global as alloc::alloc::ManagedDealloc>::deallocate_managed`.
    {
        let id_dealloc_std_global = interns.intern_str(p_dealloc_std_global);
        let mut std_table = BTreeMap::new();
        let std_item = mk_item_with_path(
            &interns,
            ItemPathSpec {
                name: "dealloc_std_global",
                crate_id: alloc_crate,
                id_hash: 799,
                debug_path: p_dealloc_std_global,
                path_id: id_dealloc_std_global,
                semantic: BodySemantic::Ordinary,
                sig: mk_sig(vec![nn_u8, u32_ty], unit),
                refs: vec![],
                root: false,
            },
        );
        std_table.insert(std_item.name.clone(), std_item);
        assert!(!super::audit::is_alloc_deallocate_callee(
            &std_table,
            &interns,
            r_dealloc_global.link_name,
        ));
        let std_name = interns.intern_str("dealloc_std_global");
        assert!(super::audit::is_alloc_deallocate_callee(
            &std_table, &interns, std_name,
        ));
    }
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "tests plan_box_drops noop_drop_glues seeding for Box<u32>, recursive Box<Quad>, and fail-closed CustomDrop/raw-ptr boxes"
)]
fn plan_box_drops_seeds_noop_for_pod_and_recursive_quad_but_keeps_custom_drop_live() {
    use mires_object::jir::semantic::DropGlueLoop;
    use mires_object::jir::types::{
        DropKind, EnumTagLayout, PointerForm, VariantDescriptor, WireEnumRepr,
    };

    let mut interns = Interns::new();
    let unit = TypeId(1);
    let u32_ty = TypeId(2);
    let box_u32 = TypeId(3);
    let quad = TypeId(4);
    let box_quad = TypeId(5);
    let opt_box_quad = TypeId(6);
    let arr_kids = TypeId(7);
    let custom_ty = TypeId(8);
    let box_custom = TypeId(9);
    let disq_box_u32 = TypeId(10);

    let s_box = interns.intern_str("Box");
    let s_quad = interns.intern_str("Quad");
    let s_kids = interns.intern_str("kids");
    let s_none = interns.intern_str("None");
    let s_some = interns.intern_str("Some");
    let s_f0 = interns.intern_str("_0");
    let s_custom = interns.intern_str("CustomDrop");

    let mk_t = |id: u128, kind: TypeKind, size: u64, is_indirect: bool, drop: DropKind| {
        let mut d = mk_desc(id, kind, size, is_indirect);
        d.layout = d.layout.with_drop(drop);
        d
    };

    interns
        .types
        .insert(mk_t(1, TypeKind::Tuple(vec![]), 0, false, DropKind::None));
    interns.types.insert(mk_t(
        2,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        4,
        false,
        DropKind::None,
    ));
    let mk_box = |id: u128, pointee: TypeId| {
        mk_t(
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
        )
    };
    interns.types.insert(mk_box(3, u32_ty));
    interns.types.insert(mk_box(5, quad));
    interns.types.insert(mk_box(9, custom_ty));
    interns.types.insert(mk_box(10, u32_ty));

    let mut opt_desc = mk_t(
        6,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 6,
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
                            key: FieldKey::Name(s_f0),
                            ty: box_quad,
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
        DropKind::Structural,
    );
    opt_desc.js.shape = JsShape::Enum(WireEnumRepr::Tag { fieldless: false });
    interns.types.insert(opt_desc);

    interns.types.insert(mk_t(
        7,
        TypeKind::Array {
            element: opt_box_quad,
            length: 4,
        },
        16,
        true,
        DropKind::Structural,
    ));
    interns.types.insert(mk_t(
        4,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 4,
            },
            args: vec![],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_quad,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Name(s_kids),
                    ty: arr_kids,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
        },
        16,
        true,
        DropKind::Structural,
    ));
    interns.types.insert(mk_t(
        8,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 8,
            },
            args: vec![],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_custom,
                fields: IndexVec::new(),
                meta: StructMeta::default(),
            },
        },
        4,
        true,
        DropKind::Own,
    ));

    let mk_ptr = |interns: &mut Interns, id: u128, pointee: TypeId| {
        let mut r = mk_t(
            id,
            TypeKind::Reference {
                pointee,
                mutable: true,
            },
            4,
            false,
            DropKind::None,
        );
        r.js.shape = JsShape::Pointer(PointerForm::Slot);
        interns.types.insert(r);
        TypeId(id)
    };
    let p_box_u32 = mk_ptr(&mut interns, 20, box_u32);
    let p_box_quad = mk_ptr(&mut interns, 21, box_quad);
    let p_box_custom = mk_ptr(&mut interns, 22, box_custom);
    let p_disq_box = mk_ptr(&mut interns, 23, disq_box_u32);

    let items = vec![
        mk_item(
            "entry",
            1,
            &interns,
            BodySemantic::Ordinary,
            mk_sig(vec![], unit),
            vec!["dg_box_u32", "dg_box_quad", "dg_box_custom", "dg_disq_box"],
            true,
        ),
        mk_item(
            "dg_box_u32",
            2,
            &interns,
            BodySemantic::DropGlue {
                ty: box_u32,
                loop_bound: DropGlueLoop::General,
            },
            mk_sig(vec![p_box_u32], unit),
            vec![],
            false,
        ),
        mk_item(
            "dg_box_quad",
            3,
            &interns,
            BodySemantic::DropGlue {
                ty: box_quad,
                loop_bound: DropGlueLoop::General,
            },
            mk_sig(vec![p_box_quad], unit),
            vec![],
            false,
        ),
        mk_item(
            "dg_box_custom",
            4,
            &interns,
            BodySemantic::DropGlue {
                ty: box_custom,
                loop_bound: DropGlueLoop::General,
            },
            mk_sig(vec![p_box_custom], unit),
            vec![],
            false,
        ),
        mk_item(
            "dg_disq_box",
            5,
            &interns,
            BodySemantic::DropGlue {
                ty: disq_box_u32,
                loop_bound: DropGlueLoop::General,
            },
            mk_sig(vec![p_disq_box], unit),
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

    let opts = Opts::for_profile(mires_object::opts::Profile::ReleaseSpeed);
    let mut drop_glue = DropGlueIndex::default();
    drop_glue.insert(quad, "dg_quad".to_owned());
    drop_glue.insert(custom_ty, "dg_custom".to_owned());
    let heap = HeapPlan::default();
    let cx = ReprCx {
        opts: &opts,
        drop_glue: &drop_glue,
        heap: &heap,
    };
    let mut audit = TypeAudit::default();
    audit.disqualified_boxes.insert(disq_box_u32);
    let mut outcome = ReprOutcome::default();

    plan_box_drops(&table, &live, &cx, true, &audit, &mut outcome);

    assert!(
        outcome.noop_drop_glues.contains("dg_box_u32"),
        "Box<u32> drop glue must be seeded into noop_drop_glues"
    );
    assert!(
        outcome.noop_drop_glues.contains("dg_box_quad"),
        "recursive Box<Quad> drop glue must be coinductively seeded into noop_drop_glues"
    );
    assert_eq!(
        outcome.bodies["dg_box_quad"].statements.len(),
        1,
        "coinductive Box<Quad> drop glue must collapse to bare return;"
    );
    assert!(
        !outcome.bodies.contains_key("dg_box_custom")
            && !outcome.noop_drop_glues.contains("dg_box_custom"),
        "Box<CustomDrop> must decline and stay live"
    );
    assert!(
        !outcome.bodies.contains_key("dg_disq_box")
            && !outcome.noop_drop_glues.contains("dg_disq_box"),
        "disqualified Box<u32> must decline and stay live"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "tests ZST-erased pointer equality and sentinel-only Switch cases (inlined + PurePtrHelper) with fail-closed negatives"
)]
fn zst_erased_ptr_eq_and_sentinel_switch_unlock_native_maps_while_failing_closed() {
    use mires_jir_ssa::repr::{BlockTarget, SwitchCase};
    use mires_object::jir::semantic::DirectItemRef;

    #[derive(Clone, Copy)]
    enum AuditCase {
        ZstPtrEq,
        ZstPtrNeNull,
        UnInlinedZstCastPtrEq,
        NonZstBytePtrEqFailsClosed,
        ZstPtrEqPlusCastBackFailsClosed,
        ZstPtrEqWithNonSentinelIntFailsClosed,
        InlinedSwitchSentinelMax,
        InlinedSwitchSentinelZeroAndMax,
        InlinedSwitchNonSentinel42FailsClosed,
        InlinedSwitchWidthMismatchFailsClosed,
        UnInlinedHelperSwitchSentinelMax,
        UnInlinedHelperSwitchNonSentinel42FailsClosed,
    }

    let run = |case: AuditCase| -> bool {
        let mut interns = Interns::new();
        let core_crate = 10u64;
        let alloc_crate = 11u64;
        let std_crate = 12u64;

        let unit = TypeId(1);
        let bool_ty = TypeId(2);
        let u8_ty = TypeId(3);
        let u32_ty = TypeId(4);
        let u64_ty = TypeId(5);
        let rs_ty = TypeId(9);
        interns
            .types
            .insert(mk_desc(1, TypeKind::Tuple(vec![]), 0, false));
        interns.types.insert(mk_desc(2, TypeKind::Bool, 1, false));
        let mut u8_desc = mk_desc(
            3,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W8,
            },
            1,
            false,
        );
        u8_desc.js.byte_element = true;
        interns.types.insert(u8_desc);
        interns.types.insert(mk_desc(
            4,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            4,
            false,
        ));
        interns.types.insert(mk_desc(
            5,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W64,
            },
            8,
            false,
        ));
        let s_rs = interns.intern_str("RandomState");
        interns.types.insert(mk_desc(
            9,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: std_crate,
                    local_hash: 99,
                },
                args: vec![],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_rs,
                    fields: IndexVec::new(),
                    meta: StructMeta::default(),
                },
            },
            16,
            false,
        ));

        let hm_ty = TypeId(10);
        let s_hm = interns.intern_str("HashMap");
        interns.types.insert(mk_desc(
            10,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: std_crate,
                    local_hash: 10,
                },
                args: vec![u32_ty, u32_ty, rs_ty],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_hm,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Index(0),
                        ty: u32_ty,
                        offset: 0,
                    }]),
                    meta: StructMeta {
                        boundary_kind: StructBoundaryKind::StdHashMap,
                        ..StructMeta::default()
                    },
                },
            },
            24,
            true,
        ));

        let rc_inner = TypeId(11);
        let f_val = interns.intern_str("value");
        let s_rc_inner = interns.intern_str("RcInner");
        interns.types.insert(mk_desc(
            11,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: alloc_crate,
                    local_hash: 11,
                },
                args: vec![hm_ty],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_rc_inner,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(f_val),
                        ty: hm_ty,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            32,
            true,
        ));
        let raw_const_rc = TypeId(12);
        let raw_unit = TypeId(13);
        let raw_u8 = TypeId(14);
        for (id, pointee) in [(12, rc_inner), (13, unit), (14, u8_ty)] {
            let mut d = mk_desc(
                id,
                TypeKind::RawPointer {
                    pointee,
                    mutable: false,
                },
                4,
                false,
            );
            d.js.shape = JsShape::Pointer(PointerForm::Slot);
            interns.types.insert(d);
        }

        let p_hm_new = "std::collections::hash::map::HashMap::new";
        let id_hm_new = interns.intern_str(p_hm_new);
        let p_cast_unit = "core::ptr::const_ptr::<impl *const T>::cast";
        let id_cast_unit = interns.intern_str(p_cast_unit);
        let p_is_dangling = "alloc::rc::is_dangling";
        let id_is_dangling = interns.intern_str(p_is_dangling);
        let p_user = "app::check";
        let id_user = interns.intern_str(p_user);

        let mk_ref_item = |interns: &mut Interns, name: &str, h: u64, cid: u64| DirectItemRef {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: cid,
                    local_hash: h,
                },
                instantiation: u128::from(h),
            },
            link_name: interns.intern_str(name),
        };
        let r_hm_new = mk_ref_item(&mut interns, "hm_new", 801, std_crate);
        let r_cast_unit = mk_ref_item(&mut interns, "ptr_cast_unit", 802, core_crate);
        let r_is_dangling = mk_ref_item(&mut interns, "is_dangling", 803, alloc_crate);
        let r_user = mk_ref_item(&mut interns, "user_fn", 804, 1);

        // `entry`: creates `HashMap` so it is active.
        let entry_sig = mk_sig(vec![], unit);
        let mut eb = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 1,
                },
                instantiation: 1,
            },
            entry_sig.clone(),
        );
        let _m = eb.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: r_hm_new.item,
                    link_name: r_hm_new.link_name,
                },
                args: vec![],
                semantic: CallSemantic::Ordinary,
                track_caller: CallerLocation::None,
            },
            hm_ty,
            O,
        );
        eb.terminate(FuncBuilder::ENTRY, RTerm::Return(None));

        // Helper `ptr_cast_unit(*const RcInner<HashMap>) -> *const ()`
        let sig_cast_unit = mk_sig(vec![raw_const_rc], raw_unit);
        let mut b_cast_unit = FuncBuilder::new(r_cast_unit.item, sig_cast_unit.clone());
        let p_cu = b_cast_unit.param(raw_const_rc, O);
        let zp_cu = b_cast_unit.op(
            FuncBuilder::ENTRY,
            OpKind::Cast {
                kind: CastKind::PtrToPtr,
                v: p_cu,
                from: raw_const_rc,
                to: raw_unit,
            },
            raw_unit,
            O,
        );
        b_cast_unit.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(zp_cu)));

        // Helper `is_dangling(*const RcInner<HashMap>) -> bool` using `RTerm::Switch`
        let sig_is_dangling = mk_sig(vec![raw_const_rc], bool_ty);
        let mut b_is_dangling = FuncBuilder::new(r_is_dangling.item, sig_is_dangling.clone());
        let p_id = b_is_dangling.param(raw_const_rc, O);
        let zp_id = b_is_dangling.op(
            FuncBuilder::ENTRY,
            OpKind::Cast {
                kind: CastKind::PtrToPtr,
                v: p_id,
                from: raw_const_rc,
                to: raw_unit,
            },
            raw_unit,
            O,
        );
        let addr_id = b_is_dangling.op(
            FuncBuilder::ENTRY,
            OpKind::Cast {
                kind: CastKind::Transmute,
                v: zp_id,
                from: raw_unit,
                to: u32_ty,
            },
            u32_ty,
            O,
        );
        let b_true = b_is_dangling.block();
        let b_false = b_is_dangling.block();
        let switch_val = if matches!(
            case,
            AuditCase::UnInlinedHelperSwitchNonSentinel42FailsClosed
        ) {
            42u128
        } else {
            u128::from(u32::MAX)
        };
        b_is_dangling.terminate(
            FuncBuilder::ENTRY,
            RTerm::Switch {
                scrut: addr_id,
                scrut_ty: u32_ty,
                cases: vec![SwitchCase {
                    value: switch_val,
                    target: BlockTarget::bare(b_true),
                }],
                default: BlockTarget::bare(b_false),
            },
        );
        let ct = b_is_dangling.op(
            b_true,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W8,
            }),
            bool_ty,
            O,
        );
        b_is_dangling.terminate(b_true, RTerm::Return(Some(ct)));
        let cf = b_is_dangling.op(
            b_false,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W8,
            }),
            bool_ty,
            O,
        );
        b_is_dangling.terminate(b_false, RTerm::Return(Some(cf)));

        // `user_fn(p: *const RcInner<HashMap>, q: *const RcInner<HashMap>) -> bool`
        let sig_user = mk_sig(vec![raw_const_rc, raw_const_rc], bool_ty);
        let mut ub = FuncBuilder::new(r_user.item, sig_user.clone());
        let p = ub.param(raw_const_rc, O);
        let q = ub.param(raw_const_rc, O);
        let mut user_refs: Vec<&str> = Vec::new();
        match case {
            AuditCase::ZstPtrEq => {
                let pu = ub.op(
                    FuncBuilder::ENTRY,
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: p,
                        from: raw_const_rc,
                        to: raw_unit,
                    },
                    raw_unit,
                    O,
                );
                let qu = ub.op(
                    FuncBuilder::ENTRY,
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: q,
                        from: raw_const_rc,
                        to: raw_unit,
                    },
                    raw_unit,
                    O,
                );
                let eq = ub.op(
                    FuncBuilder::ENTRY,
                    OpKind::Binary {
                        op: BinaryOp::Eq,
                        l: pu,
                        r: qu,
                        ty: raw_unit,
                    },
                    bool_ty,
                    O,
                );
                ub.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(eq)));
            }
            AuditCase::ZstPtrNeNull => {
                let pu = ub.op(
                    FuncBuilder::ENTRY,
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: p,
                        from: raw_const_rc,
                        to: raw_unit,
                    },
                    raw_unit,
                    O,
                );
                let null_p = ub.op(
                    FuncBuilder::ENTRY,
                    OpKind::Const(ConstTree::Scalar {
                        bits: 0,
                        width: IntWidth::W32,
                    }),
                    raw_unit,
                    O,
                );
                let ne = ub.op(
                    FuncBuilder::ENTRY,
                    OpKind::Binary {
                        op: BinaryOp::Ne,
                        l: pu,
                        r: null_p,
                        ty: raw_unit,
                    },
                    bool_ty,
                    O,
                );
                ub.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(ne)));
            }
            AuditCase::UnInlinedZstCastPtrEq => {
                user_refs.push("ptr_cast_unit");
                let pu = ub.op(
                    FuncBuilder::ENTRY,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: r_cast_unit.item,
                            link_name: r_cast_unit.link_name,
                        },
                        args: vec![p],
                        semantic: CallSemantic::Ordinary,
                        track_caller: CallerLocation::None,
                    },
                    raw_unit,
                    O,
                );
                let qu = ub.op(
                    FuncBuilder::ENTRY,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: r_cast_unit.item,
                            link_name: r_cast_unit.link_name,
                        },
                        args: vec![q],
                        semantic: CallSemantic::Ordinary,
                        track_caller: CallerLocation::None,
                    },
                    raw_unit,
                    O,
                );
                let eq = ub.op(
                    FuncBuilder::ENTRY,
                    OpKind::Binary {
                        op: BinaryOp::Eq,
                        l: pu,
                        r: qu,
                        ty: raw_unit,
                    },
                    bool_ty,
                    O,
                );
                ub.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(eq)));
            }
            AuditCase::NonZstBytePtrEqFailsClosed => {
                let pb = ub.op(
                    FuncBuilder::ENTRY,
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: p,
                        from: raw_const_rc,
                        to: raw_u8,
                    },
                    raw_u8,
                    O,
                );
                let qb = ub.op(
                    FuncBuilder::ENTRY,
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: q,
                        from: raw_const_rc,
                        to: raw_u8,
                    },
                    raw_u8,
                    O,
                );
                let eq = ub.op(
                    FuncBuilder::ENTRY,
                    OpKind::Binary {
                        op: BinaryOp::Eq,
                        l: pb,
                        r: qb,
                        ty: raw_u8,
                    },
                    bool_ty,
                    O,
                );
                ub.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(eq)));
            }
            AuditCase::ZstPtrEqPlusCastBackFailsClosed => {
                let pu = ub.op(
                    FuncBuilder::ENTRY,
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: p,
                        from: raw_const_rc,
                        to: raw_unit,
                    },
                    raw_unit,
                    O,
                );
                let qu = ub.op(
                    FuncBuilder::ENTRY,
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: q,
                        from: raw_const_rc,
                        to: raw_unit,
                    },
                    raw_unit,
                    O,
                );
                let eq = ub.op(
                    FuncBuilder::ENTRY,
                    OpKind::Binary {
                        op: BinaryOp::Eq,
                        l: pu,
                        r: qu,
                        ty: raw_unit,
                    },
                    bool_ty,
                    O,
                );
                let _back = ub.op(
                    FuncBuilder::ENTRY,
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: pu,
                        from: raw_unit,
                        to: raw_const_rc,
                    },
                    raw_const_rc,
                    O,
                );
                ub.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(eq)));
            }
            AuditCase::ZstPtrEqWithNonSentinelIntFailsClosed => {
                let pu = ub.op(
                    FuncBuilder::ENTRY,
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: p,
                        from: raw_const_rc,
                        to: raw_unit,
                    },
                    raw_unit,
                    O,
                );
                let c42 = ub.op(
                    FuncBuilder::ENTRY,
                    OpKind::Const(ConstTree::Scalar {
                        bits: 42,
                        width: IntWidth::W32,
                    }),
                    u32_ty,
                    O,
                );
                let eq = ub.op(
                    FuncBuilder::ENTRY,
                    OpKind::Binary {
                        op: BinaryOp::Eq,
                        l: pu,
                        r: c42,
                        ty: u32_ty,
                    },
                    bool_ty,
                    O,
                );
                ub.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(eq)));
            }
            AuditCase::InlinedSwitchSentinelMax
            | AuditCase::InlinedSwitchSentinelZeroAndMax
            | AuditCase::InlinedSwitchNonSentinel42FailsClosed
            | AuditCase::InlinedSwitchWidthMismatchFailsClosed => {
                let pu = ub.op(
                    FuncBuilder::ENTRY,
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: p,
                        from: raw_const_rc,
                        to: raw_unit,
                    },
                    raw_unit,
                    O,
                );
                let int_ty = if matches!(case, AuditCase::InlinedSwitchWidthMismatchFailsClosed) {
                    u64_ty
                } else {
                    u32_ty
                };
                let addr = ub.op(
                    FuncBuilder::ENTRY,
                    OpKind::Cast {
                        kind: CastKind::Transmute,
                        v: pu,
                        from: raw_unit,
                        to: int_ty,
                    },
                    int_ty,
                    O,
                );
                let b_hit = ub.block();
                let b_def = ub.block();
                let cases = match case {
                    AuditCase::InlinedSwitchSentinelMax
                    | AuditCase::InlinedSwitchWidthMismatchFailsClosed => vec![SwitchCase {
                        value: u128::from(u32::MAX),
                        target: BlockTarget::bare(b_hit),
                    }],
                    AuditCase::InlinedSwitchSentinelZeroAndMax => vec![
                        SwitchCase {
                            value: 0,
                            target: BlockTarget::bare(b_hit),
                        },
                        SwitchCase {
                            value: u128::from(u32::MAX),
                            target: BlockTarget::bare(b_hit),
                        },
                    ],
                    AuditCase::InlinedSwitchNonSentinel42FailsClosed => vec![SwitchCase {
                        value: 42,
                        target: BlockTarget::bare(b_hit),
                    }],
                    AuditCase::ZstPtrEq
                    | AuditCase::ZstPtrNeNull
                    | AuditCase::UnInlinedZstCastPtrEq
                    | AuditCase::NonZstBytePtrEqFailsClosed
                    | AuditCase::ZstPtrEqPlusCastBackFailsClosed
                    | AuditCase::ZstPtrEqWithNonSentinelIntFailsClosed
                    | AuditCase::UnInlinedHelperSwitchSentinelMax
                    | AuditCase::UnInlinedHelperSwitchNonSentinel42FailsClosed => unreachable!(),
                };
                ub.terminate(
                    FuncBuilder::ENTRY,
                    RTerm::Switch {
                        scrut: addr,
                        scrut_ty: int_ty,
                        cases,
                        default: BlockTarget::bare(b_def),
                    },
                );
                let t = ub.op(
                    b_hit,
                    OpKind::Const(ConstTree::Scalar {
                        bits: 1,
                        width: IntWidth::W8,
                    }),
                    bool_ty,
                    O,
                );
                ub.terminate(b_hit, RTerm::Return(Some(t)));
                let f = ub.op(
                    b_def,
                    OpKind::Const(ConstTree::Scalar {
                        bits: 0,
                        width: IntWidth::W8,
                    }),
                    bool_ty,
                    O,
                );
                ub.terminate(b_def, RTerm::Return(Some(f)));
            }
            AuditCase::UnInlinedHelperSwitchSentinelMax
            | AuditCase::UnInlinedHelperSwitchNonSentinel42FailsClosed => {
                user_refs.push("is_dangling");
                let r = ub.op(
                    FuncBuilder::ENTRY,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: r_is_dangling.item,
                            link_name: r_is_dangling.link_name,
                        },
                        args: vec![p],
                        semantic: CallSemantic::Ordinary,
                        track_caller: CallerLocation::None,
                    },
                    bool_ty,
                    O,
                );
                ub.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(r)));
            }
        }

        let mut table = BTreeMap::new();
        let mut live = BTreeSet::new();
        let mut funcs: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::new();
        for item in [
            mk_item(
                "entry",
                1,
                &interns,
                BodySemantic::Ordinary,
                entry_sig,
                vec!["hm_new", "user_fn"],
                true,
            ),
            mk_item_with_path(
                &interns,
                ItemPathSpec {
                    name: "hm_new",
                    crate_id: std_crate,
                    id_hash: 801,
                    debug_path: p_hm_new,
                    path_id: id_hm_new,
                    semantic: BodySemantic::Ordinary,
                    sig: mk_sig(vec![], hm_ty),
                    refs: vec![],
                    root: false,
                },
            ),
            mk_item_with_path(
                &interns,
                ItemPathSpec {
                    name: "ptr_cast_unit",
                    crate_id: core_crate,
                    id_hash: 802,
                    debug_path: p_cast_unit,
                    path_id: id_cast_unit,
                    semantic: BodySemantic::Ordinary,
                    sig: sig_cast_unit,
                    refs: vec![],
                    root: false,
                },
            ),
            mk_item_with_path(
                &interns,
                ItemPathSpec {
                    name: "is_dangling",
                    crate_id: alloc_crate,
                    id_hash: 803,
                    debug_path: p_is_dangling,
                    path_id: id_is_dangling,
                    semantic: BodySemantic::Ordinary,
                    sig: sig_is_dangling,
                    refs: vec![],
                    root: false,
                },
            ),
            mk_item_with_path(
                &interns,
                ItemPathSpec {
                    name: "user_fn",
                    crate_id: 1,
                    id_hash: 804,
                    debug_path: p_user,
                    path_id: id_user,
                    semantic: BodySemantic::Ordinary,
                    sig: sig_user,
                    refs: user_refs,
                    root: false,
                },
            ),
        ] {
            live.insert(item.name.clone());
            table.insert(item.name.clone(), item);
        }
        funcs.insert(JsName::new("entry".to_owned()), Ok(eb.finish()));
        funcs.insert(
            JsName::new("ptr_cast_unit".to_owned()),
            Ok(b_cast_unit.finish()),
        );
        funcs.insert(
            JsName::new("is_dangling".to_owned()),
            Ok(b_is_dangling.finish()),
        );
        funcs.insert(JsName::new("user_fn".to_owned()), Ok(ub.finish()));

        let drop_glue = DropGlueIndex::default();
        let opts = Opts::default();
        let heap = HeapPlan::default();
        let cx = ReprCx {
            opts: &opts,
            heap: &heap,
            drop_glue: &drop_glue,
        };
        plan_and_commit(&table, &funcs, &live, &cx)
            .committed_native_types
            .contains(&hm_ty)
    };

    assert!(
        run(AuditCase::ZstPtrEq),
        "ZST-erased *const () BinaryOp::Eq (Rc::ptr_eq / ptr::addr_eq) must preserve native HashMap"
    );
    assert!(
        run(AuditCase::ZstPtrNeNull),
        "ZST-erased *const () BinaryOp::Ne against null must preserve native HashMap"
    );
    assert!(
        run(AuditCase::UnInlinedZstCastPtrEq),
        "un-inlined PurePtrHelper::ToZstPtr feeding BinaryOp::Eq must preserve native HashMap"
    );
    assert!(
        !run(AuditCase::NonZstBytePtrEqFailsClosed),
        "non-ZST *const u8 BinaryOp::Eq must fail closed and disqualify HashMap"
    );
    assert!(
        !run(AuditCase::ZstPtrEqPlusCastBackFailsClosed),
        "ZST *const () used in BinaryOp::Eq AND cast back to concrete ptr must fail closed"
    );
    assert!(
        !run(AuditCase::ZstPtrEqWithNonSentinelIntFailsClosed),
        "ZST *const () compared against non-sentinel integer 42 must fail closed"
    );
    assert!(
        run(AuditCase::InlinedSwitchSentinelMax),
        "SimplifyComparisonIntegral RTerm::Switch on u32::MAX must preserve native HashMap"
    );
    assert!(
        run(AuditCase::InlinedSwitchSentinelZeroAndMax),
        "RTerm::Switch with sentinel-only cases [0, u32::MAX] must preserve native HashMap"
    );
    assert!(
        !run(AuditCase::InlinedSwitchNonSentinel42FailsClosed),
        "RTerm::Switch with non-sentinel case 42 must fail closed"
    );
    assert!(
        !run(AuditCase::InlinedSwitchWidthMismatchFailsClosed),
        "RTerm::Switch with u32::MAX on W64 scrutinee must fail closed"
    );
    assert!(
        run(AuditCase::UnInlinedHelperSwitchSentinelMax),
        "un-inlined is_dangling using RTerm::Switch on u32::MAX must classify as SentinelPred and preserve native HashMap"
    );
    assert!(
        !run(AuditCase::UnInlinedHelperSwitchNonSentinel42FailsClosed),
        "un-inlined helper switching on non-sentinel 42 must fail closed"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "tests std:: alloc/box paths and non-ZST PhantomData ADT collection walking with fail-closed negatives"
)]
fn std_alloc_paths_and_non_zst_phantom_data_adt_audit() {
    use mires_object::jir::semantic::DirectItemRef;

    let mut interns = Interns::new();
    let std_crate = 12u64;
    let user_crate = 1u64;
    let unit = TypeId(1);
    let u8_ty = TypeId(2);
    let u32_ty = TypeId(3);
    let rs_ty = TypeId(9);
    interns
        .types
        .insert(mk_desc(1, TypeKind::Tuple(vec![]), 0, false));
    let mut u8_desc = mk_desc(
        2,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W8,
        },
        1,
        false,
    );
    u8_desc.js.byte_element = true;
    interns.types.insert(u8_desc);
    interns.types.insert(mk_desc(
        3,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        4,
        false,
    ));
    let s_rs = interns.intern_str("RandomState");
    interns.types.insert(mk_desc(
        9,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: std_crate,
                local_hash: 99,
            },
            args: vec![],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_rs,
                fields: IndexVec::new(),
                meta: StructMeta::default(),
            },
        },
        16,
        false,
    ));

    let hm_ty = TypeId(10);
    let s_hm = interns.intern_str("HashMap");
    interns.types.insert(mk_desc(
        10,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: std_crate,
                local_hash: 10,
            },
            args: vec![u32_ty, u32_ty, rs_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_hm,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Index(0),
                    ty: u32_ty,
                    offset: 0,
                }]),
                meta: StructMeta {
                    boundary_kind: StructBoundaryKind::StdHashMap,
                    ..StructMeta::default()
                },
            },
        },
        24,
        true,
    ));

    // Part 1: Verify `std::` paths for `Box` constructors / drops and `alloc` backing storage.
    let raw_u8 = TypeId(11);
    let raw_hm = TypeId(12);
    for (id, pointee) in [(11, u8_ty), (12, hm_ty)] {
        let mut d = mk_desc(
            id,
            TypeKind::RawPointer {
                pointee,
                mutable: true,
            },
            4,
            false,
        );
        d.js.shape = JsShape::Pointer(PointerForm::Slot);
        interns.types.insert(d);
    }

    let check_std_backing_cast = |path: &str, crate_id: u64| -> bool {
        let mut local_interns = interns.clone();
        let p_hm_new = "std::collections::hash::map::HashMap::new";
        let id_hm_new = local_interns.intern_str(p_hm_new);
        let id_fn = local_interns.intern_str(path);
        let r_hm_new = DirectItemRef {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: std_crate,
                    local_hash: 901,
                },
                instantiation: 901,
            },
            link_name: local_interns.intern_str("hm_new"),
        };
        let r_fn = DirectItemRef {
            item: ItemId {
                definition: DefinitionId {
                    crate_id,
                    local_hash: 902,
                },
                instantiation: 902,
            },
            link_name: local_interns.intern_str("alloc_fn"),
        };

        let entry_sig = mk_sig(vec![], unit);
        let mut eb = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: user_crate,
                    local_hash: 1,
                },
                instantiation: 1,
            },
            entry_sig.clone(),
        );
        let _m = eb.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: r_hm_new.item,
                    link_name: r_hm_new.link_name,
                },
                args: vec![],
                semantic: CallSemantic::Ordinary,
                track_caller: CallerLocation::None,
            },
            hm_ty,
            O,
        );
        eb.terminate(FuncBuilder::ENTRY, RTerm::Return(None));

        let fn_sig = mk_sig(vec![raw_u8], raw_hm);
        let mut fb = FuncBuilder::new(r_fn.item, fn_sig.clone());
        let p = fb.param(raw_u8, O);
        let c = fb.op(
            FuncBuilder::ENTRY,
            OpKind::Cast {
                kind: CastKind::PtrToPtr,
                v: p,
                from: raw_u8,
                to: raw_hm,
            },
            raw_hm,
            O,
        );
        fb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(c)));

        let mut table = BTreeMap::new();
        let mut live = BTreeSet::new();
        let mut funcs: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::new();
        for item in [
            mk_item(
                "entry",
                1,
                &local_interns,
                BodySemantic::Ordinary,
                entry_sig,
                vec!["hm_new", "alloc_fn"],
                true,
            ),
            mk_item_with_path(
                &local_interns,
                ItemPathSpec {
                    name: "hm_new",
                    crate_id: std_crate,
                    id_hash: 901,
                    debug_path: p_hm_new,
                    path_id: id_hm_new,
                    semantic: BodySemantic::Ordinary,
                    sig: mk_sig(vec![], hm_ty),
                    refs: vec![],
                    root: false,
                },
            ),
            mk_item_with_path(
                &local_interns,
                ItemPathSpec {
                    name: "alloc_fn",
                    crate_id,
                    id_hash: 902,
                    debug_path: path,
                    path_id: id_fn,
                    semantic: BodySemantic::Ordinary,
                    sig: fn_sig,
                    refs: vec![],
                    root: false,
                },
            ),
        ] {
            live.insert(item.name.clone());
            table.insert(item.name.clone(), item);
        }
        funcs.insert(JsName::new("entry".to_owned()), Ok(eb.finish()));
        funcs.insert(JsName::new("alloc_fn".to_owned()), Ok(fb.finish()));

        let drop_glue = DropGlueIndex::default();
        let opts = Opts::default();
        let heap = HeapPlan::default();
        let cx = ReprCx {
            opts: &opts,
            heap: &heap,
            drop_glue: &drop_glue,
        };
        plan_and_commit(&table, &funcs, &live, &cx)
            .committed_native_types
            .contains(&hm_ty)
    };

    assert!(
        check_std_backing_cast("std::raw_vec::RawVec::grow_one", std_crate),
        "std::raw_vec::* backing storage cast must preserve native HashMap"
    );
    assert!(
        check_std_backing_cast("std::boxed::Box::new_uninit", std_crate),
        "std::boxed::Box::new_uninit must preserve native HashMap"
    );
    assert!(
        check_std_backing_cast(
            "<std::boxed::Box<HashMap> as core::ops::Drop>::drop",
            std_crate
        ),
        "<std::boxed::Box<T> as Drop>::drop must preserve native HashMap"
    );
    assert!(
        check_std_backing_cast(
            "<std::alloc::Global as std::alloc::ManagedAlloc<HashMap>>::alloc_elems",
            std_crate
        ),
        "std::alloc::ManagedAlloc impl must preserve native HashMap"
    );
    assert!(
        !check_std_backing_cast("std::boxed::Box::new_zeroed", std_crate),
        "std::boxed::Box::new_zeroed must fail closed"
    );
    assert!(
        !check_std_backing_cast("app::raw_vec::fake_cast", user_crate),
        "downstream user path must fail closed"
    );

    // Also verify `is_box_constructor_or_drop` and `is_box_non_zeroed_constructor` accept `std::`
    // paths (and reject `zeroed` / user paths).
    let mk_probe_item = |path: &str, crate_id: u64| {
        let mut local_interns = interns.clone();
        let pid = local_interns.intern_str(path);
        let item = mk_item_with_path(
            &local_interns,
            ItemPathSpec {
                name: "probe",
                crate_id,
                id_hash: 950,
                debug_path: path,
                path_id: pid,
                semantic: BodySemantic::Ordinary,
                sig: mk_sig(vec![], unit),
                refs: vec![],
                root: false,
            },
        );
        (item, local_interns)
    };
    for p in [
        "std::boxed::Box::new",
        "std::boxed::Box::try_new",
        "std::boxed::Box::pin",
        "alloc::boxed::Box::new",
    ] {
        let (item, li) = mk_probe_item(p, std_crate);
        assert!(
            is_box_constructor_or_drop(&item, &li),
            "{p} must be recognized as a box constructor"
        );
        assert!(
            is_box_non_zeroed_constructor(&item, &li),
            "{p} must be recognized as a non-zeroed box constructor"
        );
    }
    let (zeroed_item, zeroed_li) = mk_probe_item("std::boxed::Box::new_zeroed", std_crate);
    assert!(
        !is_box_non_zeroed_constructor(&zeroed_item, &zeroed_li),
        "std::boxed::Box::new_zeroed must NOT be recognized as a non-zeroed box constructor"
    );
    let (user_box_item, user_box_li) = mk_probe_item("app::boxed::Box::new", user_crate);
    assert!(
        !is_box_constructor_or_drop(&user_box_item, &user_box_li),
        "user-crate boxed::Box::new must fail closed"
    );

    // Part 2: Non-ZST ADT with `PhantomData<Changeset<HashMap>>` (e.g. `Callback<Changeset<E>>`)
    // must NOT disqualify `HashMap`, while real fields, type-erased raw-ptr storage (`RawVec`),
    // `HostBox`, and `AdtKind::Opaque` MUST still disqualify `HashMap`.
    let changeset_ty = TypeId(20);
    let f_map = interns.intern_str("changes");
    let s_changeset = interns.intern_str("Changeset");
    let s_host_handle = interns.intern_str("HostHandle");
    let s_phantom = interns.intern_str("PhantomData");
    let s_callback = interns.intern_str("Callback");
    let s_real_holder = interns.intern_str("RealHolder");
    let s_erased_buf = interns.intern_str("ErasedBuf");
    let s_host_box = interns.intern_str("HostBox");
    interns.types.insert(mk_desc(
        20,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: user_crate,
                local_hash: 20,
            },
            args: vec![],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_changeset,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Name(f_map),
                    ty: hm_ty,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
        },
        24,
        true,
    ));

    let host_handle = TypeId(21);
    let f0 = interns.intern_str("0");
    interns.types.insert(mk_desc(
        21,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 21,
            },
            args: vec![],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::Host,
            kind: AdtKind::Struct {
                name: s_host_handle,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Name(f0),
                    ty: u32_ty,
                    offset: 0,
                }]),
                meta: StructMeta {
                    boundary_kind: StructBoundaryKind::HostAny,
                    ..StructMeta::default()
                },
            },
        },
        4,
        false,
    ));

    let phantom_ty = TypeId(22);
    let mut phantom_d = mk_desc(
        22,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 22,
            },
            args: vec![changeset_ty],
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
    phantom_d.layout = LayoutFacts::zst();
    interns.types.insert(phantom_d);

    let f1 = interns.intern_str("1");
    let callback_ty = TypeId(23);
    interns.types.insert(mk_desc(
        23,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 3,
                local_hash: 23,
            },
            args: vec![changeset_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_callback,
                fields: IndexVec::from(vec![
                    FieldDescriptor {
                        key: FieldKey::Name(f0),
                        ty: host_handle,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: FieldKey::Name(f1),
                        ty: phantom_ty,
                        offset: 4,
                    },
                ]),
                meta: StructMeta::default(),
            },
        },
        4,
        false,
    ));

    let real_holder = TypeId(24);
    interns.types.insert(mk_desc(
        24,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: user_crate,
                local_hash: 24,
            },
            args: vec![changeset_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_real_holder,
                fields: IndexVec::from(vec![
                    FieldDescriptor {
                        key: FieldKey::Name(f0),
                        ty: changeset_ty,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: FieldKey::Name(f1),
                        ty: u32_ty,
                        offset: 24,
                    },
                ]),
                meta: StructMeta::default(),
            },
        },
        28,
        true,
    ));

    // Type-erased backing storage (`RawVec`-like): `*mut u8` + `PhantomData<Changeset>` -> MUST disqualify!
    let erased_buf = TypeId(25);
    interns.types.insert(mk_desc(
        25,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: user_crate,
                local_hash: 25,
            },
            args: vec![changeset_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_erased_buf,
                fields: IndexVec::from(vec![
                    FieldDescriptor {
                        key: FieldKey::Name(f0),
                        ty: raw_u8,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: FieldKey::Name(f1),
                        ty: phantom_ty,
                        offset: 4,
                    },
                ]),
                meta: StructMeta::default(),
            },
        },
        8,
        true,
    ));

    let opaque_adt = TypeId(26);
    interns.types.insert(mk_desc(
        26,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: user_crate,
                local_hash: 26,
            },
            args: vec![changeset_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Opaque,
        },
        8,
        true,
    ));

    let host_box = TypeId(27);
    interns.types.insert(mk_desc(
        27,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 27,
            },
            args: vec![changeset_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::Host,
            kind: AdtKind::Struct {
                name: s_host_box,
                fields: IndexVec::from(vec![
                    FieldDescriptor {
                        key: FieldKey::Name(f0),
                        ty: host_handle,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: FieldKey::Name(f1),
                        ty: phantom_ty,
                        offset: 4,
                    },
                ]),
                meta: StructMeta {
                    boundary_kind: StructBoundaryKind::HostBox,
                    ..StructMeta::default()
                },
            },
        },
        4,
        false,
    ));

    let check_exported_param = |param_ty: TypeId| -> bool {
        let mut local_interns = interns.clone();
        let p_hm_new = "std::collections::hash::map::HashMap::new";
        let id_hm_new = local_interns.intern_str(p_hm_new);
        let r_hm_new = DirectItemRef {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: std_crate,
                    local_hash: 910,
                },
                instantiation: 910,
            },
            link_name: local_interns.intern_str("hm_new"),
        };
        let entry_sig = mk_sig(vec![param_ty], unit);
        let mut eb = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: user_crate,
                    local_hash: 1,
                },
                instantiation: 1,
            },
            entry_sig.clone(),
        );
        let _p = eb.param(param_ty, O);
        let _m = eb.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: r_hm_new.item,
                    link_name: r_hm_new.link_name,
                },
                args: vec![],
                semantic: CallSemantic::Ordinary,
                track_caller: CallerLocation::None,
            },
            hm_ty,
            O,
        );
        eb.terminate(FuncBuilder::ENTRY, RTerm::Return(None));

        let mut table = BTreeMap::new();
        let mut live = BTreeSet::new();
        let mut funcs: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::new();
        for item in [
            mk_item(
                "entry",
                1,
                &local_interns,
                BodySemantic::Ordinary,
                entry_sig,
                vec!["hm_new"],
                true,
            ),
            mk_item_with_path(
                &local_interns,
                ItemPathSpec {
                    name: "hm_new",
                    crate_id: std_crate,
                    id_hash: 910,
                    debug_path: p_hm_new,
                    path_id: id_hm_new,
                    semantic: BodySemantic::Ordinary,
                    sig: mk_sig(vec![], hm_ty),
                    refs: vec![],
                    root: false,
                },
            ),
        ] {
            live.insert(item.name.clone());
            table.insert(item.name.clone(), item);
        }
        funcs.insert(JsName::new("entry".to_owned()), Ok(eb.finish()));

        let drop_glue = DropGlueIndex::default();
        let opts = Opts::default();
        let heap = HeapPlan::default();
        let cx = ReprCx {
            opts: &opts,
            heap: &heap,
            drop_glue: &drop_glue,
        };
        plan_and_commit(&table, &funcs, &live, &cx)
            .committed_native_types
            .contains(&hm_ty)
    };

    assert!(
        check_exported_param(callback_ty),
        "Callback<Changeset<HashMap>>(HostHandle, PhantomData) must NOT falsely disqualify HashMap"
    );
    assert!(
        !check_exported_param(real_holder),
        "non-ZST ADT holding Changeset<HashMap> in a real field must fail closed"
    );
    assert!(
        !check_exported_param(erased_buf),
        "type-erased *mut u8 + PhantomData<Changeset<HashMap>> storage must fail closed"
    );
    assert!(
        !check_exported_param(opaque_adt),
        "AdtKind::Opaque carrying Changeset<HashMap> in args must fail closed"
    );
    assert!(
        !check_exported_param(host_box),
        "HostBox<Changeset<HashMap>> on an exported boundary must fail closed"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end outer Box<T>->Box<dyn Trait> coercion positive and fail-closed tests"
)]
fn outer_dyn_coercion_unlocks_captured_host_and_std_maps_and_fails_closed() {
    use mires_object::jir::semantic::{DirectItemRef, VtableBody, VtableMethod};
    use mires_object::jir::types::TransparentField;

    let std_crate = 10u64;
    let host_crate = 11u64;
    let user_crate = 1u64;
    let alloc_crate = 2u64;

    let mut interns = Interns::default();
    let unit = TypeId(1);
    let u32_ty = TypeId(2);
    let rs_ty = TypeId(3);
    let std_map = TypeId(4);
    let host_map = TypeId(5);
    let host_inner = TypeId(6);
    let closure_ty = TypeId(7);
    let dyn_ty = TypeId(8);
    let box_closure = TypeId(9);
    let box_dyn = TypeId(10);
    let box_std_map = TypeId(11);
    let wrap_closure = TypeId(12);
    let wrap_dyn = TypeId(13);
    let box_wrap_closure = TypeId(14);
    let box_wrap_dyn = TypeId(15);

    let s_rs = interns.intern_str("RandomState");
    let s_hm = interns.intern_str("HashMap");
    let s_host_hm = interns.intern_str("HostHashMap");
    let s_closure = interns.intern_str("ClosureWithMaps");
    let s_box = interns.intern_str("Box");
    let s_wrap = interns.intern_str("Wrap");
    let f0 = interns.intern_str("0");
    let f1 = interns.intern_str("1");

    interns
        .types
        .insert(mk_desc(1, TypeKind::Tuple(vec![]), 0, false));
    interns.types.insert(mk_desc(
        2,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        4,
        false,
    ));
    interns.types.insert(mk_desc(
        3,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: std_crate,
                local_hash: 3,
            },
            args: vec![],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_rs,
                fields: IndexVec::new(),
                meta: StructMeta::default(),
            },
        },
        16,
        true,
    ));
    interns.types.insert(mk_desc(
        4,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: std_crate,
                local_hash: 4,
            },
            args: vec![u32_ty, u32_ty, rs_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_hm,
                fields: IndexVec::new(),
                meta: StructMeta {
                    boundary_kind: StructBoundaryKind::StdHashMap,
                    ..StructMeta::default()
                },
            },
        },
        24,
        true,
    ));
    interns.types.insert(mk_desc(6, TypeKind::Opaque, 4, false));
    let mut host_d = mk_desc(
        5,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: host_crate,
                local_hash: 5,
            },
            args: vec![u32_ty, u32_ty],
            abi: NominalAbi::Transparent,
            boundary: PinnedBoundary::Host,
            kind: AdtKind::Struct {
                name: s_host_hm,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Name(f0),
                    ty: host_inner,
                    offset: 0,
                }]),
                meta: StructMeta {
                    boundary_kind: StructBoundaryKind::HostHashMap,
                    ..StructMeta::default()
                },
            },
        },
        4,
        false,
    );
    host_d.js.transparent = Some(TransparentField {
        field: FieldIdx(0),
        ty: host_inner,
    });
    host_d.js.peeled = host_inner;
    interns.types.insert(host_d);

    interns.types.insert(mk_desc(
        7,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: user_crate,
                local_hash: 7,
            },
            args: vec![],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_closure,
                fields: IndexVec::from(vec![
                    FieldDescriptor {
                        key: FieldKey::Name(f0),
                        ty: std_map,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: FieldKey::Name(f1),
                        ty: host_map,
                        offset: 24,
                    },
                ]),
                meta: StructMeta::default(),
            },
        },
        28,
        true,
    ));
    let trait_def = DefinitionId {
        crate_id: user_crate,
        local_hash: 88,
    };
    let mut dyn_d = mk_desc(
        8,
        TypeKind::Dynamic {
            principal: Some(trait_def),
            auto: vec![],
        },
        0,
        true,
    );
    dyn_d.layout = LayoutFacts::unknown(false);
    interns.types.insert(dyn_d);

    let mk_box = |interns: &mut Interns, id: u128, pointee: TypeId| {
        let mut d = mk_desc(
            id,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: alloc_crate,
                    local_hash: id as u64,
                },
                args: vec![pointee],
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
        );
        d.js.shape = JsShape::Pointer(PointerForm::Slot);
        interns.types.insert(d);
    };
    mk_box(&mut interns, 9, closure_ty);
    mk_box(&mut interns, 10, dyn_ty);
    mk_box(&mut interns, 11, std_map);

    interns.types.insert(mk_desc(
        12,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: user_crate,
                local_hash: 12,
            },
            args: vec![closure_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_wrap,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Name(f0),
                    ty: closure_ty,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
        },
        28,
        true,
    ));
    let mut wd = mk_desc(
        13,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: user_crate,
                local_hash: 13,
            },
            args: vec![dyn_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_wrap,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Name(f0),
                    ty: dyn_ty,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
        },
        0,
        true,
    );
    wd.layout = LayoutFacts::unknown(false);
    interns.types.insert(wd);
    mk_box(&mut interns, 14, wrap_closure);
    mk_box(&mut interns, 15, wrap_dyn);

    let run_case = |from_ty: TypeId, to_ty: TypeId, vtable_has_escape: bool| -> ReprOutcome {
        let mut local = interns.clone();
        let p_std_new = "std::collections::hash::map::HashMap::new";
        let p_host_new = "mires::host::HashMap::new";
        let id_std_new = local.intern_str(p_std_new);
        let id_host_new = local.intern_str(p_host_new);
        let r_std_new = DirectItemRef {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: std_crate,
                    local_hash: 501,
                },
                instantiation: 501,
            },
            link_name: local.intern_str("std_new"),
        };
        let r_host_new = DirectItemRef {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: host_crate,
                    local_hash: 502,
                },
                instantiation: 502,
            },
            link_name: local.intern_str("host_new"),
        };
        let r_vt_method = DirectItemRef {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: user_crate,
                    local_hash: 503,
                },
                instantiation: 503,
            },
            link_name: local.intern_str("vt_call"),
        };
        let id_vt_path = local.intern_str("vtable_closure_trait");
        let vt_item_id = ItemId {
            definition: DefinitionId {
                crate_id: user_crate,
                local_hash: 504,
            },
            instantiation: 504,
        };

        let r_coerce = DirectItemRef {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: user_crate,
                    local_hash: 505,
                },
                instantiation: 505,
            },
            link_name: local.intern_str("coerce_fn"),
        };

        // Keep `entry` signature `() -> ()` (root boundary) and perform the `Box<T> -> Box<dyn>`
        // coercion in internal `coerce_fn`, matching real Rust code where closures stay internal.
        let entry_sig = mk_sig(vec![], unit);
        let mut eb = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: user_crate,
                    local_hash: 1,
                },
                instantiation: 1,
            },
            entry_sig.clone(),
        );
        let s = eb.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: r_std_new.item,
                    link_name: r_std_new.link_name,
                },
                args: vec![],
                semantic: CallSemantic::Ordinary,
                track_caller: CallerLocation::None,
            },
            std_map,
            O,
        );
        let h = eb.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: r_host_new.item,
                    link_name: r_host_new.link_name,
                },
                args: vec![],
                semantic: CallSemantic::Ordinary,
                track_caller: CallerLocation::None,
            },
            host_map,
            O,
        );
        let c_from = eb.cell(from_ty, false, O);
        let p_from = eb.op(FuncBuilder::ENTRY, OpKind::CellLoad(c_from), from_ty, O);
        let _coerced = eb.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: r_coerce.item,
                    link_name: r_coerce.link_name,
                },
                args: vec![p_from],
                semantic: CallSemantic::Ordinary,
                track_caller: CallerLocation::None,
            },
            to_ty,
            O,
        );
        let _ = (s, h);
        eb.terminate(FuncBuilder::ENTRY, RTerm::Return(None));

        let coerce_sig = mk_sig(vec![from_ty], to_ty);
        let mut cb = FuncBuilder::new(r_coerce.item, coerce_sig.clone());
        let p = cb.param(from_ty, O);
        let coerced = cb.op(
            FuncBuilder::ENTRY,
            OpKind::Cast {
                kind: CastKind::PointerCoercion,
                v: p,
                from: from_ty,
                to: to_ty,
            },
            to_ty,
            O,
        );
        cb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(coerced)));

        let vt_sig = mk_sig(vec![std_map], unit);
        let mut vb = FuncBuilder::new(r_vt_method.item, vt_sig.clone());
        let vp = vb.param(std_map, O);
        if vtable_has_escape {
            let _ = vb.op(
                FuncBuilder::ENTRY,
                OpKind::RawView {
                    root: Root::Value(vp),
                    path: vec![],
                    mutable: true,
                },
                u32_ty,
                O,
            );
        }
        vb.terminate(FuncBuilder::ENTRY, RTerm::Return(None));

        let mut table = BTreeMap::new();
        let mut live = BTreeSet::new();
        let mut funcs: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::new();
        // Deliberately omit `vtable_closure_trait` and `vt_call` from `coerce_fn.refs` to verify
        // `enqueue_direct_func_targets` discovers inlined `PointerCoercion` vtables automatically!
        for item in [
            mk_item(
                "entry",
                1,
                &local,
                BodySemantic::Ordinary,
                entry_sig,
                vec!["std_new", "host_new", "coerce_fn"],
                true,
            ),
            mk_item(
                "coerce_fn",
                505,
                &local,
                BodySemantic::Ordinary,
                coerce_sig,
                vec![],
                false,
            ),
            mk_item_with_path(
                &local,
                ItemPathSpec {
                    name: "std_new",
                    crate_id: std_crate,
                    id_hash: 501,
                    debug_path: p_std_new,
                    path_id: id_std_new,
                    semantic: BodySemantic::Ordinary,
                    sig: mk_sig(vec![], std_map),
                    refs: vec![],
                    root: false,
                },
            ),
            mk_item_with_path(
                &local,
                ItemPathSpec {
                    name: "host_new",
                    crate_id: host_crate,
                    id_hash: 502,
                    debug_path: p_host_new,
                    path_id: id_host_new,
                    semantic: BodySemantic::Ordinary,
                    sig: mk_sig(vec![], host_map),
                    refs: vec![],
                    root: false,
                },
            ),
            mk_item(
                "vt_call",
                503,
                &local,
                BodySemantic::Ordinary,
                vt_sig,
                vec![],
                false,
            ),
        ] {
            live.insert(item.name.clone());
            table.insert(item.name.clone(), item);
        }
        let mut vt_item = mk_item(
            "vtable_closure_trait",
            504,
            &local,
            BodySemantic::Ordinary,
            mk_sig(vec![], unit),
            vec!["vt_call"],
            false,
        );
        vt_item.kind = crate::item::ItemKind::Vtable;
        vt_item.jir = crate::item::LinkJir::from_decoded(
            crate::jir::summary::ItemSummary::synthetic_available(
                JsName::from("vtable_closure_trait"),
                Some(vt_item_id),
            ),
            Body::Vtable(VtableBody {
                item: vt_item_id,
                concrete: closure_ty,
                trait_ref: Some(trait_def),
                drop_in_place: None,
                size: 28,
                align: std::num::NonZeroU64::new(8).unwrap(),
                methods: vec![VtableMethod::Method(r_vt_method)],
            }),
            crate::jir::origin::OriginTable::empty(id_vt_path),
            std::sync::Arc::new(local.clone()),
        );
        live.insert(vt_item.name.clone());
        table.insert(vt_item.name.clone(), vt_item);
        funcs.insert(JsName::new("entry".to_owned()), Ok(eb.finish()));
        funcs.insert(JsName::new("coerce_fn".to_owned()), Ok(cb.finish()));
        funcs.insert(JsName::new("vt_call".to_owned()), Ok(vb.finish()));

        let drop_glue = DropGlueIndex::default();
        let opts = Opts::default();
        let heap = HeapPlan::default();
        let cx = ReprCx {
            opts: &opts,
            heap: &heap,
            drop_glue: &drop_glue,
        };
        plan_and_commit(&table, &funcs, &live, &cx)
    };

    // 1. Positive: `Box<ClosureWithMaps, Global> -> Box<dyn Trait, Global>` unlocks BOTH maps!
    let ok = run_case(box_closure, box_dyn, false);
    assert!(
        ok.committed_native_types.contains(&std_map)
            && ok.committed_native_types.contains(&host_map),
        "outer Box<Closure> -> Box<dyn Trait> must commit both captured StdHashMap and HostHashMap"
    );

    // 2. Fail closed when vtable method (discovered from inlined PointerCoercion!) escapes map.
    let vt_escape = run_case(box_closure, box_dyn, true);
    assert!(
        !vt_escape.committed_native_types.contains(&std_map),
        "inlined PointerCoercion vtable method raw-escaping StdHashMap must fail closed"
    );

    // 3. Fail closed when the direct pointee IS the map (`Box<StdHashMap> -> Box<dyn Trait>`).
    let direct_map = run_case(box_std_map, box_dyn, false);
    assert!(
        !direct_map.committed_native_types.contains(&std_map),
        "Box<StdHashMap> -> Box<dyn Trait> must fail closed for StdHashMap itself"
    );

    // 4. Fail closed on nested structural unsizing (`Box<Wrap<Closure>> -> Box<Wrap<dyn Trait>>`).
    let nested = run_case(box_wrap_closure, box_wrap_dyn, false);
    assert!(
        !nested.committed_native_types.contains(&std_map)
            && !nested.committed_native_types.contains(&host_map),
        "nested structural unsizing Box<Wrap<T>> -> Box<Wrap<dyn Trait>> must fail closed"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end Rc::drop NonNull<u8> field + deallocate_managed and RawView audit tests"
)]
fn rc_drop_inlined_nonnull_u8_field_and_raw_view_unlock_and_fail_closed() {
    use mires_object::jir::semantic::DirectItemRef;
    use mires_object::jir::types::TransparentField;

    let std_crate = 10u64;
    let alloc_crate = 12u64;
    let user_crate = 1u64;

    let mut interns = Interns::default();
    let unit = TypeId(1);
    let u32_ty = TypeId(2);
    let u8_ty = TypeId(3);
    let raw_u8 = TypeId(4);
    let nn_u8 = TypeId(5);
    let rs_ty = TypeId(6);
    let map_ty = TypeId(7);
    let holder_ty = TypeId(8);
    let raw_holder = TypeId(9);
    let opt_holder = TypeId(10);
    let ref_u32 = TypeId(11);

    let s_rs = interns.intern_str("RandomState");
    let s_hm = interns.intern_str("HashMap");
    let s_nn = interns.intern_str("NonNull");
    let s_holder = interns.intern_str("Holder");
    let f_ptr = interns.intern_str("pointer");
    let f_map = interns.intern_str("map");
    let f_tag = interns.intern_str("tag");

    interns
        .types
        .insert(mk_desc(1, TypeKind::Tuple(vec![]), 0, false));
    interns.types.insert(mk_desc(
        2,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        4,
        false,
    ));
    let mut u8_d = mk_desc(
        3,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W8,
        },
        1,
        false,
    );
    u8_d.js.byte_element = true;
    interns.types.insert(u8_d);
    let mut raw_u8_d = mk_desc(
        4,
        TypeKind::RawPointer {
            pointee: u8_ty,
            mutable: true,
        },
        4,
        false,
    );
    raw_u8_d.js.shape = JsShape::Pointer(PointerForm::Slot);
    interns.types.insert(raw_u8_d);
    let mut nn_d = mk_desc(
        5,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 5,
            },
            args: vec![u8_ty],
            abi: NominalAbi::Transparent,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_nn,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Name(f_ptr),
                    ty: raw_u8,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
        },
        4,
        false,
    );
    nn_d.js.transparent = Some(TransparentField {
        field: FieldIdx(0),
        ty: raw_u8,
    });
    nn_d.js.peeled = raw_u8;
    nn_d.js.shape = JsShape::Pointer(PointerForm::Slot);
    interns.types.insert(nn_d);

    interns.types.insert(mk_desc(
        6,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: std_crate,
                local_hash: 6,
            },
            args: vec![],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_rs,
                fields: IndexVec::new(),
                meta: StructMeta::default(),
            },
        },
        16,
        true,
    ));
    interns.types.insert(mk_desc(
        7,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: std_crate,
                local_hash: 7,
            },
            args: vec![u32_ty, u32_ty, rs_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_hm,
                fields: IndexVec::new(),
                meta: StructMeta {
                    boundary_kind: StructBoundaryKind::StdHashMap,
                    ..StructMeta::default()
                },
            },
        },
        24,
        true,
    ));
    interns.types.insert(mk_desc(
        8,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: user_crate,
                local_hash: 8,
            },
            args: vec![],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_holder,
                fields: IndexVec::from(vec![
                    FieldDescriptor {
                        key: FieldKey::Name(f_map),
                        ty: map_ty,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: FieldKey::Name(f_tag),
                        ty: u32_ty,
                        offset: 24,
                    },
                ]),
                meta: StructMeta::default(),
            },
        },
        28,
        true,
    ));
    let mut raw_h_d = mk_desc(
        9,
        TypeKind::RawPointer {
            pointee: holder_ty,
            mutable: true,
        },
        4,
        false,
    );
    raw_h_d.js.shape = JsShape::Pointer(PointerForm::Slot);
    interns.types.insert(raw_h_d);
    let _ = mk_option(&mut interns, 10, holder_ty);
    let _ = mk_ref(&mut interns, 11, u32_ty, false);

    let run = |escape_dealloc_ptr: bool, raw_view_into_map: bool| -> bool {
        let mut local = interns.clone();
        let p_hm_new = "std::collections::hash::map::HashMap::new";
        let p_rc_drop = "alloc::rc::Rc::drop";
        let p_typed_dealloc = "alloc::alloc::mires_typed_dealloc_raw";
        let id_hm_new = local.intern_str(p_hm_new);
        let id_rc_drop = local.intern_str(p_rc_drop);
        let id_dealloc = local.intern_str(p_typed_dealloc);

        let r_hm_new = DirectItemRef {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: std_crate,
                    local_hash: 601,
                },
                instantiation: 601,
            },
            link_name: local.intern_str("hm_new"),
        };
        let r_rc_drop = DirectItemRef {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: alloc_crate,
                    local_hash: 602,
                },
                instantiation: 602,
            },
            link_name: local.intern_str("rc_drop"),
        };
        let r_dealloc = DirectItemRef {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: alloc_crate,
                    local_hash: 603,
                },
                instantiation: 603,
            },
            link_name: local.intern_str("typed_dealloc_raw"),
        };

        // `rc_drop`: mimics inlined `Global::deallocate_managed`:
        // `raw_holder -> Cast(PtrToPtr) *mut u8 -> Aggregate(NonNull<u8>) -> Field(nn, 0) -> TypedDeallocRaw`
        // plus an enum `RawView([Downcast(1), Field(tag)])` on `Option<Holder>`.
        let rc_sig = mk_sig(vec![raw_holder, opt_holder], unit);
        let mut rb = FuncBuilder::new(r_rc_drop.item, rc_sig.clone());
        let p_h = rb.param(raw_holder, O);
        let p_opt = rb.param(opt_holder, O);
        let p_u8 = rb.op(
            FuncBuilder::ENTRY,
            OpKind::Cast {
                kind: CastKind::PtrToPtr,
                v: p_h,
                from: raw_holder,
                to: raw_u8,
            },
            raw_u8,
            O,
        );
        let nn = rb.op(
            FuncBuilder::ENTRY,
            OpKind::Aggregate {
                ty: nn_u8,
                variant: 0,
                active_field: None,
                fields: vec![p_u8],
            },
            nn_u8,
            O,
        );
        let extracted_u8 = rb.op(
            FuncBuilder::ENTRY,
            OpKind::Field {
                base: nn,
                variant: None,
                field: 0,
            },
            raw_u8,
            O,
        );
        if escape_dealloc_ptr {
            // Real escape: storing through the cast byte pointer must fail closed!
            let z = rb.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Scalar {
                    bits: 0,
                    width: IntWidth::W8,
                }),
                u8_ty,
                O,
            );
            rb.effect(
                FuncBuilder::ENTRY,
                OpKind::StoreThrough {
                    ptr: extracted_u8,
                    v: z,
                },
                O,
            );
        } else {
            rb.effect(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: r_dealloc.item,
                        link_name: r_dealloc.link_name,
                    },
                    args: vec![extracted_u8],
                    semantic: CallSemantic::Ordinary,
                    track_caller: CallerLocation::None,
                },
                O,
            );
        }
        // Enum `RawView` stepping through `Downcast(1)` to map-free `tag: u32` vs `map`.
        let rv_path = if raw_view_into_map {
            vec![
                Proj::Downcast { variant: 1 },
                Proj::Field {
                    field: 0,
                    ty: holder_ty,
                },
                Proj::Field {
                    field: 0,
                    ty: map_ty,
                },
            ]
        } else {
            vec![
                Proj::Downcast { variant: 1 },
                Proj::Field {
                    field: 0,
                    ty: holder_ty,
                },
                Proj::Field {
                    field: 1,
                    ty: u32_ty,
                },
            ]
        };
        let rv = rb.op(
            FuncBuilder::ENTRY,
            OpKind::RawView {
                root: Root::Value(p_opt),
                path: rv_path,
                mutable: false,
            },
            ref_u32,
            O,
        );
        let _d = rb.op(FuncBuilder::ENTRY, OpKind::Deref(rv), u32_ty, O);
        rb.terminate(FuncBuilder::ENTRY, RTerm::Return(None));

        let entry_sig = mk_sig(vec![], unit);
        let mut eb = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: user_crate,
                    local_hash: 1,
                },
                instantiation: 1,
            },
            entry_sig.clone(),
        );
        let m = eb.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: r_hm_new.item,
                    link_name: r_hm_new.link_name,
                },
                args: vec![],
                semantic: CallSemantic::Ordinary,
                track_caller: CallerLocation::None,
            },
            map_ty,
            O,
        );
        let z_u32 = eb.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            u32_ty,
            O,
        );
        let h_val = eb.op(
            FuncBuilder::ENTRY,
            OpKind::Aggregate {
                ty: holder_ty,
                variant: 0,
                active_field: None,
                fields: vec![m, z_u32],
            },
            holder_ty,
            O,
        );
        let c_opt = eb.cell(opt_holder, false, O);
        let opt_val = eb.op(
            FuncBuilder::ENTRY,
            OpKind::Aggregate {
                ty: opt_holder,
                variant: 1,
                active_field: None,
                fields: vec![h_val],
            },
            opt_holder,
            O,
        );
        eb.effect(
            FuncBuilder::ENTRY,
            OpKind::CellStore {
                cell: c_opt,
                v: opt_val,
            },
            O,
        );
        let ep1 = eb.op(FuncBuilder::ENTRY, OpKind::CellLoad(c_opt), opt_holder, O);
        let c_raw = eb.cell(raw_holder, false, O);
        let ep0 = eb.op(FuncBuilder::ENTRY, OpKind::CellLoad(c_raw), raw_holder, O);
        eb.effect(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: r_rc_drop.item,
                    link_name: r_rc_drop.link_name,
                },
                args: vec![ep0, ep1],
                semantic: CallSemantic::Ordinary,
                track_caller: CallerLocation::None,
            },
            O,
        );
        eb.terminate(FuncBuilder::ENTRY, RTerm::Return(None));

        let mut table = BTreeMap::new();
        let mut live = BTreeSet::new();
        let mut funcs: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::new();
        for item in [
            mk_item(
                "entry",
                1,
                &local,
                BodySemantic::Ordinary,
                entry_sig,
                vec!["hm_new", "rc_drop"],
                true,
            ),
            mk_item_with_path(
                &local,
                ItemPathSpec {
                    name: "hm_new",
                    crate_id: std_crate,
                    id_hash: 601,
                    debug_path: p_hm_new,
                    path_id: id_hm_new,
                    semantic: BodySemantic::Ordinary,
                    sig: mk_sig(vec![], map_ty),
                    refs: vec![],
                    root: false,
                },
            ),
            mk_item_with_path(
                &local,
                ItemPathSpec {
                    name: "rc_drop",
                    crate_id: alloc_crate,
                    id_hash: 602,
                    debug_path: p_rc_drop,
                    path_id: id_rc_drop,
                    semantic: BodySemantic::Ordinary,
                    sig: rc_sig,
                    refs: vec!["typed_dealloc_raw"],
                    root: false,
                },
            ),
            mk_item_with_path(
                &local,
                ItemPathSpec {
                    name: "typed_dealloc_raw",
                    crate_id: alloc_crate,
                    id_hash: 603,
                    debug_path: p_typed_dealloc,
                    path_id: id_dealloc,
                    semantic: BodySemantic::Standard(StandardOperation::TypedDeallocRaw),
                    sig: mk_sig(vec![raw_u8], unit),
                    refs: vec![],
                    root: false,
                },
            ),
        ] {
            live.insert(item.name.clone());
            table.insert(item.name.clone(), item);
        }
        funcs.insert(JsName::new("entry".to_owned()), Ok(eb.finish()));
        funcs.insert(JsName::new("rc_drop".to_owned()), Ok(rb.finish()));

        let drop_glue = DropGlueIndex::default();
        let opts = Opts::default();
        let heap = HeapPlan::default();
        let cx = ReprCx {
            opts: &opts,
            heap: &heap,
            drop_glue: &drop_glue,
        };
        plan_and_commit(&table, &funcs, &live, &cx)
            .committed_native_types
            .contains(&map_ty)
    };

    assert!(
        run(false, false),
        "Rc::drop with NonNull<u8>.pointer Field -> TypedDeallocRaw and Downcast map-free field RawView must commit"
    );
    assert!(
        !run(true, false),
        "writing through cast byte pointer in Rc::drop must fail closed"
    );
    assert!(
        !run(false, true),
        "RawView pointing directly into HashMap field through Downcast must fail closed"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end pure custom BuildHasher, derived newtype key, and live iter audit tests"
)]
fn pure_custom_build_hasher_derived_newtype_and_live_iter_commit_and_fail_closed() {
    use mires_object::jir::semantic::{DirectItemRef, HostPayload};
    use mires_object::jir::types::DropKind;

    let std_crate = 10u64;
    let user_crate = 1u64;

    let mut interns = Interns::default();
    let unit = TypeId(1);
    let bool_ty = TypeId(2);
    let u32_ty = TypeId(3);
    let u64_ty = TypeId(4);
    let rs_ty = TypeId(5);
    let fx_builder_ty = TypeId(6);
    let fx_hasher_ty = TypeId(7);
    let fx_builder_ref = TypeId(8);
    let fx_hasher_mut = TypeId(9);
    let fx_hasher_ref = TypeId(10);
    let ucell_builder_ty = TypeId(11);
    let node_id_ty = TypeId(12);
    let node_id_ref = TypeId(13);
    let drop_id_ty = TypeId(14);
    let drop_id_ref = TypeId(15);
    let map_custom_h = TypeId(20);
    let map_custom_h_mut = TypeId(21);
    let map_custom_h_ref = TypeId(22);
    let map_ucell_h = TypeId(23);
    let map_newtype = TypeId(24);
    let map_newtype_mut = TypeId(25);
    let map_drop_newtype = TypeId(26);
    let map_drop_newtype_mut = TypeId(27);
    let opt_u32 = TypeId(28);
    let u64_ref = TypeId(29);
    let iter_ty = TypeId(30);

    let s_rs = interns.intern_str("RandomState");
    let s_hm = interns.intern_str("HashMap");
    let s_fx_b = interns.intern_str("FxBuildHasher");
    let s_fx_h = interns.intern_str("FxHasher");
    let s_uc = interns.intern_str("UnsafeCell");
    let s_nid = interns.intern_str("NodeId");
    let s_did = interns.intern_str("DroppableId");
    let s_iter = interns.intern_str("Iter");
    let f0 = interns.intern_str("0");
    let f_hash = interns.intern_str("hash");

    interns
        .types
        .insert(mk_desc(1, TypeKind::Tuple(vec![]), 0, false));
    interns.types.insert(mk_desc(2, TypeKind::Bool, 1, false));
    interns.types.insert(mk_desc(
        3,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        4,
        false,
    ));
    interns.types.insert(mk_desc(
        4,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W64,
        },
        8,
        false,
    ));
    interns.types.insert(mk_desc(
        5,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: std_crate,
                local_hash: 5,
            },
            args: vec![],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_rs,
                fields: IndexVec::new(),
                meta: StructMeta::default(),
            },
        },
        16,
        true,
    ));
    let mut fx_b_d = mk_desc(
        6,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: user_crate,
                local_hash: 6,
            },
            args: vec![],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_fx_b,
                fields: IndexVec::new(),
                meta: StructMeta::default(),
            },
        },
        0,
        false,
    );
    fx_b_d.layout = LayoutFacts::zst();
    interns.types.insert(fx_b_d);
    interns.types.insert(mk_desc(
        7,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: user_crate,
                local_hash: 7,
            },
            args: vec![],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_fx_h,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Name(f_hash),
                    ty: u64_ty,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
        },
        8,
        true,
    ));
    let _ = mk_ref(&mut interns, 8, fx_builder_ty, false);
    let _ = mk_ref(&mut interns, 9, fx_hasher_ty, true);
    let _ = mk_ref(&mut interns, 10, fx_hasher_ty, false);

    let mut ucell_d = mk_desc(
        11,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: user_crate,
                local_hash: 11,
            },
            args: vec![u64_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_uc,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Name(f0),
                    ty: u64_ty,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
        },
        8,
        true,
    );
    ucell_d.name = Some(s_uc);
    interns.types.insert(ucell_d);

    interns.types.insert(mk_desc(
        12,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: user_crate,
                local_hash: 12,
            },
            args: vec![],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_nid,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Index(0),
                    ty: u32_ty,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
        },
        4,
        true,
    ));
    let _ = mk_ref(&mut interns, 13, node_id_ty, false);

    let mut drop_id_d = mk_desc(
        14,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: user_crate,
                local_hash: 14,
            },
            args: vec![],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_did,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Index(0),
                    ty: u32_ty,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
        },
        4,
        true,
    );
    drop_id_d.layout = drop_id_d.layout.with_drop(DropKind::Own);
    interns.types.insert(drop_id_d);
    let _ = mk_ref(&mut interns, 15, drop_id_ty, false);

    let mk_hm = |interns: &mut Interns, id: u128, k: TypeId, v: TypeId, s: TypeId| {
        interns.types.insert(mk_desc(
            id,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: std_crate,
                    local_hash: id as u64,
                },
                args: vec![k, v, s],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_hm,
                    fields: IndexVec::new(),
                    meta: StructMeta {
                        boundary_kind: StructBoundaryKind::StdHashMap,
                        ..StructMeta::default()
                    },
                },
            },
            24,
            true,
        ));
    };
    mk_hm(&mut interns, 20, u64_ty, u32_ty, fx_builder_ty);
    let _ = mk_ref(&mut interns, 21, map_custom_h, true);
    let _ = mk_ref(&mut interns, 22, map_custom_h, false);
    mk_hm(&mut interns, 23, u64_ty, u32_ty, ucell_builder_ty);
    mk_hm(&mut interns, 24, node_id_ty, u32_ty, rs_ty);
    let _ = mk_ref(&mut interns, 25, map_newtype, true);
    mk_hm(&mut interns, 26, drop_id_ty, u32_ty, rs_ty);
    let _ = mk_ref(&mut interns, 27, map_drop_newtype, true);
    let _ = mk_option(&mut interns, 28, u32_ty);
    let _ = mk_ref(&mut interns, 29, u64_ty, false);
    interns.types.insert(mk_desc(
        30,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: std_crate,
                local_hash: 30,
            },
            args: vec![u64_ty, u32_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_iter,
                fields: IndexVec::new(),
                meta: StructMeta::default(),
            },
        },
        16,
        true,
    ));

    // ---- Part 1: Pure custom BuildHasher + fail-closed negatives ----
    #[derive(Clone, Copy)]
    enum HasherMode {
        Pure,
        HostSideEffect,
        Panics,
        UnsafeCellState,
        CallsHasherMethod,
    }
    let run_custom_hasher = |mode: HasherMode| -> ReprOutcome {
        let mut local = interns.clone();
        let target_map = if matches!(mode, HasherMode::UnsafeCellState) {
            map_ucell_h
        } else {
            map_custom_h
        };
        let target_s = if matches!(mode, HasherMode::UnsafeCellState) {
            ucell_builder_ty
        } else {
            fx_builder_ty
        };
        let target_map_mut = if matches!(mode, HasherMode::UnsafeCellState) {
            mk_ref(&mut local, 40, map_ucell_h, true)
        } else {
            map_custom_h_mut
        };

        let p_with_h = "std::collections::hash::map::HashMap::with_hasher";
        let p_ins = "std::collections::hash::map::HashMap::insert";
        let p_hasher = "std::collections::hash::map::HashMap::hasher";
        let p_build = "<FxBuildHasher as core::hash::BuildHasher>::build_hasher";
        let p_write = "<FxHasher as core::hash::Hasher>::write_u64";
        let p_finish = "<FxHasher as core::hash::Hasher>::finish";

        let id_with_h = local.intern_str(p_with_h);
        let id_ins = local.intern_str(p_ins);
        let id_hasher = local.intern_str(p_hasher);
        let id_build = local.intern_str(p_build);
        let id_write = local.intern_str(p_write);
        let id_finish = local.intern_str(p_finish);

        let mk_d = |local: &mut Interns, crate_id: u64, h: u64, n: &str| DirectItemRef {
            item: ItemId {
                definition: DefinitionId {
                    crate_id,
                    local_hash: h,
                },
                instantiation: u128::from(h),
            },
            link_name: local.intern_str(n),
        };
        let r_with_h = mk_d(&mut local, std_crate, 701, "hm_with_hasher");
        let r_ins = mk_d(&mut local, std_crate, 702, "hm_ins");
        let r_hasher = mk_d(&mut local, std_crate, 703, "hm_hasher");
        let r_build = mk_d(&mut local, user_crate, 704, "fx_build");
        let r_write = mk_d(&mut local, user_crate, 705, "fx_write_u64");
        let r_finish = mk_d(&mut local, user_crate, 706, "fx_finish");

        // `fx_build(&FxBuildHasher) -> FxHasher`
        let build_sig = mk_sig(vec![fx_builder_ref], fx_hasher_ty);
        let mut bb = FuncBuilder::new(r_build.item, build_sig.clone());
        let _bp = bb.param(fx_builder_ref, O);
        let z64 = bb.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W64,
            }),
            u64_ty,
            O,
        );
        let h_val = bb.op(
            FuncBuilder::ENTRY,
            OpKind::Aggregate {
                ty: fx_hasher_ty,
                variant: 0,
                active_field: None,
                fields: vec![z64],
            },
            fx_hasher_ty,
            O,
        );
        bb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(h_val)));

        // `fx_write_u64(&mut FxHasher, u64) -> ()`
        let write_sig = mk_sig(vec![fx_hasher_mut, u64_ty], unit);
        let mut wb = FuncBuilder::new(r_write.item, write_sig.clone());
        let wp_self = wb.param(fx_hasher_mut, O);
        let wp_x = wb.param(u64_ty, O);
        match mode {
            HasherMode::HostSideEffect => {
                let s_marker = local.intern_str("side_effect");
                wb.effect(
                    FuncBuilder::ENTRY,
                    OpKind::Host {
                        payload: HostPayload::Map { marker: s_marker },
                        args: vec![],
                    },
                    O,
                );
            }
            HasherMode::Panics => {
                let f_cond = wb.op(
                    FuncBuilder::ENTRY,
                    OpKind::Const(ConstTree::Scalar {
                        bits: 0,
                        width: IntWidth::W8,
                    }),
                    bool_ty,
                    O,
                );
                wb.effect(
                    FuncBuilder::ENTRY,
                    OpKind::Assert {
                        cond: f_cond,
                        expected: true,
                        msg: mires_object::jir::semantic::AssertMessage::NullPointer,
                        track_caller: CallerLocation::None,
                    },
                    O,
                );
            }
            HasherMode::Pure | HasherMode::UnsafeCellState | HasherMode::CallsHasherMethod => {
                let fld = wb.op(
                    FuncBuilder::ENTRY,
                    OpKind::BorrowView {
                        root: Root::Value(wp_self),
                        path: vec![
                            Proj::Deref,
                            Proj::Field {
                                field: 0,
                                ty: u64_ty,
                            },
                        ],
                        mutable: true,
                    },
                    fx_hasher_mut,
                    O,
                );
                wb.effect(
                    FuncBuilder::ENTRY,
                    OpKind::StoreThrough { ptr: fld, v: wp_x },
                    O,
                );
            }
        }
        wb.terminate(FuncBuilder::ENTRY, RTerm::Return(None));

        // `fx_finish(&FxHasher) -> u64`
        let fin_sig = mk_sig(vec![fx_hasher_ref], u64_ty);
        let mut fb = FuncBuilder::new(r_finish.item, fin_sig.clone());
        let fp_self = fb.param(fx_hasher_ref, O);
        let fv = fb.op(
            FuncBuilder::ENTRY,
            OpKind::Field {
                base: fp_self,
                variant: None,
                field: 0,
            },
            u64_ty,
            O,
        );
        fb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(fv)));

        // `hm_with_hasher(S) -> HashMap`
        let wh_sig = mk_sig(vec![target_s], target_map);
        let mut whb = FuncBuilder::new(r_with_h.item, wh_sig.clone());
        let _wh_s = whb.param(target_s, O);
        let wh_res = whb.op(
            FuncBuilder::ENTRY,
            OpKind::Aggregate {
                ty: target_map,
                variant: 0,
                active_field: None,
                fields: vec![],
            },
            target_map,
            O,
        );
        whb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(wh_res)));

        // `hm_ins(&mut HashMap, u64, u32) -> Option<u32>` calls `fx_build`, `fx_write_u64`, `fx_finish`
        let ins_sig = mk_sig(vec![target_map_mut, u64_ty, u32_ty], opt_u32);
        let mut ib = FuncBuilder::new(r_ins.item, ins_sig.clone());
        let _ip0 = ib.param(target_map_mut, O);
        let ip_k = ib.param(u64_ty, O);
        let _ip_v = ib.param(u32_ty, O);
        let c_s = ib.cell(fx_builder_ty, false, O);
        let r_s = ib.op(
            FuncBuilder::ENTRY,
            OpKind::BorrowView {
                root: Root::Cell(c_s),
                path: vec![],
                mutable: false,
            },
            fx_builder_ref,
            O,
        );
        let h_inst = ib.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: r_build.item,
                    link_name: r_build.link_name,
                },
                args: vec![r_s],
                semantic: CallSemantic::Ordinary,
                track_caller: CallerLocation::None,
            },
            fx_hasher_ty,
            O,
        );
        let c_h = ib.cell(fx_hasher_ty, false, O);
        ib.effect(
            FuncBuilder::ENTRY,
            OpKind::CellStore {
                cell: c_h,
                v: h_inst,
            },
            O,
        );
        let h_mut = ib.op(
            FuncBuilder::ENTRY,
            OpKind::BorrowView {
                root: Root::Cell(c_h),
                path: vec![],
                mutable: true,
            },
            fx_hasher_mut,
            O,
        );
        ib.effect(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: r_write.item,
                    link_name: r_write.link_name,
                },
                args: vec![h_mut, ip_k],
                semantic: CallSemantic::Ordinary,
                track_caller: CallerLocation::None,
            },
            O,
        );
        let h_ref = ib.op(
            FuncBuilder::ENTRY,
            OpKind::BorrowView {
                root: Root::Cell(c_h),
                path: vec![],
                mutable: false,
            },
            fx_hasher_ref,
            O,
        );
        let _h64 = ib.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: r_finish.item,
                    link_name: r_finish.link_name,
                },
                args: vec![h_ref],
                semantic: CallSemantic::Ordinary,
                track_caller: CallerLocation::None,
            },
            u64_ty,
            O,
        );
        let none_v = ib.op(
            FuncBuilder::ENTRY,
            OpKind::Aggregate {
                ty: opt_u32,
                variant: 0,
                active_field: None,
                fields: vec![],
            },
            opt_u32,
            O,
        );
        ib.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(none_v)));

        // `hm_hasher(&HashMap) -> &FxBuildHasher` (ZST return whose body has zero field reads!)
        let hasher_sig = mk_sig(vec![map_custom_h_ref], fx_builder_ref);
        let mut hb = FuncBuilder::new(r_hasher.item, hasher_sig.clone());
        let _hp = hb.param(map_custom_h_ref, O);
        let z_ref = hb.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Unit),
            fx_builder_ref,
            O,
        );
        hb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(z_ref)));

        // `entry(S, u64, u32)`
        let entry_sig = mk_sig(vec![target_s, u64_ty, u32_ty], unit);
        let mut eb = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: user_crate,
                    local_hash: 1,
                },
                instantiation: 1,
            },
            entry_sig.clone(),
        );
        let es = eb.param(target_s, O);
        let ek = eb.param(u64_ty, O);
        let ev = eb.param(u32_ty, O);
        let m = eb.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: r_with_h.item,
                    link_name: r_with_h.link_name,
                },
                args: vec![es],
                semantic: CallSemantic::Ordinary,
                track_caller: CallerLocation::None,
            },
            target_map,
            O,
        );
        let cm = eb.cell(target_map, false, O);
        eb.effect(FuncBuilder::ENTRY, OpKind::CellStore { cell: cm, v: m }, O);
        let m_mut = eb.op(
            FuncBuilder::ENTRY,
            OpKind::BorrowView {
                root: Root::Cell(cm),
                path: vec![],
                mutable: true,
            },
            target_map_mut,
            O,
        );
        let _ = eb.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: r_ins.item,
                    link_name: r_ins.link_name,
                },
                args: vec![m_mut, ek, ev],
                semantic: CallSemantic::Ordinary,
                track_caller: CallerLocation::None,
            },
            opt_u32,
            O,
        );
        let mut entry_refs = vec!["hm_with_hasher", "hm_ins"];
        if matches!(mode, HasherMode::CallsHasherMethod) {
            let m_ref = eb.op(
                FuncBuilder::ENTRY,
                OpKind::BorrowView {
                    root: Root::Cell(cm),
                    path: vec![],
                    mutable: false,
                },
                map_custom_h_ref,
                O,
            );
            let _ = eb.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: r_hasher.item,
                        link_name: r_hasher.link_name,
                    },
                    args: vec![m_ref],
                    semantic: CallSemantic::Ordinary,
                    track_caller: CallerLocation::None,
                },
                fx_builder_ref,
                O,
            );
            entry_refs.push("hm_hasher");
        }
        eb.terminate(FuncBuilder::ENTRY, RTerm::Return(None));

        let mut table = BTreeMap::new();
        let mut live = BTreeSet::new();
        let mut funcs: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::new();
        for item in [
            mk_item(
                "entry",
                1,
                &local,
                BodySemantic::Ordinary,
                entry_sig,
                entry_refs,
                true,
            ),
            mk_item_with_path(
                &local,
                ItemPathSpec {
                    name: "hm_with_hasher",
                    crate_id: std_crate,
                    id_hash: 701,
                    debug_path: p_with_h,
                    path_id: id_with_h,
                    semantic: BodySemantic::Ordinary,
                    sig: wh_sig,
                    refs: vec![],
                    root: false,
                },
            ),
            mk_item_with_path(
                &local,
                ItemPathSpec {
                    name: "hm_ins",
                    crate_id: std_crate,
                    id_hash: 702,
                    debug_path: p_ins,
                    path_id: id_ins,
                    semantic: BodySemantic::Ordinary,
                    sig: ins_sig,
                    refs: vec!["fx_build", "fx_write_u64", "fx_finish"],
                    root: false,
                },
            ),
            mk_item_with_path(
                &local,
                ItemPathSpec {
                    name: "hm_hasher",
                    crate_id: std_crate,
                    id_hash: 703,
                    debug_path: p_hasher,
                    path_id: id_hasher,
                    semantic: BodySemantic::Ordinary,
                    sig: hasher_sig,
                    refs: vec![],
                    root: false,
                },
            ),
            mk_item_with_path(
                &local,
                ItemPathSpec {
                    name: "fx_build",
                    crate_id: user_crate,
                    id_hash: 704,
                    debug_path: p_build,
                    path_id: id_build,
                    semantic: BodySemantic::Ordinary,
                    sig: build_sig,
                    refs: vec![],
                    root: false,
                },
            ),
            mk_item_with_path(
                &local,
                ItemPathSpec {
                    name: "fx_write_u64",
                    crate_id: user_crate,
                    id_hash: 705,
                    debug_path: p_write,
                    path_id: id_write,
                    semantic: BodySemantic::Ordinary,
                    sig: write_sig,
                    refs: vec![],
                    root: false,
                },
            ),
            mk_item_with_path(
                &local,
                ItemPathSpec {
                    name: "fx_finish",
                    crate_id: user_crate,
                    id_hash: 706,
                    debug_path: p_finish,
                    path_id: id_finish,
                    semantic: BodySemantic::Ordinary,
                    sig: fin_sig,
                    refs: vec![],
                    root: false,
                },
            ),
        ] {
            live.insert(item.name.clone());
            table.insert(item.name.clone(), item);
        }
        funcs.insert(JsName::new("entry".to_owned()), Ok(eb.finish()));
        funcs.insert(JsName::new("hm_with_hasher".to_owned()), Ok(whb.finish()));
        funcs.insert(JsName::new("hm_ins".to_owned()), Ok(ib.finish()));
        funcs.insert(JsName::new("hm_hasher".to_owned()), Ok(hb.finish()));
        funcs.insert(JsName::new("fx_build".to_owned()), Ok(bb.finish()));
        funcs.insert(JsName::new("fx_write_u64".to_owned()), Ok(wb.finish()));
        funcs.insert(JsName::new("fx_finish".to_owned()), Ok(fb.finish()));

        let drop_glue = DropGlueIndex::default();
        let opts = Opts::default();
        let heap = HeapPlan::default();
        let cx = ReprCx {
            opts: &opts,
            heap: &heap,
            drop_glue: &drop_glue,
        };
        plan_and_commit(&table, &funcs, &live, &cx)
    };

    let pure_out = run_custom_hasher(HasherMode::Pure);
    assert!(
        pure_out.committed_native_types.contains(&map_custom_h),
        "pure custom BuildHasher HashMap<u64, u32, FxBuildHasher> must commit"
    );
    assert!(
        matches!(
            pure_out.committed_map_configs.get(&map_custom_h),
            Some((MapStorage::Tier1I64 { signed: false, .. }, _))
        ),
        "u64-keyed custom hasher map must commit as Tier1I64 split Uint32Array×2"
    );
    assert_eq!(
        pure_out
            .discarding_hasher_callees
            .get(&JsName::new("hm_with_hasher".to_owned())),
        Some(&0),
        "HashMap::with_hasher must register arg 0 as discarded hasher"
    );
    assert!(
        !run_custom_hasher(HasherMode::HostSideEffect)
            .committed_native_types
            .contains(&map_custom_h),
        "side-effecting custom Hasher::write_u64 (Host) must fail closed"
    );
    assert!(
        !run_custom_hasher(HasherMode::Panics)
            .committed_native_types
            .contains(&map_custom_h),
        "panicking custom Hasher::write_u64 (Assert) must fail closed"
    );
    assert!(
        !run_custom_hasher(HasherMode::UnsafeCellState)
            .committed_native_types
            .contains(&map_ucell_h),
        "UnsafeCell-bearing BuildHasher must fail closed"
    );
    assert!(
        !run_custom_hasher(HasherMode::CallsHasherMethod)
            .committed_native_types
            .contains(&map_custom_h),
        "reachable HashMap::hasher() (even on ZST S) must fail closed"
    );

    // ---- Part 2: Derived-Eq/Hash newtype key peeling + fail-closed negatives ----
    #[derive(Clone, Copy)]
    enum NewtypeMode {
        Derived,
        NormalizingEq,
        ExtraSaltHash,
        DroppableKey,
    }
    let run_newtype = |mode: NewtypeMode| -> ReprOutcome {
        let mut local = interns.clone();
        let (k_ty, k_ref, target_map, target_map_mut) = match mode {
            NewtypeMode::DroppableKey => (
                drop_id_ty,
                drop_id_ref,
                map_drop_newtype,
                map_drop_newtype_mut,
            ),
            NewtypeMode::Derived | NewtypeMode::NormalizingEq | NewtypeMode::ExtraSaltHash => {
                (node_id_ty, node_id_ref, map_newtype, map_newtype_mut)
            }
        };
        let p_new = "std::collections::hash::map::HashMap::new";
        let p_ins = "std::collections::hash::map::HashMap::insert";
        let p_eq = "<NodeId as core::cmp::PartialEq>::eq";
        let p_hash = "<NodeId as core::hash::Hash>::hash";
        let p_write_u32 = "<FxHasher as core::hash::Hasher>::write_u32";
        let id_new = local.intern_str(p_new);
        let id_ins = local.intern_str(p_ins);
        let id_eq = local.intern_str(p_eq);
        let id_hash = local.intern_str(p_hash);
        let id_wu32 = local.intern_str(p_write_u32);

        let mk_d = |local: &mut Interns, crate_id: u64, h: u64, n: &str| DirectItemRef {
            item: ItemId {
                definition: DefinitionId {
                    crate_id,
                    local_hash: h,
                },
                instantiation: u128::from(h),
            },
            link_name: local.intern_str(n),
        };
        let r_new = mk_d(&mut local, std_crate, 801, "nt_new");
        let r_ins = mk_d(&mut local, std_crate, 802, "nt_ins");
        let r_eq = mk_d(&mut local, user_crate, 803, "nt_eq");
        let r_hash = mk_d(&mut local, user_crate, 804, "nt_hash");
        let r_wu32 = mk_d(&mut local, user_crate, 805, "h_write_u32");

        // `<NodeId as PartialEq>::eq(&K, &K) -> bool`
        let eq_sig = mk_sig(vec![k_ref, k_ref], bool_ty);
        let mut eqb = FuncBuilder::new(r_eq.item, eq_sig.clone());
        let a = eqb.param(k_ref, O);
        let b = eqb.param(k_ref, O);
        let a0 = eqb.op(
            FuncBuilder::ENTRY,
            OpKind::Field {
                base: a,
                variant: None,
                field: 0,
            },
            u32_ty,
            O,
        );
        let b0 = eqb.op(
            FuncBuilder::ENTRY,
            OpKind::Field {
                base: b,
                variant: None,
                field: 0,
            },
            u32_ty,
            O,
        );
        let eq_res = if matches!(mode, NewtypeMode::NormalizingEq) {
            let one = eqb.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Scalar {
                    bits: 1,
                    width: IntWidth::W32,
                }),
                u32_ty,
                O,
            );
            let ma = eqb.op(
                FuncBuilder::ENTRY,
                OpKind::Binary {
                    op: BinaryOp::BitAnd,
                    l: a0,
                    r: one,
                    ty: u32_ty,
                },
                u32_ty,
                O,
            );
            let mb = eqb.op(
                FuncBuilder::ENTRY,
                OpKind::Binary {
                    op: BinaryOp::BitAnd,
                    l: b0,
                    r: one,
                    ty: u32_ty,
                },
                u32_ty,
                O,
            );
            eqb.op(
                FuncBuilder::ENTRY,
                OpKind::Binary {
                    op: BinaryOp::Eq,
                    l: ma,
                    r: mb,
                    ty: bool_ty,
                },
                bool_ty,
                O,
            )
        } else {
            eqb.op(
                FuncBuilder::ENTRY,
                OpKind::Binary {
                    op: BinaryOp::Eq,
                    l: a0,
                    r: b0,
                    ty: bool_ty,
                },
                bool_ty,
                O,
            )
        };
        eqb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(eq_res)));

        // `<NodeId as Hash>::hash(&K, &mut FxHasher) -> ()`
        let hash_sig = mk_sig(vec![k_ref, fx_hasher_mut], unit);
        let mut hsb = FuncBuilder::new(r_hash.item, hash_sig.clone());
        let hk = hsb.param(k_ref, O);
        let hs = hsb.param(fx_hasher_mut, O);
        let hk0 = hsb.op(
            FuncBuilder::ENTRY,
            OpKind::Field {
                base: hk,
                variant: None,
                field: 0,
            },
            u32_ty,
            O,
        );
        hsb.effect(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: r_wu32.item,
                    link_name: r_wu32.link_name,
                },
                args: vec![hs, hk0],
                semantic: CallSemantic::Ordinary,
                track_caller: CallerLocation::None,
            },
            O,
        );
        if matches!(mode, NewtypeMode::ExtraSaltHash) {
            let salt = hsb.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Scalar {
                    bits: 7,
                    width: IntWidth::W32,
                }),
                u32_ty,
                O,
            );
            hsb.effect(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: r_wu32.item,
                        link_name: r_wu32.link_name,
                    },
                    args: vec![hs, salt],
                    semantic: CallSemantic::Ordinary,
                    track_caller: CallerLocation::None,
                },
                O,
            );
        }
        hsb.terminate(FuncBuilder::ENTRY, RTerm::Return(None));

        let entry_sig = mk_sig(vec![k_ty, u32_ty], unit);
        let mut eb = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: user_crate,
                    local_hash: 1,
                },
                instantiation: 1,
            },
            entry_sig.clone(),
        );
        let ek = eb.param(k_ty, O);
        let ev = eb.param(u32_ty, O);
        let m = eb.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: r_new.item,
                    link_name: r_new.link_name,
                },
                args: vec![],
                semantic: CallSemantic::Ordinary,
                track_caller: CallerLocation::None,
            },
            target_map,
            O,
        );
        let cm = eb.cell(target_map, false, O);
        eb.effect(FuncBuilder::ENTRY, OpKind::CellStore { cell: cm, v: m }, O);
        let m_mut = eb.op(
            FuncBuilder::ENTRY,
            OpKind::BorrowView {
                root: Root::Cell(cm),
                path: vec![],
                mutable: true,
            },
            target_map_mut,
            O,
        );
        let _ = eb.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: r_ins.item,
                    link_name: r_ins.link_name,
                },
                args: vec![m_mut, ek, ev],
                semantic: CallSemantic::Ordinary,
                track_caller: CallerLocation::None,
            },
            opt_u32,
            O,
        );
        eb.terminate(FuncBuilder::ENTRY, RTerm::Return(None));

        let mut table = BTreeMap::new();
        let mut live = BTreeSet::new();
        let mut funcs: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::new();
        for item in [
            mk_item(
                "entry",
                1,
                &local,
                BodySemantic::Ordinary,
                entry_sig,
                vec!["nt_new", "nt_ins"],
                true,
            ),
            mk_item_with_path(
                &local,
                ItemPathSpec {
                    name: "nt_new",
                    crate_id: std_crate,
                    id_hash: 801,
                    debug_path: p_new,
                    path_id: id_new,
                    semantic: BodySemantic::Ordinary,
                    sig: mk_sig(vec![], target_map),
                    refs: vec![],
                    root: false,
                },
            ),
            mk_item_with_path(
                &local,
                ItemPathSpec {
                    name: "nt_ins",
                    crate_id: std_crate,
                    id_hash: 802,
                    debug_path: p_ins,
                    path_id: id_ins,
                    semantic: BodySemantic::Ordinary,
                    sig: mk_sig(vec![target_map_mut, k_ty, u32_ty], opt_u32),
                    refs: vec!["nt_eq", "nt_hash"],
                    root: false,
                },
            ),
            mk_item_with_path(
                &local,
                ItemPathSpec {
                    name: "nt_eq",
                    crate_id: user_crate,
                    id_hash: 803,
                    debug_path: p_eq,
                    path_id: id_eq,
                    semantic: BodySemantic::Ordinary,
                    sig: eq_sig,
                    refs: vec![],
                    root: false,
                },
            ),
            mk_item_with_path(
                &local,
                ItemPathSpec {
                    name: "nt_hash",
                    crate_id: user_crate,
                    id_hash: 804,
                    debug_path: p_hash,
                    path_id: id_hash,
                    semantic: BodySemantic::Ordinary,
                    sig: hash_sig,
                    refs: vec!["h_write_u32"],
                    root: false,
                },
            ),
            mk_item_with_path(
                &local,
                ItemPathSpec {
                    name: "h_write_u32",
                    crate_id: user_crate,
                    id_hash: 805,
                    debug_path: p_write_u32,
                    path_id: id_wu32,
                    semantic: BodySemantic::Ordinary,
                    sig: mk_sig(vec![fx_hasher_mut, u32_ty], unit),
                    refs: vec![],
                    root: false,
                },
            ),
        ] {
            live.insert(item.name.clone());
            table.insert(item.name.clone(), item);
        }
        funcs.insert(JsName::new("entry".to_owned()), Ok(eb.finish()));
        funcs.insert(JsName::new("nt_eq".to_owned()), Ok(eqb.finish()));
        funcs.insert(JsName::new("nt_hash".to_owned()), Ok(hsb.finish()));

        let drop_glue = DropGlueIndex::default();
        let opts = Opts::default();
        let heap = HeapPlan::default();
        let cx = ReprCx {
            opts: &opts,
            heap: &heap,
            drop_glue: &drop_glue,
        };
        plan_and_commit(&table, &funcs, &live, &cx)
    };

    let nt_ok = run_newtype(NewtypeMode::Derived);
    assert!(
        nt_ok.committed_native_types.contains(&map_newtype),
        "derived-Eq/Hash newtype struct NodeId(u32) HashMap must commit"
    );
    assert!(
        matches!(
            nt_ok.committed_map_configs.get(&map_newtype),
            Some((MapStorage::Tier1(_), _))
        ),
        "NodeId(u32) HashMap must unlock Tier-1 flat TypedArray table"
    );
    assert!(
        !run_newtype(NewtypeMode::NormalizingEq)
            .committed_native_types
            .contains(&map_newtype),
        "custom normalizing PartialEq on newtype key must fail closed"
    );
    assert!(
        !run_newtype(NewtypeMode::ExtraSaltHash)
            .committed_native_types
            .contains(&map_newtype),
        "custom extra-salting Hash on newtype key must fail closed"
    );
    assert!(
        !run_newtype(NewtypeMode::DroppableKey)
            .committed_native_types
            .contains(&map_drop_newtype),
        "newtype key with own Drop impl must fail closed"
    );

    // ---- Part 3: Live JS MapIterator mode (Copy + Drop::None stays Live; real Copy -> Snapshot) ----
    let run_iter_mode = |multi_use_copy: bool| -> JsMapIterMode {
        let mut local = interns.clone();
        // Use String-keyed HashMap so storage is JsMap (not Tier1) and iter mode is visible.
        let s_str = local.intern_str("String");
        let str_ty = TypeId(45);
        local.types.insert(mk_desc(
            45,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 45,
                },
                args: vec![],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_str,
                    fields: IndexVec::new(),
                    meta: StructMeta {
                        candidate: StructCandidate::String,
                        ..StructMeta::default()
                    },
                },
            },
            12,
            true,
        ));
        let str_map = TypeId(46);
        mk_hm(&mut local, 46, str_ty, u32_ty, rs_ty);
        let str_map_ref = mk_ref(&mut local, 47, str_map, false);
        let str_iter_ty = TypeId(48);
        local.types.insert(mk_desc(
            48,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: std_crate,
                    local_hash: 48,
                },
                args: vec![str_ty, u32_ty],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_iter,
                    fields: IndexVec::new(),
                    meta: StructMeta::default(),
                },
            },
            16,
            true,
        ));
        let p_new = "std::collections::hash::map::HashMap::new";
        let p_iter = "std::collections::hash::map::HashMap::iter";
        let id_new = local.intern_str(p_new);
        let id_iter = local.intern_str(p_iter);
        let r_new = DirectItemRef {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: std_crate,
                    local_hash: 901,
                },
                instantiation: 901,
            },
            link_name: local.intern_str("sm_new"),
        };
        let r_iter = DirectItemRef {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: std_crate,
                    local_hash: 902,
                },
                instantiation: 902,
            },
            link_name: local.intern_str("sm_iter"),
        };
        let entry_sig = mk_sig(vec![], unit);
        let mut eb = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: user_crate,
                    local_hash: 1,
                },
                instantiation: 1,
            },
            entry_sig.clone(),
        );
        let m = eb.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: r_new.item,
                    link_name: r_new.link_name,
                },
                args: vec![],
                semantic: CallSemantic::Ordinary,
                track_caller: CallerLocation::None,
            },
            str_map,
            O,
        );
        let cm = eb.cell(str_map, false, O);
        eb.effect(FuncBuilder::ENTRY, OpKind::CellStore { cell: cm, v: m }, O);
        let m_ref = eb.op(
            FuncBuilder::ENTRY,
            OpKind::BorrowView {
                root: Root::Cell(cm),
                path: vec![],
                mutable: false,
            },
            str_map_ref,
            O,
        );
        let it = eb.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: r_iter.item,
                    link_name: r_iter.link_name,
                },
                args: vec![m_ref],
                semantic: CallSemantic::Ordinary,
                track_caller: CallerLocation::None,
            },
            str_iter_ty,
            O,
        );
        let _c1 = eb.op(FuncBuilder::ENTRY, OpKind::Copy(it), str_iter_ty, O);
        if multi_use_copy {
            let _c2 = eb.op(FuncBuilder::ENTRY, OpKind::Copy(it), str_iter_ty, O);
        } else {
            // `Drop { glue: DropGlue::None }` is a zero-cost MIR scope marker and must NOT force Snapshot!
            eb.effect(
                FuncBuilder::ENTRY,
                OpKind::Drop {
                    root: Root::Value(it),
                    path: vec![],
                    glue: DropGlue::None,
                },
                O,
            );
        }
        eb.terminate(FuncBuilder::ENTRY, RTerm::Return(None));

        let mut table = BTreeMap::new();
        let mut live = BTreeSet::new();
        let mut funcs: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::new();
        for item in [
            mk_item(
                "entry",
                1,
                &local,
                BodySemantic::Ordinary,
                entry_sig,
                vec!["sm_new", "sm_iter"],
                true,
            ),
            mk_item_with_path(
                &local,
                ItemPathSpec {
                    name: "sm_new",
                    crate_id: std_crate,
                    id_hash: 901,
                    debug_path: p_new,
                    path_id: id_new,
                    semantic: BodySemantic::Ordinary,
                    sig: mk_sig(vec![], str_map),
                    refs: vec![],
                    root: false,
                },
            ),
            mk_item_with_path(
                &local,
                ItemPathSpec {
                    name: "sm_iter",
                    crate_id: std_crate,
                    id_hash: 902,
                    debug_path: p_iter,
                    path_id: id_iter,
                    semantic: BodySemantic::Ordinary,
                    sig: mk_sig(vec![str_map_ref], str_iter_ty),
                    refs: vec![],
                    root: false,
                },
            ),
        ] {
            live.insert(item.name.clone());
            table.insert(item.name.clone(), item);
        }
        funcs.insert(JsName::new("entry".to_owned()), Ok(eb.finish()));

        let drop_glue = DropGlueIndex::default();
        let opts = Opts::default();
        let heap = HeapPlan::default();
        let cx = ReprCx {
            opts: &opts,
            heap: &heap,
            drop_glue: &drop_glue,
        };
        let out = plan_and_commit(&table, &funcs, &live, &cx);
        let (storage, _) = out
            .committed_map_configs
            .get(&str_map)
            .expect("String HashMap must commit");
        match *storage {
            MapStorage::JsMap { iter, .. }
            | MapStorage::AdaptiveStrMap { iter, .. }
            | MapStorage::NestedStrMap { iter, .. } => iter,
            MapStorage::Tier1(_) | MapStorage::Tier1I64 { .. } => {
                panic!("String HashMap must use JsMap/AdaptiveStrMap, not Tier1")
            }
        }
    };
    let _ = (u64_ref, iter_ty);

    assert_eq!(
        run_iter_mode(false),
        JsMapIterMode::Live,
        "single Copy + Drop::None on HashMap::iter() must stay JsMapIterMode::Live"
    );
    assert_eq!(
        run_iter_mode(true),
        JsMapIterMode::Snapshot,
        "multi-use Copy on HashMap::iter() must select JsMapIterMode::Snapshot"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end plan_and_commit test for RefCell<HashMap<usize, f64>> UnsafeCell DropGlue Tier1 commit and ManuallyDrop/CustomGuard fail-closed checks"
)]
fn refcell_unsafe_cell_hashmap_drop_glue_commits_tier1_and_custom_guard_fails_closed() {
    use mires_object::jir::types::{DropKind, FloatWidth, TransparentField};

    let mut interns = Interns::new();
    let std_crate = 1u64;
    let core_crate = 2u64;
    let user_crate = 3u64;

    let unit = TypeId(1);
    let usize_ty = TypeId(2);
    let f64_ty = TypeId(3);
    let rs_ty = TypeId(4);
    let hm_ty = TypeId(5);
    let uc_hm_ty = TypeId(6);
    let mut_uc_hm_ty = TypeId(7);
    let refcell_hm_ty = TypeId(8);
    let mut_refcell_hm_ty = TypeId(9);
    let md_hm_ty = TypeId(10);
    let mut_md_hm_ty = TypeId(11);
    let guard_hm_ty = TypeId(12);
    let mut_guard_hm_ty = TypeId(13);
    let mut_hm_ty = TypeId(14);
    let ref_hm_ty = TypeId(15);
    let ref_usize_ty = TypeId(16);
    let opt_f64_ty = TypeId(17);
    let ref_f64_ty = TypeId(18);
    let opt_ref_f64_ty = TypeId(19);

    let s_rs = interns.intern_str("RandomState");
    let s_hm = interns.intern_str("HashMap");
    let s_uc = interns.intern_str("UnsafeCell");
    let s_rc = interns.intern_str("RefCell");
    let s_md = interns.intern_str("ManuallyDrop");
    let s_guard = interns.intern_str("CustomGuard");
    let s_borrow = interns.intern_str("borrow");
    let s_value = interns.intern_str("value");
    let p_new = "std::collections::hash::map::HashMap::new";
    let p_ins = "std::collections::hash::map::HashMap::insert";
    let p_get = "std::collections::hash::map::HashMap::get";
    let p_dg = "core::ptr::drop_in_place";
    let id_new = interns.intern_str(p_new);
    let id_ins = interns.intern_str(p_ins);
    let id_get = interns.intern_str(p_get);
    let id_dg = interns.intern_str(p_dg);
    let l_new = interns.intern_str("hm_new");
    let l_dg_uc = interns.intern_str("dg_uc_hm");
    let l_dg_rc = interns.intern_str("dg_refcell_hm");
    let l_dg_md = interns.intern_str("dg_md_hm");
    let l_dg_guard = interns.intern_str("dg_guard_hm");
    let l_dg_hm = interns.intern_str("dg_hm");

    interns
        .types
        .insert(mk_desc(1, TypeKind::Tuple(Vec::new()), 0, false));
    interns.types.insert(mk_desc(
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
        .insert(mk_desc(3, TypeKind::Float(FloatWidth::F64), 8, false));
    interns.types.insert(mk_desc(
        4,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: std_crate,
                local_hash: 1,
            },
            args: vec![],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_rs,
                fields: IndexVec::new(),
                meta: StructMeta::default(),
            },
        },
        16,
        true,
    ));
    let mut hm_desc = mk_desc(
        5,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: std_crate,
                local_hash: 2,
            },
            args: vec![usize_ty, f64_ty, rs_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_hm,
                fields: IndexVec::new(),
                meta: StructMeta {
                    boundary_kind: StructBoundaryKind::StdHashMap,
                    ..StructMeta::default()
                },
            },
        },
        24,
        true,
    );
    hm_desc.layout.drop = DropKind::Own;
    interns.types.insert(hm_desc);

    let mk_wrap = |id: u128,
                   name: mires_object::jir::interns::StrId,
                   crate_id: u64,
                   local_hash: u64,
                   drop: DropKind| {
        let mut d = mk_desc(
            id,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id,
                    local_hash,
                },
                args: vec![hm_ty],
                abi: NominalAbi::Transparent,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Transparent,
                        ty: hm_ty,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            24,
            true,
        );
        d.layout.drop = drop;
        d.js.transparent = Some(TransparentField {
            field: FieldIdx(0),
            ty: hm_ty,
        });
        d.js.peeled = hm_ty;
        d
    };
    interns
        .types
        .insert(mk_wrap(6, s_uc, core_crate, 10, DropKind::Structural));
    interns.types.insert(mk_desc(
        7,
        TypeKind::Reference {
            pointee: uc_hm_ty,
            mutable: true,
        },
        4,
        false,
    ));
    let mut rc_desc = mk_desc(
        8,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: core_crate,
                local_hash: 11,
            },
            args: vec![hm_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_rc,
                fields: IndexVec::from(vec![
                    FieldDescriptor {
                        key: FieldKey::Name(s_borrow),
                        ty: usize_ty,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: FieldKey::Name(s_value),
                        ty: uc_hm_ty,
                        offset: 4,
                    },
                ]),
                meta: StructMeta {
                    candidate: StructCandidate::RefCell,
                    ..StructMeta::default()
                },
            },
        },
        28,
        true,
    );
    rc_desc.layout.drop = DropKind::Structural;
    interns.types.insert(rc_desc);
    interns.types.insert(mk_desc(
        9,
        TypeKind::Reference {
            pointee: refcell_hm_ty,
            mutable: true,
        },
        4,
        false,
    ));
    interns
        .types
        .insert(mk_wrap(10, s_md, core_crate, 12, DropKind::None));
    interns.types.insert(mk_desc(
        11,
        TypeKind::Reference {
            pointee: md_hm_ty,
            mutable: true,
        },
        4,
        false,
    ));
    interns
        .types
        .insert(mk_wrap(12, s_guard, user_crate, 13, DropKind::Own));
    interns.types.insert(mk_desc(
        13,
        TypeKind::Reference {
            pointee: guard_hm_ty,
            mutable: true,
        },
        4,
        false,
    ));
    interns.types.insert(mk_desc(
        14,
        TypeKind::Reference {
            pointee: hm_ty,
            mutable: true,
        },
        4,
        false,
    ));
    interns.types.insert(mk_desc(
        15,
        TypeKind::Reference {
            pointee: hm_ty,
            mutable: false,
        },
        4,
        false,
    ));
    interns.types.insert(mk_desc(
        16,
        TypeKind::Reference {
            pointee: usize_ty,
            mutable: false,
        },
        4,
        false,
    ));
    let _ = mk_option(&mut interns, 17, f64_ty);
    interns.types.insert(mk_desc(
        18,
        TypeKind::Reference {
            pointee: f64_ty,
            mutable: false,
        },
        4,
        false,
    ));
    let _ = mk_option(&mut interns, 19, ref_f64_ty);

    let r_new = mires_object::jir::semantic::DirectItemRef {
        item: ItemId {
            definition: DefinitionId {
                crate_id: std_crate,
                local_hash: 101,
            },
            instantiation: 101,
        },
        link_name: l_new,
    };
    let r_dg_uc = mires_object::jir::semantic::DirectItemRef {
        item: ItemId {
            definition: DefinitionId {
                crate_id: core_crate,
                local_hash: 104,
            },
            instantiation: 104,
        },
        link_name: l_dg_uc,
    };
    let r_dg_rc = mires_object::jir::semantic::DirectItemRef {
        item: ItemId {
            definition: DefinitionId {
                crate_id: core_crate,
                local_hash: 105,
            },
            instantiation: 105,
        },
        link_name: l_dg_rc,
    };
    let r_dg_md = mires_object::jir::semantic::DirectItemRef {
        item: ItemId {
            definition: DefinitionId {
                crate_id: core_crate,
                local_hash: 106,
            },
            instantiation: 106,
        },
        link_name: l_dg_md,
    };
    let r_dg_guard = mires_object::jir::semantic::DirectItemRef {
        item: ItemId {
            definition: DefinitionId {
                crate_id: user_crate,
                local_hash: 107,
            },
            instantiation: 107,
        },
        link_name: l_dg_guard,
    };
    let r_dg_hm = mires_object::jir::semantic::DirectItemRef {
        item: ItemId {
            definition: DefinitionId {
                crate_id: std_crate,
                local_hash: 108,
            },
            instantiation: 108,
        },
        link_name: l_dg_hm,
    };

    // `dg_refcell_hm(&mut RefCell<HashMap<usize, f64>>)` drops field 1 via `dg_uc_hm`.
    let mut rcb = FuncBuilder::new(r_dg_rc.item, mk_sig(vec![mut_refcell_hm_ty], unit));
    let p_rc = rcb.param(mut_refcell_hm_ty, O);
    rcb.effect(
        FuncBuilder::ENTRY,
        OpKind::Drop {
            root: Root::Value(p_rc),
            path: vec![
                Proj::Deref,
                Proj::Field {
                    field: 1,
                    ty: uc_hm_ty,
                },
            ],
            glue: DropGlue::Direct(r_dg_uc),
        },
        O,
    );
    rcb.terminate(FuncBuilder::ENTRY, RTerm::Return(None));

    // `dg_md_hm(&mut ManuallyDrop<HashMap<usize, f64>>)` is a no-op empty body.
    let mut mdb = FuncBuilder::new(r_dg_md.item, mk_sig(vec![mut_md_hm_ty], unit));
    let _ = mdb.param(mut_md_hm_ty, O);
    mdb.terminate(FuncBuilder::ENTRY, RTerm::Return(None));

    // `dg_guard_hm(&mut CustomGuard)` runs custom drop logic + drops inner HashMap via `dg_hm`.
    let mut gb = FuncBuilder::new(r_dg_guard.item, mk_sig(vec![mut_guard_hm_ty], unit));
    let p_g = gb.param(mut_guard_hm_ty, O);
    gb.effect(
        FuncBuilder::ENTRY,
        OpKind::Drop {
            root: Root::Value(p_g),
            path: vec![
                Proj::Deref,
                Proj::Field {
                    field: 0,
                    ty: hm_ty,
                },
            ],
            glue: DropGlue::Direct(r_dg_hm),
        },
        O,
    );
    gb.terminate(FuncBuilder::ENTRY, RTerm::Return(None));

    // `entry` constructs `RefCell<HashMap<usize, f64>>`, `ManuallyDrop`, `CustomGuard` and drops all 3.
    let entry_sig = mk_sig(vec![], unit);
    let entry_id = ItemId {
        definition: DefinitionId {
            crate_id: user_crate,
            local_hash: 1,
        },
        instantiation: 1,
    };
    let mut eb = FuncBuilder::new(entry_id, entry_sig.clone());
    let m0 = eb.op(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: r_new.item,
                link_name: r_new.link_name,
            },
            args: vec![],
            semantic: CallSemantic::Ordinary,
            track_caller: CallerLocation::None,
        },
        hm_ty,
        O,
    );
    let uc = eb.op(
        FuncBuilder::ENTRY,
        OpKind::Aggregate {
            ty: uc_hm_ty,
            variant: 0,
            active_field: None,
            fields: vec![m0],
        },
        uc_hm_ty,
        O,
    );
    let zero = eb.op(
        FuncBuilder::ENTRY,
        OpKind::Const(ConstTree::Scalar {
            bits: 0,
            width: IntWidth::W32,
        }),
        usize_ty,
        O,
    );
    let rc_val = eb.op(
        FuncBuilder::ENTRY,
        OpKind::Aggregate {
            ty: refcell_hm_ty,
            variant: 0,
            active_field: None,
            fields: vec![zero, uc],
        },
        refcell_hm_ty,
        O,
    );
    let c_rc = eb.cell(refcell_hm_ty, false, O);
    eb.effect(
        FuncBuilder::ENTRY,
        OpKind::CellStore {
            cell: c_rc,
            v: rc_val,
        },
        O,
    );
    eb.effect(
        FuncBuilder::ENTRY,
        OpKind::Drop {
            root: Root::Cell(c_rc),
            path: vec![],
            glue: DropGlue::Direct(r_dg_rc),
        },
        O,
    );
    let m1 = eb.op(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: r_new.item,
                link_name: r_new.link_name,
            },
            args: vec![],
            semantic: CallSemantic::Ordinary,
            track_caller: CallerLocation::None,
        },
        hm_ty,
        O,
    );
    let md_val = eb.op(
        FuncBuilder::ENTRY,
        OpKind::Aggregate {
            ty: md_hm_ty,
            variant: 0,
            active_field: None,
            fields: vec![m1],
        },
        md_hm_ty,
        O,
    );
    let c_md = eb.cell(md_hm_ty, false, O);
    eb.effect(
        FuncBuilder::ENTRY,
        OpKind::CellStore {
            cell: c_md,
            v: md_val,
        },
        O,
    );
    eb.effect(
        FuncBuilder::ENTRY,
        OpKind::Drop {
            root: Root::Cell(c_md),
            path: vec![],
            glue: DropGlue::Direct(r_dg_md),
        },
        O,
    );
    let m2 = eb.op(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: r_new.item,
                link_name: r_new.link_name,
            },
            args: vec![],
            semantic: CallSemantic::Ordinary,
            track_caller: CallerLocation::None,
        },
        hm_ty,
        O,
    );
    let g_val = eb.op(
        FuncBuilder::ENTRY,
        OpKind::Aggregate {
            ty: guard_hm_ty,
            variant: 0,
            active_field: None,
            fields: vec![m2],
        },
        guard_hm_ty,
        O,
    );
    let c_g = eb.cell(guard_hm_ty, false, O);
    eb.effect(
        FuncBuilder::ENTRY,
        OpKind::CellStore {
            cell: c_g,
            v: g_val,
        },
        O,
    );
    eb.effect(
        FuncBuilder::ENTRY,
        OpKind::Drop {
            root: Root::Cell(c_g),
            path: vec![],
            glue: DropGlue::Direct(r_dg_guard),
        },
        O,
    );
    eb.terminate(FuncBuilder::ENTRY, RTerm::Return(None));

    let items = [
        mk_item(
            "entry",
            1,
            &interns,
            BodySemantic::Ordinary,
            entry_sig,
            vec![
                "hm_new",
                "hm_ins",
                "hm_get",
                "dg_refcell_hm",
                "dg_md_hm",
                "dg_guard_hm",
            ],
            true,
        ),
        mk_item_with_path(
            &interns,
            ItemPathSpec {
                name: "hm_new",
                crate_id: std_crate,
                id_hash: 101,
                debug_path: p_new,
                path_id: id_new,
                semantic: BodySemantic::Ordinary,
                sig: mk_sig(vec![], hm_ty),
                refs: vec![],
                root: false,
            },
        ),
        mk_item_with_path(
            &interns,
            ItemPathSpec {
                name: "hm_ins",
                crate_id: std_crate,
                id_hash: 102,
                debug_path: p_ins,
                path_id: id_ins,
                semantic: BodySemantic::Ordinary,
                sig: mk_sig(vec![mut_hm_ty, usize_ty, f64_ty], opt_f64_ty),
                refs: vec![],
                root: false,
            },
        ),
        mk_item_with_path(
            &interns,
            ItemPathSpec {
                name: "hm_get",
                crate_id: std_crate,
                id_hash: 103,
                debug_path: p_get,
                path_id: id_get,
                semantic: BodySemantic::Ordinary,
                sig: mk_sig(vec![ref_hm_ty, ref_usize_ty], opt_ref_f64_ty),
                refs: vec![],
                root: false,
            },
        ),
        mk_item_with_path(
            &interns,
            ItemPathSpec {
                name: "dg_uc_hm",
                crate_id: core_crate,
                id_hash: 104,
                debug_path: p_dg,
                path_id: id_dg,
                semantic: BodySemantic::DropGlue {
                    ty: uc_hm_ty,
                    loop_bound: DropGlueLoop::General,
                },
                sig: mk_sig(vec![mut_uc_hm_ty], unit),
                refs: vec![],
                root: false,
            },
        ),
        mk_item_with_path(
            &interns,
            ItemPathSpec {
                name: "dg_refcell_hm",
                crate_id: core_crate,
                id_hash: 105,
                debug_path: p_dg,
                path_id: id_dg,
                semantic: BodySemantic::DropGlue {
                    ty: refcell_hm_ty,
                    loop_bound: DropGlueLoop::General,
                },
                sig: mk_sig(vec![mut_refcell_hm_ty], unit),
                refs: vec!["dg_uc_hm"],
                root: false,
            },
        ),
        mk_item_with_path(
            &interns,
            ItemPathSpec {
                name: "dg_md_hm",
                crate_id: core_crate,
                id_hash: 106,
                debug_path: p_dg,
                path_id: id_dg,
                semantic: BodySemantic::DropGlue {
                    ty: md_hm_ty,
                    loop_bound: DropGlueLoop::General,
                },
                sig: mk_sig(vec![mut_md_hm_ty], unit),
                refs: vec![],
                root: false,
            },
        ),
        mk_item_with_path(
            &interns,
            ItemPathSpec {
                name: "dg_guard_hm",
                crate_id: user_crate,
                id_hash: 107,
                debug_path: p_dg,
                path_id: id_dg,
                semantic: BodySemantic::DropGlue {
                    ty: guard_hm_ty,
                    loop_bound: DropGlueLoop::General,
                },
                sig: mk_sig(vec![mut_guard_hm_ty], unit),
                refs: vec!["dg_hm"],
                root: false,
            },
        ),
        mk_item_with_path(
            &interns,
            ItemPathSpec {
                name: "dg_hm",
                crate_id: std_crate,
                id_hash: 108,
                debug_path: p_dg,
                path_id: id_dg,
                semantic: BodySemantic::DropGlue {
                    ty: hm_ty,
                    loop_bound: DropGlueLoop::General,
                },
                sig: mk_sig(vec![mut_hm_ty], unit),
                refs: vec![],
                root: false,
            },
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
    funcs.insert(JsName::new("dg_refcell_hm".to_owned()), Ok(rcb.finish()));
    funcs.insert(JsName::new("dg_md_hm".to_owned()), Ok(mdb.finish()));
    funcs.insert(JsName::new("dg_guard_hm".to_owned()), Ok(gb.finish()));

    let drop_glue = DropGlueIndex::default();
    let opts = Opts::for_profile(mires_object::opts::Profile::ReleaseSpeed);
    let heap = HeapPlan::default();
    let cx = ReprCx {
        opts: &opts,
        heap: &heap,
        drop_glue: &drop_glue,
    };
    let out = plan_and_commit(&table, &funcs, &live, &cx);
    let (storage, _) = out
        .committed_map_configs
        .get(&hm_ty)
        .expect("RefCell<HashMap<usize, f64>> with UnsafeCell DropGlue must commit");
    assert!(
        matches!(storage, MapStorage::Tier1(_)),
        "HashMap<usize, f64> inside RefCell must commit to Tier1, got {storage:?}"
    );
    assert!(
        out.noop_drop_glues.contains("dg_uc_hm"),
        "UnsafeCell<HashMap<usize, f64>> DropGlue must be rewritten and recorded as no-op drop glue"
    );
    assert!(
        !out.bodies.contains_key("dg_md_hm") && !out.ssa_bodies.contains_key("dg_md_hm"),
        "ManuallyDrop<HashMap> DropGlue must NOT be misclassified/replaced as MapOp::Drop"
    );
    assert!(
        !out.bodies.contains_key("dg_guard_hm") && !out.ssa_bodies.contains_key("dg_guard_hm"),
        "CustomGuard(HashMap) with DropKind::Own must NOT have its DropGlue replaced by MapOp::Drop"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "tests MaybeUninit<&Outer> / [&Outer; 1] -> [MaybeUninit<&Outer>; 1] / transmute_unchecked positive unlocks and fail-closed negative transmutes"
)]
fn maybe_uninit_outer_ref_and_array_transmute_unlocks_host_maps_and_fails_closed() {
    use mires_object::jir::types::TransparentField;

    let mut interns = Interns::new();
    let mires_crate = 1u64;
    let user_crate = 2u64;

    let unit = TypeId(1);
    let u32_ty = TypeId(2);
    let u8_ty = TypeId(3);
    let mut_u8_ty = TypeId(4);
    let raw_inner_ty = TypeId(5);
    let host_hm_ty = TypeId(6);
    let peer_ty = TypeId(7);
    let ref_peer_ty = TypeId(8);
    let md_ref_peer_ty = TypeId(9);
    let mu_ref_peer_unpeeled_ty = TypeId(10);
    let arr1_ref_peer_ty = TypeId(11);
    let arr1_mu_ref_peer_ty = TypeId(12);
    let arr2_mu_ref_peer_ty = TypeId(13);
    let mu_mut_u8_ty = TypeId(14);
    let multi_union_ty = TypeId(15);
    let ref_host_hm_ty = TypeId(16);
    let mu_ref_host_hm_ty = TypeId(17);
    let mut_host_hm_ref_ty = TypeId(18);
    let raw_mut_host_hm_ty = TypeId(19);
    let mu_raw_mut_host_hm_ty = TypeId(20);
    let ref_raw_inner_ty = TypeId(21);
    let mu_ref_raw_inner_ty = TypeId(22);

    let s_inner = interns.intern_str("RawInner");
    let s_host_hm = interns.intern_str("HostHashMap");
    let s_peer = interns.intern_str("Peer");
    let s_map = interns.intern_str("map");
    let s_md = interns.intern_str("ManuallyDrop");
    let s_mu = interns.intern_str("MaybeUninit");
    let s_bad_union = interns.intern_str("PunUnion");
    let s_tu = interns.intern_str("transmute_unchecked");
    let p_new = "mires::collections::map::HostHashMap::new";
    let id_new = interns.intern_str(p_new);
    let l_new = interns.intern_str("host_new");

    interns
        .types
        .insert(mk_desc(1, TypeKind::Tuple(Vec::new()), 0, false));
    interns.types.insert(mk_desc(
        2,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        4,
        false,
    ));
    interns.types.insert(mk_desc(
        3,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W8,
        },
        1,
        false,
    ));
    interns.types.insert(mk_desc(
        4,
        TypeKind::RawPointer {
            pointee: u8_ty,
            mutable: true,
        },
        4,
        false,
    ));
    interns.types.insert(mk_desc(
        5,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: mires_crate,
                local_hash: 1,
            },
            args: vec![],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::Host,
            kind: AdtKind::Struct {
                name: s_inner,
                fields: IndexVec::new(),
                meta: StructMeta::default(),
            },
        },
        4,
        true,
    ));
    let mut host_hm = mk_desc(
        6,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: mires_crate,
                local_hash: 2,
            },
            args: vec![u32_ty, u32_ty],
            abi: NominalAbi::Transparent,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_host_hm,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Transparent,
                    ty: raw_inner_ty,
                    offset: 0,
                }]),
                meta: StructMeta {
                    boundary_kind: StructBoundaryKind::HostHashMap,
                    ..StructMeta::default()
                },
            },
        },
        4,
        true,
    );
    host_hm.js.transparent = Some(TransparentField {
        field: FieldIdx(0),
        ty: raw_inner_ty,
    });
    host_hm.js.peeled = raw_inner_ty;
    interns.types.insert(host_hm);
    interns.types.insert(mk_desc(
        7,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: user_crate,
                local_hash: 3,
            },
            args: vec![],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_peer,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Name(s_map),
                    ty: host_hm_ty,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
        },
        8,
        true,
    ));
    interns.types.insert(mk_desc(
        8,
        TypeKind::Reference {
            pointee: peer_ty,
            mutable: false,
        },
        4,
        false,
    ));
    let mut md_ref_peer = mk_desc(
        9,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 0,
                local_hash: 4,
            },
            args: vec![ref_peer_ty],
            abi: NominalAbi::Transparent,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_md,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Transparent,
                    ty: ref_peer_ty,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
        },
        4,
        false,
    );
    md_ref_peer.js.transparent = Some(TransparentField {
        field: FieldIdx(0),
        ty: ref_peer_ty,
    });
    md_ref_peer.js.peeled = ref_peer_ty;
    interns.types.insert(md_ref_peer);

    // Helper to build a single-non-ZST-field MaybeUninit union WITHOUT setting js.peeled so we
    // explicitly exercise union unwrapping in `unwrap_maybe_uninit_wrapper`.
    let mk_mu_unpeeled = |id: u128, inner_ty: TypeId| {
        let mut d = mk_desc(
            id,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 0,
                    local_hash: 5,
                },
                args: vec![inner_ty],
                abi: NominalAbi::Transparent,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Union {
                    name: s_mu,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Index(0),
                            ty: unit,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Index(1),
                            ty: inner_ty,
                            offset: 0,
                        },
                    ]),
                    opaque: false,
                },
            },
            4,
            false,
        );
        d.js.crosses_transparent_union = true;
        d
    };
    interns.types.insert(mk_mu_unpeeled(10, md_ref_peer_ty));
    interns.types.insert(mk_desc(
        11,
        TypeKind::Array {
            element: ref_peer_ty,
            length: 1,
        },
        4,
        true,
    ));
    interns.types.insert(mk_desc(
        12,
        TypeKind::Array {
            element: mu_ref_peer_unpeeled_ty,
            length: 1,
        },
        4,
        true,
    ));
    interns.types.insert(mk_desc(
        13,
        TypeKind::Array {
            element: mu_ref_peer_unpeeled_ty,
            length: 2,
        },
        8,
        true,
    ));
    interns.types.insert(mk_mu_unpeeled(14, mut_u8_ty));
    // Multi-field non-ZST union (2 non-ZST fields -> MUST fail closed!).
    interns.types.insert(mk_desc(
        15,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: user_crate,
                local_hash: 6,
            },
            args: vec![],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Union {
                name: s_bad_union,
                fields: IndexVec::from(vec![
                    FieldDescriptor {
                        key: FieldKey::Index(0),
                        ty: ref_peer_ty,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: FieldKey::Index(1),
                        ty: u32_ty,
                        offset: 0,
                    },
                ]),
                opaque: false,
            },
        },
        4,
        false,
    ));
    interns.types.insert(mk_desc(
        16,
        TypeKind::Reference {
            pointee: host_hm_ty,
            mutable: false,
        },
        4,
        false,
    ));
    interns.types.insert(mk_mu_unpeeled(17, ref_host_hm_ty));
    interns.types.insert(mk_desc(
        18,
        TypeKind::Reference {
            pointee: host_hm_ty,
            mutable: true,
        },
        4,
        false,
    ));
    interns.types.insert(mk_desc(
        19,
        TypeKind::RawPointer {
            pointee: host_hm_ty,
            mutable: true,
        },
        4,
        false,
    ));
    interns.types.insert(mk_mu_unpeeled(20, raw_mut_host_hm_ty));
    interns.types.insert(mk_desc(
        21,
        TypeKind::Reference {
            pointee: raw_inner_ty,
            mutable: false,
        },
        4,
        false,
    ));
    interns.types.insert(mk_mu_unpeeled(22, ref_raw_inner_ty));

    let r_new = mires_object::jir::semantic::DirectItemRef {
        item: ItemId {
            definition: DefinitionId {
                crate_id: mires_crate,
                local_hash: 201,
            },
            instantiation: 201,
        },
        link_name: l_new,
    };

    enum Case {
        Cast(TypeId, TypeId),
        Intrinsic(TypeId, TypeId),
    }

    let run_case = |case: Case| -> bool {
        let mut eb = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: user_crate,
                    local_hash: 1,
                },
                instantiation: 1,
            },
            mk_sig(vec![], unit),
        );
        let m = eb.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: r_new.item,
                    link_name: r_new.link_name,
                },
                args: vec![],
                semantic: CallSemantic::Ordinary,
                track_caller: CallerLocation::None,
            },
            host_hm_ty,
            O,
        );
        let cm = eb.cell(host_hm_ty, false, O);
        eb.effect(FuncBuilder::ENTRY, OpKind::CellStore { cell: cm, v: m }, O);
        let m_for_peer = eb.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: r_new.item,
                    link_name: r_new.link_name,
                },
                args: vec![],
                semantic: CallSemantic::Ordinary,
                track_caller: CallerLocation::None,
            },
            host_hm_ty,
            O,
        );
        let peer = eb.op(
            FuncBuilder::ENTRY,
            OpKind::Aggregate {
                ty: peer_ty,
                variant: 0,
                active_field: None,
                fields: vec![m_for_peer],
            },
            peer_ty,
            O,
        );
        let cp = eb.cell(peer_ty, false, O);
        eb.effect(
            FuncBuilder::ENTRY,
            OpKind::CellStore { cell: cp, v: peer },
            O,
        );
        let ref_peer = eb.op(
            FuncBuilder::ENTRY,
            OpKind::BorrowView {
                root: Root::Cell(cp),
                path: vec![],
                mutable: false,
            },
            ref_peer_ty,
            O,
        );
        let arr1_ref_peer = eb.op(
            FuncBuilder::ENTRY,
            OpKind::Aggregate {
                ty: arr1_ref_peer_ty,
                variant: 0,
                active_field: None,
                fields: vec![ref_peer],
            },
            arr1_ref_peer_ty,
            O,
        );
        let ref_hm = eb.op(
            FuncBuilder::ENTRY,
            OpKind::BorrowView {
                root: Root::Cell(cm),
                path: vec![],
                mutable: false,
            },
            ref_host_hm_ty,
            O,
        );
        let mut_hm = eb.op(
            FuncBuilder::ENTRY,
            OpKind::BorrowView {
                root: Root::Cell(cm),
                path: vec![],
                mutable: true,
            },
            mut_host_hm_ref_ty,
            O,
        );
        let src_val = |ty: TypeId| {
            if ty == ref_peer_ty {
                ref_peer
            } else if ty == arr1_ref_peer_ty {
                arr1_ref_peer
            } else if ty == ref_host_hm_ty {
                ref_hm
            } else if ty == mut_host_hm_ref_ty {
                mut_hm
            } else {
                unreachable!("unexpected source type {ty:?}")
            }
        };
        match case {
            Case::Cast(from, to) => {
                let v = src_val(from);
                let _ = eb.op(
                    FuncBuilder::ENTRY,
                    OpKind::Cast {
                        v,
                        kind: CastKind::Transmute,
                        from,
                        to,
                    },
                    to,
                    O,
                );
            }
            Case::Intrinsic(from, to) => {
                let v = src_val(from);
                let _ = eb.op(
                    FuncBuilder::ENTRY,
                    OpKind::Intrinsic {
                        name: s_tu,
                        args: vec![v],
                        types: vec![from, to],
                        fallback: None,
                        track_caller: CallerLocation::None,
                    },
                    to,
                    O,
                );
            }
        }
        eb.terminate(FuncBuilder::ENTRY, RTerm::Return(None));

        let mut table = BTreeMap::new();
        let mut live = BTreeSet::new();
        for item in [
            mk_item(
                "entry",
                1,
                &interns,
                BodySemantic::Ordinary,
                mk_sig(vec![], unit),
                vec!["host_new"],
                true,
            ),
            mk_item_with_path(
                &interns,
                ItemPathSpec {
                    name: "host_new",
                    crate_id: mires_crate,
                    id_hash: 201,
                    debug_path: p_new,
                    path_id: id_new,
                    semantic: BodySemantic::Ordinary,
                    sig: mk_sig(vec![], host_hm_ty),
                    refs: vec![],
                    root: false,
                },
            ),
        ] {
            live.insert(item.name.clone());
            table.insert(item.name.clone(), item);
        }
        let mut funcs: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::new();
        funcs.insert(JsName::new("entry".to_owned()), Ok(eb.finish()));

        let drop_glue = DropGlueIndex::default();
        let opts = Opts::default();
        let heap = HeapPlan::default();
        let cx = ReprCx {
            opts: &opts,
            heap: &heap,
            drop_glue: &drop_glue,
        };
        plan_and_commit(&table, &funcs, &live, &cx)
            .committed_map_configs
            .contains_key(&host_hm_ty)
    };

    // Positive unlocks (all mirror `[&reader].into_iter()` / `core::array::IntoIter::new`).
    assert!(
        run_case(Case::Cast(ref_peer_ty, mu_ref_peer_unpeeled_ty)),
        "&Peer -> MaybeUninit<&Peer> transmute must preserve HostHashMap inside Peer"
    );
    assert!(
        run_case(Case::Cast(arr1_ref_peer_ty, arr1_mu_ref_peer_ty)),
        "[&Peer; 1] -> [MaybeUninit<&Peer>; 1] transmute must preserve HostHashMap"
    );
    assert!(
        run_case(Case::Cast(ref_peer_ty, arr1_mu_ref_peer_ty)),
        "&Peer -> [MaybeUninit<&Peer>; 1] 1-element array transmute must preserve HostHashMap"
    );
    assert!(
        run_case(Case::Intrinsic(arr1_ref_peer_ty, arr1_mu_ref_peer_ty)),
        "transmute_unchecked([&Peer; 1] -> [MaybeUninit<&Peer>; 1]) must preserve HostHashMap"
    );
    assert!(
        run_case(Case::Cast(ref_host_hm_ty, mu_ref_host_hm_ty)),
        "same-ref &HostHashMap -> MaybeUninit<&HostHashMap> must preserve HostHashMap"
    );

    // Negative fail-closed cases.
    assert!(
        !run_case(Case::Cast(ref_peer_ty, mu_mut_u8_ty)),
        "&Peer -> MaybeUninit<*mut u8> byte-punning transmute MUST fail closed"
    );
    assert!(
        !run_case(Case::Cast(ref_peer_ty, multi_union_ty)),
        "&Peer -> multi-field Union {{ &Peer, u32 }} transmute MUST fail closed"
    );
    assert!(
        !run_case(Case::Cast(ref_host_hm_ty, mu_ref_raw_inner_ty)),
        "&HostHashMap -> MaybeUninit<&RawInner> peeling transmute MUST fail closed"
    );
    assert!(
        !run_case(Case::Cast(ref_host_hm_ty, mu_raw_mut_host_hm_ty)),
        "&HostHashMap -> MaybeUninit<*mut HostHashMap> raw downgrade MUST fail closed"
    );
    assert!(
        !run_case(Case::Cast(mut_host_hm_ref_ty, mu_ref_host_hm_ty)),
        "&mut HostHashMap -> MaybeUninit<&HostHashMap> mutability mismatch MUST fail closed"
    );
    assert!(
        !run_case(Case::Cast(arr1_ref_peer_ty, arr2_mu_ref_peer_ty)),
        "[&Peer; 1] -> [MaybeUninit<&Peer>; 2] length mismatch MUST fail closed"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end FnPtr audit tests covering weak getrandom fallback, opaque host payloads, same-pointee/FnPtrToPtr/Subtype casts, HRTB signature unification, inlined ClosureFnPointer reachability, and fail-closed controls"
)]
fn indirect_fn_ptr_audit_handles_getrandom_opaque_host_same_pointee_casts_hrtb_and_fails_closed() {
    use mires_object::jir::semantic::HostPayload;
    use mires_object::jir::types::{SigAbi, SigDescriptor};

    let mut interns = Interns::new();
    let std_crate = 1u64;
    let user_crate = 2u64;

    let unit = TypeId(1);
    let u32_ty = TypeId(2);
    let rs_ty = TypeId(3);
    let hm_ty = TypeId(4);
    let listeners_ty = TypeId(5);
    let stores_ty = TypeId(6);
    let ref_stores_ty = TypeId(7);
    let ref_listeners_ty = TypeId(8);
    let fn_ptr_hrtb_ty = TypeId(9);
    let fn_ptr_erased_ty = TypeId(10);
    let closure_ty = TypeId(11);
    let stores_ref_ty = TypeId(12);
    let raw_mut_stores_ref_ty = TypeId(13);
    let raw_const_stores_ref_ty = TypeId(14);
    let raw_const_unit_ty = TypeId(15);
    let ref_fn_hrtb_ty = TypeId(16);
    let ref_fn_erased_ty = TypeId(17);

    let s_rs = interns.intern_str("RandomState");
    let s_hm = interns.intern_str("HashMap");
    let s_listeners = interns.intern_str("Listeners");
    let s_stores = interns.intern_str("Stores");
    let s_stores_ref = interns.intern_str("StoresRef");
    let s_index = interns.intern_str("index");
    let s_list_f = interns.intern_str("listeners");
    let s_stores_f = interns.intern_str("stores");
    let s_getter_f = interns.intern_str("getter");
    let s_cb0 = interns.intern_str("mires.host.callback0");
    let s_opaque_to = interns.intern_str("mires.host.opaquetojs");
    let s_raw_from = interns.intern_str("mires.host.rawfromjs");
    let p_new = "std::collections::hash::map::HashMap::new";
    let id_new = interns.intern_str(p_new);
    let l_new = interns.intern_str("hm_new");
    let l_getter = interns.intern_str("audited_getter_shim");
    let l_dispatch = interns.intern_str("stores_ref_dispatch");
    let l_bad_target = interns.intern_str("unaudited_getter_shim");

    interns
        .types
        .insert(mk_desc(1, TypeKind::Tuple(Vec::new()), 0, false));
    interns.types.insert(mk_desc(
        2,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        4,
        false,
    ));
    interns.types.insert(mk_desc(
        3,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: std_crate,
                local_hash: 1,
            },
            args: vec![],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_rs,
                fields: IndexVec::new(),
                meta: StructMeta::default(),
            },
        },
        16,
        true,
    ));
    interns.types.insert(mk_desc(
        4,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: std_crate,
                local_hash: 2,
            },
            args: vec![u32_ty, u32_ty, rs_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_hm,
                fields: IndexVec::new(),
                meta: StructMeta {
                    boundary_kind: StructBoundaryKind::StdHashMap,
                    ..StructMeta::default()
                },
            },
        },
        24,
        true,
    ));
    interns.types.insert(mk_desc(
        5,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: user_crate,
                local_hash: 3,
            },
            args: vec![],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_listeners,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Name(s_list_f),
                    ty: hm_ty,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
        },
        24,
        true,
    ));
    interns.types.insert(mk_desc(
        6,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: user_crate,
                local_hash: 4,
            },
            args: vec![],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_stores,
                fields: IndexVec::from(vec![
                    FieldDescriptor {
                        key: FieldKey::Name(s_index),
                        ty: hm_ty,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: FieldKey::Name(s_list_f),
                        ty: listeners_ty,
                        offset: 24,
                    },
                ]),
                meta: StructMeta::default(),
            },
        },
        48,
        true,
    ));
    interns.types.insert(mk_desc(
        7,
        TypeKind::Reference {
            pointee: stores_ty,
            mutable: false,
        },
        4,
        false,
    ));
    interns.types.insert(mk_desc(
        8,
        TypeKind::Reference {
            pointee: listeners_ty,
            mutable: false,
        },
        4,
        false,
    ));

    // Two distinct FnPtr TypeIds (`for<'a> fn(&'a Stores) -> &'a Listeners` vs erased-region
    // `fn(&Stores) -> &Listeners`) sharing the exact same canonical SigDescriptor.
    let fn_sig_id = interns.intern_sig(SigDescriptor {
        inputs: vec![ref_stores_ty],
        output: ref_listeners_ty,
        abi: SigAbi::Rust,
        track_caller: false,
        unwind: false,
    });
    interns
        .types
        .insert(mk_desc(9, TypeKind::FnPtr { sig: fn_sig_id }, 4, false));
    interns
        .types
        .insert(mk_desc(10, TypeKind::FnPtr { sig: fn_sig_id }, 4, false));

    let getter_item_id = ItemId {
        definition: DefinitionId {
            crate_id: user_crate,
            local_hash: 301,
        },
        instantiation: 301,
    };
    let getter_ref = mires_object::jir::semantic::DirectItemRef {
        item: getter_item_id,
        link_name: l_getter,
    };
    let mut closure_desc = mk_desc(
        11,
        TypeKind::Closure {
            def: DefinitionId {
                crate_id: user_crate,
                local_hash: 302,
            },
            upvars: vec![],
            fn_pointer_shim: Some(getter_ref),
        },
        0,
        false,
    );
    closure_desc.layout = LayoutFacts::zst();
    interns.types.insert(closure_desc);

    interns.types.insert(mk_desc(
        12,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: user_crate,
                local_hash: 5,
            },
            args: vec![],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_stores_ref,
                fields: IndexVec::from(vec![
                    FieldDescriptor {
                        key: FieldKey::Name(s_stores_f),
                        ty: ref_stores_ty,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: FieldKey::Name(s_getter_f),
                        ty: fn_ptr_hrtb_ty,
                        offset: 4,
                    },
                ]),
                meta: StructMeta::default(),
            },
        },
        8,
        true,
    ));
    interns.types.insert(mk_desc(
        13,
        TypeKind::RawPointer {
            pointee: stores_ref_ty,
            mutable: true,
        },
        4,
        false,
    ));
    interns.types.insert(mk_desc(
        14,
        TypeKind::RawPointer {
            pointee: stores_ref_ty,
            mutable: false,
        },
        4,
        false,
    ));
    interns.types.insert(mk_desc(
        15,
        TypeKind::RawPointer {
            pointee: unit,
            mutable: false,
        },
        4,
        false,
    ));
    interns.types.insert(mk_desc(
        16,
        TypeKind::Reference {
            pointee: fn_ptr_hrtb_ty,
            mutable: false,
        },
        4,
        false,
    ));
    interns.types.insert(mk_desc(
        17,
        TypeKind::Reference {
            pointee: fn_ptr_erased_ty,
            mutable: false,
        },
        4,
        false,
    ));

    let r_new = mires_object::jir::semantic::DirectItemRef {
        item: ItemId {
            definition: DefinitionId {
                crate_id: std_crate,
                local_hash: 201,
            },
            instantiation: 201,
        },
        link_name: l_new,
    };
    let dispatch_id = ItemId {
        definition: DefinitionId {
            crate_id: user_crate,
            local_hash: 303,
        },
        instantiation: 303,
    };

    #[derive(Clone, Copy)]
    enum Mode {
        PositiveAll,
        NonWeakBodylessFn,
        NonOpaqueRawFromJs,
        TransmuteIntToFnPtr,
        UnauditedReifyTarget,
    }

    let run_mode = |mode: Mode| -> bool {
        let mut local = interns.clone();
        let bad_fn_def_ty = TypeId(18);
        if matches!(mode, Mode::UnauditedReifyTarget) {
            let bad_ref = mires_object::jir::semantic::DirectItemRef {
                item: ItemId {
                    definition: DefinitionId {
                        crate_id: user_crate,
                        local_hash: 399,
                    },
                    instantiation: 399,
                },
                link_name: l_bad_target,
            };
            let mut bd = mk_desc(
                18,
                TypeKind::FnDef {
                    def: bad_ref.item.definition,
                    sig: fn_sig_id,
                    instance: Some(bad_ref),
                },
                0,
                false,
            );
            bd.layout = LayoutFacts::zst();
            local.types.insert(bd);
        }

        // `audited_getter_shim(&Stores) -> &Listeners`
        let getter_sig = mk_sig(vec![ref_stores_ty], ref_listeners_ty);
        let mut gb = FuncBuilder::new(getter_item_id, getter_sig.clone());
        let p_s = gb.param(ref_stores_ty, O);
        let list_ref = gb.op(
            FuncBuilder::ENTRY,
            OpKind::BorrowView {
                root: Root::Value(p_s),
                path: vec![
                    Proj::Deref,
                    Proj::Field {
                        field: 1,
                        ty: listeners_ty,
                    },
                ],
                mutable: false,
            },
            ref_listeners_ty,
            O,
        );
        gb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(list_ref)));

        // `stores_ref_dispatch(getter: fn_ptr_erased_ty, stores: &Stores) -> &Listeners`
        // Note: parameter uses `fn_ptr_erased_ty` while reification produces `fn_ptr_hrtb_ty`!
        let disp_sig = mk_sig(vec![fn_ptr_erased_ty, ref_stores_ty], ref_listeners_ty);
        let mut db = FuncBuilder::new(dispatch_id, disp_sig.clone());
        let p_fn = db.param(fn_ptr_erased_ty, O);
        let p_st = db.param(ref_stores_ty, O);
        let got = db.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Indirect {
                    function: p_fn,
                    signature: fn_ptr_erased_ty,
                },
                args: vec![p_st],
                semantic: CallSemantic::Ordinary,
                track_caller: CallerLocation::None,
            },
            ref_listeners_ty,
            O,
        );
        db.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(got)));

        // `entry`: creates `Stores` + `StoresRef`, coerces closure -> `fn_ptr_hrtb_ty` (NOTE:
        // `audited_getter_shim` is intentionally NOT in `entry.refs` to test inlined
        // `enqueue_direct_func_targets`!), exercises opaque host payloads, same-pointee PtrToPtr,
        // FnPtrToPtr, structural Subtype, and calls `stores_ref_dispatch`.
        let entry_sig = mk_sig(vec![], unit);
        let entry_id = ItemId {
            definition: DefinitionId {
                crate_id: user_crate,
                local_hash: 1,
            },
            instantiation: 1,
        };
        let mut eb = FuncBuilder::new(entry_id, entry_sig.clone());
        let m0 = eb.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: r_new.item,
                    link_name: r_new.link_name,
                },
                args: vec![],
                semantic: CallSemantic::Ordinary,
                track_caller: CallerLocation::None,
            },
            hm_ty,
            O,
        );
        let m1 = eb.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: r_new.item,
                    link_name: r_new.link_name,
                },
                args: vec![],
                semantic: CallSemantic::Ordinary,
                track_caller: CallerLocation::None,
            },
            hm_ty,
            O,
        );
        let listeners = eb.op(
            FuncBuilder::ENTRY,
            OpKind::Aggregate {
                ty: listeners_ty,
                variant: 0,
                active_field: None,
                fields: vec![m1],
            },
            listeners_ty,
            O,
        );
        let stores = eb.op(
            FuncBuilder::ENTRY,
            OpKind::Aggregate {
                ty: stores_ty,
                variant: 0,
                active_field: None,
                fields: vec![m0, listeners],
            },
            stores_ty,
            O,
        );
        let c_stores = eb.cell(stores_ty, false, O);
        eb.effect(
            FuncBuilder::ENTRY,
            OpKind::CellStore {
                cell: c_stores,
                v: stores,
            },
            O,
        );
        let ref_stores = eb.op(
            FuncBuilder::ENTRY,
            OpKind::BorrowView {
                root: Root::Cell(c_stores),
                path: vec![],
                mutable: false,
            },
            ref_stores_ty,
            O,
        );
        let clos_zst = eb.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Unit),
            closure_ty,
            O,
        );
        let fp_hrtb = eb.op(
            FuncBuilder::ENTRY,
            OpKind::Cast {
                v: clos_zst,
                kind: CastKind::PointerCoercion,
                from: closure_ty,
                to: fn_ptr_hrtb_ty,
            },
            fn_ptr_hrtb_ty,
            O,
        );
        let sr = eb.op(
            FuncBuilder::ENTRY,
            OpKind::Aggregate {
                ty: stores_ref_ty,
                variant: 0,
                active_field: None,
                fields: vec![ref_stores, fp_hrtb],
            },
            stores_ref_ty,
            O,
        );
        // Opaque host payloads (`callback0` + `opaquetojs`) passing `StoresRef` must NOT taint!
        eb.effect(
            FuncBuilder::ENTRY,
            OpKind::Host {
                payload: HostPayload::Marker {
                    section: s_cb0,
                    def: DefinitionId {
                        crate_id: 0,
                        local_hash: 1,
                    },
                    helpers: vec![],
                },
                args: vec![sr],
            },
            O,
        );
        eb.effect(
            FuncBuilder::ENTRY,
            OpKind::Host {
                payload: HostPayload::Marker {
                    section: s_opaque_to,
                    def: DefinitionId {
                        crate_id: 0,
                        local_hash: 2,
                    },
                    helpers: vec![],
                },
                args: vec![sr],
            },
            O,
        );
        // Same-pointee `PtrToPtr` on `*mut StoresRef -> *const StoresRef` + `FnPtrToPtr` +
        // container `Subtype(&FnPtrHrtb -> &FnPtrErased)` must NOT taint!
        let c_sr = eb.cell(stores_ref_ty, false, O);
        eb.effect(
            FuncBuilder::ENTRY,
            OpKind::CellStore { cell: c_sr, v: sr },
            O,
        );
        let sr_ref = eb.op(
            FuncBuilder::ENTRY,
            OpKind::BorrowView {
                root: Root::Cell(c_sr),
                path: vec![],
                mutable: true,
            },
            raw_mut_stores_ref_ty,
            O,
        );
        let _sr_const = eb.op(
            FuncBuilder::ENTRY,
            OpKind::Cast {
                v: sr_ref,
                kind: CastKind::PtrToPtr,
                from: raw_mut_stores_ref_ty,
                to: raw_const_stores_ref_ty,
            },
            raw_const_stores_ref_ty,
            O,
        );
        let _addr_ptr = eb.op(
            FuncBuilder::ENTRY,
            OpKind::Cast {
                v: fp_hrtb,
                kind: CastKind::FnPtrToPtr,
                from: fn_ptr_hrtb_ty,
                to: raw_const_unit_ty,
            },
            raw_const_unit_ty,
            O,
        );
        let c_fp = eb.cell(fn_ptr_hrtb_ty, false, O);
        eb.effect(
            FuncBuilder::ENTRY,
            OpKind::CellStore {
                cell: c_fp,
                v: fp_hrtb,
            },
            O,
        );
        let ref_fp = eb.op(
            FuncBuilder::ENTRY,
            OpKind::BorrowView {
                root: Root::Cell(c_fp),
                path: vec![],
                mutable: false,
            },
            ref_fn_hrtb_ty,
            O,
        );
        let _sub_ref_fp = eb.op(
            FuncBuilder::ENTRY,
            OpKind::Cast {
                v: ref_fp,
                kind: CastKind::Subtype,
                from: ref_fn_hrtb_ty,
                to: ref_fn_erased_ty,
            },
            ref_fn_erased_ty,
            O,
        );

        match mode {
            Mode::PositiveAll | Mode::NonWeakBodylessFn => {}
            Mode::NonOpaqueRawFromJs => {
                // Pass ONLY the FnPtr (not `StoresRef`) through non-opaque `rawfromjs` so
                // `audit_host` sees zero maps and ONLY `FnPtrAudit` tainting the FnPtr signature
                // causes `stores_ref_dispatch`'s indirect call to fail closed.
                let _ = eb.op(
                    FuncBuilder::ENTRY,
                    OpKind::Host {
                        payload: HostPayload::Marker {
                            section: s_raw_from,
                            def: DefinitionId {
                                crate_id: 0,
                                local_hash: 3,
                            },
                            helpers: vec![],
                        },
                        args: vec![fp_hrtb],
                    },
                    fn_ptr_hrtb_ty,
                    O,
                );
            }
            Mode::TransmuteIntToFnPtr => {
                let raw = eb.op(
                    FuncBuilder::ENTRY,
                    OpKind::Const(ConstTree::Scalar {
                        bits: 0,
                        width: IntWidth::W32,
                    }),
                    u32_ty,
                    O,
                );
                let _ = eb.op(
                    FuncBuilder::ENTRY,
                    OpKind::Cast {
                        v: raw,
                        kind: CastKind::Transmute,
                        from: u32_ty,
                        to: fn_ptr_hrtb_ty,
                    },
                    fn_ptr_hrtb_ty,
                    O,
                );
            }
            Mode::UnauditedReifyTarget => {
                let bad_zst = eb.op(
                    FuncBuilder::ENTRY,
                    OpKind::Const(ConstTree::Unit),
                    bad_fn_def_ty,
                    O,
                );
                let _ = eb.op(
                    FuncBuilder::ENTRY,
                    OpKind::Cast {
                        v: bad_zst,
                        kind: CastKind::PointerCoercion,
                        from: bad_fn_def_ty,
                        to: fn_ptr_hrtb_ty,
                    },
                    fn_ptr_hrtb_ty,
                    O,
                );
            }
        }

        let _ = eb.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: dispatch_id,
                    link_name: l_dispatch,
                },
                args: vec![fp_hrtb, ref_stores],
                semantic: CallSemantic::Ordinary,
                track_caller: CallerLocation::None,
            },
            ref_listeners_ty,
            O,
        );
        eb.terminate(FuncBuilder::ENTRY, RTerm::Return(None));

        let mut entry_refs = vec!["hm_new", "stores_ref_dispatch", "__getrandom_v03_custom"];
        if matches!(mode, Mode::NonWeakBodylessFn) {
            entry_refs.push("unknown_external_js_fn");
        }
        let mut table = BTreeMap::new();
        let mut live = BTreeSet::new();
        for item in [
            mk_item(
                "entry",
                1,
                &local,
                BodySemantic::Ordinary,
                entry_sig,
                entry_refs,
                true,
            ),
            mk_item_with_path(
                &local,
                ItemPathSpec {
                    name: "hm_new",
                    crate_id: std_crate,
                    id_hash: 201,
                    debug_path: p_new,
                    path_id: id_new,
                    semantic: BodySemantic::Ordinary,
                    sig: mk_sig(vec![], hm_ty),
                    refs: vec![],
                    root: false,
                },
            ),
            mk_item(
                "audited_getter_shim",
                301,
                &local,
                BodySemantic::Ordinary,
                getter_sig,
                vec![],
                false,
            ),
            mk_item(
                "stores_ref_dispatch",
                303,
                &local,
                BodySemantic::Ordinary,
                disp_sig,
                vec![],
                false,
            ),
        ] {
            live.insert(item.name.clone());
            table.insert(item.name.clone(), item);
        }
        // Synthesized weak `getrandom` fallback (present in every std::HashMap program!).
        let getrandom_item = LinkItem {
            name: JsName::new("__getrandom_v03_custom".to_owned()),
            kind: ItemKind::Fn,
            js: "function __getrandom_v03_custom(a,b){return 0;}".to_owned(),
            refs: BTreeSet::new(),
            zombies: Vec::new(),
            linkage: ItemLinkage::internal(),
            debug_path: "mires weak fallback for `__getrandom_v03_custom`".to_owned(),
            crate_name: "generated".to_owned(),
            synthesized: None,
            map: crate::item::ItemMap::default(),
            dts: None,
            optimization: Default::default(),
            allocator_provider: Default::default(),
            jir: crate::item::LinkJir::Synthesized,
        };
        live.insert(getrandom_item.name.clone());
        table.insert(getrandom_item.name.clone(), getrandom_item);

        if matches!(mode, Mode::NonWeakBodylessFn) {
            let ext_item = LinkItem {
                name: JsName::new("unknown_external_js_fn".to_owned()),
                kind: ItemKind::Fn,
                js: "function unknown_external_js_fn(){}".to_owned(),
                refs: BTreeSet::new(),
                zombies: Vec::new(),
                linkage: ItemLinkage::internal(),
                debug_path: "user::unknown_external_js_fn".to_owned(),
                crate_name: "user".to_owned(),
                synthesized: None,
                map: crate::item::ItemMap::default(),
                dts: None,
                optimization: Default::default(),
                allocator_provider: Default::default(),
                jir: crate::item::LinkJir::Synthesized,
            };
            live.insert(ext_item.name.clone());
            table.insert(ext_item.name.clone(), ext_item);
        }

        let mut funcs: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::new();
        funcs.insert(JsName::new("entry".to_owned()), Ok(eb.finish()));
        funcs.insert(
            JsName::new("audited_getter_shim".to_owned()),
            Ok(gb.finish()),
        );
        funcs.insert(
            JsName::new("stores_ref_dispatch".to_owned()),
            Ok(db.finish()),
        );

        let drop_glue = DropGlueIndex::default();
        let opts = Opts::default();
        let heap = HeapPlan::default();
        let cx = ReprCx {
            opts: &opts,
            heap: &heap,
            drop_glue: &drop_glue,
        };
        plan_and_commit(&table, &funcs, &live, &cx)
            .committed_map_configs
            .contains_key(&hm_ty)
    };

    assert!(
        run_mode(Mode::PositiveAll),
        "audited FnPtr with weak getrandom, opaque host payloads, same-pointee/FnPtrToPtr/Subtype casts, HRTB signature match, and inlined closure shim must commit HashMap"
    );
    assert!(
        !run_mode(Mode::NonWeakBodylessFn),
        "non-weak bodyless ItemKind::Fn MUST fail closed and disqualify FnPtr audit"
    );
    assert!(
        !run_mode(Mode::NonOpaqueRawFromJs),
        "non-opaque mires.host.rawfromjs touching StoresRef MUST taint FnPtr and fail closed"
    );
    assert!(
        !run_mode(Mode::TransmuteIntToFnPtr),
        "Transmute(u32 -> FnPtr) MUST taint FnPtr and fail closed"
    );
    assert!(
        !run_mode(Mode::UnauditedReifyTarget),
        "reifying an unaudited function to FnPtr MUST fail closed"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "tests Cell::take RawView whole-value typed ops (Deref+StoreThrough, read_via_copy+write_via_move, un-inlined ptr::replace, un-inlined UnsafeCell::get) and all fail-closed negative controls"
)]
fn cell_take_raw_view_typed_whole_value_ops_unlock_nested_map_and_fail_closed() {
    use mires_object::jir::semantic::HostPayload;
    use mires_object::jir::types::TransparentField;

    let mut interns = Interns::new();
    let std_crate = 1u64;
    let core_crate = 2u64;
    let user_crate = 3u64;

    let unit = TypeId(1);
    let u32_ty = TypeId(2);
    let u8_ty = TypeId(3);
    let raw_mut_u8_ty = TypeId(4);
    let rs_ty = TypeId(5);
    let hm_ty = TypeId(6);
    let changeset_ty = TypeId(7);
    let pair_ty = TypeId(8);
    let opt_pair_ty = TypeId(9);
    let uc_outer_ty = TypeId(10);
    let cell_outer_ty = TypeId(11);
    let ref_cell_outer_ty = TypeId(12);
    let ref_uc_outer_ty = TypeId(13);
    let raw_mut_outer_ty = TypeId(14);
    let raw_mut_hm_ty = TypeId(15);
    let uc_hm_ty = TypeId(16);
    let cell_hm_ty = TypeId(17);
    let ref_cell_hm_ty = TypeId(18);
    let opt_hm_ty = TypeId(19);
    let uc_opt_hm_ty = TypeId(20);
    let cell_opt_hm_ty = TypeId(21);
    let ref_cell_opt_hm_ty = TypeId(22);
    let raw_mut_opt_hm_ty = TypeId(23);
    let raw_mut_changeset_ty = TypeId(24);

    let s_rs = interns.intern_str("RandomState");
    let s_hm = interns.intern_str("HashMap");
    let s_cs = interns.intern_str("Changeset");
    let s_map = interns.intern_str("map");
    let s_uc = interns.intern_str("UnsafeCell");
    let s_cell = interns.intern_str("Cell");
    let s_rvc = interns.intern_str("read_via_copy");
    let s_wvm = interns.intern_str("write_via_move");
    let s_host_raw = interns.intern_str("mires.host.rawtojs");
    let p_new = "std::collections::hash::map::HashMap::new";
    let id_new = interns.intern_str(p_new);
    let l_new = interns.intern_str("hm_new");
    let l_ptr_replace = interns.intern_str("ptr_replace_outer");
    let l_uc_get = interns.intern_str("unsafe_cell_get_outer");

    interns
        .types
        .insert(mk_desc(1, TypeKind::Tuple(Vec::new()), 0, false));
    interns.types.insert(mk_desc(
        2,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        4,
        false,
    ));
    interns.types.insert(mk_desc(
        3,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W8,
        },
        1,
        false,
    ));
    interns.types.insert(mk_desc(
        4,
        TypeKind::RawPointer {
            pointee: u8_ty,
            mutable: true,
        },
        4,
        false,
    ));
    interns.types.insert(mk_desc(
        5,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: std_crate,
                local_hash: 1,
            },
            args: vec![],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_rs,
                fields: IndexVec::new(),
                meta: StructMeta::default(),
            },
        },
        16,
        true,
    ));
    interns.types.insert(mk_desc(
        6,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: std_crate,
                local_hash: 2,
            },
            args: vec![u32_ty, u32_ty, rs_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_hm,
                fields: IndexVec::new(),
                meta: StructMeta {
                    boundary_kind: StructBoundaryKind::StdHashMap,
                    ..StructMeta::default()
                },
            },
        },
        24,
        true,
    ));
    interns.types.insert(mk_desc(
        7,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: user_crate,
                local_hash: 3,
            },
            args: vec![],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_cs,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Name(s_map),
                    ty: hm_ty,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
        },
        24,
        true,
    ));
    interns.types.insert(mk_desc(
        8,
        TypeKind::Tuple(vec![changeset_ty, u32_ty]),
        28,
        true,
    ));
    let _ = mk_option(&mut interns, 9, pair_ty);

    let mk_transparent_cell = |id: u128,
                               name: mires_object::jir::interns::StrId,
                               local_hash: u64,
                               inner: TypeId,
                               peeled: TypeId| {
        let mut d = mk_desc(
            id,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: core_crate,
                    local_hash,
                },
                args: vec![inner],
                abi: NominalAbi::Transparent,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Transparent,
                        ty: inner,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            32,
            true,
        );
        d.js.transparent = Some(TransparentField {
            field: FieldIdx(0),
            ty: inner,
        });
        d.js.peeled = peeled;
        d
    };
    interns
        .types
        .insert(mk_transparent_cell(10, s_uc, 10, opt_pair_ty, opt_pair_ty));
    interns.types.insert(mk_transparent_cell(
        11,
        s_cell,
        11,
        uc_outer_ty,
        opt_pair_ty,
    ));
    interns.types.insert(mk_desc(
        12,
        TypeKind::Reference {
            pointee: cell_outer_ty,
            mutable: false,
        },
        4,
        false,
    ));
    interns.types.insert(mk_desc(
        13,
        TypeKind::Reference {
            pointee: uc_outer_ty,
            mutable: false,
        },
        4,
        false,
    ));
    interns.types.insert(mk_desc(
        14,
        TypeKind::RawPointer {
            pointee: opt_pair_ty,
            mutable: true,
        },
        4,
        false,
    ));
    interns.types.insert(mk_desc(
        15,
        TypeKind::RawPointer {
            pointee: hm_ty,
            mutable: true,
        },
        4,
        false,
    ));
    interns
        .types
        .insert(mk_transparent_cell(16, s_uc, 10, hm_ty, hm_ty));
    interns
        .types
        .insert(mk_transparent_cell(17, s_cell, 11, uc_hm_ty, hm_ty));
    interns.types.insert(mk_desc(
        18,
        TypeKind::Reference {
            pointee: cell_hm_ty,
            mutable: false,
        },
        4,
        false,
    ));
    let _ = mk_option(&mut interns, 19, hm_ty);
    interns
        .types
        .insert(mk_transparent_cell(20, s_uc, 10, opt_hm_ty, opt_hm_ty));
    interns
        .types
        .insert(mk_transparent_cell(21, s_cell, 11, uc_opt_hm_ty, opt_hm_ty));
    interns.types.insert(mk_desc(
        22,
        TypeKind::Reference {
            pointee: cell_opt_hm_ty,
            mutable: false,
        },
        4,
        false,
    ));
    interns.types.insert(mk_desc(
        23,
        TypeKind::RawPointer {
            pointee: opt_hm_ty,
            mutable: true,
        },
        4,
        false,
    ));
    interns.types.insert(mk_desc(
        24,
        TypeKind::RawPointer {
            pointee: changeset_ty,
            mutable: true,
        },
        4,
        false,
    ));

    let r_new = mires_object::jir::semantic::DirectItemRef {
        item: ItemId {
            definition: DefinitionId {
                crate_id: std_crate,
                local_hash: 201,
            },
            instantiation: 201,
        },
        link_name: l_new,
    };
    let ptr_replace_id = ItemId {
        definition: DefinitionId {
            crate_id: core_crate,
            local_hash: 401,
        },
        instantiation: 401,
    };
    let uc_get_id = ItemId {
        definition: DefinitionId {
            crate_id: core_crate,
            local_hash: 402,
        },
        instantiation: 402,
    };

    #[derive(Clone, Copy)]
    enum CellCase {
        InlinedDerefStore,
        InlinedReadWriteIntrinsics,
        UninlinedPtrReplace,
        UninlinedUnsafeCellGet,
        DirectCellHashMap,
        NicheCellOptionHashMap,
        CastToBytePtr,
        RawFieldProjIntoChangeset,
        OffsetRawPtr,
        HostEscapeRawPtr,
        UninlinedUnsafeCellGetBadCaller,
    }

    let run_case = |case: CellCase| -> bool {
        let entry_id = ItemId {
            definition: DefinitionId {
                crate_id: user_crate,
                local_hash: 1,
            },
            instantiation: 1,
        };
        let mut eb = FuncBuilder::new(entry_id, mk_sig(vec![], unit));
        let m = eb.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: r_new.item,
                    link_name: r_new.link_name,
                },
                args: vec![],
                semantic: CallSemantic::Ordinary,
                track_caller: CallerLocation::None,
            },
            hm_ty,
            O,
        );
        let cs = eb.op(
            FuncBuilder::ENTRY,
            OpKind::Aggregate {
                ty: changeset_ty,
                variant: 0,
                active_field: None,
                fields: vec![m],
            },
            changeset_ty,
            O,
        );
        let zero = eb.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            u32_ty,
            O,
        );
        let pair = eb.op(
            FuncBuilder::ENTRY,
            OpKind::Aggregate {
                ty: pair_ty,
                variant: 0,
                active_field: None,
                fields: vec![cs, zero],
            },
            pair_ty,
            O,
        );
        let some_outer = eb.op(
            FuncBuilder::ENTRY,
            OpKind::Aggregate {
                ty: opt_pair_ty,
                variant: 1,
                active_field: None,
                fields: vec![pair],
            },
            opt_pair_ty,
            O,
        );
        let none_outer = eb.op(
            FuncBuilder::ENTRY,
            OpKind::Aggregate {
                ty: opt_pair_ty,
                variant: 0,
                active_field: None,
                fields: vec![],
            },
            opt_pair_ty,
            O,
        );
        let uc_outer = eb.op(
            FuncBuilder::ENTRY,
            OpKind::Aggregate {
                ty: uc_outer_ty,
                variant: 0,
                active_field: None,
                fields: vec![some_outer],
            },
            uc_outer_ty,
            O,
        );
        let cell_outer = eb.op(
            FuncBuilder::ENTRY,
            OpKind::Aggregate {
                ty: cell_outer_ty,
                variant: 0,
                active_field: None,
                fields: vec![uc_outer],
            },
            cell_outer_ty,
            O,
        );
        let c_cell = eb.cell(cell_outer_ty, false, O);
        eb.effect(
            FuncBuilder::ENTRY,
            OpKind::CellStore {
                cell: c_cell,
                v: cell_outer,
            },
            O,
        );
        let ref_cell = eb.op(
            FuncBuilder::ENTRY,
            OpKind::BorrowView {
                root: Root::Cell(c_cell),
                path: vec![],
                mutable: false,
            },
            ref_cell_outer_ty,
            O,
        );

        let mut extra_items: Vec<LinkItem> = Vec::new();
        let mut extra_funcs: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::new();
        let mut entry_refs = vec!["hm_new"];

        match case {
            CellCase::InlinedDerefStore => {
                let raw_p = eb.op(
                    FuncBuilder::ENTRY,
                    OpKind::RawView {
                        root: Root::Value(ref_cell),
                        path: vec![
                            Proj::Deref,
                            Proj::Field {
                                field: 0,
                                ty: uc_outer_ty,
                            },
                            Proj::Field {
                                field: 0,
                                ty: opt_pair_ty,
                            },
                        ],
                        mutable: true,
                    },
                    raw_mut_outer_ty,
                    O,
                );
                let _old = eb.op(FuncBuilder::ENTRY, OpKind::Deref(raw_p), opt_pair_ty, O);
                eb.effect(
                    FuncBuilder::ENTRY,
                    OpKind::StoreThrough {
                        ptr: raw_p,
                        v: none_outer,
                    },
                    O,
                );
            }
            CellCase::InlinedReadWriteIntrinsics => {
                let raw_p = eb.op(
                    FuncBuilder::ENTRY,
                    OpKind::RawView {
                        root: Root::Value(ref_cell),
                        path: vec![
                            Proj::Deref,
                            Proj::Field {
                                field: 0,
                                ty: uc_outer_ty,
                            },
                        ],
                        mutable: true,
                    },
                    raw_mut_outer_ty,
                    O,
                );
                let _old = eb.op(
                    FuncBuilder::ENTRY,
                    OpKind::Intrinsic {
                        name: s_rvc,
                        args: vec![raw_p],
                        types: vec![opt_pair_ty],
                        fallback: None,
                        track_caller: CallerLocation::None,
                    },
                    opt_pair_ty,
                    O,
                );
                eb.effect(
                    FuncBuilder::ENTRY,
                    OpKind::Intrinsic {
                        name: s_wvm,
                        args: vec![raw_p, none_outer],
                        types: vec![opt_pair_ty],
                        fallback: None,
                        track_caller: CallerLocation::None,
                    },
                    O,
                );
            }
            CellCase::UninlinedPtrReplace => {
                let rep_sig = mk_sig(vec![raw_mut_outer_ty, opt_pair_ty], opt_pair_ty);
                let mut rb = FuncBuilder::new(ptr_replace_id, rep_sig.clone());
                let p_dst = rb.param(raw_mut_outer_ty, O);
                let p_src = rb.param(opt_pair_ty, O);
                let old = rb.op(FuncBuilder::ENTRY, OpKind::Deref(p_dst), opt_pair_ty, O);
                rb.effect(
                    FuncBuilder::ENTRY,
                    OpKind::StoreThrough {
                        ptr: p_dst,
                        v: p_src,
                    },
                    O,
                );
                rb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(old)));
                extra_items.push(mk_item(
                    "ptr_replace_outer",
                    401,
                    &interns,
                    BodySemantic::Ordinary,
                    rep_sig,
                    vec![],
                    false,
                ));
                extra_funcs.insert(JsName::new("ptr_replace_outer".to_owned()), Ok(rb.finish()));
                entry_refs.push("ptr_replace_outer");

                let raw_p = eb.op(
                    FuncBuilder::ENTRY,
                    OpKind::RawView {
                        root: Root::Value(ref_cell),
                        path: vec![
                            Proj::Deref,
                            Proj::Field {
                                field: 0,
                                ty: uc_outer_ty,
                            },
                        ],
                        mutable: true,
                    },
                    raw_mut_outer_ty,
                    O,
                );
                let _ = eb.op(
                    FuncBuilder::ENTRY,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: ptr_replace_id,
                            link_name: l_ptr_replace,
                        },
                        args: vec![raw_p, none_outer],
                        semantic: CallSemantic::Ordinary,
                        track_caller: CallerLocation::None,
                    },
                    opt_pair_ty,
                    O,
                );
            }
            CellCase::UninlinedUnsafeCellGet | CellCase::UninlinedUnsafeCellGetBadCaller => {
                let get_sig = mk_sig(vec![ref_uc_outer_ty], raw_mut_outer_ty);
                let mut ub = FuncBuilder::new(uc_get_id, get_sig.clone());
                let p_uc = ub.param(ref_uc_outer_ty, O);
                let raw_p = ub.op(
                    FuncBuilder::ENTRY,
                    OpKind::RawView {
                        root: Root::Value(p_uc),
                        path: vec![
                            Proj::Deref,
                            Proj::Field {
                                field: 0,
                                ty: opt_pair_ty,
                            },
                        ],
                        mutable: true,
                    },
                    raw_mut_outer_ty,
                    O,
                );
                ub.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(raw_p)));
                extra_items.push(mk_item(
                    "unsafe_cell_get_outer",
                    402,
                    &interns,
                    BodySemantic::Ordinary,
                    get_sig,
                    vec![],
                    false,
                ));
                extra_funcs.insert(
                    JsName::new("unsafe_cell_get_outer".to_owned()),
                    Ok(ub.finish()),
                );
                entry_refs.push("unsafe_cell_get_outer");

                let ref_uc = eb.op(
                    FuncBuilder::ENTRY,
                    OpKind::BorrowView {
                        root: Root::Value(ref_cell),
                        path: vec![
                            Proj::Deref,
                            Proj::Field {
                                field: 0,
                                ty: uc_outer_ty,
                            },
                        ],
                        mutable: false,
                    },
                    ref_uc_outer_ty,
                    O,
                );
                let got_p = eb.op(
                    FuncBuilder::ENTRY,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: uc_get_id,
                            link_name: l_uc_get,
                        },
                        args: vec![ref_uc],
                        semantic: CallSemantic::Ordinary,
                        track_caller: CallerLocation::None,
                    },
                    raw_mut_outer_ty,
                    O,
                );
                if matches!(case, CellCase::UninlinedUnsafeCellGet) {
                    let _old = eb.op(FuncBuilder::ENTRY, OpKind::Deref(got_p), opt_pair_ty, O);
                    eb.effect(
                        FuncBuilder::ENTRY,
                        OpKind::StoreThrough {
                            ptr: got_p,
                            v: none_outer,
                        },
                        O,
                    );
                } else {
                    let _bad = eb.op(
                        FuncBuilder::ENTRY,
                        OpKind::Cast {
                            v: got_p,
                            kind: CastKind::PtrToPtr,
                            from: raw_mut_outer_ty,
                            to: raw_mut_u8_ty,
                        },
                        raw_mut_u8_ty,
                        O,
                    );
                }
            }
            CellCase::DirectCellHashMap => {
                let m2 = eb.op(
                    FuncBuilder::ENTRY,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: r_new.item,
                            link_name: r_new.link_name,
                        },
                        args: vec![],
                        semantic: CallSemantic::Ordinary,
                        track_caller: CallerLocation::None,
                    },
                    hm_ty,
                    O,
                );
                let uc_m = eb.op(
                    FuncBuilder::ENTRY,
                    OpKind::Aggregate {
                        ty: uc_hm_ty,
                        variant: 0,
                        active_field: None,
                        fields: vec![m2],
                    },
                    uc_hm_ty,
                    O,
                );
                let cell_m = eb.op(
                    FuncBuilder::ENTRY,
                    OpKind::Aggregate {
                        ty: cell_hm_ty,
                        variant: 0,
                        active_field: None,
                        fields: vec![uc_m],
                    },
                    cell_hm_ty,
                    O,
                );
                let cm = eb.cell(cell_hm_ty, false, O);
                eb.effect(
                    FuncBuilder::ENTRY,
                    OpKind::CellStore {
                        cell: cm,
                        v: cell_m,
                    },
                    O,
                );
                let r_cm = eb.op(
                    FuncBuilder::ENTRY,
                    OpKind::BorrowView {
                        root: Root::Cell(cm),
                        path: vec![],
                        mutable: false,
                    },
                    ref_cell_hm_ty,
                    O,
                );
                let raw_hm = eb.op(
                    FuncBuilder::ENTRY,
                    OpKind::RawView {
                        root: Root::Value(r_cm),
                        path: vec![
                            Proj::Deref,
                            Proj::Field {
                                field: 0,
                                ty: uc_hm_ty,
                            },
                            Proj::Field {
                                field: 0,
                                ty: hm_ty,
                            },
                        ],
                        mutable: true,
                    },
                    raw_mut_hm_ty,
                    O,
                );
                let _old = eb.op(FuncBuilder::ENTRY, OpKind::Deref(raw_hm), hm_ty, O);
            }
            CellCase::NicheCellOptionHashMap => {
                let none_hm = eb.op(
                    FuncBuilder::ENTRY,
                    OpKind::Aggregate {
                        ty: opt_hm_ty,
                        variant: 0,
                        active_field: None,
                        fields: vec![],
                    },
                    opt_hm_ty,
                    O,
                );
                let uc_om = eb.op(
                    FuncBuilder::ENTRY,
                    OpKind::Aggregate {
                        ty: uc_opt_hm_ty,
                        variant: 0,
                        active_field: None,
                        fields: vec![none_hm],
                    },
                    uc_opt_hm_ty,
                    O,
                );
                let cell_om = eb.op(
                    FuncBuilder::ENTRY,
                    OpKind::Aggregate {
                        ty: cell_opt_hm_ty,
                        variant: 0,
                        active_field: None,
                        fields: vec![uc_om],
                    },
                    cell_opt_hm_ty,
                    O,
                );
                let com = eb.cell(cell_opt_hm_ty, false, O);
                eb.effect(
                    FuncBuilder::ENTRY,
                    OpKind::CellStore {
                        cell: com,
                        v: cell_om,
                    },
                    O,
                );
                let r_com = eb.op(
                    FuncBuilder::ENTRY,
                    OpKind::BorrowView {
                        root: Root::Cell(com),
                        path: vec![],
                        mutable: false,
                    },
                    ref_cell_opt_hm_ty,
                    O,
                );
                let raw_om = eb.op(
                    FuncBuilder::ENTRY,
                    OpKind::RawView {
                        root: Root::Value(r_com),
                        path: vec![
                            Proj::Deref,
                            Proj::Field {
                                field: 0,
                                ty: uc_opt_hm_ty,
                            },
                            Proj::Field {
                                field: 0,
                                ty: opt_hm_ty,
                            },
                        ],
                        mutable: true,
                    },
                    raw_mut_opt_hm_ty,
                    O,
                );
                let _old = eb.op(FuncBuilder::ENTRY, OpKind::Deref(raw_om), opt_hm_ty, O);
                eb.effect(
                    FuncBuilder::ENTRY,
                    OpKind::StoreThrough {
                        ptr: raw_om,
                        v: none_hm,
                    },
                    O,
                );
            }
            CellCase::CastToBytePtr => {
                let raw_p = eb.op(
                    FuncBuilder::ENTRY,
                    OpKind::RawView {
                        root: Root::Value(ref_cell),
                        path: vec![
                            Proj::Deref,
                            Proj::Field {
                                field: 0,
                                ty: uc_outer_ty,
                            },
                        ],
                        mutable: true,
                    },
                    raw_mut_outer_ty,
                    O,
                );
                let _bad = eb.op(
                    FuncBuilder::ENTRY,
                    OpKind::Cast {
                        v: raw_p,
                        kind: CastKind::PtrToPtr,
                        from: raw_mut_outer_ty,
                        to: raw_mut_u8_ty,
                    },
                    raw_mut_u8_ty,
                    O,
                );
            }
            CellCase::RawFieldProjIntoChangeset => {
                let raw_p = eb.op(
                    FuncBuilder::ENTRY,
                    OpKind::RawView {
                        root: Root::Value(ref_cell),
                        path: vec![
                            Proj::Deref,
                            Proj::Field {
                                field: 0,
                                ty: uc_outer_ty,
                            },
                        ],
                        mutable: true,
                    },
                    raw_mut_outer_ty,
                    O,
                );
                let _proj = eb.op(
                    FuncBuilder::ENTRY,
                    OpKind::RawView {
                        root: Root::Value(raw_p),
                        path: vec![
                            Proj::Deref,
                            Proj::Downcast { variant: 1 },
                            Proj::Field {
                                field: 0,
                                ty: pair_ty,
                            },
                            Proj::Field {
                                field: 0,
                                ty: changeset_ty,
                            },
                        ],
                        mutable: true,
                    },
                    raw_mut_changeset_ty,
                    O,
                );
            }
            CellCase::OffsetRawPtr => {
                let raw_p = eb.op(
                    FuncBuilder::ENTRY,
                    OpKind::RawView {
                        root: Root::Value(ref_cell),
                        path: vec![
                            Proj::Deref,
                            Proj::Field {
                                field: 0,
                                ty: uc_outer_ty,
                            },
                        ],
                        mutable: true,
                    },
                    raw_mut_outer_ty,
                    O,
                );
                let _off = eb.op(
                    FuncBuilder::ENTRY,
                    OpKind::Binary {
                        op: BinaryOp::Offset,
                        l: raw_p,
                        r: zero,
                        ty: raw_mut_outer_ty,
                    },
                    raw_mut_outer_ty,
                    O,
                );
            }
            CellCase::HostEscapeRawPtr => {
                let raw_p = eb.op(
                    FuncBuilder::ENTRY,
                    OpKind::RawView {
                        root: Root::Value(ref_cell),
                        path: vec![
                            Proj::Deref,
                            Proj::Field {
                                field: 0,
                                ty: uc_outer_ty,
                            },
                        ],
                        mutable: true,
                    },
                    raw_mut_outer_ty,
                    O,
                );
                eb.effect(
                    FuncBuilder::ENTRY,
                    OpKind::Host {
                        payload: HostPayload::Marker {
                            section: s_host_raw,
                            def: DefinitionId {
                                crate_id: 0,
                                local_hash: 4,
                            },
                            helpers: vec![],
                        },
                        args: vec![raw_p],
                    },
                    O,
                );
            }
        }
        eb.terminate(FuncBuilder::ENTRY, RTerm::Return(None));

        let mut table = BTreeMap::new();
        let mut live = BTreeSet::new();
        for item in [
            mk_item(
                "entry",
                1,
                &interns,
                BodySemantic::Ordinary,
                mk_sig(vec![], unit),
                entry_refs,
                true,
            ),
            mk_item_with_path(
                &interns,
                ItemPathSpec {
                    name: "hm_new",
                    crate_id: std_crate,
                    id_hash: 201,
                    debug_path: p_new,
                    path_id: id_new,
                    semantic: BodySemantic::Ordinary,
                    sig: mk_sig(vec![], hm_ty),
                    refs: vec![],
                    root: false,
                },
            ),
        ]
        .into_iter()
        .chain(extra_items)
        {
            live.insert(item.name.clone());
            table.insert(item.name.clone(), item);
        }
        let mut funcs: BTreeMap<JsName, Result<Func, Decline>> = extra_funcs;
        funcs.insert(JsName::new("entry".to_owned()), Ok(eb.finish()));

        let drop_glue = DropGlueIndex::default();
        let opts = Opts::default();
        let heap = HeapPlan::default();
        let cx = ReprCx {
            opts: &opts,
            heap: &heap,
            drop_glue: &drop_glue,
        };
        plan_and_commit(&table, &funcs, &live, &cx)
            .committed_map_configs
            .contains_key(&hm_ty)
    };

    // Positive unlocks.
    assert!(
        run_case(CellCase::InlinedDerefStore),
        "Cell::take RawView feeding whole-value Deref + StoreThrough on Option<(Changeset, u32)> must commit HashMap"
    );
    assert!(
        run_case(CellCase::InlinedReadWriteIntrinsics),
        "Cell::take RawView feeding read_via_copy + write_via_move on Option<(Changeset, u32)> must commit HashMap"
    );
    assert!(
        run_case(CellCase::UninlinedPtrReplace),
        "Cell::take RawView feeding un-inlined audited ptr::replace must commit HashMap"
    );
    assert!(
        run_case(CellCase::UninlinedUnsafeCellGet),
        "un-inlined UnsafeCell::get whose sole caller performs whole-value Deref + StoreThrough must commit HashMap"
    );

    // Negative fail-closed cases.
    assert!(
        !run_case(CellCase::DirectCellHashMap),
        "RawView on direct Cell<HashMap> MUST fail closed"
    );
    assert!(
        !run_case(CellCase::NicheCellOptionHashMap),
        "RawView on niche-unboxable Cell<Option<HashMap>> MUST fail closed"
    );
    assert!(
        !run_case(CellCase::CastToBytePtr),
        "Cell::take RawView cast to *mut u8 MUST fail closed"
    );
    assert!(
        !run_case(CellCase::RawFieldProjIntoChangeset),
        "RawView projecting a nested raw field pointer into Changeset MUST fail closed"
    );
    assert!(
        !run_case(CellCase::OffsetRawPtr),
        "RawView used in BinaryOp::Offset MUST fail closed"
    );
    assert!(
        !run_case(CellCase::HostEscapeRawPtr),
        "RawView escaping to host boundary MUST fail closed"
    );
    assert!(
        !run_case(CellCase::UninlinedUnsafeCellGetBadCaller),
        "un-inlined UnsafeCell::get with a caller casting to *mut u8 MUST fail closed"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "tests closure-upvar Cell::take RawView and MaybeUninit<&Peer> slice-index RawView positive unlocks and fail-closed negatives"
)]
fn raw_view_closure_upvar_and_maybe_uninit_slice_index_unlock_and_fail_closed() {
    use mires_object::jir::types::TransparentField;

    let mut interns = Interns::new();
    let std_crate = 1u64;
    let core_crate = 2u64;
    let user_crate = 3u64;

    let unit = TypeId(1);
    let u32_ty = TypeId(2);
    let usize_ty = TypeId(3);
    let u8_ty = TypeId(4);
    let raw_const_u8_ty = TypeId(5);
    let rs_ty = TypeId(6);
    let hm_a_ty = TypeId(7); // Changeset's HashMap
    let hm_b_ty = TypeId(8); // Sibling store's HashMap captured by closure
    let changeset_ty = TypeId(9);
    let pair_ty = TypeId(10);
    let opt_pair_ty = TypeId(11);
    let uc_opt_pair_ty = TypeId(12);
    let cell_opt_pair_ty = TypeId(13);
    let ref_hm_b_ty = TypeId(14);
    let closure_ty = TypeId(15);
    let ref_closure_ty = TypeId(16);
    let raw_const_uc_opt_pair_ty = TypeId(17);
    let raw_mut_opt_pair_ty = TypeId(18);
    let ref_mut_opt_pair_ty = TypeId(19);
    let peer_ty = TypeId(20);
    let ref_peer_ty = TypeId(21);
    let mu_ref_peer_ty = TypeId(22);
    let slice_mu_ref_peer_ty = TypeId(23);
    let ref_slice_mu_ref_peer_ty = TypeId(24);
    let raw_const_mu_ref_peer_ty = TypeId(25);
    let raw_const_ref_peer_ty = TypeId(26);
    let mu_hm_a_ty = TypeId(27);
    let slice_mu_hm_a_ty = TypeId(28);
    let ref_slice_mu_hm_a_ty = TypeId(29);
    let raw_const_mu_hm_a_ty = TypeId(30);
    let raw_const_hm_a_ty = TypeId(31);
    let opt_hm_a_ty = TypeId(32);
    let mu_opt_hm_a_ty = TypeId(33);
    let slice_mu_opt_hm_a_ty = TypeId(34);
    let ref_slice_mu_opt_hm_a_ty = TypeId(35);
    let raw_const_mu_opt_hm_a_ty = TypeId(36);
    let raw_const_opt_hm_a_ty = TypeId(37);
    let multi_union_ty = TypeId(38);
    let slice_multi_union_ty = TypeId(39);
    let ref_slice_multi_union_ty = TypeId(40);
    let raw_const_multi_union_ty = TypeId(41);
    let uc_hm_a_ty = TypeId(42);
    let cell_hm_a_ty = TypeId(43);
    let closure_direct_hm_ty = TypeId(44);
    let ref_closure_direct_hm_ty = TypeId(45);
    let raw_const_uc_hm_a_ty = TypeId(46);
    let raw_mut_hm_a_ty = TypeId(47);

    let s_rs = interns.intern_str("RandomState");
    let s_hm = interns.intern_str("HashMap");
    let s_cs = interns.intern_str("Changeset");
    let s_peer = interns.intern_str("Peer");
    let s_map = interns.intern_str("map");
    let s_uc = interns.intern_str("UnsafeCell");
    let s_cell = interns.intern_str("Cell");
    let s_mu = interns.intern_str("MaybeUninit");
    let s_uninit = interns.intern_str("uninit");
    let s_value = interns.intern_str("value");
    let s_multi = interns.intern_str("MultiFieldUnion");
    let s_other = interns.intern_str("other");
    let p_new = "std::collections::hash::map::HashMap::new";
    let id_new = interns.intern_str(p_new);
    let l_new_a = interns.intern_str("hm_a_new");
    let l_new_b = interns.intern_str("hm_b_new");

    interns
        .types
        .insert(mk_desc(1, TypeKind::Tuple(Vec::new()), 0, false));
    interns.types.insert(mk_desc(
        2,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        4,
        false,
    ));
    interns.types.insert(mk_desc(
        3,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        4,
        false,
    ));
    interns.types.insert(mk_desc(
        4,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W8,
        },
        1,
        false,
    ));
    interns.types.insert(mk_desc(
        5,
        TypeKind::RawPointer {
            pointee: u8_ty,
            mutable: false,
        },
        4,
        false,
    ));
    interns.types.insert(mk_desc(
        6,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: std_crate,
                local_hash: 1,
            },
            args: vec![],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_rs,
                fields: IndexVec::new(),
                meta: StructMeta::default(),
            },
        },
        16,
        true,
    ));
    for (id, k_ty) in [(7u128, u32_ty), (8u128, usize_ty)] {
        interns.types.insert(mk_desc(
            id,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: std_crate,
                    local_hash: 2,
                },
                args: vec![k_ty, u32_ty, rs_ty],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_hm,
                    fields: IndexVec::new(),
                    meta: StructMeta {
                        boundary_kind: StructBoundaryKind::StdHashMap,
                        ..StructMeta::default()
                    },
                },
            },
            24,
            true,
        ));
    }
    interns.types.insert(mk_desc(
        9,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: user_crate,
                local_hash: 3,
            },
            args: vec![],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_cs,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Name(s_map),
                    ty: hm_a_ty,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
        },
        24,
        true,
    ));
    interns.types.insert(mk_desc(
        10,
        TypeKind::Tuple(vec![changeset_ty, u32_ty]),
        28,
        true,
    ));
    let _ = mk_option(&mut interns, 11, pair_ty);

    let mk_transparent_struct = |id: u128,
                                 name: mires_object::jir::interns::StrId,
                                 local_hash: u64,
                                 inner: TypeId,
                                 peeled: TypeId| {
        let mut d = mk_desc(
            id,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: core_crate,
                    local_hash,
                },
                args: vec![inner],
                abi: NominalAbi::Transparent,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Transparent,
                        ty: inner,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            32,
            true,
        );
        d.js.transparent = Some(TransparentField {
            field: FieldIdx(0),
            ty: inner,
        });
        d.js.peeled = peeled;
        d
    };
    let mk_maybe_uninit = |id: u128, inner: TypeId, size: u64| {
        let mut d = mk_desc(
            id,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: core_crate,
                    local_hash: 12,
                },
                args: vec![inner],
                abi: NominalAbi::Transparent,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Union {
                    name: s_mu,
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
            size,
            false,
        );
        d.js.transparent = Some(TransparentField {
            field: FieldIdx(1),
            ty: inner,
        });
        d.js.peeled = inner;
        d.js.crosses_transparent_union = true;
        d
    };

    interns.types.insert(mk_transparent_struct(
        12,
        s_uc,
        10,
        opt_pair_ty,
        opt_pair_ty,
    ));
    interns.types.insert(mk_transparent_struct(
        13,
        s_cell,
        11,
        uc_opt_pair_ty,
        opt_pair_ty,
    ));
    interns.types.insert(mk_desc(
        14,
        TypeKind::Reference {
            pointee: hm_b_ty,
            mutable: false,
        },
        4,
        false,
    ));
    interns.types.insert(mk_desc(
        15,
        TypeKind::Closure {
            def: DefinitionId {
                crate_id: user_crate,
                local_hash: 50,
            },
            upvars: vec![cell_opt_pair_ty, ref_hm_b_ty],
            fn_pointer_shim: None,
        },
        36,
        true,
    ));
    interns.types.insert(mk_desc(
        16,
        TypeKind::Reference {
            pointee: closure_ty,
            mutable: false,
        },
        4,
        false,
    ));
    interns.types.insert(mk_desc(
        17,
        TypeKind::RawPointer {
            pointee: uc_opt_pair_ty,
            mutable: false,
        },
        4,
        false,
    ));
    interns.types.insert(mk_desc(
        18,
        TypeKind::RawPointer {
            pointee: opt_pair_ty,
            mutable: true,
        },
        4,
        false,
    ));
    interns.types.insert(mk_desc(
        19,
        TypeKind::Reference {
            pointee: opt_pair_ty,
            mutable: true,
        },
        4,
        false,
    ));
    interns.types.insert(mk_desc(
        20,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: user_crate,
                local_hash: 4,
            },
            args: vec![],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_peer,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Name(s_map),
                    ty: hm_a_ty,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
        },
        24,
        true,
    ));
    interns.types.insert(mk_desc(
        21,
        TypeKind::Reference {
            pointee: peer_ty,
            mutable: false,
        },
        4,
        false,
    ));
    interns.types.insert(mk_maybe_uninit(22, ref_peer_ty, 4));
    interns
        .types
        .insert(mk_desc(23, TypeKind::Slice(mu_ref_peer_ty), 0, true));
    interns.types.insert(mk_desc(
        24,
        TypeKind::Reference {
            pointee: slice_mu_ref_peer_ty,
            mutable: false,
        },
        8,
        false,
    ));
    interns.types.insert(mk_desc(
        25,
        TypeKind::RawPointer {
            pointee: mu_ref_peer_ty,
            mutable: false,
        },
        4,
        false,
    ));
    interns.types.insert(mk_desc(
        26,
        TypeKind::RawPointer {
            pointee: ref_peer_ty,
            mutable: false,
        },
        4,
        false,
    ));
    interns.types.insert(mk_maybe_uninit(27, hm_a_ty, 24));
    interns
        .types
        .insert(mk_desc(28, TypeKind::Slice(mu_hm_a_ty), 0, true));
    interns.types.insert(mk_desc(
        29,
        TypeKind::Reference {
            pointee: slice_mu_hm_a_ty,
            mutable: false,
        },
        8,
        false,
    ));
    interns.types.insert(mk_desc(
        30,
        TypeKind::RawPointer {
            pointee: mu_hm_a_ty,
            mutable: false,
        },
        4,
        false,
    ));
    interns.types.insert(mk_desc(
        31,
        TypeKind::RawPointer {
            pointee: hm_a_ty,
            mutable: false,
        },
        4,
        false,
    ));
    let _ = mk_option(&mut interns, 32, hm_a_ty);
    interns.types.insert(mk_maybe_uninit(33, opt_hm_a_ty, 24));
    interns
        .types
        .insert(mk_desc(34, TypeKind::Slice(mu_opt_hm_a_ty), 0, true));
    interns.types.insert(mk_desc(
        35,
        TypeKind::Reference {
            pointee: slice_mu_opt_hm_a_ty,
            mutable: false,
        },
        8,
        false,
    ));
    interns.types.insert(mk_desc(
        36,
        TypeKind::RawPointer {
            pointee: mu_opt_hm_a_ty,
            mutable: false,
        },
        4,
        false,
    ));
    interns.types.insert(mk_desc(
        37,
        TypeKind::RawPointer {
            pointee: opt_hm_a_ty,
            mutable: false,
        },
        4,
        false,
    ));
    interns.types.insert(mk_desc(
        38,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: user_crate,
                local_hash: 51,
            },
            args: vec![],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Union {
                name: s_multi,
                fields: IndexVec::from(vec![
                    FieldDescriptor {
                        key: FieldKey::Name(s_value),
                        ty: ref_peer_ty,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: FieldKey::Name(s_other),
                        ty: u32_ty,
                        offset: 0,
                    },
                ]),
                opaque: false,
            },
        },
        4,
        false,
    ));
    interns
        .types
        .insert(mk_desc(39, TypeKind::Slice(multi_union_ty), 0, true));
    interns.types.insert(mk_desc(
        40,
        TypeKind::Reference {
            pointee: slice_multi_union_ty,
            mutable: false,
        },
        8,
        false,
    ));
    interns.types.insert(mk_desc(
        41,
        TypeKind::RawPointer {
            pointee: multi_union_ty,
            mutable: false,
        },
        4,
        false,
    ));
    interns
        .types
        .insert(mk_transparent_struct(42, s_uc, 10, hm_a_ty, hm_a_ty));
    interns
        .types
        .insert(mk_transparent_struct(43, s_cell, 11, uc_hm_a_ty, hm_a_ty));
    interns.types.insert(mk_desc(
        44,
        TypeKind::Closure {
            def: DefinitionId {
                crate_id: user_crate,
                local_hash: 52,
            },
            upvars: vec![cell_hm_a_ty],
            fn_pointer_shim: None,
        },
        24,
        true,
    ));
    interns.types.insert(mk_desc(
        45,
        TypeKind::Reference {
            pointee: closure_direct_hm_ty,
            mutable: false,
        },
        4,
        false,
    ));
    interns.types.insert(mk_desc(
        46,
        TypeKind::RawPointer {
            pointee: uc_hm_a_ty,
            mutable: false,
        },
        4,
        false,
    ));
    interns.types.insert(mk_desc(
        47,
        TypeKind::RawPointer {
            pointee: hm_a_ty,
            mutable: true,
        },
        4,
        false,
    ));

    let r_new_a = mires_object::jir::semantic::DirectItemRef {
        item: ItemId {
            definition: DefinitionId {
                crate_id: std_crate,
                local_hash: 201,
            },
            instantiation: 201,
        },
        link_name: l_new_a,
    };
    let r_new_b = mires_object::jir::semantic::DirectItemRef {
        item: ItemId {
            definition: DefinitionId {
                crate_id: std_crate,
                local_hash: 201,
            },
            instantiation: 202,
        },
        link_name: l_new_b,
    };

    #[derive(Clone, Copy)]
    enum Case {
        ClosureCellTakeSafe,
        ClosureDirectCellHashMap,
        ClosureCellTakeByteCast,
        MaybeUninitRefPeerSliceRead,
        MaybeUninitDirectMapSliceRead,
        MaybeUninitOptionMapSliceRead,
        MultiFieldUnionSliceRead,
        MaybeUninitRefPeerByteCast,
    }

    let run = |case: Case| -> BTreeSet<TypeId> {
        let entry_id = ItemId {
            definition: DefinitionId {
                crate_id: user_crate,
                local_hash: 1,
            },
            instantiation: 1,
        };
        let extra_param_ty = match case {
            Case::MaybeUninitRefPeerSliceRead | Case::MaybeUninitRefPeerByteCast => {
                Some(ref_slice_mu_ref_peer_ty)
            }
            Case::MaybeUninitDirectMapSliceRead => Some(ref_slice_mu_hm_a_ty),
            Case::MaybeUninitOptionMapSliceRead => Some(ref_slice_mu_opt_hm_a_ty),
            Case::MultiFieldUnionSliceRead => Some(ref_slice_multi_union_ty),
            Case::ClosureCellTakeSafe
            | Case::ClosureDirectCellHashMap
            | Case::ClosureCellTakeByteCast => None,
        };
        let params: Vec<TypeId> = extra_param_ty.into_iter().collect();
        let mut eb = FuncBuilder::new(entry_id, mk_sig(params, unit));
        let slice_param = extra_param_ty.map(|ty| eb.param(ty, O));
        let m_a = eb.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: r_new_a.item,
                    link_name: r_new_a.link_name,
                },
                args: vec![],
                semantic: CallSemantic::Ordinary,
                track_caller: CallerLocation::None,
            },
            hm_a_ty,
            O,
        );
        let m_b = eb.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: r_new_b.item,
                    link_name: r_new_b.link_name,
                },
                args: vec![],
                semantic: CallSemantic::Ordinary,
                track_caller: CallerLocation::None,
            },
            hm_b_ty,
            O,
        );
        let zero_u32 = eb.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            u32_ty,
            O,
        );
        let zero_usize = eb.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            usize_ty,
            O,
        );

        match case {
            Case::ClosureCellTakeSafe | Case::ClosureCellTakeByteCast => {
                let cs = eb.op(
                    FuncBuilder::ENTRY,
                    OpKind::Aggregate {
                        ty: changeset_ty,
                        variant: 0,
                        active_field: None,
                        fields: vec![m_a],
                    },
                    changeset_ty,
                    O,
                );
                let pair = eb.op(
                    FuncBuilder::ENTRY,
                    OpKind::Aggregate {
                        ty: pair_ty,
                        variant: 0,
                        active_field: None,
                        fields: vec![cs, zero_u32],
                    },
                    pair_ty,
                    O,
                );
                let some_pair = eb.op(
                    FuncBuilder::ENTRY,
                    OpKind::Aggregate {
                        ty: opt_pair_ty,
                        variant: 1,
                        active_field: None,
                        fields: vec![pair],
                    },
                    opt_pair_ty,
                    O,
                );
                let none_pair = eb.op(
                    FuncBuilder::ENTRY,
                    OpKind::Aggregate {
                        ty: opt_pair_ty,
                        variant: 0,
                        active_field: None,
                        fields: vec![],
                    },
                    opt_pair_ty,
                    O,
                );
                let uc = eb.op(
                    FuncBuilder::ENTRY,
                    OpKind::Aggregate {
                        ty: uc_opt_pair_ty,
                        variant: 0,
                        active_field: None,
                        fields: vec![some_pair],
                    },
                    uc_opt_pair_ty,
                    O,
                );
                let cell = eb.op(
                    FuncBuilder::ENTRY,
                    OpKind::Aggregate {
                        ty: cell_opt_pair_ty,
                        variant: 0,
                        active_field: None,
                        fields: vec![uc],
                    },
                    cell_opt_pair_ty,
                    O,
                );
                let ref_b = eb.op(
                    FuncBuilder::ENTRY,
                    OpKind::BorrowView {
                        root: Root::Value(m_b),
                        path: vec![],
                        mutable: false,
                    },
                    ref_hm_b_ty,
                    O,
                );
                let clos = eb.op(
                    FuncBuilder::ENTRY,
                    OpKind::Aggregate {
                        ty: closure_ty,
                        variant: 0,
                        active_field: None,
                        fields: vec![cell, ref_b],
                    },
                    closure_ty,
                    O,
                );
                let ref_clos = eb.op(
                    FuncBuilder::ENTRY,
                    OpKind::BorrowView {
                        root: Root::Value(clos),
                        path: vec![],
                        mutable: false,
                    },
                    ref_closure_ty,
                    O,
                );
                let raw_uc = eb.op(
                    FuncBuilder::ENTRY,
                    OpKind::RawView {
                        root: Root::Value(ref_clos),
                        path: vec![
                            Proj::Deref,
                            Proj::Field {
                                field: 0,
                                ty: cell_opt_pair_ty,
                            },
                            Proj::Field {
                                field: 0,
                                ty: uc_opt_pair_ty,
                            },
                        ],
                        mutable: false,
                    },
                    raw_const_uc_opt_pair_ty,
                    O,
                );
                if matches!(case, Case::ClosureCellTakeSafe) {
                    let raw_opt = eb.op(
                        FuncBuilder::ENTRY,
                        OpKind::Cast {
                            kind: CastKind::PtrToPtr,
                            v: raw_uc,
                            from: raw_const_uc_opt_pair_ty,
                            to: raw_mut_opt_pair_ty,
                        },
                        raw_mut_opt_pair_ty,
                        O,
                    );
                    let _old = eb.op(FuncBuilder::ENTRY, OpKind::Deref(raw_opt), opt_pair_ty, O);
                    let reborrow = eb.op(
                        FuncBuilder::ENTRY,
                        OpKind::BorrowView {
                            root: Root::Value(raw_opt),
                            path: vec![Proj::Deref],
                            mutable: true,
                        },
                        ref_mut_opt_pair_ty,
                        O,
                    );
                    eb.effect(
                        FuncBuilder::ENTRY,
                        OpKind::StoreThrough {
                            ptr: reborrow,
                            v: none_pair,
                        },
                        O,
                    );
                } else {
                    let _bad = eb.op(
                        FuncBuilder::ENTRY,
                        OpKind::Cast {
                            kind: CastKind::PtrToPtr,
                            v: raw_uc,
                            from: raw_const_uc_opt_pair_ty,
                            to: raw_const_u8_ty,
                        },
                        raw_const_u8_ty,
                        O,
                    );
                }
            }
            Case::ClosureDirectCellHashMap => {
                let uc = eb.op(
                    FuncBuilder::ENTRY,
                    OpKind::Aggregate {
                        ty: uc_hm_a_ty,
                        variant: 0,
                        active_field: None,
                        fields: vec![m_a],
                    },
                    uc_hm_a_ty,
                    O,
                );
                let cell = eb.op(
                    FuncBuilder::ENTRY,
                    OpKind::Aggregate {
                        ty: cell_hm_a_ty,
                        variant: 0,
                        active_field: None,
                        fields: vec![uc],
                    },
                    cell_hm_a_ty,
                    O,
                );
                let clos = eb.op(
                    FuncBuilder::ENTRY,
                    OpKind::Aggregate {
                        ty: closure_direct_hm_ty,
                        variant: 0,
                        active_field: None,
                        fields: vec![cell],
                    },
                    closure_direct_hm_ty,
                    O,
                );
                let ref_clos = eb.op(
                    FuncBuilder::ENTRY,
                    OpKind::BorrowView {
                        root: Root::Value(clos),
                        path: vec![],
                        mutable: false,
                    },
                    ref_closure_direct_hm_ty,
                    O,
                );
                let raw_uc = eb.op(
                    FuncBuilder::ENTRY,
                    OpKind::RawView {
                        root: Root::Value(ref_clos),
                        path: vec![
                            Proj::Deref,
                            Proj::Field {
                                field: 0,
                                ty: cell_hm_a_ty,
                            },
                            Proj::Field {
                                field: 0,
                                ty: uc_hm_a_ty,
                            },
                        ],
                        mutable: false,
                    },
                    raw_const_uc_hm_a_ty,
                    O,
                );
                let raw_hm = eb.op(
                    FuncBuilder::ENTRY,
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: raw_uc,
                        from: raw_const_uc_hm_a_ty,
                        to: raw_mut_hm_a_ty,
                    },
                    raw_mut_hm_a_ty,
                    O,
                );
                let _old = eb.op(FuncBuilder::ENTRY, OpKind::Deref(raw_hm), hm_a_ty, O);
            }
            Case::MaybeUninitRefPeerSliceRead => {
                let sl = slice_param.expect("slice param");
                let raw_mu = eb.op(
                    FuncBuilder::ENTRY,
                    OpKind::RawView {
                        root: Root::Value(sl),
                        path: vec![Proj::Deref, Proj::Index(zero_usize)],
                        mutable: false,
                    },
                    raw_const_mu_ref_peer_ty,
                    O,
                );
                let raw_ref = eb.op(
                    FuncBuilder::ENTRY,
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: raw_mu,
                        from: raw_const_mu_ref_peer_ty,
                        to: raw_const_ref_peer_ty,
                    },
                    raw_const_ref_peer_ty,
                    O,
                );
                let _peer_ref = eb.op(FuncBuilder::ENTRY, OpKind::Deref(raw_ref), ref_peer_ty, O);
            }
            Case::MaybeUninitRefPeerByteCast => {
                let sl = slice_param.expect("slice param");
                let raw_mu = eb.op(
                    FuncBuilder::ENTRY,
                    OpKind::RawView {
                        root: Root::Value(sl),
                        path: vec![Proj::Deref, Proj::Index(zero_usize)],
                        mutable: false,
                    },
                    raw_const_mu_ref_peer_ty,
                    O,
                );
                let _bad = eb.op(
                    FuncBuilder::ENTRY,
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: raw_mu,
                        from: raw_const_mu_ref_peer_ty,
                        to: raw_const_u8_ty,
                    },
                    raw_const_u8_ty,
                    O,
                );
            }
            Case::MaybeUninitDirectMapSliceRead => {
                let sl = slice_param.expect("slice param");
                let raw_mu = eb.op(
                    FuncBuilder::ENTRY,
                    OpKind::RawView {
                        root: Root::Value(sl),
                        path: vec![Proj::Deref, Proj::Index(zero_usize)],
                        mutable: false,
                    },
                    raw_const_mu_hm_a_ty,
                    O,
                );
                let raw_hm = eb.op(
                    FuncBuilder::ENTRY,
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: raw_mu,
                        from: raw_const_mu_hm_a_ty,
                        to: raw_const_hm_a_ty,
                    },
                    raw_const_hm_a_ty,
                    O,
                );
                let _hm = eb.op(FuncBuilder::ENTRY, OpKind::Deref(raw_hm), hm_a_ty, O);
            }
            Case::MaybeUninitOptionMapSliceRead => {
                let sl = slice_param.expect("slice param");
                let raw_mu = eb.op(
                    FuncBuilder::ENTRY,
                    OpKind::RawView {
                        root: Root::Value(sl),
                        path: vec![Proj::Deref, Proj::Index(zero_usize)],
                        mutable: false,
                    },
                    raw_const_mu_opt_hm_a_ty,
                    O,
                );
                let raw_opt = eb.op(
                    FuncBuilder::ENTRY,
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: raw_mu,
                        from: raw_const_mu_opt_hm_a_ty,
                        to: raw_const_opt_hm_a_ty,
                    },
                    raw_const_opt_hm_a_ty,
                    O,
                );
                let _opt = eb.op(FuncBuilder::ENTRY, OpKind::Deref(raw_opt), opt_hm_a_ty, O);
            }
            Case::MultiFieldUnionSliceRead => {
                let sl = slice_param.expect("slice param");
                let raw_u = eb.op(
                    FuncBuilder::ENTRY,
                    OpKind::RawView {
                        root: Root::Value(sl),
                        path: vec![Proj::Deref, Proj::Index(zero_usize)],
                        mutable: false,
                    },
                    raw_const_multi_union_ty,
                    O,
                );
                let _u = eb.op(FuncBuilder::ENTRY, OpKind::Deref(raw_u), multi_union_ty, O);
            }
        }
        eb.terminate(FuncBuilder::ENTRY, RTerm::Return(None));

        let entry_params: Vec<TypeId> = extra_param_ty.into_iter().collect();
        let mut table = BTreeMap::new();
        let mut live = BTreeSet::new();
        for item in [
            mk_item(
                "entry",
                1,
                &interns,
                BodySemantic::Ordinary,
                mk_sig(entry_params, unit),
                vec!["hm_a_new", "hm_b_new"],
                true,
            ),
            mk_item_with_path(
                &interns,
                ItemPathSpec {
                    name: "hm_a_new",
                    crate_id: std_crate,
                    id_hash: 201,
                    debug_path: p_new,
                    path_id: id_new,
                    semantic: BodySemantic::Ordinary,
                    sig: mk_sig(vec![], hm_a_ty),
                    refs: vec![],
                    root: false,
                },
            ),
            mk_item_with_path(
                &interns,
                ItemPathSpec {
                    name: "hm_b_new",
                    crate_id: std_crate,
                    id_hash: 202,
                    debug_path: p_new,
                    path_id: id_new,
                    semantic: BodySemantic::Ordinary,
                    sig: mk_sig(vec![], hm_b_ty),
                    refs: vec![],
                    root: false,
                },
            ),
        ] {
            live.insert(item.name.clone());
            table.insert(item.name.clone(), item);
        }
        let mut funcs: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::new();
        funcs.insert(JsName::new("entry".to_owned()), Ok(eb.finish()));

        let drop_glue = DropGlueIndex::default();
        let opts = Opts::default();
        let heap = HeapPlan::default();
        let cx = ReprCx {
            opts: &opts,
            heap: &heap,
            drop_glue: &drop_glue,
        };
        plan_and_commit(&table, &funcs, &live, &cx)
            .committed_map_configs
            .into_keys()
            .collect()
    };

    // Positive unlocks:
    let closure_ok = run(Case::ClosureCellTakeSafe);
    assert!(
        closure_ok.contains(&hm_a_ty) && closure_ok.contains(&hm_b_ty),
        "closure-captured Cell::take RawView feeding whole-value Deref + BorrowView([Deref]) + StoreThrough must commit both Changeset's and sibling upvar's HashMap"
    );
    assert!(
        run(Case::MaybeUninitRefPeerSliceRead).contains(&hm_a_ty),
        "slice-indexed RawView on &[MaybeUninit<&Peer>] cast to *const &Peer and dereferenced must commit Peer's HashMap"
    );

    // Negative fail-closed cases:
    assert!(
        !run(Case::ClosureDirectCellHashMap).contains(&hm_a_ty),
        "closure-captured Cell<HashMap> RawView MUST fail closed"
    );
    assert!(
        !run(Case::ClosureCellTakeByteCast).contains(&hm_a_ty),
        "closure-captured Cell::take RawView cast to *const u8 MUST fail closed"
    );
    assert!(
        !run(Case::MaybeUninitDirectMapSliceRead).contains(&hm_a_ty),
        "slice-indexed RawView on &[MaybeUninit<HashMap>] MUST fail closed"
    );
    assert!(
        !run(Case::MaybeUninitOptionMapSliceRead).contains(&hm_a_ty),
        "slice-indexed RawView on &[MaybeUninit<Option<HashMap>>] MUST fail closed"
    );
    assert!(
        !run(Case::MultiFieldUnionSliceRead).contains(&hm_a_ty),
        "slice-indexed RawView on multi-field union MUST fail closed"
    );
    assert!(
        !run(Case::MaybeUninitRefPeerByteCast).contains(&hm_a_ty),
        "slice-indexed RawView on &[MaybeUninit<&Peer>] cast to *const u8 MUST fail closed"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "covers HostHashMap into_iter/entry, unboxed HostIter/RcClone, and escaping &V fail-closed"
)]
fn host_hashmap_into_iter_entry_unboxed_iter_and_rc_value_unlocks() {
    use crate::jir::types::IntWidth;
    use mires_jir_ssa::repr::NativeMapKind;
    use mires_object::jir::semantic::{CallSemantic, ConstTree, StandardOperation};

    #[derive(Clone, Copy)]
    enum Mode {
        HostIntoIter,
        HostEntry,
        HostIterDerefOnly,
        HostIterEscapeValRef,
        StdMapRcClone,
    }

    let run = |mode: Mode| {
        let mut interns = Interns::new();
        let std_crate: u64 = 10;
        let mires_crate: u64 = 11;
        let alloc_crate: u64 = 12;
        let user_crate: u64 = 13;

        let s_rs = interns.intern_str("RandomState");
        let s_hm = interns.intern_str("HashMap");
        let s_host_hm = interns.intern_str("HostHashMap");
        let s_into_iter = interns.intern_str("IntoIter");
        let s_iter = interns.intern_str("Iter");
        let s_occ = interns.intern_str("OccupiedEntry");
        let s_vac = interns.intern_str("VacantEntry");
        let s_v_occ = interns.intern_str("Occupied");
        let s_v_vac = interns.intern_str("Vacant");
        let s_f0 = interns.intern_str("_0");
        let s_rc = interns.intern_str("Rc");
        let s_string = interns.intern_str("String");
        let s_listeners = interns.intern_str("Listeners");
        let s_count = interns.intern_str("count");
        let p_dg = interns.intern_str("core::ptr::drop_in_place");

        let p_host_new = interns.intern_str("mires::collections::map::HostHashMap::new");
        let p_host_into_iter = interns.intern_str(
            "<mires::collections::map::HostHashMap<u32, u32> as core::iter::traits::collect::IntoIterator>::into_iter",
        );
        let p_into_iter_next = interns.intern_str(
            "<mires::collections::map::IntoIter<u32, u32> as core::iter::traits::iterator::Iterator>::next",
        );
        let p_host_entry = interns.intern_str("mires::collections::map::HostHashMap::entry");
        let p_vac_insert = interns.intern_str("mires::collections::map::VacantEntry::insert");
        let p_host_iter = interns.intern_str("mires::collections::map::HostHashMap::iter");
        let p_host_iter_next = interns.intern_str(
            "<mires::collections::map::Iter<u32, u32> as core::iter::traits::iterator::Iterator>::next",
        );
        let p_std_new = interns.intern_str("std::collections::hash::map::HashMap::new");
        let p_std_get = interns.intern_str("std::collections::hash::map::HashMap::get");

        let s_fn_new = interns.intern_str("hm_new");
        let s_fn_into_iter = interns.intern_str("hm_into_iter");
        let s_fn_into_next = interns.intern_str("into_iter_next");
        let s_fn_entry = interns.intern_str("hm_entry");
        let s_fn_vac_insert = interns.intern_str("vac_insert");
        let s_fn_iter = interns.intern_str("hm_iter");
        let s_fn_iter_next = interns.intern_str("iter_next");
        let s_fn_escape = interns.intern_str("escape_ref");
        let s_fn_std_new = interns.intern_str("std_new");
        let s_fn_std_get = interns.intern_str("std_get");
        let s_fn_rc_clone = interns.intern_str("rc_clone");

        let unit = TypeId(1);
        let u32_ty = TypeId(2);
        let ref_u32 = TypeId(3);
        let mut_u32 = TypeId(4);
        let host_hm_ty = TypeId(5);
        let ref_host_hm = TypeId(6);
        let mut_host_hm = TypeId(7);
        let into_iter_ty = TypeId(8);
        let mut_into_iter = TypeId(9);
        let pair_u32 = TypeId(10);
        let opt_pair_u32 = TypeId(11);
        let occ_ty = TypeId(12);
        let vac_ty = TypeId(13);
        let entry_ty = TypeId(14);
        let host_iter_ty = TypeId(15);
        let mut_host_iter = TypeId(16);
        let pair_ref_u32 = TypeId(17);
        let opt_pair_ref_u32 = TypeId(18);
        let rs_ty = TypeId(19);
        let listeners_ty = TypeId(20);
        let rc_listeners_ty = TypeId(21);
        let ref_rc_listeners = TypeId(22);
        let opt_ref_rc = TypeId(23);
        let std_hm_rc_ty = TypeId(24);
        let ref_std_hm_rc = TypeId(25);
        let string_ty = TypeId(26);
        let ref_string = TypeId(27);
        let mut_rc_listeners = TypeId(28);

        interns
            .types
            .insert(mk_desc(1, TypeKind::Tuple(Vec::new()), 0, false));
        interns.types.insert(mk_desc(
            2,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            4,
            false,
        ));
        let _ = mk_ref(&mut interns, 3, u32_ty, false);
        let _ = mk_ref(&mut interns, 4, u32_ty, true);
        interns.types.insert(mk_desc(
            5,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: mires_crate,
                    local_hash: 5,
                },
                args: vec![u32_ty, u32_ty],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_host_hm,
                    fields: IndexVec::new(),
                    meta: StructMeta {
                        boundary_kind: StructBoundaryKind::HostHashMap,
                        ..StructMeta::default()
                    },
                },
            },
            4,
            true,
        ));
        let _ = mk_ref(&mut interns, 6, host_hm_ty, false);
        let _ = mk_ref(&mut interns, 7, host_hm_ty, true);
        interns.types.insert(mk_desc(
            8,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: mires_crate,
                    local_hash: 8,
                },
                args: vec![u32_ty, u32_ty],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_into_iter,
                    fields: IndexVec::new(),
                    meta: StructMeta::default(),
                },
            },
            16,
            true,
        ));
        let _ = mk_ref(&mut interns, 9, into_iter_ty, true);
        interns
            .types
            .insert(mk_desc(10, TypeKind::Tuple(vec![u32_ty, u32_ty]), 8, true));
        let _ = mk_option(&mut interns, 11, pair_u32);
        interns.types.insert(mk_desc(
            12,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: mires_crate,
                    local_hash: 12,
                },
                args: vec![u32_ty, u32_ty],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_occ,
                    fields: IndexVec::new(),
                    meta: StructMeta::default(),
                },
            },
            16,
            true,
        ));
        interns.types.insert(mk_desc(
            13,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: mires_crate,
                    local_hash: 13,
                },
                args: vec![u32_ty, u32_ty],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_vac,
                    fields: IndexVec::new(),
                    meta: StructMeta::default(),
                },
            },
            16,
            true,
        ));
        let mut entry_desc = mk_desc(
            14,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: mires_crate,
                    local_hash: 14,
                },
                args: vec![u32_ty, u32_ty],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Enum {
                    variants: IndexVec::from(vec![
                        VariantDescriptor {
                            name: s_v_occ,
                            fields: IndexVec::from(vec![FieldDescriptor {
                                key: FieldKey::Name(s_f0),
                                ty: occ_ty,
                                offset: 0,
                            }]),
                            logical_discr: 0,
                        },
                        VariantDescriptor {
                            name: s_v_vac,
                            fields: IndexVec::from(vec![FieldDescriptor {
                                key: FieldKey::Name(s_f0),
                                ty: vac_ty,
                                offset: 0,
                            }]),
                            logical_discr: 1,
                        },
                    ]),
                    tag_layout: mires_object::jir::types::EnumTagLayout::None,
                    result_ok_variant: None,
                    tag_key: None,
                    meta: EnumMeta::default(),
                },
            },
            24,
            true,
        );
        entry_desc.js.shape =
            JsShape::Enum(mires_object::jir::types::WireEnumRepr::Tag { fieldless: false });
        interns.types.insert(entry_desc);
        interns.types.insert(mk_desc(
            15,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: mires_crate,
                    local_hash: 15,
                },
                args: vec![u32_ty, u32_ty],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_iter,
                    fields: IndexVec::new(),
                    meta: StructMeta::default(),
                },
            },
            16,
            true,
        ));
        let _ = mk_ref(&mut interns, 16, host_iter_ty, true);
        interns.types.insert(mk_desc(
            17,
            TypeKind::Tuple(vec![ref_u32, ref_u32]),
            16,
            true,
        ));
        let _ = mk_option(&mut interns, 18, pair_ref_u32);
        interns.types.insert(mk_desc(
            19,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: std_crate,
                    local_hash: 19,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_rs,
                    fields: IndexVec::new(),
                    meta: StructMeta::default(),
                },
            },
            16,
            false,
        ));
        interns.types.insert(mk_desc(
            20,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: user_crate,
                    local_hash: 20,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_listeners,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_count),
                        ty: u32_ty,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            4,
            true,
        ));
        let mut rc_desc = mk_desc(
            21,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: alloc_crate,
                    local_hash: 21,
                },
                args: vec![listeners_ty],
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
            false,
        );
        rc_desc.layout = rc_desc
            .layout
            .with_drop(mires_object::jir::types::DropKind::Own);
        interns.types.insert(rc_desc);
        let _ = mk_ref(&mut interns, 22, rc_listeners_ty, false);
        let _ = mk_option(&mut interns, 23, ref_rc_listeners);
        interns.types.insert(mk_desc(
            26,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: alloc_crate,
                    local_hash: 26,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_string,
                    fields: IndexVec::new(),
                    meta: StructMeta {
                        candidate: StructCandidate::String,
                        ..StructMeta::default()
                    },
                },
            },
            24,
            true,
        ));
        let _ = mk_ref(&mut interns, 27, string_ty, false);
        let _ = mk_ref(&mut interns, 28, rc_listeners_ty, true);
        interns.types.insert(mk_desc(
            24,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: std_crate,
                    local_hash: 24,
                },
                args: vec![string_ty, rc_listeners_ty, rs_ty],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_hm,
                    fields: IndexVec::new(),
                    meta: StructMeta {
                        boundary_kind: StructBoundaryKind::StdHashMap,
                        ..StructMeta::default()
                    },
                },
            },
            24,
            true,
        ));
        let _ = mk_ref(&mut interns, 25, std_hm_rc_ty, false);

        const O: OriginId = OriginId(0);
        let mk_id = |c, h: u64| ItemId {
            definition: DefinitionId {
                crate_id: c,
                local_hash: h,
            },
            instantiation: u128::from(h),
        };
        let id_entry = mk_id(user_crate, 900);
        let id_hnew = mk_id(mires_crate, 901);
        let id_hinto = mk_id(mires_crate, 902);
        let id_hinto_next = mk_id(mires_crate, 903);
        let id_hentry = mk_id(mires_crate, 904);
        let id_vac_ins = mk_id(mires_crate, 905);
        let id_hiter = mk_id(mires_crate, 906);
        let id_hiter_next = mk_id(mires_crate, 907);
        let id_escape = mk_id(user_crate, 908);
        let id_snew = mk_id(std_crate, 909);
        let id_sget = mk_id(std_crate, 910);
        let id_rc_clone = mk_id(alloc_crate, 911);

        let entry_params = if matches!(mode, Mode::StdMapRcClone) {
            vec![ref_string]
        } else {
            vec![]
        };
        let mut eb = FuncBuilder::new(id_entry, mk_sig(entry_params.clone(), unit));
        let k_str_param = if matches!(mode, Mode::StdMapRcClone) {
            Some(eb.param(ref_string, O))
        } else {
            None
        };
        let mut refs: Vec<&str> = Vec::new();
        let mut items: Vec<LinkItem> = Vec::new();

        match mode {
            Mode::HostIntoIter => {
                refs.extend(["hm_new", "hm_into_iter", "into_iter_next"]);
                let m = eb.op(
                    FuncBuilder::ENTRY,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: id_hnew,
                            link_name: s_fn_new,
                        },
                        args: vec![],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                    host_hm_ty,
                    O,
                );
                let it = eb.op(
                    FuncBuilder::ENTRY,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: id_hinto,
                            link_name: s_fn_into_iter,
                        },
                        args: vec![m],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                    into_iter_ty,
                    O,
                );
                let it_cell = eb.cell(into_iter_ty, false, O);
                eb.effect(
                    FuncBuilder::ENTRY,
                    OpKind::CellStore {
                        cell: it_cell,
                        v: it,
                    },
                    O,
                );
                let it_mut = eb.op(
                    FuncBuilder::ENTRY,
                    OpKind::BorrowView {
                        root: Root::Cell(it_cell),
                        path: vec![],
                        mutable: true,
                    },
                    mut_into_iter,
                    O,
                );
                let _next = eb.op(
                    FuncBuilder::ENTRY,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: id_hinto_next,
                            link_name: s_fn_into_next,
                        },
                        args: vec![it_mut],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                    opt_pair_u32,
                    O,
                );
                items.extend([
                    mk_item_with_path(
                        &interns,
                        ItemPathSpec {
                            name: "hm_new",
                            crate_id: mires_crate,
                            id_hash: 901,
                            debug_path: "mires::collections::map::HostHashMap::new",
                            path_id: p_host_new,
                            semantic: BodySemantic::Ordinary,
                            sig: mk_sig(vec![], host_hm_ty),
                            refs: vec![],
                            root: false,
                        },
                    ),
                    mk_item_with_path(
                        &interns,
                        ItemPathSpec {
                            name: "hm_into_iter",
                            crate_id: mires_crate,
                            id_hash: 902,
                            debug_path: "<mires::collections::map::HostHashMap<u32, u32> as core::iter::traits::collect::IntoIterator>::into_iter",
                            path_id: p_host_into_iter,
                            semantic: BodySemantic::Ordinary,
                            sig: mk_sig(vec![host_hm_ty], into_iter_ty),
                            refs: vec![],
                            root: false,
                        },
                    ),
                    mk_item_with_path(
                        &interns,
                        ItemPathSpec {
                            name: "into_iter_next",
                            crate_id: mires_crate,
                            id_hash: 903,
                            debug_path: "<mires::collections::map::IntoIter<u32, u32> as core::iter::traits::iterator::Iterator>::next",
                            path_id: p_into_iter_next,
                            semantic: BodySemantic::Ordinary,
                            sig: mk_sig(vec![mut_into_iter], opt_pair_u32),
                            refs: vec![],
                            root: false,
                        },
                    ),
                ]);
            }
            Mode::HostEntry => {
                refs.extend(["hm_new", "hm_entry", "vac_insert"]);
                let m = eb.op(
                    FuncBuilder::ENTRY,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: id_hnew,
                            link_name: s_fn_new,
                        },
                        args: vec![],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                    host_hm_ty,
                    O,
                );
                let cell = eb.cell(host_hm_ty, false, O);
                eb.effect(FuncBuilder::ENTRY, OpKind::CellStore { cell, v: m }, O);
                let m_mut = eb.op(
                    FuncBuilder::ENTRY,
                    OpKind::BorrowView {
                        root: Root::Cell(cell),
                        path: vec![],
                        mutable: true,
                    },
                    mut_host_hm,
                    O,
                );
                let k = eb.op(
                    FuncBuilder::ENTRY,
                    OpKind::Const(ConstTree::Scalar {
                        bits: 7,
                        width: IntWidth::W32,
                    }),
                    u32_ty,
                    O,
                );
                let ent = eb.op(
                    FuncBuilder::ENTRY,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: id_hentry,
                            link_name: s_fn_entry,
                        },
                        args: vec![m_mut, k],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                    entry_ty,
                    O,
                );
                let vac = eb.op(
                    FuncBuilder::ENTRY,
                    OpKind::Field {
                        base: ent,
                        variant: Some(1),
                        field: 0,
                    },
                    vac_ty,
                    O,
                );
                let val = eb.op(
                    FuncBuilder::ENTRY,
                    OpKind::Const(ConstTree::Scalar {
                        bits: 42,
                        width: IntWidth::W32,
                    }),
                    u32_ty,
                    O,
                );
                let _ins = eb.op(
                    FuncBuilder::ENTRY,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: id_vac_ins,
                            link_name: s_fn_vac_insert,
                        },
                        args: vec![vac, val],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                    mut_u32,
                    O,
                );
                items.extend([
                    mk_item_with_path(
                        &interns,
                        ItemPathSpec {
                            name: "hm_new",
                            crate_id: mires_crate,
                            id_hash: 901,
                            debug_path: "mires::collections::map::HostHashMap::new",
                            path_id: p_host_new,
                            semantic: BodySemantic::Ordinary,
                            sig: mk_sig(vec![], host_hm_ty),
                            refs: vec![],
                            root: false,
                        },
                    ),
                    mk_item_with_path(
                        &interns,
                        ItemPathSpec {
                            name: "hm_entry",
                            crate_id: mires_crate,
                            id_hash: 904,
                            debug_path: "mires::collections::map::HostHashMap::entry",
                            path_id: p_host_entry,
                            semantic: BodySemantic::Ordinary,
                            sig: mk_sig(vec![mut_host_hm, u32_ty], entry_ty),
                            refs: vec![],
                            root: false,
                        },
                    ),
                    mk_item_with_path(
                        &interns,
                        ItemPathSpec {
                            name: "vac_insert",
                            crate_id: mires_crate,
                            id_hash: 905,
                            debug_path: "mires::collections::map::VacantEntry::insert",
                            path_id: p_vac_insert,
                            semantic: BodySemantic::Ordinary,
                            sig: mk_sig(vec![vac_ty, u32_ty], mut_u32),
                            refs: vec![],
                            root: false,
                        },
                    ),
                ]);
            }
            Mode::HostIterDerefOnly | Mode::HostIterEscapeValRef => {
                refs.extend(["hm_new", "hm_iter", "iter_next"]);
                let m = eb.op(
                    FuncBuilder::ENTRY,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: id_hnew,
                            link_name: s_fn_new,
                        },
                        args: vec![],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                    host_hm_ty,
                    O,
                );
                let cell = eb.cell(host_hm_ty, false, O);
                eb.effect(FuncBuilder::ENTRY, OpKind::CellStore { cell, v: m }, O);
                let m_ref = eb.op(
                    FuncBuilder::ENTRY,
                    OpKind::BorrowView {
                        root: Root::Cell(cell),
                        path: vec![],
                        mutable: false,
                    },
                    ref_host_hm,
                    O,
                );
                let it = eb.op(
                    FuncBuilder::ENTRY,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: id_hiter,
                            link_name: s_fn_iter,
                        },
                        args: vec![m_ref],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                    host_iter_ty,
                    O,
                );
                let it_cell = eb.cell(host_iter_ty, false, O);
                eb.effect(
                    FuncBuilder::ENTRY,
                    OpKind::CellStore {
                        cell: it_cell,
                        v: it,
                    },
                    O,
                );
                let it_mut = eb.op(
                    FuncBuilder::ENTRY,
                    OpKind::BorrowView {
                        root: Root::Cell(it_cell),
                        path: vec![],
                        mutable: true,
                    },
                    mut_host_iter,
                    O,
                );
                let opt_kv = eb.op(
                    FuncBuilder::ENTRY,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: id_hiter_next,
                            link_name: s_fn_iter_next,
                        },
                        args: vec![it_mut],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                    opt_pair_ref_u32,
                    O,
                );
                let pair = eb.op(
                    FuncBuilder::ENTRY,
                    OpKind::Field {
                        base: opt_kv,
                        variant: Some(1),
                        field: 0,
                    },
                    pair_ref_u32,
                    O,
                );
                let v_ref = eb.op(
                    FuncBuilder::ENTRY,
                    OpKind::Field {
                        base: pair,
                        variant: None,
                        field: 1,
                    },
                    ref_u32,
                    O,
                );
                if matches!(mode, Mode::HostIterDerefOnly) {
                    let _v = eb.op(FuncBuilder::ENTRY, OpKind::Deref(v_ref), u32_ty, O);
                } else {
                    refs.push("escape_ref");
                    let _esc = eb.op(
                        FuncBuilder::ENTRY,
                        OpKind::Call {
                            callee: RCallee::Direct {
                                item: id_escape,
                                link_name: s_fn_escape,
                            },
                            args: vec![v_ref],
                            track_caller: CallerLocation::None,
                            semantic: CallSemantic::Ordinary,
                        },
                        unit,
                        O,
                    );
                    items.push(mk_item(
                        "escape_ref",
                        908,
                        &interns,
                        BodySemantic::Ordinary,
                        mk_sig(vec![ref_u32], unit),
                        vec![],
                        false,
                    ));
                }
                items.extend([
                    mk_item_with_path(
                        &interns,
                        ItemPathSpec {
                            name: "hm_new",
                            crate_id: mires_crate,
                            id_hash: 901,
                            debug_path: "mires::collections::map::HostHashMap::new",
                            path_id: p_host_new,
                            semantic: BodySemantic::Ordinary,
                            sig: mk_sig(vec![], host_hm_ty),
                            refs: vec![],
                            root: false,
                        },
                    ),
                    mk_item_with_path(
                        &interns,
                        ItemPathSpec {
                            name: "hm_iter",
                            crate_id: mires_crate,
                            id_hash: 906,
                            debug_path: "mires::collections::map::HostHashMap::iter",
                            path_id: p_host_iter,
                            semantic: BodySemantic::Ordinary,
                            sig: mk_sig(vec![ref_host_hm], host_iter_ty),
                            refs: vec![],
                            root: false,
                        },
                    ),
                    mk_item_with_path(
                        &interns,
                        ItemPathSpec {
                            name: "iter_next",
                            crate_id: mires_crate,
                            id_hash: 907,
                            debug_path: "<mires::collections::map::Iter<u32, u32> as core::iter::traits::iterator::Iterator>::next",
                            path_id: p_host_iter_next,
                            semantic: BodySemantic::Ordinary,
                            sig: mk_sig(vec![mut_host_iter], opt_pair_ref_u32),
                            refs: vec![],
                            root: false,
                        },
                    ),
                ]);
            }
            Mode::StdMapRcClone => {
                refs.extend(["std_new", "std_get", "rc_clone", "rc_dg"]);
                let m = eb.op(
                    FuncBuilder::ENTRY,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: id_snew,
                            link_name: s_fn_std_new,
                        },
                        args: vec![],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                    std_hm_rc_ty,
                    O,
                );
                let cell = eb.cell(std_hm_rc_ty, false, O);
                eb.effect(FuncBuilder::ENTRY, OpKind::CellStore { cell, v: m }, O);
                let m_ref = eb.op(
                    FuncBuilder::ENTRY,
                    OpKind::BorrowView {
                        root: Root::Cell(cell),
                        path: vec![],
                        mutable: false,
                    },
                    ref_std_hm_rc,
                    O,
                );
                let k_ref = k_str_param.expect("string ref param");
                let opt_ref = eb.op(
                    FuncBuilder::ENTRY,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: id_sget,
                            link_name: s_fn_std_get,
                        },
                        args: vec![m_ref, k_ref],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                    opt_ref_rc,
                    O,
                );
                let r_rc = eb.op(
                    FuncBuilder::ENTRY,
                    OpKind::Field {
                        base: opt_ref,
                        variant: Some(1),
                        field: 0,
                    },
                    ref_rc_listeners,
                    O,
                );
                let _cloned = eb.op(
                    FuncBuilder::ENTRY,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: id_rc_clone,
                            link_name: s_fn_rc_clone,
                        },
                        args: vec![r_rc],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Standard(StandardOperation::RcClone),
                    },
                    rc_listeners_ty,
                    O,
                );
                items.extend([
                    mk_item_with_path(
                        &interns,
                        ItemPathSpec {
                            name: "std_new",
                            crate_id: std_crate,
                            id_hash: 909,
                            debug_path: "std::collections::hash::map::HashMap::new",
                            path_id: p_std_new,
                            semantic: BodySemantic::Ordinary,
                            sig: mk_sig(vec![], std_hm_rc_ty),
                            refs: vec![],
                            root: false,
                        },
                    ),
                    mk_item_with_path(
                        &interns,
                        ItemPathSpec {
                            name: "std_get",
                            crate_id: std_crate,
                            id_hash: 910,
                            debug_path: "std::collections::hash::map::HashMap::get",
                            path_id: p_std_get,
                            semantic: BodySemantic::Ordinary,
                            sig: mk_sig(vec![ref_std_hm_rc, ref_string], opt_ref_rc),
                            refs: vec![],
                            root: false,
                        },
                    ),
                    mk_item(
                        "rc_clone",
                        911,
                        &interns,
                        BodySemantic::Standard(StandardOperation::RcClone),
                        mk_sig(vec![ref_rc_listeners], rc_listeners_ty),
                        vec![],
                        false,
                    ),
                    mk_item_with_path(
                        &interns,
                        ItemPathSpec {
                            name: "rc_dg",
                            crate_id: alloc_crate,
                            id_hash: 912,
                            debug_path: "core::ptr::drop_in_place",
                            path_id: p_dg,
                            semantic: BodySemantic::DropGlue {
                                ty: rc_listeners_ty,
                                loop_bound: DropGlueLoop::General,
                            },
                            sig: mk_sig(vec![mut_rc_listeners], unit),
                            refs: vec![],
                            root: false,
                        },
                    ),
                ]);
            }
        }
        eb.terminate(FuncBuilder::ENTRY, RTerm::Return(None));

        items.push(mk_item(
            "entry",
            900,
            &interns,
            BodySemantic::Ordinary,
            mk_sig(entry_params, unit),
            refs,
            true,
        ));
        let mut table = BTreeMap::new();
        let mut live = BTreeSet::new();
        for it in items {
            live.insert(it.name.clone());
            table.insert(it.name.clone(), it);
        }
        let mut funcs: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::new();
        funcs.insert(JsName::new("entry".to_owned()), Ok(eb.finish()));
        let mut drop_glue = DropGlueIndex::default();
        if matches!(mode, Mode::StdMapRcClone) {
            drop_glue.insert(rc_listeners_ty, "rc_dg".to_owned());
        }
        let opts = Opts::default();
        let heap = HeapPlan::default().with_native_string(true);
        let cx = ReprCx {
            opts: &opts,
            heap: &heap,
            drop_glue: &drop_glue,
        };
        let out = plan_and_commit(&table, &funcs, &live, &cx);
        let target_ty = if matches!(mode, Mode::StdMapRcClone) {
            std_hm_rc_ty
        } else {
            host_hm_ty
        };
        let new_fn = if matches!(mode, Mode::StdMapRcClone) {
            "std_new"
        } else {
            "hm_new"
        };
        let meta = out
            .ssa_bodies
            .get(&JsName::new(new_fn.to_owned()))
            .and_then(|f| {
                f.blocks
                    .iter()
                    .flat_map(|b| b.plain_ops.iter())
                    .find_map(|op| {
                        if let OpKind::NativeMap(m) = &op.kind {
                            Some(m.meta)
                        } else {
                            None
                        }
                    })
            });
        (out.committed_native_types.contains(&target_ty), meta)
    };

    // 1. HostHashMap::into_iter commits as insertion-order-preserving Tier-2 JS Map, unboxed.
    let (committed, meta) = run(Mode::HostIntoIter);
    assert!(committed, "HostHashMap::into_iter must commit");
    let meta = meta.expect("HostHashMap::into_iter must emit NativeMap op");
    assert_eq!(
        meta.kind(),
        NativeMapKind::JsMap,
        "HostHashMap::into_iter must stay Tier-2 JS Map to preserve insertion order"
    );
    assert!(
        meta.unboxed_values(),
        "HostHashMap::into_iter with u32 values must use unboxed JS Map values"
    );

    // 2. HostHashMap::entry + VacantEntry::insert (without insertion-order iterators) commits
    //    to Tier-1 FlatTable (or boxed Tier-2 JS Map when insertion order is observed).
    let (committed, meta) = run(Mode::HostEntry);
    assert!(committed, "HostHashMap::entry must commit");
    let meta = meta.expect("HostHashMap::entry must emit NativeMap op");
    assert_eq!(
        meta.kind(),
        NativeMapKind::Tier1Map,
        "HostHashMap<u32, u32>::entry without insertion-order iterators upgrades to Tier-1 Tier1Map"
    );

    // 3. HostHashMap::iter where &V (field 1) is only dereferenced commits unboxed.
    let (committed, meta) = run(Mode::HostIterDerefOnly);
    assert!(committed, "HostHashMap::iter deref-only must commit");
    let meta = meta.expect("HostHashMap::iter deref-only must emit NativeMap op");
    assert_eq!(meta.kind(), NativeMapKind::JsMap);
    assert!(
        meta.unboxed_values(),
        "HostHashMap::iter whose &V is only dereferenced must unlock unboxed JS Map values"
    );

    // 4. HostHashMap::iter where &V escapes to an external call fails closed to boxed slots.
    let (committed, meta) = run(Mode::HostIterEscapeValRef);
    assert!(committed, "HostHashMap::iter escaping &V still commits");
    let meta = meta.expect("HostHashMap::iter escaping &V must emit NativeMap op");
    assert!(
        !meta.unboxed_values(),
        "HostHashMap::iter whose &V escapes MUST stay boxed"
    );

    // 5. StdHashMap<String, Rc<Listeners>> with get() -> Rc::clone unlocks unboxed JS Map values.
    let (committed, meta) = run(Mode::StdMapRcClone);
    assert!(committed, "StdHashMap<String, Rc<Listeners>> must commit");
    let meta = meta.expect("StdHashMap<String, Rc<Listeners>> must emit NativeMap op");
    assert_eq!(meta.kind(), NativeMapKind::JsMap);
    assert!(
        meta.unboxed_values(),
        "StdHashMap with non-undefined Rc<T> values accessed only via Rc::clone must unlock unboxed values"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies finalized direct NullNiche OnceCell<HashMap> commits while copy_nonoverlapping fails closed"
)]
fn finalized_direct_null_niche_once_cell_option_hashmap_commits_while_copy_fails_closed() {
    use crate::jir::types::{IntWidth, TransparentField};
    use mires_object::jir::semantic::{CallSemantic, CastKind, ConstTree};

    #[derive(Clone, Copy)]
    enum Case {
        OnceCellBorrowAndStore,
        OnceCellCopyNonOverlapping,
        UnfinalizedIndirectOption,
    }

    let run = |case: Case| {
        let mut interns = Interns::new();
        let std_crate: u64 = 10;
        let core_crate: u64 = 11;

        let s_rs = interns.intern_str("RandomState");
        let s_hm = interns.intern_str("HashMap");
        let s_uc = interns.intern_str("UnsafeCell");
        let s_oc = interns.intern_str("OnceCell");
        let s_copy_nonoverlap = interns.intern_str("copy_nonoverlapping");
        let p_new = "std::collections::hash::map::HashMap::new";
        let id_new = interns.intern_str(p_new);
        let l_new = interns.intern_str("hm_new");

        let unit = TypeId(1);
        let i32_ty = TypeId(2);
        let u32_ty = TypeId(3);
        let usize_ty = TypeId(4);
        let rs_ty = TypeId(5);
        let hm_ty = TypeId(6);
        let opt_hm_ty = TypeId(7);
        let uc_opt_hm_ty = TypeId(8);
        let oc_hm_ty = TypeId(9);
        let ref_oc_hm_ty = TypeId(10);
        let raw_const_uc_ty = TypeId(11);
        let raw_mut_opt_ty = TypeId(12);
        let ref_opt_ty = TypeId(13);

        interns
            .types
            .insert(mk_desc(1, TypeKind::Tuple(Vec::new()), 0, false));
        interns.types.insert(mk_desc(
            2,
            TypeKind::Integer {
                signed: true,
                width: IntWidth::W32,
            },
            4,
            false,
        ));
        interns.types.insert(mk_desc(
            3,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            4,
            false,
        ));
        interns.types.insert(mk_desc(
            4,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            4,
            false,
        ));
        interns.types.insert(mk_desc(
            5,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: std_crate,
                    local_hash: 5,
                },
                args: vec![],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_rs,
                    fields: IndexVec::new(),
                    meta: StructMeta::default(),
                },
            },
            16,
            false,
        ));
        interns.types.insert(mk_desc(
            6,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: std_crate,
                    local_hash: 6,
                },
                args: vec![i32_ty, u32_ty, rs_ty],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_hm,
                    fields: IndexVec::new(),
                    meta: StructMeta {
                        boundary_kind: StructBoundaryKind::StdHashMap,
                        ..StructMeta::default()
                    },
                },
            },
            24,
            true,
        ));
        let _ = mk_option(&mut interns, 7, hm_ty);
        if !matches!(case, Case::UnfinalizedIndirectOption) {
            // Simulate `enum_repr::apply` finalizing `NullNiche`: direct slot (`is_indirect = false`),
            // while `needs_clone` stays `true` because payload `HashMap` has `needs_clone = true`.
            if let Some(d) = interns.types.get_mut(opt_hm_ty) {
                d.js.is_indirect = false;
                d.js.needs_clone = true;
            }
        }
        let mk_transparent = |id: u128,
                              name: mires_object::jir::interns::StrId,
                              local_hash: u64,
                              inner: TypeId,
                              peeled: TypeId,
                              is_indirect: bool| {
            let mut d = mk_desc(
                id,
                TypeKind::Adt {
                    def: DefinitionId {
                        crate_id: core_crate,
                        local_hash,
                    },
                    args: vec![inner],
                    abi: NominalAbi::Transparent,
                    boundary: PinnedBoundary::None,
                    kind: AdtKind::Struct {
                        name,
                        fields: IndexVec::from(vec![FieldDescriptor {
                            key: FieldKey::Transparent,
                            ty: inner,
                            offset: 0,
                        }]),
                        meta: StructMeta::default(),
                    },
                },
                24,
                is_indirect,
            );
            d.js.transparent = Some(TransparentField {
                field: FieldIdx(0),
                ty: inner,
            });
            d.js.peeled = peeled;
            d
        };
        let opt_indirect = matches!(case, Case::UnfinalizedIndirectOption);
        interns.types.insert(mk_transparent(
            8,
            s_uc,
            8,
            opt_hm_ty,
            opt_hm_ty,
            opt_indirect,
        ));
        interns.types.insert(mk_transparent(
            9,
            s_oc,
            9,
            uc_opt_hm_ty,
            opt_hm_ty,
            opt_indirect,
        ));
        let _ = mk_ref(&mut interns, 10, oc_hm_ty, false);
        interns.types.insert(mk_desc(
            11,
            TypeKind::RawPointer {
                pointee: uc_opt_hm_ty,
                mutable: false,
            },
            4,
            false,
        ));
        interns.types.insert(mk_desc(
            12,
            TypeKind::RawPointer {
                pointee: opt_hm_ty,
                mutable: true,
            },
            4,
            false,
        ));
        let _ = mk_ref(&mut interns, 13, opt_hm_ty, false);

        const O: OriginId = OriginId(0);
        let id_entry = ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 950,
            },
            instantiation: 950,
        };
        let id_hm_new = ItemId {
            definition: DefinitionId {
                crate_id: std_crate,
                local_hash: 951,
            },
            instantiation: 951,
        };

        let mut eb = FuncBuilder::new(id_entry, mk_sig(vec![], unit));
        let none = eb.op(
            FuncBuilder::ENTRY,
            OpKind::Aggregate {
                ty: opt_hm_ty,
                variant: 0,
                active_field: None,
                fields: vec![],
            },
            opt_hm_ty,
            O,
        );
        let uc = eb.op(
            FuncBuilder::ENTRY,
            OpKind::Aggregate {
                ty: uc_opt_hm_ty,
                variant: 0,
                active_field: None,
                fields: vec![none],
            },
            uc_opt_hm_ty,
            O,
        );
        let oc = eb.op(
            FuncBuilder::ENTRY,
            OpKind::Aggregate {
                ty: oc_hm_ty,
                variant: 0,
                active_field: None,
                fields: vec![uc],
            },
            oc_hm_ty,
            O,
        );
        let oc_cell = eb.cell(oc_hm_ty, false, O);
        eb.effect(
            FuncBuilder::ENTRY,
            OpKind::CellStore {
                cell: oc_cell,
                v: oc,
            },
            O,
        );
        let r_oc = eb.op(
            FuncBuilder::ENTRY,
            OpKind::BorrowView {
                root: Root::Cell(oc_cell),
                path: vec![],
                mutable: false,
            },
            ref_oc_hm_ty,
            O,
        );
        let raw_uc = eb.op(
            FuncBuilder::ENTRY,
            OpKind::RawView {
                root: Root::Value(r_oc),
                path: vec![
                    Proj::Deref,
                    Proj::Field {
                        field: 0,
                        ty: uc_opt_hm_ty,
                    },
                ],
                mutable: false,
            },
            raw_const_uc_ty,
            O,
        );
        let raw_opt = eb.op(
            FuncBuilder::ENTRY,
            OpKind::Cast {
                kind: CastKind::PtrToPtr,
                v: raw_uc,
                from: raw_const_uc_ty,
                to: raw_mut_opt_ty,
            },
            raw_mut_opt_ty,
            O,
        );
        let hm = eb.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: id_hm_new,
                    link_name: l_new,
                },
                args: vec![],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            hm_ty,
            O,
        );
        let some_hm = eb.op(
            FuncBuilder::ENTRY,
            OpKind::Aggregate {
                ty: opt_hm_ty,
                variant: 1,
                active_field: None,
                fields: vec![hm],
            },
            opt_hm_ty,
            O,
        );
        match case {
            Case::OnceCellBorrowAndStore | Case::UnfinalizedIndirectOption => {
                eb.effect(
                    FuncBuilder::ENTRY,
                    OpKind::StoreThrough {
                        ptr: raw_opt,
                        v: some_hm,
                    },
                    O,
                );
                let _r_opt = eb.op(
                    FuncBuilder::ENTRY,
                    OpKind::BorrowView {
                        root: Root::Value(raw_opt),
                        path: vec![Proj::Deref],
                        mutable: false,
                    },
                    ref_opt_ty,
                    O,
                );
            }
            Case::OnceCellCopyNonOverlapping => {
                let one = eb.op(
                    FuncBuilder::ENTRY,
                    OpKind::Const(ConstTree::Scalar {
                        bits: 1,
                        width: IntWidth::W32,
                    }),
                    usize_ty,
                    O,
                );
                let src_cell = eb.cell(opt_hm_ty, false, O);
                eb.effect(
                    FuncBuilder::ENTRY,
                    OpKind::CellStore {
                        cell: src_cell,
                        v: some_hm,
                    },
                    O,
                );
                let raw_src = eb.op(
                    FuncBuilder::ENTRY,
                    OpKind::RawView {
                        root: Root::Cell(src_cell),
                        path: vec![],
                        mutable: false,
                    },
                    raw_mut_opt_ty,
                    O,
                );
                eb.effect(
                    FuncBuilder::ENTRY,
                    OpKind::Intrinsic {
                        name: s_copy_nonoverlap,
                        types: vec![opt_hm_ty],
                        args: vec![raw_src, raw_opt, one],
                        fallback: None,
                        track_caller: CallerLocation::None,
                    },
                    O,
                );
            }
        }
        eb.terminate(FuncBuilder::ENTRY, RTerm::Return(None));

        let mut table = BTreeMap::new();
        let mut live = BTreeSet::new();
        for it in [
            mk_item(
                "entry",
                950,
                &interns,
                BodySemantic::Ordinary,
                mk_sig(vec![], unit),
                vec!["hm_new"],
                true,
            ),
            mk_item_with_path(
                &interns,
                ItemPathSpec {
                    name: "hm_new",
                    crate_id: std_crate,
                    id_hash: 951,
                    debug_path: p_new,
                    path_id: id_new,
                    semantic: BodySemantic::Ordinary,
                    sig: mk_sig(vec![], hm_ty),
                    refs: vec![],
                    root: false,
                },
            ),
        ] {
            live.insert(it.name.clone());
            table.insert(it.name.clone(), it);
        }
        let mut funcs: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::new();
        funcs.insert(JsName::new("entry".to_owned()), Ok(eb.finish()));

        let drop_glue = DropGlueIndex::default();
        let opts = Opts::default();
        let heap = HeapPlan::default();
        let cx = ReprCx {
            opts: &opts,
            heap: &heap,
            drop_glue: &drop_glue,
        };
        plan_and_commit(&table, &funcs, &live, &cx)
            .committed_native_types
            .contains(&hm_ty)
    };

    assert!(
        run(Case::OnceCellBorrowAndStore),
        "finalized direct NullNiche OnceCell<HashMap> (StoreThrough + BorrowView([Deref])) must commit"
    );
    assert!(
        !run(Case::OnceCellCopyNonOverlapping),
        "finalized direct NullNiche OnceCell<HashMap> feeding copy_nonoverlapping MUST fail closed"
    );
    assert!(
        !run(Case::UnfinalizedIndirectOption),
        "unfinalized indirect Option<HashMap> MUST fail closed"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "verifies interprocedural Option::expect/copied and try_fold WrapperTuple pair combinators unlock UnboxedDirect while escaping closures stay boxed"
)]
fn interprocedural_option_expect_and_try_fold_pair_combinators_unlock_unboxed_values() {
    use crate::jir::types::IntWidth;
    use mires_jir_ssa::repr::NativeMapKind;
    use mires_object::jir::semantic::{CallSemantic, ConstTree};

    #[derive(Clone, Copy)]
    enum Case {
        OptionExpectDerefAndTryFoldDeref,
        TryFoldClosureEscapesValRef,
    }

    let run = |case: Case| {
        let mut interns = Interns::new();
        let mires_crate: u64 = 11;
        let core_crate: u64 = 12;
        let user_crate: u64 = 13;

        let s_host_hm = interns.intern_str("HostHashMap");
        let s_iter = interns.intern_str("Iter");
        let p_host_new = interns.intern_str("mires::collections::map::HostHashMap::new");
        let p_host_get = interns.intern_str("mires::collections::map::HostHashMap::get");
        let p_host_iter = interns.intern_str("mires::collections::map::HostHashMap::iter");
        let p_iter_next = interns.intern_str(
            "<mires::collections::map::Iter<u32, u32> as core::iter::traits::iterator::Iterator>::next",
        );

        let s_fn_new = interns.intern_str("hm_new");
        let s_fn_get = interns.intern_str("hm_get");
        let s_fn_iter = interns.intern_str("hm_iter");
        let s_fn_next = interns.intern_str("iter_next");
        let s_fn_expect = interns.intern_str("opt_expect");
        let s_fn_fold_cb = interns.intern_str("fold_cb");
        let s_fn_escape = interns.intern_str("escape_ref");

        let unit = TypeId(1);
        let u32_ty = TypeId(2);
        let ref_u32 = TypeId(3);
        let opt_ref_u32 = TypeId(4);
        let host_hm_ty = TypeId(5);
        let ref_host_hm = TypeId(6);
        let host_iter_ty = TypeId(7);
        let mut_host_iter = TypeId(8);
        let pair_ref_u32 = TypeId(9);
        let opt_pair_ref_u32 = TypeId(10);
        let fold_args_tuple = TypeId(11);

        interns
            .types
            .insert(mk_desc(1, TypeKind::Tuple(Vec::new()), 0, false));
        interns.types.insert(mk_desc(
            2,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            4,
            false,
        ));
        let _ = mk_ref(&mut interns, 3, u32_ty, false);
        let _ = mk_option(&mut interns, 4, ref_u32);
        interns.types.insert(mk_desc(
            5,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: mires_crate,
                    local_hash: 5,
                },
                args: vec![u32_ty, u32_ty],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_host_hm,
                    fields: IndexVec::new(),
                    meta: StructMeta {
                        boundary_kind: StructBoundaryKind::HostHashMap,
                        ..StructMeta::default()
                    },
                },
            },
            4,
            true,
        ));
        let _ = mk_ref(&mut interns, 6, host_hm_ty, false);
        interns.types.insert(mk_desc(
            7,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: mires_crate,
                    local_hash: 7,
                },
                args: vec![u32_ty, u32_ty],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_iter,
                    fields: IndexVec::new(),
                    meta: StructMeta::default(),
                },
            },
            16,
            true,
        ));
        let _ = mk_ref(&mut interns, 8, host_iter_ty, true);
        interns.types.insert(mk_desc(
            9,
            TypeKind::Tuple(vec![ref_u32, ref_u32]),
            16,
            true,
        ));
        let _ = mk_option(&mut interns, 10, pair_ref_u32);
        interns.types.insert(mk_desc(
            11,
            TypeKind::Tuple(vec![u32_ty, pair_ref_u32]),
            20,
            true,
        ));

        const O: OriginId = OriginId(0);
        let mk_id = |c, h: u64| ItemId {
            definition: DefinitionId {
                crate_id: c,
                local_hash: h,
            },
            instantiation: u128::from(h),
        };
        let id_entry = mk_id(user_crate, 970);
        let id_hnew = mk_id(mires_crate, 971);
        let id_hget = mk_id(mires_crate, 972);
        let id_hiter = mk_id(mires_crate, 973);
        let id_next = mk_id(mires_crate, 974);
        let id_expect = mk_id(core_crate, 975);
        let id_fold_cb = mk_id(user_crate, 976);
        let id_escape = mk_id(user_crate, 977);

        // Helper 1: `opt_expect(opt: Option<&u32>) -> &u32` (returns unpacked Direct `&u32`).
        let mut exp_b = FuncBuilder::new(id_expect, mk_sig(vec![opt_ref_u32], ref_u32));
        let p_opt = exp_b.param(opt_ref_u32, O);
        let inner_ref = exp_b.op(
            FuncBuilder::ENTRY,
            OpKind::Field {
                base: p_opt,
                variant: Some(1),
                field: 0,
            },
            ref_u32,
            O,
        );
        exp_b.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(inner_ref)));

        // Helper 2: `fold_cb(tup: (u32, (&u32, &u32))) -> ()` simulating `FnMut::call_mut`
        // inside `Iterator::try_fold` unpacking field 1 (`(&u32, &u32)`).
        let mut cb_b = FuncBuilder::new(id_fold_cb, mk_sig(vec![fold_args_tuple], unit));
        let p_tup = cb_b.param(fold_args_tuple, O);
        let cb_pair = cb_b.op(
            FuncBuilder::ENTRY,
            OpKind::Field {
                base: p_tup,
                variant: None,
                field: 1,
            },
            pair_ref_u32,
            O,
        );
        let cb_vref = cb_b.op(
            FuncBuilder::ENTRY,
            OpKind::Field {
                base: cb_pair,
                variant: None,
                field: 1,
            },
            ref_u32,
            O,
        );
        match case {
            Case::OptionExpectDerefAndTryFoldDeref => {
                let _v = cb_b.op(FuncBuilder::ENTRY, OpKind::Deref(cb_vref), u32_ty, O);
            }
            Case::TryFoldClosureEscapesValRef => {
                let _esc = cb_b.op(
                    FuncBuilder::ENTRY,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: id_escape,
                            link_name: s_fn_escape,
                        },
                        args: vec![cb_vref],
                        track_caller: CallerLocation::None,
                        semantic: CallSemantic::Ordinary,
                    },
                    unit,
                    O,
                );
            }
        }
        cb_b.terminate(FuncBuilder::ENTRY, RTerm::Return(None));

        // Caller `entry`: calls `get()` -> `opt_expect()` -> `Deref`, and `iter()` -> `next()`
        // -> wraps `(0, pair)` -> `fold_cb(tup)`.
        let mut eb = FuncBuilder::new(id_entry, mk_sig(vec![], unit));
        let m = eb.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: id_hnew,
                    link_name: s_fn_new,
                },
                args: vec![],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            host_hm_ty,
            O,
        );
        let cell = eb.cell(host_hm_ty, false, O);
        eb.effect(FuncBuilder::ENTRY, OpKind::CellStore { cell, v: m }, O);
        let m_ref = eb.op(
            FuncBuilder::ENTRY,
            OpKind::BorrowView {
                root: Root::Cell(cell),
                path: vec![],
                mutable: false,
            },
            ref_host_hm,
            O,
        );
        let k = eb.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Scalar {
                bits: 9,
                width: IntWidth::W32,
            }),
            u32_ty,
            O,
        );
        let k_cell = eb.cell(u32_ty, false, O);
        eb.effect(
            FuncBuilder::ENTRY,
            OpKind::CellStore { cell: k_cell, v: k },
            O,
        );
        let k_ref = eb.op(
            FuncBuilder::ENTRY,
            OpKind::BorrowView {
                root: Root::Cell(k_cell),
                path: vec![],
                mutable: false,
            },
            ref_u32,
            O,
        );
        let opt_v = eb.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: id_hget,
                    link_name: s_fn_get,
                },
                args: vec![m_ref, k_ref],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            opt_ref_u32,
            O,
        );
        let unwrapped = eb.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: id_expect,
                    link_name: s_fn_expect,
                },
                args: vec![opt_v],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            ref_u32,
            O,
        );
        let _got_val = eb.op(FuncBuilder::ENTRY, OpKind::Deref(unwrapped), u32_ty, O);

        let it = eb.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: id_hiter,
                    link_name: s_fn_iter,
                },
                args: vec![m_ref],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            host_iter_ty,
            O,
        );
        let it_cell = eb.cell(host_iter_ty, false, O);
        eb.effect(
            FuncBuilder::ENTRY,
            OpKind::CellStore {
                cell: it_cell,
                v: it,
            },
            O,
        );
        let it_mut = eb.op(
            FuncBuilder::ENTRY,
            OpKind::BorrowView {
                root: Root::Cell(it_cell),
                path: vec![],
                mutable: true,
            },
            mut_host_iter,
            O,
        );
        let opt_pair = eb.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: id_next,
                    link_name: s_fn_next,
                },
                args: vec![it_mut],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            opt_pair_ref_u32,
            O,
        );
        let pair = eb.op(
            FuncBuilder::ENTRY,
            OpKind::Field {
                base: opt_pair,
                variant: Some(1),
                field: 0,
            },
            pair_ref_u32,
            O,
        );
        let acc = eb.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            u32_ty,
            O,
        );
        let fold_tup = eb.op(
            FuncBuilder::ENTRY,
            OpKind::Aggregate {
                ty: fold_args_tuple,
                variant: 0,
                active_field: None,
                fields: vec![acc, pair],
            },
            fold_args_tuple,
            O,
        );
        let _cb = eb.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: id_fold_cb,
                    link_name: s_fn_fold_cb,
                },
                args: vec![fold_tup],
                track_caller: CallerLocation::None,
                semantic: CallSemantic::Ordinary,
            },
            unit,
            O,
        );
        eb.terminate(FuncBuilder::ENTRY, RTerm::Return(None));

        let mut cb_refs = Vec::new();
        let mut items = vec![
            mk_item(
                "entry",
                970,
                &interns,
                BodySemantic::Ordinary,
                mk_sig(vec![], unit),
                vec!["hm_new", "hm_get", "hm_iter", "iter_next", "opt_expect", "fold_cb"],
                true,
            ),
            mk_item_with_path(
                &interns,
                ItemPathSpec {
                    name: "hm_new",
                    crate_id: mires_crate,
                    id_hash: 971,
                    debug_path: "mires::collections::map::HostHashMap::new",
                    path_id: p_host_new,
                    semantic: BodySemantic::Ordinary,
                    sig: mk_sig(vec![], host_hm_ty),
                    refs: vec![],
                    root: false,
                },
            ),
            mk_item_with_path(
                &interns,
                ItemPathSpec {
                    name: "hm_get",
                    crate_id: mires_crate,
                    id_hash: 972,
                    debug_path: "mires::collections::map::HostHashMap::get",
                    path_id: p_host_get,
                    semantic: BodySemantic::Ordinary,
                    sig: mk_sig(vec![ref_host_hm, ref_u32], opt_ref_u32),
                    refs: vec![],
                    root: false,
                },
            ),
            mk_item_with_path(
                &interns,
                ItemPathSpec {
                    name: "hm_iter",
                    crate_id: mires_crate,
                    id_hash: 973,
                    debug_path: "mires::collections::map::HostHashMap::iter",
                    path_id: p_host_iter,
                    semantic: BodySemantic::Ordinary,
                    sig: mk_sig(vec![ref_host_hm], host_iter_ty),
                    refs: vec![],
                    root: false,
                },
            ),
            mk_item_with_path(
                &interns,
                ItemPathSpec {
                    name: "iter_next",
                    crate_id: mires_crate,
                    id_hash: 974,
                    debug_path: "<mires::collections::map::Iter<u32, u32> as core::iter::traits::iterator::Iterator>::next",
                    path_id: p_iter_next,
                    semantic: BodySemantic::Ordinary,
                    sig: mk_sig(vec![mut_host_iter], opt_pair_ref_u32),
                    refs: vec![],
                    root: false,
                },
            ),
            mk_item(
                "opt_expect",
                975,
                &interns,
                BodySemantic::Ordinary,
                mk_sig(vec![opt_ref_u32], ref_u32),
                vec![],
                false,
            ),
        ];
        if matches!(case, Case::TryFoldClosureEscapesValRef) {
            cb_refs.push("escape_ref");
            items.push(mk_item(
                "escape_ref",
                977,
                &interns,
                BodySemantic::Ordinary,
                mk_sig(vec![ref_u32], unit),
                vec![],
                false,
            ));
        }
        items.push(mk_item(
            "fold_cb",
            976,
            &interns,
            BodySemantic::Ordinary,
            mk_sig(vec![fold_args_tuple], unit),
            cb_refs,
            false,
        ));

        let mut table = BTreeMap::new();
        let mut live = BTreeSet::new();
        for it in items {
            live.insert(it.name.clone());
            table.insert(it.name.clone(), it);
        }
        let mut funcs: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::new();
        funcs.insert(JsName::new("entry".to_owned()), Ok(eb.finish()));
        funcs.insert(JsName::new("opt_expect".to_owned()), Ok(exp_b.finish()));
        funcs.insert(JsName::new("fold_cb".to_owned()), Ok(cb_b.finish()));

        let drop_glue = DropGlueIndex::default();
        let opts = Opts::default();
        let heap = HeapPlan::default();
        let cx = ReprCx {
            opts: &opts,
            heap: &heap,
            drop_glue: &drop_glue,
        };
        let out = plan_and_commit(&table, &funcs, &live, &cx);
        out.ssa_bodies
            .get(&JsName::new("hm_new".to_owned()))
            .and_then(|f| {
                f.blocks
                    .iter()
                    .flat_map(|b| b.plain_ops.iter())
                    .find_map(|op| {
                        if let OpKind::NativeMap(m) = &op.kind {
                            Some(m.meta)
                        } else {
                            None
                        }
                    })
            })
            .expect("HostHashMap must commit and emit NativeMap op")
    };

    let ok_meta = run(Case::OptionExpectDerefAndTryFoldDeref);
    assert_eq!(ok_meta.kind(), NativeMapKind::JsMap);
    assert!(
        ok_meta.unboxed_values(),
        "interprocedural Option::expect->Deref and try_fold WrapperTuple->Deref must unlock unboxed values"
    );

    let esc_meta = run(Case::TryFoldClosureEscapesValRef);
    assert_eq!(esc_meta.kind(), NativeMapKind::JsMap);
    assert!(
        !esc_meta.unboxed_values(),
        "try_fold closure escaping &V to an external call MUST fail closed to boxed slots"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end fixture testing HashMap::retain and HashSet::retain on Tier-1 TypedArray storage"
)]
fn plan_and_commit_lowers_hashmap_and_hashset_retain_on_tier1_and_jsmap() {
    use mires_object::jir::semantic::{
        BasicBlock, BlockId, Call, Callee, DirectItemRef, LocalId, Place, SpreadArgument,
        Terminator, Unwind,
    };

    let mut interns = Interns::new();
    let unit = TypeId(1);
    let usize_ty = TypeId(2);
    let u32_ty = TypeId(3);
    let bool_ty = TypeId(4);
    let rs_ty = TypeId(5);
    let hm_ty = TypeId(6);
    let hm_mut = TypeId(7);
    let hs_ty = TypeId(8);
    let hs_mut = TypeId(9);
    let opt_u32 = TypeId(10);
    let ref_usize = TypeId(11);
    let mut_u32 = TypeId(12);
    let f_map_ty = TypeId(13);
    let f_map_mut = TypeId(14);
    let tup_map_args = TypeId(15);
    let f_set_ty = TypeId(16);
    let f_set_mut = TypeId(17);
    let tup_set_args = TypeId(18);

    let std_crate = 7u64;
    let rs_name = interns.intern_str("RandomState");
    let k0_name = interns.intern_str("k0");
    let hm_name = interns.intern_str("HashMap");
    let hs_name = interns.intern_str("HashSet");

    let p_hm_new = "std::collections::HashMap::new";
    let p_hm_ins = "std::collections::HashMap::insert";
    let p_hm_ret = "std::collections::HashMap::retain";
    let p_hs_new = "std::collections::HashSet::new";
    let p_hs_ins = "std::collections::HashSet::insert";
    let p_hs_ret = "std::collections::HashSet::retain";
    let id_hm_new = interns.intern_str(p_hm_new);
    let id_hm_ins = interns.intern_str(p_hm_ins);
    let id_hm_ret = interns.intern_str(p_hm_ret);
    let id_hs_new = interns.intern_str(p_hs_new);
    let id_hs_ins = interns.intern_str(p_hs_ins);
    let id_hs_ret = interns.intern_str(p_hs_ret);

    interns
        .types
        .insert(mk_desc(1, TypeKind::Tuple(vec![]), 0, false));
    interns.types.insert(mk_desc(
        2,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        4,
        false,
    ));
    interns.types.insert(mk_desc(
        3,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        4,
        false,
    ));
    interns.types.insert(mk_desc(4, TypeKind::Bool, 1, false));
    interns.types.insert(mk_desc(
        5,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: std_crate,
                local_hash: 5,
            },
            args: vec![],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: rs_name,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Name(k0_name),
                    ty: u32_ty,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
        },
        4,
        true,
    ));
    let hm_d = mk_desc(
        6,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: std_crate,
                local_hash: 6,
            },
            args: vec![usize_ty, u32_ty, rs_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: hm_name,
                fields: IndexVec::new(),
                meta: StructMeta {
                    boundary_kind: StructBoundaryKind::StdHashMap,
                    ..StructMeta::default()
                },
            },
        },
        16,
        true,
    );
    interns.types.insert(hm_d);
    let _ = mk_ref(&mut interns, 7, hm_ty, true);
    let hs_d = mk_desc(
        8,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: std_crate,
                local_hash: 8,
            },
            args: vec![usize_ty, rs_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: hs_name,
                fields: IndexVec::new(),
                meta: StructMeta {
                    boundary_kind: StructBoundaryKind::StdHashSet,
                    ..StructMeta::default()
                },
            },
        },
        16,
        true,
    );
    interns.types.insert(hs_d);
    let _ = mk_ref(&mut interns, 9, hs_ty, true);
    let _ = mk_option(&mut interns, 10, u32_ty);
    let _ = mk_ref(&mut interns, 11, usize_ty, false);
    let _ = mk_ref(&mut interns, 12, u32_ty, true);

    interns.types.insert(mk_desc(
        13,
        TypeKind::Closure {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 13,
            },
            upvars: vec![],
            fn_pointer_shim: None,
        },
        0,
        false,
    ));
    let _ = mk_ref(&mut interns, 14, f_map_ty, true);
    interns.types.insert(mk_desc(
        15,
        TypeKind::Tuple(vec![ref_usize, mut_u32]),
        8,
        true,
    ));
    interns.types.insert(mk_desc(
        16,
        TypeKind::Closure {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 16,
            },
            upvars: vec![],
            fn_pointer_shim: None,
        },
        0,
        false,
    ));
    let _ = mk_ref(&mut interns, 17, f_set_ty, true);
    interns
        .types
        .insert(mk_desc(18, TypeKind::Tuple(vec![ref_usize]), 4, true));

    let mk_dref = |interns: &mut Interns, name: &str, crate_id: u64, h: u64| DirectItemRef {
        item: ItemId {
            definition: DefinitionId {
                crate_id,
                local_hash: h,
            },
            instantiation: u128::from(h),
        },
        link_name: interns.intern_str(name),
    };
    let r_hm_new = mk_dref(&mut interns, "hm_new", std_crate, 981);
    let r_hm_ins = mk_dref(&mut interns, "hm_insert", std_crate, 982);
    let r_hm_ret = mk_dref(&mut interns, "hm_retain", std_crate, 983);
    let r_hs_new = mk_dref(&mut interns, "hs_new", std_crate, 984);
    let r_hs_ins = mk_dref(&mut interns, "hs_insert", std_crate, 985);
    let r_hs_ret = mk_dref(&mut interns, "hs_retain", std_crate, 986);
    let r_pred_map = mk_dref(&mut interns, "pred_map_call_mut", 1, 987);
    let r_pred_set = mk_dref(&mut interns, "pred_set_call_mut", 1, 988);

    let entry_sig = mk_sig(vec![f_map_ty, f_set_ty], unit);
    let mut eb = FuncBuilder::new(
        ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 980,
            },
            instantiation: 980,
        },
        entry_sig.clone(),
    );
    let p_fm = eb.param(f_map_ty, O);
    let p_fs = eb.param(f_set_ty, O);
    let k0 = eb.op(
        FuncBuilder::ENTRY,
        OpKind::Const(ConstTree::Scalar {
            bits: 1,
            width: IntWidth::W32,
        }),
        usize_ty,
        O,
    );
    let v0 = eb.op(
        FuncBuilder::ENTRY,
        OpKind::Const(ConstTree::Scalar {
            bits: 42,
            width: IntWidth::W32,
        }),
        u32_ty,
        O,
    );
    let hm = eb.op(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: r_hm_new.item,
                link_name: r_hm_new.link_name,
            },
            args: vec![],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        },
        hm_ty,
        O,
    );
    let hm_ref = eb.op(
        FuncBuilder::ENTRY,
        OpKind::BorrowView {
            root: Root::Value(hm),
            path: vec![],
            mutable: true,
        },
        hm_mut,
        O,
    );
    let _ = eb.op(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: r_hm_ins.item,
                link_name: r_hm_ins.link_name,
            },
            args: vec![hm_ref, k0, v0],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        },
        opt_u32,
        O,
    );
    eb.effect(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: r_hm_ret.item,
                link_name: r_hm_ret.link_name,
            },
            args: vec![hm_ref, p_fm],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        },
        O,
    );
    let hs = eb.op(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: r_hs_new.item,
                link_name: r_hs_new.link_name,
            },
            args: vec![],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        },
        hs_ty,
        O,
    );
    let hs_ref = eb.op(
        FuncBuilder::ENTRY,
        OpKind::BorrowView {
            root: Root::Value(hs),
            path: vec![],
            mutable: true,
        },
        hs_mut,
        O,
    );
    let _ = eb.op(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: r_hs_ins.item,
                link_name: r_hs_ins.link_name,
            },
            args: vec![hs_ref, k0],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        },
        bool_ty,
        O,
    );
    eb.effect(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: r_hs_ret.item,
                link_name: r_hs_ret.link_name,
            },
            args: vec![hs_ref, p_fs],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        },
        O,
    );
    eb.terminate(FuncBuilder::ENTRY, RTerm::Return(None));

    let mk_retain_item = |name: &str,
                          id_hash: u64,
                          debug_path: &str,
                          path_id: mires_object::jir::StrId,
                          sig: Signature,
                          pred_ref: DirectItemRef,
                          pred_name: &str| {
        let mut item = mk_item_with_path(
            &interns,
            ItemPathSpec {
                name,
                crate_id: std_crate,
                id_hash,
                debug_path,
                path_id,
                semantic: BodySemantic::Ordinary,
                sig: sig.clone(),
                refs: vec![pred_name],
                root: false,
            },
        );
        let item_id = ItemId {
            definition: DefinitionId {
                crate_id: std_crate,
                local_hash: id_hash,
            },
            instantiation: u128::from(id_hash),
        };
        let blocks = IndexVec::from(vec![
            BasicBlock {
                cleanup: false,
                statements: vec![],
                terminator: Terminator::Call(Call {
                    callee: Callee::Direct(pred_ref),
                    semantic: CallSemantic::Ordinary,
                    arguments: vec![],
                    destination: Place {
                        local: LocalId(0),
                        projection: vec![],
                        ty: bool_ty,
                    },
                    target: Some(BlockId(1)),
                    unwind: Unwind::Continue,
                    track_caller: CallerLocation::NotTracked,
                }),
            },
            BasicBlock {
                cleanup: false,
                statements: vec![],
                terminator: Terminator::Return,
            },
        ]);
        item.jir = crate::item::LinkJir::from_decoded(
            crate::jir::summary::ItemSummary::synthetic_available(
                JsName::from(name),
                Some(item_id),
            ),
            Body::Function(FnBody {
                item: item_id,
                locals: IndexVec::new(),
                blocks,
                semantic: BodySemantic::Ordinary,
                signature: sig,
            }),
            crate::jir::origin::OriginTable::empty(path_id),
            std::sync::Arc::new(interns.clone()),
        );
        item
    };

    let pred_map_sig = Signature {
        arguments: vec![f_map_mut, tup_map_args],
        result: bool_ty,
        abi: AbiSignature {
            parameters: 3,
            spread: Some(SpreadArgument {
                local: LocalId(2),
                arity: 2,
            }),
            caller_location: false,
            inline: InlineHint::None,
        },
    };
    let pred_set_sig = Signature {
        arguments: vec![f_set_mut, tup_set_args],
        result: bool_ty,
        abi: AbiSignature {
            parameters: 2,
            spread: Some(SpreadArgument {
                local: LocalId(2),
                arity: 1,
            }),
            caller_location: false,
            inline: InlineHint::None,
        },
    };

    let items = vec![
        mk_item(
            "entry",
            980,
            &interns,
            BodySemantic::Ordinary,
            entry_sig,
            vec![
                "hm_new",
                "hm_insert",
                "hm_retain",
                "hs_new",
                "hs_insert",
                "hs_retain",
            ],
            true,
        ),
        mk_item_with_path(
            &interns,
            ItemPathSpec {
                name: "hm_new",
                crate_id: std_crate,
                id_hash: 981,
                debug_path: p_hm_new,
                path_id: id_hm_new,
                semantic: BodySemantic::Ordinary,
                sig: mk_sig(vec![], hm_ty),
                refs: vec![],
                root: false,
            },
        ),
        mk_item_with_path(
            &interns,
            ItemPathSpec {
                name: "hm_insert",
                crate_id: std_crate,
                id_hash: 982,
                debug_path: p_hm_ins,
                path_id: id_hm_ins,
                semantic: BodySemantic::Ordinary,
                sig: mk_sig(vec![hm_mut, usize_ty, u32_ty], opt_u32),
                refs: vec![],
                root: false,
            },
        ),
        mk_retain_item(
            "hm_retain",
            983,
            p_hm_ret,
            id_hm_ret,
            mk_sig(vec![hm_mut, f_map_ty], unit),
            r_pred_map,
            "pred_map_call_mut",
        ),
        mk_item_with_path(
            &interns,
            ItemPathSpec {
                name: "hs_new",
                crate_id: std_crate,
                id_hash: 984,
                debug_path: p_hs_new,
                path_id: id_hs_new,
                semantic: BodySemantic::Ordinary,
                sig: mk_sig(vec![], hs_ty),
                refs: vec![],
                root: false,
            },
        ),
        mk_item_with_path(
            &interns,
            ItemPathSpec {
                name: "hs_insert",
                crate_id: std_crate,
                id_hash: 985,
                debug_path: p_hs_ins,
                path_id: id_hs_ins,
                semantic: BodySemantic::Ordinary,
                sig: mk_sig(vec![hs_mut, usize_ty], bool_ty),
                refs: vec![],
                root: false,
            },
        ),
        mk_retain_item(
            "hs_retain",
            986,
            p_hs_ret,
            id_hs_ret,
            mk_sig(vec![hs_mut, f_set_ty], unit),
            r_pred_set,
            "pred_set_call_mut",
        ),
        mk_item(
            "pred_map_call_mut",
            987,
            &interns,
            BodySemantic::Ordinary,
            pred_map_sig,
            vec![],
            false,
        ),
        mk_item(
            "pred_set_call_mut",
            988,
            &interns,
            BodySemantic::Ordinary,
            pred_set_sig,
            vec![],
            false,
        ),
    ];

    let mut table = BTreeMap::new();
    let mut live = BTreeSet::new();
    for it in items {
        live.insert(it.name.clone());
        table.insert(it.name.clone(), it);
    }
    let mut funcs: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::new();
    funcs.insert(JsName::new("entry".to_owned()), Ok(eb.finish()));

    let drop_glue = DropGlueIndex::default();
    let opts = Opts::for_profile(mires_object::opts::Profile::ReleaseSpeed);
    let heap = HeapPlan::default();
    let cx = ReprCx {
        opts: &opts,
        heap: &heap,
        drop_glue: &drop_glue,
    };
    let out = plan_and_commit(&table, &funcs, &live, &cx);
    assert!(
        out.has_native_map(),
        "HashMap/HashSet with retain must commit"
    );

    let hm_ret_body = out
        .bodies
        .get(&JsName::new("hm_retain".to_owned()))
        .expect("HashMap::retain must emit NativeBody");
    let hm_ret_js = mires_jsast::jsast::stmt_to_string(&mires_jsast::jsast::function(
        "f",
        hm_ret_body.parameters.clone(),
        hm_ret_body.statements.clone(),
    ));
    assert!(
        hm_ret_js.contains("pred_map_call_mut") && hm_ret_js.contains("$nm.tomb += 1"),
        "Tier-1 HashMap::retain must scan slots, call predicate, and tombstone removed entries:\n{hm_ret_js}"
    );

    let hs_ret_body = out
        .bodies
        .get(&JsName::new("hs_retain".to_owned()))
        .expect("HashSet::retain must emit NativeBody");
    let hs_ret_js = mires_jsast::jsast::stmt_to_string(&mires_jsast::jsast::function(
        "f",
        hs_ret_body.parameters.clone(),
        hs_ret_body.statements.clone(),
    ));
    assert!(
        hs_ret_js.contains("pred_set_call_mut") && hs_ret_js.contains("$nm.tomb += 1"),
        "Tier-1 HashSet::retain must scan slots, call predicate, and tombstone removed entries:\n{hs_ret_js}"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end fixture testing StdHashMap<Rc<str>, u32> with key_drop_glue on insert overwrite, remove, clear, and drop"
)]
fn plan_and_commit_lowers_rc_str_hashmap_with_key_drop_glue() {
    use mires_object::jir::semantic::DirectItemRef;

    let mut interns = Interns::new();
    let unit = TypeId(1);
    let u32_ty = TypeId(2);
    let str_ty = TypeId(3);
    let str_ref = TypeId(4);
    let rc_str = TypeId(5);
    let rc_str_mut = TypeId(6);
    let opt_u32 = TypeId(7);
    let opt_ref_u32 = TypeId(8);
    let ref_u32 = TypeId(9);
    let rs_ty = TypeId(10);
    let map_ty = TypeId(11);
    let map_ref = TypeId(12);
    let map_mut = TypeId(13);

    let std_crate = 7u64;
    let rs_name = interns.intern_str("RandomState");
    let k0_name = interns.intern_str("k0");
    let hm_name = interns.intern_str("HashMap");
    let ptr_name = interns.intern_str("ptr");
    let p_new = "std::collections::HashMap::new";
    let p_ins = "std::collections::HashMap::insert";
    let p_get = "std::collections::HashMap::get";
    let p_rem = "std::collections::HashMap::remove";
    let p_clr = "std::collections::HashMap::clear";
    let p_drp = "<std::collections::HashMap as core::ops::Drop>::drop";
    let p_dg = "core::ptr::drop_in_place";
    let id_new = interns.intern_str(p_new);
    let id_ins = interns.intern_str(p_ins);
    let id_get = interns.intern_str(p_get);
    let id_rem = interns.intern_str(p_rem);
    let id_clr = interns.intern_str(p_clr);
    let id_drp = interns.intern_str(p_drp);
    let id_dg = interns.intern_str(p_dg);

    interns
        .types
        .insert(mk_desc(1, TypeKind::Tuple(vec![]), 0, false));
    interns.types.insert(mk_desc(
        2,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        4,
        false,
    ));
    let mut s_ty = mk_desc(3, TypeKind::Str, 0, true);
    s_ty.layout = LayoutFacts::unknown(false);
    interns.types.insert(s_ty);
    let _ = mk_ref(&mut interns, 4, str_ty, false);

    let mut rc_d = mk_desc(
        5,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 5,
            },
            args: vec![str_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: mires_object::jir::StrId(0),
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Name(ptr_name),
                    ty: str_ref,
                    offset: 0,
                }]),
                meta: StructMeta {
                    candidate: StructCandidate::Rc(HeapAllocator::Global),
                    ..StructMeta::default()
                },
            },
        },
        8,
        true,
    );
    rc_d.layout = rc_d
        .layout
        .with_drop(mires_object::jir::types::DropKind::Own);
    interns.types.insert(rc_d);
    let _ = mk_ref(&mut interns, 6, rc_str, true);
    let _ = mk_option(&mut interns, 7, u32_ty);
    let _ = mk_ref(&mut interns, 9, u32_ty, false);
    let _ = mk_option(&mut interns, 8, ref_u32);

    interns.types.insert(mk_desc(
        10,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: std_crate,
                local_hash: 10,
            },
            args: vec![],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: rs_name,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Name(k0_name),
                    ty: u32_ty,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
        },
        4,
        true,
    ));
    let mut hm_d = mk_desc(
        11,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: std_crate,
                local_hash: 11,
            },
            args: vec![rc_str, u32_ty, rs_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: hm_name,
                fields: IndexVec::new(),
                meta: StructMeta {
                    boundary_kind: StructBoundaryKind::StdHashMap,
                    ..StructMeta::default()
                },
            },
        },
        16,
        true,
    );
    hm_d.layout = hm_d
        .layout
        .with_drop(mires_object::jir::types::DropKind::Own);
    interns.types.insert(hm_d);
    let _ = mk_ref(&mut interns, 12, map_ty, false);
    let _ = mk_ref(&mut interns, 13, map_ty, true);

    let mk_dref = |interns: &mut Interns, name: &str, crate_id: u64, h: u64| DirectItemRef {
        item: ItemId {
            definition: DefinitionId {
                crate_id,
                local_hash: h,
            },
            instantiation: u128::from(h),
        },
        link_name: interns.intern_str(name),
    };
    let r_new = mk_dref(&mut interns, "hm_new", std_crate, 991);
    let r_ins = mk_dref(&mut interns, "hm_insert", std_crate, 992);
    let r_get = mk_dref(&mut interns, "hm_get", std_crate, 993);
    let r_rem = mk_dref(&mut interns, "hm_remove", std_crate, 994);
    let r_clr = mk_dref(&mut interns, "hm_clear", std_crate, 995);
    let r_drp = mk_dref(&mut interns, "hm_drop", std_crate, 996);

    let entry_sig = mk_sig(vec![rc_str, str_ref], unit);
    let mut eb = FuncBuilder::new(
        ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 990,
            },
            instantiation: 990,
        },
        entry_sig.clone(),
    );
    let p_rc = eb.param(rc_str, O);
    let p_str = eb.param(str_ref, O);
    let v0 = eb.op(
        FuncBuilder::ENTRY,
        OpKind::Const(ConstTree::Scalar {
            bits: 7,
            width: IntWidth::W32,
        }),
        u32_ty,
        O,
    );
    let m = eb.op(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: r_new.item,
                link_name: r_new.link_name,
            },
            args: vec![],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        },
        map_ty,
        O,
    );
    let m_mut = eb.op(
        FuncBuilder::ENTRY,
        OpKind::BorrowView {
            root: Root::Value(m),
            path: vec![],
            mutable: true,
        },
        map_mut,
        O,
    );
    let m_ref = eb.op(
        FuncBuilder::ENTRY,
        OpKind::BorrowView {
            root: Root::Value(m),
            path: vec![],
            mutable: false,
        },
        map_ref,
        O,
    );
    let _ = eb.op(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: r_ins.item,
                link_name: r_ins.link_name,
            },
            args: vec![m_mut, p_rc, v0],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        },
        opt_u32,
        O,
    );
    let _ = eb.op(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: r_get.item,
                link_name: r_get.link_name,
            },
            args: vec![m_ref, p_str],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        },
        opt_ref_u32,
        O,
    );
    let _ = eb.op(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: r_rem.item,
                link_name: r_rem.link_name,
            },
            args: vec![m_mut, p_str],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        },
        opt_u32,
        O,
    );
    eb.effect(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: r_clr.item,
                link_name: r_clr.link_name,
            },
            args: vec![m_mut],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        },
        O,
    );
    eb.effect(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: r_drp.item,
                link_name: r_drp.link_name,
            },
            args: vec![m_mut],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        },
        O,
    );
    eb.terminate(FuncBuilder::ENTRY, RTerm::Return(None));

    let items = vec![
        mk_item(
            "entry",
            990,
            &interns,
            BodySemantic::Ordinary,
            entry_sig,
            vec![
                "hm_new",
                "hm_insert",
                "hm_get",
                "hm_remove",
                "hm_clear",
                "hm_drop",
                "rc_str_dg",
            ],
            true,
        ),
        mk_item_with_path(
            &interns,
            ItemPathSpec {
                name: "hm_new",
                crate_id: std_crate,
                id_hash: 991,
                debug_path: p_new,
                path_id: id_new,
                semantic: BodySemantic::Ordinary,
                sig: mk_sig(vec![], map_ty),
                refs: vec![],
                root: false,
            },
        ),
        mk_item_with_path(
            &interns,
            ItemPathSpec {
                name: "hm_insert",
                crate_id: std_crate,
                id_hash: 992,
                debug_path: p_ins,
                path_id: id_ins,
                semantic: BodySemantic::Ordinary,
                sig: mk_sig(vec![map_mut, rc_str, u32_ty], opt_u32),
                refs: vec![],
                root: false,
            },
        ),
        mk_item_with_path(
            &interns,
            ItemPathSpec {
                name: "hm_get",
                crate_id: std_crate,
                id_hash: 993,
                debug_path: p_get,
                path_id: id_get,
                semantic: BodySemantic::Ordinary,
                sig: mk_sig(vec![map_ref, str_ref], opt_ref_u32),
                refs: vec![],
                root: false,
            },
        ),
        mk_item_with_path(
            &interns,
            ItemPathSpec {
                name: "hm_remove",
                crate_id: std_crate,
                id_hash: 994,
                debug_path: p_rem,
                path_id: id_rem,
                semantic: BodySemantic::Ordinary,
                sig: mk_sig(vec![map_mut, str_ref], opt_u32),
                refs: vec![],
                root: false,
            },
        ),
        mk_item_with_path(
            &interns,
            ItemPathSpec {
                name: "hm_clear",
                crate_id: std_crate,
                id_hash: 995,
                debug_path: p_clr,
                path_id: id_clr,
                semantic: BodySemantic::Ordinary,
                sig: mk_sig(vec![map_mut], unit),
                refs: vec![],
                root: false,
            },
        ),
        mk_item_with_path(
            &interns,
            ItemPathSpec {
                name: "hm_drop",
                crate_id: std_crate,
                id_hash: 996,
                debug_path: p_drp,
                path_id: id_drp,
                semantic: BodySemantic::Ordinary,
                sig: mk_sig(vec![map_mut], unit),
                refs: vec![],
                root: false,
            },
        ),
        mk_item_with_path(
            &interns,
            ItemPathSpec {
                name: "rc_str_dg",
                crate_id: 2,
                id_hash: 997,
                debug_path: p_dg,
                path_id: id_dg,
                semantic: BodySemantic::DropGlue {
                    ty: rc_str,
                    loop_bound: DropGlueLoop::General,
                },
                sig: mk_sig(vec![rc_str_mut], unit),
                refs: vec![],
                root: false,
            },
        ),
    ];

    let mut table = BTreeMap::new();
    let mut live = BTreeSet::new();
    for it in items {
        live.insert(it.name.clone());
        table.insert(it.name.clone(), it);
    }
    let mut funcs: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::new();
    funcs.insert(JsName::new("entry".to_owned()), Ok(eb.finish()));

    let mut drop_glue = DropGlueIndex::default();
    drop_glue.insert(rc_str, "rc_str_dg".to_owned());
    let opts = Opts::for_profile(mires_object::opts::Profile::ReleaseSpeed);
    let heap = HeapPlan::default().with_native_rc(true);
    let cx = ReprCx {
        opts: &opts,
        heap: &heap,
        drop_glue: &drop_glue,
    };
    let out = plan_and_commit(&table, &funcs, &live, &cx);
    assert!(
        out.has_native_map(),
        "HashMap<Rc<str>, u32> with native_rc + key_drop_glue must commit"
    );
    for op_name in ["hm_insert", "hm_remove", "hm_clear", "hm_drop"] {
        let body = out
            .bodies
            .get(&JsName::new(op_name.to_owned()))
            .unwrap_or_else(|| panic!("{op_name} must emit key-dropping NativeBody"));
        let js = mires_jsast::jsast::stmt_to_string(&mires_jsast::jsast::function(
            "f",
            body.parameters.clone(),
            body.statements.clone(),
        ));
        assert!(
            js.contains("rc_str_dg"),
            "{op_name} must drop Rc<str> key via rc_str_dg:\n{js}"
        );
    }
    assert!(
        out.bodies.contains_key(&JsName::new("hm_get".to_owned()))
            || out
                .ssa_bodies
                .contains_key(&JsName::new("hm_get".to_owned())),
        "HashMap<Rc<str>, u32>::get(&str) must commit"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "synthetic JIR fixture exercising ordered Hybrid B-Tree ext ops, range, iter_mut, and post-O lock"
)]
fn hybrid_btree_map_ordered_ext_ops_commit_and_lower_cleanly() {
    let mut interns = Interns::new();
    let alloc_crate = 1u64;
    let core_crate = 9u64;
    let unit = TypeId(1);
    let u32_ty = TypeId(2);
    let map_ty = TypeId(3);
    let iter_ty = TypeId(4);
    let iter_mut_ty = TypeId(5);
    let range_ty = TypeId(6);
    let core_range_ty = TypeId(7);
    let kv_ref_pair = TypeId(8);
    let kv_mut_pair = TypeId(9);
    let kv_val_pair = TypeId(10);
    let size_hint_ty = TypeId(11);

    let bt_name = interns.intern_str("BTreeMap");
    let it_name = interns.intern_str("Iter");
    let itm_name = interns.intern_str("IterMut");
    let rng_name = interns.intern_str("Range");
    let start_f = interns.intern_str("start");
    let end_f = interns.intern_str("end");

    interns
        .types
        .insert(mk_desc(1, TypeKind::Tuple(vec![]), 0, false));
    interns.types.insert(mk_desc(
        2,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        4,
        false,
    ));
    let u32_ref = mk_ref(&mut interns, 20, u32_ty, false);
    let u32_mut = mk_ref(&mut interns, 21, u32_ty, true);
    interns
        .types
        .insert(mk_desc(8, TypeKind::Tuple(vec![u32_ref, u32_ref]), 8, true));
    interns
        .types
        .insert(mk_desc(9, TypeKind::Tuple(vec![u32_ref, u32_mut]), 8, true));
    interns
        .types
        .insert(mk_desc(10, TypeKind::Tuple(vec![u32_ty, u32_ty]), 8, true));

    let opt_u32 = mk_option(&mut interns, 30, u32_ty);
    let opt_kv_ref = mk_option(&mut interns, 31, kv_ref_pair);
    let opt_kv_mut = mk_option(&mut interns, 32, kv_mut_pair);
    let opt_kv_val = mk_option(&mut interns, 33, kv_val_pair);
    interns.types.insert(mk_desc(
        11,
        TypeKind::Tuple(vec![u32_ty, opt_u32]),
        12,
        true,
    ));

    let mut bt_d = mk_desc(
        3,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: alloc_crate,
                local_hash: 3,
            },
            args: vec![u32_ty, u32_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: bt_name,
                fields: IndexVec::new(),
                meta: StructMeta {
                    candidate: StructCandidate::BTreeMap(HeapAllocator::Global),
                    ..StructMeta::default()
                },
            },
        },
        24,
        true,
    );
    bt_d.layout = bt_d
        .layout
        .with_drop(mires_object::jir::types::DropKind::Own);
    interns.types.insert(bt_d);
    let map_ref = mk_ref(&mut interns, 22, map_ty, false);
    let map_mut = mk_ref(&mut interns, 23, map_ty, true);

    for (tid, sname) in [(4u128, it_name), (5, itm_name), (6, rng_name)] {
        interns.types.insert(mk_desc(
            tid,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: alloc_crate,
                    local_hash: tid as u64,
                },
                args: vec![u32_ty, u32_ty],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: sname,
                    fields: IndexVec::new(),
                    meta: StructMeta::default(),
                },
            },
            16,
            true,
        ));
    }
    let iter_mut_ref = mk_ref(&mut interns, 24, iter_ty, true);
    let iterm_mut_ref = mk_ref(&mut interns, 25, iter_mut_ty, true);
    let range_ref = mk_ref(&mut interns, 26, range_ty, false);
    let range_mut_ref = mk_ref(&mut interns, 27, range_ty, true);

    interns.types.insert(mk_desc(
        7,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: core_crate,
                local_hash: 7,
            },
            args: vec![u32_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: rng_name,
                fields: IndexVec::from(vec![
                    FieldDescriptor {
                        key: FieldKey::Name(start_f),
                        ty: u32_ty,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: FieldKey::Name(end_f),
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

    let p_fkv = "alloc::collections::btree::map::BTreeMap::first_key_value";
    let p_lkv = "alloc::collections::btree::map::BTreeMap::last_key_value";
    let p_pf = "alloc::collections::btree::map::BTreeMap::pop_first";
    let p_pl = "alloc::collections::btree::map::BTreeMap::pop_last";
    let p_im = "alloc::collections::btree::map::BTreeMap::iter_mut";
    let p_im_next = "<alloc::collections::btree::map::IterMut as core::iter::Iterator>::next";
    let p_rng = "alloc::collections::btree::map::BTreeMap::range";
    let p_rng_next = "<alloc::collections::btree::map::Range as core::iter::Iterator>::next";
    let p_rng_nb =
        "<alloc::collections::btree::map::Range as core::iter::DoubleEndedIterator>::next_back";
    let p_rng_sh = "<alloc::collections::btree::map::Range as core::iter::Iterator>::size_hint";
    let p_core_marker = "core::ops::range::marker";
    let ids = (
        interns.intern_str(p_fkv),
        interns.intern_str(p_lkv),
        interns.intern_str(p_pf),
        interns.intern_str(p_pl),
        interns.intern_str(p_im),
        interns.intern_str(p_im_next),
        interns.intern_str(p_rng),
        interns.intern_str(p_rng_next),
        interns.intern_str(p_rng_nb),
        interns.intern_str(p_rng_sh),
        interns.intern_str(p_core_marker),
    );

    let mk_dref =
        |int: &mut Interns, name: &str, h: u64| mires_object::jir::semantic::DirectItemRef {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: alloc_crate,
                    local_hash: h,
                },
                instantiation: u128::from(h),
            },
            link_name: int.intern_str(name),
        };
    let r_new = mk_dref(&mut interns, "bt_new", 101);
    let r_ins = mk_dref(&mut interns, "bt_insert", 102);
    let r_fkv = mk_dref(&mut interns, "bt_fkv", 103);
    let r_lkv = mk_dref(&mut interns, "bt_lkv", 104);
    let r_pf = mk_dref(&mut interns, "bt_pf", 105);
    let r_pl = mk_dref(&mut interns, "bt_pl", 106);
    let r_it = mk_dref(&mut interns, "bt_iter", 107);
    let r_itn = mk_dref(&mut interns, "bt_iter_next", 108);
    let r_itnb = mk_dref(&mut interns, "bt_iter_nb", 109);
    let r_im = mk_dref(&mut interns, "bt_iter_mut", 110);
    let r_imn = mk_dref(&mut interns, "bt_iter_mut_next", 111);
    let r_rng = mk_dref(&mut interns, "bt_range", 112);
    let r_rngn = mk_dref(&mut interns, "bt_range_next", 113);
    let r_rngnb = mk_dref(&mut interns, "bt_range_nb", 114);
    let r_rngsh = mk_dref(&mut interns, "bt_range_sh", 115);
    let r_drp = mk_dref(&mut interns, "bt_drop", 116);

    let call = |b: &mut FuncBuilder,
                r: mires_object::jir::semantic::DirectItemRef,
                args: Vec<ValueId>,
                res: TypeId,
                sem: CallSemantic| {
        b.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: r.item,
                    link_name: r.link_name,
                },
                args,
                track_caller: CallerLocation::None,
                semantic: sem,
            },
            res,
            O,
        )
    };
    let entry_sig = mk_sig(vec![u32_ty, core_range_ty], unit);
    let mut eb = FuncBuilder::new(
        ItemId {
            definition: DefinitionId {
                crate_id: 2,
                local_hash: 1,
            },
            instantiation: 1,
        },
        entry_sig.clone(),
    );
    let k_arg = eb.param(u32_ty, O);
    let r_arg = eb.param(core_range_ty, O);
    let m_val = call(
        &mut eb,
        r_new,
        vec![],
        map_ty,
        CallSemantic::Standard(StandardOperation::BTreeMapNew),
    );
    let m_mut_v = eb.op(
        FuncBuilder::ENTRY,
        OpKind::BorrowView {
            root: Root::Value(m_val),
            path: vec![],
            mutable: true,
        },
        map_mut,
        O,
    );
    let m_ref_v = eb.op(
        FuncBuilder::ENTRY,
        OpKind::BorrowView {
            root: Root::Value(m_val),
            path: vec![],
            mutable: false,
        },
        map_ref,
        O,
    );
    let _ = call(
        &mut eb,
        r_ins,
        vec![m_mut_v, k_arg, k_arg],
        opt_u32,
        CallSemantic::Standard(StandardOperation::BTreeMapInsert),
    );
    let _ = call(
        &mut eb,
        r_fkv,
        vec![m_ref_v],
        opt_kv_ref,
        CallSemantic::Ordinary,
    );
    let _ = call(
        &mut eb,
        r_lkv,
        vec![m_ref_v],
        opt_kv_ref,
        CallSemantic::Ordinary,
    );
    let _ = call(
        &mut eb,
        r_pf,
        vec![m_mut_v],
        opt_kv_val,
        CallSemantic::Ordinary,
    );
    let _ = call(
        &mut eb,
        r_pl,
        vec![m_mut_v],
        opt_kv_val,
        CallSemantic::Ordinary,
    );
    let it_v = call(
        &mut eb,
        r_it,
        vec![m_ref_v],
        iter_ty,
        CallSemantic::Standard(StandardOperation::BTreeMapIter),
    );
    let it_m = eb.op(
        FuncBuilder::ENTRY,
        OpKind::BorrowView {
            root: Root::Value(it_v),
            path: vec![],
            mutable: true,
        },
        iter_mut_ref,
        O,
    );
    let _ = call(
        &mut eb,
        r_itn,
        vec![it_m],
        opt_kv_ref,
        CallSemantic::Standard(StandardOperation::BTreeMapIterNext),
    );
    let _ = call(
        &mut eb,
        r_itnb,
        vec![it_m],
        opt_kv_ref,
        CallSemantic::Standard(StandardOperation::BTreeMapIterNextBack),
    );
    let itm_v = call(
        &mut eb,
        r_im,
        vec![m_mut_v],
        iter_mut_ty,
        CallSemantic::Ordinary,
    );
    let itm_m = eb.op(
        FuncBuilder::ENTRY,
        OpKind::BorrowView {
            root: Root::Value(itm_v),
            path: vec![],
            mutable: true,
        },
        iterm_mut_ref,
        O,
    );
    let _ = call(
        &mut eb,
        r_imn,
        vec![itm_m],
        opt_kv_mut,
        CallSemantic::Ordinary,
    );
    let rng_v = call(
        &mut eb,
        r_rng,
        vec![m_ref_v, r_arg],
        range_ty,
        CallSemantic::Ordinary,
    );
    let rng_r = eb.op(
        FuncBuilder::ENTRY,
        OpKind::BorrowView {
            root: Root::Value(rng_v),
            path: vec![],
            mutable: false,
        },
        range_ref,
        O,
    );
    let rng_m = eb.op(
        FuncBuilder::ENTRY,
        OpKind::BorrowView {
            root: Root::Value(rng_v),
            path: vec![],
            mutable: true,
        },
        range_mut_ref,
        O,
    );
    let _ = call(
        &mut eb,
        r_rngn,
        vec![rng_m],
        opt_kv_ref,
        CallSemantic::Ordinary,
    );
    let _ = call(
        &mut eb,
        r_rngnb,
        vec![rng_m],
        opt_kv_ref,
        CallSemantic::Ordinary,
    );
    let _ = call(
        &mut eb,
        r_rngsh,
        vec![rng_r],
        size_hint_ty,
        CallSemantic::Ordinary,
    );
    eb.effect(
        FuncBuilder::ENTRY,
        OpKind::Drop {
            root: Root::Value(m_val),
            path: vec![],
            glue: DropGlue::Direct(r_drp),
        },
        O,
    );
    eb.terminate(FuncBuilder::ENTRY, RTerm::Return(None));

    let mut core_marker = mk_item_with_path(
        &interns,
        ItemPathSpec {
            name: "core_marker",
            crate_id: core_crate,
            id_hash: 90,
            debug_path: p_core_marker,
            path_id: ids.10,
            semantic: BodySemantic::Ordinary,
            sig: mk_sig(vec![], unit),
            refs: vec![],
            root: false,
        },
    );
    core_marker.crate_name = "core".to_owned();

    let items = vec![
        mk_item(
            "entry",
            1,
            &interns,
            BodySemantic::Ordinary,
            entry_sig,
            vec![
                "bt_new",
                "bt_insert",
                "bt_fkv",
                "bt_lkv",
                "bt_pf",
                "bt_pl",
                "bt_iter",
                "bt_iter_next",
                "bt_iter_nb",
                "bt_iter_mut",
                "bt_iter_mut_next",
                "bt_range",
                "bt_range_next",
                "bt_range_nb",
                "bt_range_sh",
                "bt_drop",
            ],
            true,
        ),
        core_marker,
        mk_item(
            "bt_new",
            101,
            &interns,
            BodySemantic::Standard(StandardOperation::BTreeMapNew),
            mk_sig(vec![], map_ty),
            vec![],
            false,
        ),
        mk_item(
            "bt_insert",
            102,
            &interns,
            BodySemantic::Standard(StandardOperation::BTreeMapInsert),
            mk_sig(vec![map_mut, u32_ty, u32_ty], opt_u32),
            vec![],
            false,
        ),
        mk_item_with_path(
            &interns,
            ItemPathSpec {
                name: "bt_fkv",
                crate_id: alloc_crate,
                id_hash: 103,
                debug_path: p_fkv,
                path_id: ids.0,
                semantic: BodySemantic::Ordinary,
                sig: mk_sig(vec![map_ref], opt_kv_ref),
                refs: vec![],
                root: false,
            },
        ),
        mk_item_with_path(
            &interns,
            ItemPathSpec {
                name: "bt_lkv",
                crate_id: alloc_crate,
                id_hash: 104,
                debug_path: p_lkv,
                path_id: ids.1,
                semantic: BodySemantic::Ordinary,
                sig: mk_sig(vec![map_ref], opt_kv_ref),
                refs: vec![],
                root: false,
            },
        ),
        mk_item_with_path(
            &interns,
            ItemPathSpec {
                name: "bt_pf",
                crate_id: alloc_crate,
                id_hash: 105,
                debug_path: p_pf,
                path_id: ids.2,
                semantic: BodySemantic::Ordinary,
                sig: mk_sig(vec![map_mut], opt_kv_val),
                refs: vec![],
                root: false,
            },
        ),
        mk_item_with_path(
            &interns,
            ItemPathSpec {
                name: "bt_pl",
                crate_id: alloc_crate,
                id_hash: 106,
                debug_path: p_pl,
                path_id: ids.3,
                semantic: BodySemantic::Ordinary,
                sig: mk_sig(vec![map_mut], opt_kv_val),
                refs: vec![],
                root: false,
            },
        ),
        mk_item(
            "bt_iter",
            107,
            &interns,
            BodySemantic::Standard(StandardOperation::BTreeMapIter),
            mk_sig(vec![map_ref], iter_ty),
            vec![],
            false,
        ),
        mk_item(
            "bt_iter_next",
            108,
            &interns,
            BodySemantic::Standard(StandardOperation::BTreeMapIterNext),
            mk_sig(vec![iter_mut_ref], opt_kv_ref),
            vec![],
            false,
        ),
        mk_item(
            "bt_iter_nb",
            109,
            &interns,
            BodySemantic::Standard(StandardOperation::BTreeMapIterNextBack),
            mk_sig(vec![iter_mut_ref], opt_kv_ref),
            vec![],
            false,
        ),
        mk_item_with_path(
            &interns,
            ItemPathSpec {
                name: "bt_iter_mut",
                crate_id: alloc_crate,
                id_hash: 110,
                debug_path: p_im,
                path_id: ids.4,
                semantic: BodySemantic::Ordinary,
                sig: mk_sig(vec![map_mut], iter_mut_ty),
                refs: vec![],
                root: false,
            },
        ),
        mk_item_with_path(
            &interns,
            ItemPathSpec {
                name: "bt_iter_mut_next",
                crate_id: alloc_crate,
                id_hash: 111,
                debug_path: p_im_next,
                path_id: ids.5,
                semantic: BodySemantic::Ordinary,
                sig: mk_sig(vec![iterm_mut_ref], opt_kv_mut),
                refs: vec![],
                root: false,
            },
        ),
        mk_item_with_path(
            &interns,
            ItemPathSpec {
                name: "bt_range",
                crate_id: alloc_crate,
                id_hash: 112,
                debug_path: p_rng,
                path_id: ids.6,
                semantic: BodySemantic::Ordinary,
                sig: mk_sig(vec![map_ref, core_range_ty], range_ty),
                refs: vec![],
                root: false,
            },
        ),
        mk_item_with_path(
            &interns,
            ItemPathSpec {
                name: "bt_range_next",
                crate_id: alloc_crate,
                id_hash: 113,
                debug_path: p_rng_next,
                path_id: ids.7,
                semantic: BodySemantic::Ordinary,
                sig: mk_sig(vec![range_mut_ref], opt_kv_ref),
                refs: vec![],
                root: false,
            },
        ),
        mk_item_with_path(
            &interns,
            ItemPathSpec {
                name: "bt_range_nb",
                crate_id: alloc_crate,
                id_hash: 114,
                debug_path: p_rng_nb,
                path_id: ids.8,
                semantic: BodySemantic::Ordinary,
                sig: mk_sig(vec![range_mut_ref], opt_kv_ref),
                refs: vec![],
                root: false,
            },
        ),
        mk_item_with_path(
            &interns,
            ItemPathSpec {
                name: "bt_range_sh",
                crate_id: alloc_crate,
                id_hash: 115,
                debug_path: p_rng_sh,
                path_id: ids.9,
                semantic: BodySemantic::Ordinary,
                sig: mk_sig(vec![range_ref], size_hint_ty),
                refs: vec![],
                root: false,
            },
        ),
        mk_item(
            "bt_drop",
            116,
            &interns,
            BodySemantic::DropGlue {
                ty: map_ty,
                loop_bound: DropGlueLoop::General,
            },
            mk_sig(vec![map_mut], unit),
            vec![],
            false,
        ),
    ];

    let mut table = BTreeMap::new();
    let mut live = BTreeSet::new();
    for it in items {
        live.insert(it.name.clone());
        table.insert(it.name.clone(), it);
    }
    let mut funcs: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::new();
    funcs.insert(JsName::new("entry".to_owned()), Ok(eb.finish()));

    let drop_glue = DropGlueIndex::default();
    let opts = Opts::for_profile(mires_object::opts::Profile::ReleaseSpeed);
    let heap = HeapPlan::default();
    let cx = ReprCx {
        opts: &opts,
        heap: &heap,
        drop_glue: &drop_glue,
    };
    let out = plan_and_commit(&table, &funcs, &live, &cx);
    assert!(
        out.committed_hybrid_btrees.contains(&map_ty),
        "ordered BTreeMap with pop_first/pop_last/iter_mut/range must commit as Hybrid B-Tree: {:?}",
        out.block.decisions
    );
    assert!(
        out.ssa_bodies.is_empty(),
        "Hybrid B-Tree must not emit unordered JsMap SSA ops"
    );
    let check_js = |name: &str, needle: &str| {
        let body = out
            .bodies
            .get(&JsName::new(name.to_owned()))
            .unwrap_or_else(|| panic!("missing Hybrid B-Tree body for {name}"));
        let js = mires_jsast::jsast::stmt_to_string(&mires_jsast::jsast::function(
            name,
            body.parameters.clone(),
            body.statements.clone(),
        ));
        assert!(
            js.contains(needle) && !js.contains("Array.from") && !js.contains(".sort("),
            "expected `{needle}` (no Map+sort) in {name}:\n{js}"
        );
    };
    check_js("bt_new", "__rt.bt_new(false)");
    check_js("bt_insert", "__rt.bt_set(");
    check_js("bt_fkv", "__rt.bt_first(");
    check_js("bt_lkv", "__rt.bt_last(");
    check_js("bt_pf", "__rt.bt_pop_first(");
    check_js("bt_pl", "__rt.bt_pop_last(");
    check_js("bt_iter", "__rt.bt_iter(");
    check_js("bt_iter_next", "__rt.bt_next(");
    check_js("bt_iter_nb", "__rt.bt_next_back(");
    check_js("bt_iter_mut", "__rt.bt_iter(");
    check_js("bt_iter_mut_next", "__rt.bt_next(");
    check_js("bt_range", "__rt.bt_range(");
    check_js("bt_range_next", "__rt.bt_next(");
    check_js("bt_range_nb", "__rt.bt_next_back(");
    check_js("bt_range_sh", ".rem");
    assert!(out.noop_drop_glues.contains("bt_drop"));

    let post_o = plan_and_commit_post_o(&table, &funcs, &live, &cx, &out);
    assert!(post_o.committed_hybrid_btrees.contains(&map_ty));
    assert!(out.is_compatible_post_o_upgrade(&post_o));
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "synthetic JIR fixture verifying Hybrid B-Tree droppable values and post-rcfree drop refinement"
)]
fn hybrid_btree_map_droppable_value_and_rcfree_refinement_commit() {
    let mut interns = Interns::new();
    let alloc_crate = 1u64;
    let unit = TypeId(1);
    let u32_ty = TypeId(2);
    let drop_val_ty = TypeId(3);
    let map_ty = TypeId(4);
    let rc_ty = TypeId(5);
    let rc_map_ty = TypeId(6);

    let bt_name = interns.intern_str("BTreeMap");
    let dv_name = interns.intern_str("DropVal");
    let p_def = "<alloc::collections::btree::map::BTreeMap as core::default::Default>::default";
    let id_def = interns.intern_str(p_def);

    interns
        .types
        .insert(mk_desc(1, TypeKind::Tuple(vec![]), 0, false));
    interns.types.insert(mk_desc(
        2,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        4,
        false,
    ));
    let mut dv_d = mk_desc(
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
                name: dv_name,
                fields: IndexVec::new(),
                meta: StructMeta::default(),
            },
        },
        8,
        true,
    );
    dv_d.layout = dv_d
        .layout
        .with_drop(mires_object::jir::types::DropKind::Own);
    interns.types.insert(dv_d);

    let mut rc_d = mk_desc(
        5,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: alloc_crate,
                local_hash: 5,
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
        8,
        true,
    );
    rc_d.layout = rc_d
        .layout
        .with_drop(mires_object::jir::types::DropKind::Own);
    interns.types.insert(rc_d);

    for (tid, v_ty) in [(4u128, drop_val_ty), (6u128, rc_ty)] {
        let mut bt_d = mk_desc(
            tid,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: alloc_crate,
                    local_hash: tid as u64,
                },
                args: vec![u32_ty, v_ty],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: bt_name,
                    fields: IndexVec::new(),
                    meta: StructMeta {
                        candidate: StructCandidate::BTreeMap(HeapAllocator::Global),
                        ..StructMeta::default()
                    },
                },
            },
            24,
            true,
        );
        bt_d.layout = bt_d
            .layout
            .with_drop(mires_object::jir::types::DropKind::Own);
        interns.types.insert(bt_d);
    }

    let dv_mut = mk_ref(&mut interns, 20, drop_val_ty, true);
    let rc_mut = mk_ref(&mut interns, 21, rc_ty, true);
    let map_mut = mk_ref(&mut interns, 22, map_ty, true);
    let rc_map_mut = mk_ref(&mut interns, 23, rc_map_ty, true);
    let opt_dv = mk_option(&mut interns, 30, drop_val_ty);
    let opt_rc = mk_option(&mut interns, 31, rc_ty);

    let mk_dref =
        |int: &mut Interns, name: &str, h: u64| mires_object::jir::semantic::DirectItemRef {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: alloc_crate,
                    local_hash: h,
                },
                instantiation: u128::from(h),
            },
            link_name: int.intern_str(name),
        };
    let r_def1 = mk_dref(&mut interns, "bt_def1", 201);
    let r_ins1 = mk_dref(&mut interns, "bt_ins1", 202);
    let r_drp1 = mk_dref(&mut interns, "bt_drp1", 203);
    let r_rc_new = mk_dref(&mut interns, "rc_new", 204);
    let r_def2 = mk_dref(&mut interns, "bt_def2", 205);
    let r_ins2 = mk_dref(&mut interns, "bt_ins2", 206);
    let r_drp2 = mk_dref(&mut interns, "bt_drp2", 207);

    let entry_sig = mk_sig(vec![u32_ty, drop_val_ty], unit);
    let mut eb = FuncBuilder::new(
        ItemId {
            definition: DefinitionId {
                crate_id: 2,
                local_hash: 1,
            },
            instantiation: 1,
        },
        entry_sig.clone(),
    );
    let k_arg = eb.param(u32_ty, O);
    let dv_arg = eb.param(drop_val_ty, O);
    let m1 = eb.op(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: r_def1.item,
                link_name: r_def1.link_name,
            },
            args: vec![],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        },
        map_ty,
        O,
    );
    let m1_m = eb.op(
        FuncBuilder::ENTRY,
        OpKind::BorrowView {
            root: Root::Value(m1),
            path: vec![],
            mutable: true,
        },
        map_mut,
        O,
    );
    let _ = eb.op(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: r_ins1.item,
                link_name: r_ins1.link_name,
            },
            args: vec![m1_m, k_arg, dv_arg],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Standard(StandardOperation::BTreeMapInsert),
        },
        opt_dv,
        O,
    );
    eb.effect(
        FuncBuilder::ENTRY,
        OpKind::Drop {
            root: Root::Value(m1),
            path: vec![],
            glue: DropGlue::Direct(r_drp1),
        },
        O,
    );
    let rc_v = eb.op(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: r_rc_new.item,
                link_name: r_rc_new.link_name,
            },
            args: vec![k_arg],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Standard(StandardOperation::RcNew),
        },
        rc_ty,
        O,
    );
    let m2 = eb.op(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: r_def2.item,
                link_name: r_def2.link_name,
            },
            args: vec![],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        },
        rc_map_ty,
        O,
    );
    let m2_m = eb.op(
        FuncBuilder::ENTRY,
        OpKind::BorrowView {
            root: Root::Value(m2),
            path: vec![],
            mutable: true,
        },
        rc_map_mut,
        O,
    );
    let _ = eb.op(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: r_ins2.item,
                link_name: r_ins2.link_name,
            },
            args: vec![m2_m, k_arg, rc_v],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Standard(StandardOperation::BTreeMapInsert),
        },
        opt_rc,
        O,
    );
    eb.effect(
        FuncBuilder::ENTRY,
        OpKind::Drop {
            root: Root::Value(m2),
            path: vec![],
            glue: DropGlue::Direct(r_drp2),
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
                "bt_def1", "bt_ins1", "bt_drp1", "dv_dg", "rc_new", "rc_dg", "bt_def2", "bt_ins2",
                "bt_drp2",
            ],
            true,
        ),
        mk_item_with_path(
            &interns,
            ItemPathSpec {
                name: "bt_def1",
                crate_id: alloc_crate,
                id_hash: 201,
                debug_path: p_def,
                path_id: id_def,
                semantic: BodySemantic::Ordinary,
                sig: mk_sig(vec![], map_ty),
                refs: vec![],
                root: false,
            },
        ),
        mk_item(
            "bt_ins1",
            202,
            &interns,
            BodySemantic::Standard(StandardOperation::BTreeMapInsert),
            mk_sig(vec![map_mut, u32_ty, drop_val_ty], opt_dv),
            vec![],
            false,
        ),
        mk_item(
            "bt_drp1",
            203,
            &interns,
            BodySemantic::DropGlue {
                ty: map_ty,
                loop_bound: DropGlueLoop::General,
            },
            mk_sig(vec![map_mut], unit),
            vec!["dv_dg"],
            false,
        ),
        mk_item(
            "dv_dg",
            210,
            &interns,
            BodySemantic::DropGlue {
                ty: drop_val_ty,
                loop_bound: DropGlueLoop::General,
            },
            mk_sig(vec![dv_mut], unit),
            vec![],
            false,
        ),
        mk_item(
            "rc_new",
            204,
            &interns,
            BodySemantic::Standard(StandardOperation::RcNew),
            mk_sig(vec![u32_ty], rc_ty),
            vec![],
            false,
        ),
        mk_item(
            "rc_dg",
            211,
            &interns,
            BodySemantic::DropGlue {
                ty: rc_ty,
                loop_bound: DropGlueLoop::General,
            },
            mk_sig(vec![rc_mut], unit),
            vec![],
            false,
        ),
        mk_item_with_path(
            &interns,
            ItemPathSpec {
                name: "bt_def2",
                crate_id: alloc_crate,
                id_hash: 205,
                debug_path: p_def,
                path_id: id_def,
                semantic: BodySemantic::Ordinary,
                sig: mk_sig(vec![], rc_map_ty),
                refs: vec![],
                root: false,
            },
        ),
        mk_item(
            "bt_ins2",
            206,
            &interns,
            BodySemantic::Standard(StandardOperation::BTreeMapInsert),
            mk_sig(vec![rc_map_mut, u32_ty, rc_ty], opt_rc),
            vec![],
            false,
        ),
        mk_item(
            "bt_drp2",
            207,
            &interns,
            BodySemantic::DropGlue {
                ty: rc_map_ty,
                loop_bound: DropGlueLoop::General,
            },
            mk_sig(vec![rc_map_mut], unit),
            vec!["rc_dg"],
            false,
        ),
    ];

    let mut table = BTreeMap::new();
    let mut live = BTreeSet::new();
    for it in items {
        live.insert(it.name.clone());
        table.insert(it.name.clone(), it);
    }
    let mut funcs: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::new();
    funcs.insert(JsName::new("entry".to_owned()), Ok(eb.finish()));

    let mut drop_glue = DropGlueIndex::default();
    drop_glue.insert(drop_val_ty, "dv_dg".to_owned());
    drop_glue.insert(rc_ty, "rc_dg".to_owned());
    let opts = Opts::for_profile(mires_object::opts::Profile::ReleaseSpeed);
    let heap = HeapPlan::default();
    let cx = ReprCx {
        opts: &opts,
        heap: &heap,
        drop_glue: &drop_glue,
    };
    let out = plan_and_commit(&table, &funcs, &live, &cx);
    assert!(
        out.committed_hybrid_btrees.contains(&map_ty),
        "BTreeMap<u32, DropVal> must commit as Hybrid B-Tree: {:?}",
        out.block.decisions
    );
    assert!(
        out.committed_hybrid_btrees.contains(&rc_map_ty),
        "BTreeMap<u32, Rc<u32>> must commit as Hybrid B-Tree: {:?}",
        out.block.decisions
    );

    let drp1 = &out.bodies[&JsName::new("bt_drp1".to_owned())];
    let drp1_js = mires_jsast::jsast::stmt_to_string(&mires_jsast::jsast::function(
        "bt_drp1",
        drp1.parameters.clone(),
        drp1.statements.clone(),
    ));
    assert!(
        drp1_js.contains("__rt.bt_clear(") && drp1_js.contains("dv_dg("),
        "BTreeMap<u32, DropVal> drop must drain in sorted order via __rt.bt_clear + dv_dg:\n{drp1_js}"
    );
    assert!(!out.noop_drop_glues.contains("bt_drp1"));

    assert!(
        out.committed_rcfree_types.contains(&rc_ty),
        "Rc<u32> must commit to rcfree"
    );
    let drp2 = &out.bodies[&JsName::new("bt_drp2".to_owned())];
    let drp2_js = mires_jsast::jsast::stmt_to_string(&mires_jsast::jsast::function(
        "bt_drp2",
        drp2.parameters.clone(),
        drp2.statements.clone(),
    ));
    assert!(
        !drp2_js.contains("rc_dg") && !drp2_js.contains("bt_clear"),
        "BTreeMap<u32, Rc<u32>> drop must refine to no-op after rcfree:\n{drp2_js}"
    );
    assert!(out.noop_drop_glues.contains("bt_drp2"));
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "synthetic JIR fixture verifying BTreeSet ZST-value set mode and ordered iterators"
)]
fn hybrid_btree_set_zst_value_uses_set_mode_and_supports_ordered_ops() {
    let mut interns = Interns::new();
    let alloc_crate = 1u64;
    let unit = TypeId(1);
    let u32_ty = TypeId(2);
    let zst_val_ty = TypeId(3);
    let map_ty = TypeId(4);
    let keys_ty = TypeId(5);
    let into_keys_ty = TypeId(6);

    let bt_name = interns.intern_str("BTreeMap");
    let zst_name = interns.intern_str("SetValZST");
    let keys_name = interns.intern_str("Keys");
    let ik_name = interns.intern_str("IntoKeys");

    interns
        .types
        .insert(mk_desc(1, TypeKind::Tuple(vec![]), 0, false));
    interns.types.insert(mk_desc(
        2,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        4,
        false,
    ));
    interns.types.insert(mk_desc(
        3,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: alloc_crate,
                local_hash: 3,
            },
            args: vec![],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: zst_name,
                fields: IndexVec::new(),
                meta: StructMeta::default(),
            },
        },
        0,
        false,
    ));
    let mut bt_d = mk_desc(
        4,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: alloc_crate,
                local_hash: 4,
            },
            args: vec![u32_ty, zst_val_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: bt_name,
                fields: IndexVec::new(),
                meta: StructMeta {
                    candidate: StructCandidate::BTreeMap(HeapAllocator::Global),
                    ..StructMeta::default()
                },
            },
        },
        24,
        true,
    );
    bt_d.layout = bt_d
        .layout
        .with_drop(mires_object::jir::types::DropKind::Own);
    interns.types.insert(bt_d);
    for (tid, sname) in [(5u128, keys_name), (6u128, ik_name)] {
        interns.types.insert(mk_desc(
            tid,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: alloc_crate,
                    local_hash: tid as u64,
                },
                args: vec![u32_ty, zst_val_ty],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: sname,
                    fields: IndexVec::new(),
                    meta: StructMeta::default(),
                },
            },
            16,
            true,
        ));
    }

    let u32_ref = mk_ref(&mut interns, 20, u32_ty, false);
    let map_ref = mk_ref(&mut interns, 21, map_ty, false);
    let map_mut = mk_ref(&mut interns, 22, map_ty, true);
    let keys_mut = mk_ref(&mut interns, 23, keys_ty, true);
    let ik_mut = mk_ref(&mut interns, 24, into_keys_ty, true);
    let kv_val_pair = TypeId(25);
    interns.types.insert(mk_desc(
        25,
        TypeKind::Tuple(vec![u32_ty, zst_val_ty]),
        4,
        true,
    ));
    let opt_zst = mk_option(&mut interns, 30, zst_val_ty);
    let opt_u32_ref = mk_option(&mut interns, 31, u32_ref);
    let opt_u32 = mk_option(&mut interns, 32, u32_ty);
    let opt_kv_val = mk_option(&mut interns, 33, kv_val_pair);

    let p_pf = "alloc::collections::btree::map::BTreeMap::pop_first";
    let p_ik = "alloc::collections::btree::map::BTreeMap::into_keys";
    let p_ik_next = "<alloc::collections::btree::map::IntoKeys as core::iter::Iterator>::next";
    let id_pf = interns.intern_str(p_pf);
    let id_ik = interns.intern_str(p_ik);
    let id_ik_next = interns.intern_str(p_ik_next);

    let mk_dref =
        |int: &mut Interns, name: &str, h: u64| mires_object::jir::semantic::DirectItemRef {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: alloc_crate,
                    local_hash: h,
                },
                instantiation: u128::from(h),
            },
            link_name: int.intern_str(name),
        };
    let r_new = mk_dref(&mut interns, "bs_new", 301);
    let r_ins = mk_dref(&mut interns, "bs_ins", 302);
    let r_pf = mk_dref(&mut interns, "bs_pf", 303);
    let r_ks = mk_dref(&mut interns, "bs_keys", 304);
    let r_kn = mk_dref(&mut interns, "bs_keys_next", 305);
    let r_ik = mk_dref(&mut interns, "bs_ik", 306);
    let r_ikn = mk_dref(&mut interns, "bs_ik_next", 307);

    let entry_sig = mk_sig(vec![u32_ty, zst_val_ty], unit);
    let mut eb = FuncBuilder::new(
        ItemId {
            definition: DefinitionId {
                crate_id: 2,
                local_hash: 1,
            },
            instantiation: 1,
        },
        entry_sig.clone(),
    );
    let k_arg = eb.param(u32_ty, O);
    let z_arg = eb.param(zst_val_ty, O);
    let m = eb.op(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: r_new.item,
                link_name: r_new.link_name,
            },
            args: vec![],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Standard(StandardOperation::BTreeMapNew),
        },
        map_ty,
        O,
    );
    let m_m = eb.op(
        FuncBuilder::ENTRY,
        OpKind::BorrowView {
            root: Root::Value(m),
            path: vec![],
            mutable: true,
        },
        map_mut,
        O,
    );
    let m_r = eb.op(
        FuncBuilder::ENTRY,
        OpKind::BorrowView {
            root: Root::Value(m),
            path: vec![],
            mutable: false,
        },
        map_ref,
        O,
    );
    let _ = eb.op(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: r_ins.item,
                link_name: r_ins.link_name,
            },
            args: vec![m_m, k_arg, z_arg],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Standard(StandardOperation::BTreeMapInsert),
        },
        opt_zst,
        O,
    );
    let _ = eb.op(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: r_pf.item,
                link_name: r_pf.link_name,
            },
            args: vec![m_m],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        },
        opt_kv_val,
        O,
    );
    let ks = eb.op(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: r_ks.item,
                link_name: r_ks.link_name,
            },
            args: vec![m_r],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Standard(StandardOperation::BTreeMapKeys),
        },
        keys_ty,
        O,
    );
    let ks_m = eb.op(
        FuncBuilder::ENTRY,
        OpKind::BorrowView {
            root: Root::Value(ks),
            path: vec![],
            mutable: true,
        },
        keys_mut,
        O,
    );
    let _ = eb.op(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: r_kn.item,
                link_name: r_kn.link_name,
            },
            args: vec![ks_m],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Standard(StandardOperation::BTreeMapKeysNext),
        },
        opt_u32_ref,
        O,
    );
    let ik = eb.op(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: r_ik.item,
                link_name: r_ik.link_name,
            },
            args: vec![m],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        },
        into_keys_ty,
        O,
    );
    let ik_m = eb.op(
        FuncBuilder::ENTRY,
        OpKind::BorrowView {
            root: Root::Value(ik),
            path: vec![],
            mutable: true,
        },
        ik_mut,
        O,
    );
    let _ = eb.op(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: r_ikn.item,
                link_name: r_ikn.link_name,
            },
            args: vec![ik_m],
            track_caller: CallerLocation::None,
            semantic: CallSemantic::Ordinary,
        },
        opt_u32,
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
                "bs_new",
                "bs_ins",
                "bs_pf",
                "bs_keys",
                "bs_keys_next",
                "bs_ik",
                "bs_ik_next",
            ],
            true,
        ),
        mk_item(
            "bs_new",
            301,
            &interns,
            BodySemantic::Standard(StandardOperation::BTreeMapNew),
            mk_sig(vec![], map_ty),
            vec![],
            false,
        ),
        mk_item(
            "bs_ins",
            302,
            &interns,
            BodySemantic::Standard(StandardOperation::BTreeMapInsert),
            mk_sig(vec![map_mut, u32_ty, zst_val_ty], opt_zst),
            vec![],
            false,
        ),
        mk_item_with_path(
            &interns,
            ItemPathSpec {
                name: "bs_pf",
                crate_id: alloc_crate,
                id_hash: 303,
                debug_path: p_pf,
                path_id: id_pf,
                semantic: BodySemantic::Ordinary,
                sig: mk_sig(vec![map_mut], opt_kv_val),
                refs: vec![],
                root: false,
            },
        ),
        mk_item(
            "bs_keys",
            304,
            &interns,
            BodySemantic::Standard(StandardOperation::BTreeMapKeys),
            mk_sig(vec![map_ref], keys_ty),
            vec![],
            false,
        ),
        mk_item(
            "bs_keys_next",
            305,
            &interns,
            BodySemantic::Standard(StandardOperation::BTreeMapKeysNext),
            mk_sig(vec![keys_mut], opt_u32_ref),
            vec![],
            false,
        ),
        mk_item_with_path(
            &interns,
            ItemPathSpec {
                name: "bs_ik",
                crate_id: alloc_crate,
                id_hash: 306,
                debug_path: p_ik,
                path_id: id_ik,
                semantic: BodySemantic::Ordinary,
                sig: mk_sig(vec![map_ty], into_keys_ty),
                refs: vec![],
                root: false,
            },
        ),
        mk_item_with_path(
            &interns,
            ItemPathSpec {
                name: "bs_ik_next",
                crate_id: alloc_crate,
                id_hash: 307,
                debug_path: p_ik_next,
                path_id: id_ik_next,
                semantic: BodySemantic::Ordinary,
                sig: mk_sig(vec![ik_mut], opt_u32),
                refs: vec![],
                root: false,
            },
        ),
    ];

    let mut table = BTreeMap::new();
    let mut live = BTreeSet::new();
    for it in items {
        live.insert(it.name.clone());
        table.insert(it.name.clone(), it);
    }
    let mut funcs: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::new();
    funcs.insert(JsName::new("entry".to_owned()), Ok(eb.finish()));

    let drop_glue = DropGlueIndex::default();
    let opts = Opts::for_profile(mires_object::opts::Profile::ReleaseSpeed);
    let heap = HeapPlan::default();
    let cx = ReprCx {
        opts: &opts,
        heap: &heap,
        drop_glue: &drop_glue,
    };
    let out = plan_and_commit(&table, &funcs, &live, &cx);
    assert!(
        out.committed_hybrid_btrees.contains(&map_ty),
        "BTreeSet backing BTreeMap<u32, SetValZST> must commit as Hybrid B-Tree: {:?}",
        out.block.decisions
    );
    let new_body = &out.bodies[&JsName::new("bs_new".to_owned())];
    let new_js = mires_jsast::jsast::stmt_to_string(&mires_jsast::jsast::function(
        "bs_new",
        new_body.parameters.clone(),
        new_body.statements.clone(),
    ));
    assert!(
        new_js.contains("__rt.bt_new(true)"),
        "BTreeSet backing BTreeMap<u32, SetValZST> must construct set-mode B-Tree (`v: null`):\n{new_js}"
    );
    for (op_name, needle) in [
        ("bs_ins", "__rt.bt_set("),
        ("bs_pf", "__rt.bt_pop_first("),
        ("bs_keys", "__rt.bt_iter("),
        ("bs_keys_next", "__rt.bt_next("),
        ("bs_ik", "__rt.bt_iter("),
        ("bs_ik_next", "__rt.bt_next("),
    ] {
        let body = &out.bodies[&JsName::new(op_name.to_owned())];
        let js = mires_jsast::jsast::stmt_to_string(&mires_jsast::jsast::function(
            op_name,
            body.parameters.clone(),
            body.statements.clone(),
        ));
        assert!(
            js.contains(needle),
            "expected `{needle}` in BTreeSet op {op_name}:\n{js}"
        );
    }
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "covers HostHashMap<u32, Rc<Element>>::clone CallFn, NativeRc fallback, rcfree refinement, and fail-closed unknown V: Clone"
)]
fn host_hashmap_clone_rc_value_and_rcfree_refinement_and_fail_closed() {
    use mires_object::jir::semantic::{BasicBlock, BlockId, Call, LocalId, Place, Unwind};
    use mires_object::jir::types::EnumTagLayout;

    #[derive(Clone, Copy, Debug, Eq, PartialEq)]
    enum Mode {
        LiveRcCloneCallFn,
        InlinedNativeRcFallback,
        UnresolvableCustomStructFailClosed,
    }

    let run = |mode: Mode| -> ReprOutcome {
        let mut interns = Interns::new();
        let host_crate = 20u64;
        let alloc_crate = 3u64;
        let s_host_hm = interns.intern_str("HashMap");
        let s_rc = interns.intern_str("Rc");
        let s_elem = interns.intern_str("Element");
        let s_ptr = interns.intern_str("ptr");
        let s_fx = interns.intern_str("x");
        let s_hm_new = interns.intern_str("mires_rt::HashMap::new");
        let s_hm_clone = interns.intern_str("<mires_rt::HashMap as core::clone::Clone>::clone");
        let s_rc_clone = interns.intern_str("<alloc::rc::Rc as core::clone::Clone>::clone");
        let l_hm_new = interns.intern_str("hm_new");
        let l_hm_clone = interns.intern_str("hm_clone");
        let l_rc_clone = interns.intern_str("rc_clone");

        let unit = TypeId(1);
        let u32_ty = TypeId(2);
        let elem_ty = TypeId(3);
        let ptr_elem = TypeId(4);
        let rc_ty = TypeId(5);
        let ref_rc = TypeId(6);
        let val_ty = if mode == Mode::UnresolvableCustomStructFailClosed {
            elem_ty
        } else {
            rc_ty
        };
        let hm_ty = TypeId(7);
        let ref_hm = TypeId(8);

        interns
            .types
            .insert(mk_desc(1, TypeKind::Tuple(Vec::new()), 0, false));
        interns.types.insert(mk_desc(
            2,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            4,
            false,
        ));
        let mut elem_d = mk_desc(
            3,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 3,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_elem,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_fx),
                        ty: u32_ty,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            4,
            true,
        );
        let _ = EnumTagLayout::None;
        interns.types.insert(elem_d.clone());
        elem_d.layout = LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap());
        interns.types.insert(mk_desc(
            4,
            TypeKind::RawPointer {
                pointee: elem_ty,
                mutable: false,
            },
            4,
            false,
        ));
        let mut rc_d = mk_desc(
            5,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: alloc_crate,
                    local_hash: 5,
                },
                args: vec![elem_ty],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_rc,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_ptr),
                        ty: ptr_elem,
                        offset: 0,
                    }]),
                    meta: StructMeta {
                        candidate: StructCandidate::Rc(HeapAllocator::Global),
                        ..StructMeta::default()
                    },
                },
            },
            4,
            true,
        );
        rc_d.layout = rc_d
            .layout
            .with_drop(mires_object::jir::types::DropKind::Own);
        interns.types.insert(rc_d);
        interns.types.insert(mk_desc(
            6,
            TypeKind::Reference {
                pointee: rc_ty,
                mutable: false,
            },
            4,
            false,
        ));
        interns.types.insert(mk_desc(
            7,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: host_crate,
                    local_hash: 7,
                },
                args: vec![u32_ty, val_ty],
                abi: NominalAbi::Transparent,
                boundary: PinnedBoundary::Host,
                kind: AdtKind::Struct {
                    name: s_host_hm,
                    fields: IndexVec::new(),
                    meta: StructMeta {
                        boundary_kind: StructBoundaryKind::HostHashMap,
                        ..StructMeta::default()
                    },
                },
            },
            8,
            true,
        ));
        interns.types.insert(mk_desc(
            8,
            TypeKind::Reference {
                pointee: hm_ty,
                mutable: false,
            },
            4,
            false,
        ));

        let id_new = ItemId {
            definition: DefinitionId {
                crate_id: host_crate,
                local_hash: 101,
            },
            instantiation: 101,
        };
        let id_clone = ItemId {
            definition: DefinitionId {
                crate_id: host_crate,
                local_hash: 102,
            },
            instantiation: 102,
        };
        let id_rc_clone = ItemId {
            definition: DefinitionId {
                crate_id: alloc_crate,
                local_hash: 103,
            },
            instantiation: 103,
        };
        let id_entry = ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 100,
            },
            instantiation: 100,
        };

        let mut eb = FuncBuilder::new(id_entry, mk_sig(vec![], unit));
        let m = eb.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: id_new,
                    link_name: l_hm_new,
                },
                args: vec![],
                semantic: CallSemantic::Ordinary,
                track_caller: CallerLocation::NotTracked,
            },
            hm_ty,
            O,
        );
        let rm = eb.op(
            FuncBuilder::ENTRY,
            OpKind::BorrowView {
                root: Root::Value(m),
                path: vec![],
                mutable: false,
            },
            ref_hm,
            O,
        );
        let _cloned = eb.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: id_clone,
                    link_name: l_hm_clone,
                },
                args: vec![rm],
                semantic: CallSemantic::Ordinary,
                track_caller: CallerLocation::NotTracked,
            },
            hm_ty,
            O,
        );
        eb.terminate(FuncBuilder::ENTRY, RTerm::Return(None));

        let mut hm_clone_item = mk_item_with_path(
            &interns,
            ItemPathSpec {
                name: "hm_clone",
                crate_id: host_crate,
                id_hash: 102,
                debug_path: "<mires_rt::HashMap as core::clone::Clone>::clone",
                path_id: s_hm_clone,
                semantic: BodySemantic::Ordinary,
                sig: mk_sig(vec![ref_hm], hm_ty),
                refs: if mode == Mode::LiveRcCloneCallFn {
                    vec!["rc_clone"]
                } else {
                    vec![]
                },
                root: false,
            },
        );
        if mode == Mode::LiveRcCloneCallFn {
            let rc_ref = mires_object::jir::semantic::DirectItemRef {
                item: id_rc_clone,
                link_name: l_rc_clone,
            };
            hm_clone_item.jir = crate::item::LinkJir::from_decoded(
                crate::jir::summary::ItemSummary::synthetic_available(
                    JsName::from("hm_clone"),
                    Some(id_clone),
                ),
                Body::Function(FnBody {
                    item: id_clone,
                    locals: IndexVec::new(),
                    blocks: IndexVec::from(vec![
                        BasicBlock {
                            cleanup: false,
                            statements: vec![],
                            terminator: Terminator::Call(Call {
                                callee: Callee::Direct(rc_ref),
                                semantic: CallSemantic::Ordinary,
                                arguments: vec![],
                                destination: Place {
                                    local: LocalId(0),
                                    projection: vec![],
                                    ty: rc_ty,
                                },
                                target: Some(BlockId(1)),
                                unwind: Unwind::Continue,
                                track_caller: CallerLocation::NotTracked,
                            }),
                        },
                        BasicBlock {
                            cleanup: false,
                            statements: vec![],
                            terminator: Terminator::Return,
                        },
                    ]),
                    semantic: BodySemantic::Ordinary,
                    signature: mk_sig(vec![ref_hm], hm_ty),
                }),
                crate::jir::origin::OriginTable::empty(s_hm_clone),
                std::sync::Arc::new(interns.clone()),
            );
        }

        let mut table = BTreeMap::new();
        let mut live = BTreeSet::new();
        let mut funcs: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::new();
        for it in [
            mk_item(
                "entry",
                100,
                &interns,
                BodySemantic::Ordinary,
                mk_sig(vec![], unit),
                vec!["hm_new", "hm_clone"],
                true,
            ),
            mk_item_with_path(
                &interns,
                ItemPathSpec {
                    name: "hm_new",
                    crate_id: host_crate,
                    id_hash: 101,
                    debug_path: "mires_rt::HashMap::new",
                    path_id: s_hm_new,
                    semantic: BodySemantic::Ordinary,
                    sig: mk_sig(vec![], hm_ty),
                    refs: vec![],
                    root: false,
                },
            ),
            hm_clone_item,
        ] {
            live.insert(it.name.clone());
            table.insert(it.name.clone(), it);
        }
        funcs.insert(JsName::from("entry"), Ok(eb.finish()));
        if mode == Mode::LiveRcCloneCallFn {
            let mut rcb = FuncBuilder::new(id_rc_clone, mk_sig(vec![ref_rc], rc_ty));
            let p0 = rcb.param(ref_rc, O);
            let deref_rc = rcb.op(FuncBuilder::ENTRY, OpKind::Deref(p0), rc_ty, O);
            rcb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(deref_rc)));
            let rc_item = mk_item_with_path(
                &interns,
                ItemPathSpec {
                    name: "rc_clone",
                    crate_id: alloc_crate,
                    id_hash: 103,
                    debug_path: "<alloc::rc::Rc as core::clone::Clone>::clone",
                    path_id: s_rc_clone,
                    semantic: BodySemantic::Standard(StandardOperation::RcClone),
                    sig: mk_sig(vec![ref_rc], rc_ty),
                    refs: vec![],
                    root: false,
                },
            );
            live.insert(rc_item.name.clone());
            table.insert(rc_item.name.clone(), rc_item);
            funcs.insert(JsName::from("rc_clone"), Ok(rcb.finish()));
        }

        let mut drop_glue = DropGlueIndex::default();
        if mode != Mode::UnresolvableCustomStructFailClosed {
            let dg_item = mk_item(
                "dg_rc",
                104,
                &interns,
                BodySemantic::DropGlue {
                    ty: rc_ty,
                    loop_bound: DropGlueLoop::General,
                },
                mk_sig(vec![ref_rc], unit),
                vec![],
                false,
            );
            let mut dgb = FuncBuilder::new(
                ItemId {
                    definition: DefinitionId {
                        crate_id: 1,
                        local_hash: 104,
                    },
                    instantiation: 104,
                },
                mk_sig(vec![ref_rc], unit),
            );
            let _ = dgb.param(ref_rc, O);
            dgb.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
            live.insert(dg_item.name.clone());
            table.insert(dg_item.name.clone(), dg_item);
            funcs.insert(JsName::from("dg_rc"), Ok(dgb.finish()));
            drop_glue.insert(rc_ty, "dg_rc".to_owned());
        }

        let opts = Opts::for_profile(mires_object::opts::Profile::ReleaseSpeed);
        let heap = HeapPlan::default().with_native_rc(true);
        let cx = ReprCx {
            opts: &opts,
            heap: &heap,
            drop_glue: &drop_glue,
        };
        plan_and_commit(&table, &funcs, &live, &cx)
    };

    let live_out = run(Mode::LiveRcCloneCallFn);
    assert!(
        live_out.committed_collections.contains_key(&TypeId(7)),
        "HostHashMap<u32, Rc<Element>>::clone with live Rc::clone must commit: {:?}",
        live_out.block.decisions
    );
    let clone_js = mires_jsast::jsast::stmt_to_string(&mires_jsast::jsast::function(
        "hm_clone",
        live_out.bodies[&JsName::from("hm_clone")]
            .parameters
            .clone(),
        live_out.bodies[&JsName::from("hm_clone")]
            .statements
            .clone(),
    ));
    assert!(
        clone_js.contains("rc_clone(") || clone_js.contains(".ptr"),
        "HostHashMap::clone must invoke resolved rc_clone or refined rcfree clone:\n{clone_js}"
    );

    let fallback_out = run(Mode::InlinedNativeRcFallback);
    assert!(
        fallback_out.committed_collections.contains_key(&TypeId(7)),
        "HostHashMap<u32, Rc<Element>>::clone with inlined NativeRc fallback must commit: {:?}",
        fallback_out.block.decisions
    );
    assert!(
        matches!(
            fallback_out
                .committed_map_proofs
                .get(&TypeId(7))
                .and_then(|p| p.value_clone.as_ref()),
            Some(crate::lower::semantic_ops::map::ValueClonePlan::NativeRc { .. })
        ),
        "inlined Rc::clone fallback must select ValueClonePlan::NativeRc"
    );

    let bad_out = run(Mode::UnresolvableCustomStructFailClosed);
    assert!(
        !bad_out.committed_collections.contains_key(&TypeId(7)),
        "HostHashMap<u32, Element>::clone with no resolvable Element::clone MUST fail closed"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "covers RawView stopping at Rc indirection, from_ref pointer-identity exemption, and fail-closed adversarial cases"
)]
fn raw_view_stops_at_rc_indirection_and_ptr_identity_from_ref_and_fails_closed() {
    #[derive(Clone, Copy, Debug, Eq, PartialEq)]
    enum Case {
        RcIndirectionInMaybeUninitArraySafe,
        InlineMapInMaybeUninitArrayDisqualifies,
        FromRefPtrIdentitySafe,
        FromRefMutableDisqualifies,
        FromRefByteCastDisqualifies,
        FromRefOffsetDisqualifies,
        FromRefEscapesReturnDisqualifies,
    }

    let run = |case: Case| -> bool {
        let mut interns = Interns::new();
        let std_crate = 10u64;
        let alloc_crate = 3u64;
        let s_hm = interns.intern_str("HashMap");
        let s_hs = interns.intern_str("HashSet");
        let s_rs = interns.intern_str("RandomState");
        let s_vnode = interns.intern_str("VNode");
        let s_rc = interns.intern_str("Rc");
        let s_child = interns.intern_str("Child");
        let s_mu = interns.intern_str("MaybeUninit");
        let s_f0 = interns.intern_str("f0");
        let s_hm_new = interns.intern_str("std::collections::hash_map::HashMap::new");
        let s_hs_new = interns.intern_str("std::collections::hash_set::HashSet::new");
        let s_hs_ins = interns.intern_str("std::collections::hash_set::HashSet::insert");
        let l_hm_new = interns.intern_str("hm_new");
        let l_hs_new = interns.intern_str("hs_new");
        let l_hs_ins = interns.intern_str("hs_ins");

        let unit = TypeId(1);
        let bool_ty = TypeId(2);
        let u32_ty = TypeId(3);
        let rs_ty = TypeId(4);
        let hm_ty = TypeId(5);
        let vnode_ty = TypeId(6);
        let ptr_vnode = TypeId(7);
        let rc_vnode = TypeId(8);
        let child_ty = TypeId(9);
        let mu_child = TypeId(10);
        let arr_mu = TypeId(11);
        let mut_arr_mu = TypeId(12);
        let raw_arr_mu = TypeId(13);
        let ref_vnode = TypeId(14);
        let mut_vnode = TypeId(15);
        let hs_ptr_vnode = TypeId(16);
        let mut_hs_ptr = TypeId(17);
        let u8_ty = TypeId(18);
        let ptr_u8 = TypeId(19);
        let intr_offset = interns.intern_str("offset");

        interns
            .types
            .insert(mk_desc(1, TypeKind::Tuple(Vec::new()), 0, false));
        interns.types.insert(mk_desc(2, TypeKind::Bool, 1, false));
        interns.types.insert(mk_desc(
            3,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            4,
            false,
        ));
        interns.types.insert(mk_desc(
            4,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: std_crate,
                    local_hash: 4,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_rs,
                    fields: IndexVec::new(),
                    meta: StructMeta::default(),
                },
            },
            16,
            true,
        ));
        interns.types.insert(mk_desc(
            5,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: std_crate,
                    local_hash: 5,
                },
                args: vec![u32_ty, u32_ty, rs_ty],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_hm,
                    fields: IndexVec::new(),
                    meta: StructMeta {
                        boundary_kind: StructBoundaryKind::StdHashMap,
                        ..StructMeta::default()
                    },
                },
            },
            24,
            true,
        ));
        interns.types.insert(mk_desc(
            6,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 6,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_vnode,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_f0),
                        ty: hm_ty,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            24,
            true,
        ));
        let mut ptr_vnode_d = mk_desc(
            7,
            TypeKind::RawPointer {
                pointee: vnode_ty,
                mutable: false,
            },
            4,
            false,
        );
        ptr_vnode_d.js.shape = JsShape::Pointer(PointerForm::Slot);
        interns.types.insert(ptr_vnode_d);
        interns.types.insert(mk_desc(
            8,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: alloc_crate,
                    local_hash: 8,
                },
                args: vec![vnode_ty],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_rc,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_f0),
                        ty: ptr_vnode,
                        offset: 0,
                    }]),
                    meta: StructMeta {
                        candidate: StructCandidate::Rc(HeapAllocator::Global),
                        ..StructMeta::default()
                    },
                },
            },
            4,
            true,
        ));
        let child_field_ty = if case == Case::InlineMapInMaybeUninitArrayDisqualifies {
            hm_ty
        } else {
            rc_vnode
        };
        interns.types.insert(mk_desc(
            9,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 9,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_child,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_f0),
                        ty: child_field_ty,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            24,
            true,
        ));
        interns.types.insert(mk_desc(
            10,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 10,
                },
                args: vec![child_ty],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Union {
                    name: s_mu,
                    opaque: false,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(s_f0),
                            ty: unit,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_f0),
                            ty: child_ty,
                            offset: 0,
                        },
                    ]),
                },
            },
            24,
            true,
        ));
        interns.types.insert(mk_desc(
            11,
            TypeKind::Array {
                element: mu_child,
                length: 4,
            },
            96,
            true,
        ));
        interns.types.insert(mk_desc(
            12,
            TypeKind::Reference {
                pointee: arr_mu,
                mutable: true,
            },
            4,
            false,
        ));
        interns.types.insert(mk_desc(
            13,
            TypeKind::RawPointer {
                pointee: arr_mu,
                mutable: true,
            },
            4,
            false,
        ));
        interns.types.insert(mk_desc(
            14,
            TypeKind::Reference {
                pointee: vnode_ty,
                mutable: false,
            },
            4,
            false,
        ));
        interns.types.insert(mk_desc(
            15,
            TypeKind::Reference {
                pointee: vnode_ty,
                mutable: true,
            },
            4,
            false,
        ));
        interns.types.insert(mk_desc(
            16,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: std_crate,
                    local_hash: 16,
                },
                args: vec![ptr_vnode, rs_ty],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_hs,
                    fields: IndexVec::new(),
                    meta: StructMeta {
                        boundary_kind: StructBoundaryKind::StdHashSet,
                        ..StructMeta::default()
                    },
                },
            },
            24,
            true,
        ));
        interns.types.insert(mk_desc(
            17,
            TypeKind::Reference {
                pointee: hs_ptr_vnode,
                mutable: true,
            },
            4,
            false,
        ));
        interns.types.insert(mk_desc(
            18,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W8,
            },
            1,
            false,
        ));
        let mut ptr_u8_d = mk_desc(
            19,
            TypeKind::RawPointer {
                pointee: u8_ty,
                mutable: false,
            },
            4,
            false,
        );
        ptr_u8_d.js.shape = JsShape::Pointer(PointerForm::Slot);
        interns.types.insert(ptr_u8_d);

        let id_hm_new = ItemId {
            definition: DefinitionId {
                crate_id: std_crate,
                local_hash: 201,
            },
            instantiation: 201,
        };
        let id_hs_new = ItemId {
            definition: DefinitionId {
                crate_id: std_crate,
                local_hash: 202,
            },
            instantiation: 202,
        };
        let id_hs_ins = ItemId {
            definition: DefinitionId {
                crate_id: std_crate,
                local_hash: 203,
            },
            instantiation: 203,
        };
        let id_entry = ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 200,
            },
            instantiation: 200,
        };

        let (probe_args, probe_ret) = match case {
            Case::RcIndirectionInMaybeUninitArraySafe
            | Case::InlineMapInMaybeUninitArrayDisqualifies => (vec![mut_arr_mu], unit),
            Case::FromRefPtrIdentitySafe
            | Case::FromRefByteCastDisqualifies
            | Case::FromRefOffsetDisqualifies => (vec![ref_vnode], unit),
            Case::FromRefMutableDisqualifies => (vec![mut_vnode], unit),
            Case::FromRefEscapesReturnDisqualifies => (vec![ref_vnode], ptr_vnode),
        };
        let id_probe = ItemId {
            definition: DefinitionId {
                crate_id: 2,
                local_hash: 204,
            },
            instantiation: 204,
        };
        let l_probe = interns.intern_str("probe");
        let entry_sig = mk_sig(vec![], unit);
        let probe_sig = mk_sig(probe_args.clone(), probe_ret);
        let mut eb = FuncBuilder::new(id_entry, entry_sig.clone());
        let _m = eb.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: id_hm_new,
                    link_name: l_hm_new,
                },
                args: vec![],
                semantic: CallSemantic::Ordinary,
                track_caller: CallerLocation::NotTracked,
            },
            hm_ty,
            O,
        );
        // Keep `probe` reachable from `entry` without exposing `VNode`/`MaybeUninit<Child>` in
        // `entry`'s root export signature.
        eb.terminate(FuncBuilder::ENTRY, RTerm::Return(None));

        let mut pb = FuncBuilder::new(id_probe, probe_sig.clone());
        let p0 = pb.param(probe_args[0], O);
        match case {
            Case::RcIndirectionInMaybeUninitArraySafe
            | Case::InlineMapInMaybeUninitArrayDisqualifies => {
                let _raw = pb.op(
                    FuncBuilder::ENTRY,
                    OpKind::RawView {
                        root: Root::Value(p0),
                        path: vec![Proj::Deref],
                        mutable: true,
                    },
                    raw_arr_mu,
                    O,
                );
                pb.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
            }
            Case::FromRefPtrIdentitySafe => {
                let raw = pb.op(
                    FuncBuilder::ENTRY,
                    OpKind::RawView {
                        root: Root::Value(p0),
                        path: vec![Proj::Deref],
                        mutable: false,
                    },
                    ptr_vnode,
                    O,
                );
                let _addr = pb.op(
                    FuncBuilder::ENTRY,
                    OpKind::Cast {
                        kind: CastKind::PointerExposeProvenance,
                        v: raw,
                        from: ptr_vnode,
                        to: u32_ty,
                    },
                    u32_ty,
                    O,
                );
                let hs = pb.op(
                    FuncBuilder::ENTRY,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: id_hs_new,
                            link_name: l_hs_new,
                        },
                        args: vec![],
                        semantic: CallSemantic::Ordinary,
                        track_caller: CallerLocation::NotTracked,
                    },
                    hs_ptr_vnode,
                    O,
                );
                let rhs = pb.op(
                    FuncBuilder::ENTRY,
                    OpKind::BorrowView {
                        root: Root::Value(hs),
                        path: vec![],
                        mutable: true,
                    },
                    mut_hs_ptr,
                    O,
                );
                let _ = pb.op(
                    FuncBuilder::ENTRY,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: id_hs_ins,
                            link_name: l_hs_ins,
                        },
                        args: vec![rhs, raw],
                        semantic: CallSemantic::Ordinary,
                        track_caller: CallerLocation::NotTracked,
                    },
                    bool_ty,
                    O,
                );
                pb.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
            }
            Case::FromRefMutableDisqualifies => {
                let _raw = pb.op(
                    FuncBuilder::ENTRY,
                    OpKind::RawView {
                        root: Root::Value(p0),
                        path: vec![Proj::Deref],
                        mutable: true,
                    },
                    ptr_vnode,
                    O,
                );
                pb.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
            }
            Case::FromRefByteCastDisqualifies => {
                let raw = pb.op(
                    FuncBuilder::ENTRY,
                    OpKind::RawView {
                        root: Root::Value(p0),
                        path: vec![Proj::Deref],
                        mutable: false,
                    },
                    ptr_vnode,
                    O,
                );
                let byte_ptr = pb.op(
                    FuncBuilder::ENTRY,
                    OpKind::Cast {
                        kind: CastKind::PtrToPtr,
                        v: raw,
                        from: ptr_vnode,
                        to: ptr_u8,
                    },
                    ptr_u8,
                    O,
                );
                let _b = pb.op(FuncBuilder::ENTRY, OpKind::Deref(byte_ptr), u8_ty, O);
                pb.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
            }
            Case::FromRefOffsetDisqualifies => {
                let raw = pb.op(
                    FuncBuilder::ENTRY,
                    OpKind::RawView {
                        root: Root::Value(p0),
                        path: vec![Proj::Deref],
                        mutable: false,
                    },
                    ptr_vnode,
                    O,
                );
                let one = pb.op(
                    FuncBuilder::ENTRY,
                    OpKind::Const(ConstTree::Scalar {
                        bits: 1,
                        width: IntWidth::W32,
                    }),
                    u32_ty,
                    O,
                );
                let _off = pb.op(
                    FuncBuilder::ENTRY,
                    OpKind::Intrinsic {
                        name: intr_offset,
                        types: vec![ptr_vnode, u32_ty],
                        args: vec![raw, one],
                        fallback: None,
                        track_caller: CallerLocation::NotTracked,
                    },
                    ptr_vnode,
                    O,
                );
                pb.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
            }
            Case::FromRefEscapesReturnDisqualifies => {
                let raw = pb.op(
                    FuncBuilder::ENTRY,
                    OpKind::RawView {
                        root: Root::Value(p0),
                        path: vec![Proj::Deref],
                        mutable: false,
                    },
                    ptr_vnode,
                    O,
                );
                pb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(raw)));
            }
        }
        let _ = l_probe;

        let mut table = BTreeMap::new();
        let mut live = BTreeSet::new();
        for it in [
            mk_item(
                "entry",
                200,
                &interns,
                BodySemantic::Ordinary,
                entry_sig,
                vec!["hm_new", "probe"],
                true,
            ),
            mk_item(
                "probe",
                204,
                &interns,
                BodySemantic::Ordinary,
                probe_sig,
                vec!["hs_new", "hs_ins"],
                false,
            ),
            mk_item_with_path(
                &interns,
                ItemPathSpec {
                    name: "hm_new",
                    crate_id: std_crate,
                    id_hash: 201,
                    debug_path: "std::collections::hash_map::HashMap::new",
                    path_id: s_hm_new,
                    semantic: BodySemantic::Ordinary,
                    sig: mk_sig(vec![], hm_ty),
                    refs: vec![],
                    root: false,
                },
            ),
            mk_item_with_path(
                &interns,
                ItemPathSpec {
                    name: "hs_new",
                    crate_id: std_crate,
                    id_hash: 202,
                    debug_path: "std::collections::hash_set::HashSet::new",
                    path_id: s_hs_new,
                    semantic: BodySemantic::Ordinary,
                    sig: mk_sig(vec![], hs_ptr_vnode),
                    refs: vec![],
                    root: false,
                },
            ),
            mk_item_with_path(
                &interns,
                ItemPathSpec {
                    name: "hs_ins",
                    crate_id: std_crate,
                    id_hash: 203,
                    debug_path: "std::collections::hash_set::HashSet::insert",
                    path_id: s_hs_ins,
                    semantic: BodySemantic::Ordinary,
                    sig: mk_sig(vec![mut_hs_ptr, ptr_vnode], bool_ty),
                    refs: vec![],
                    root: false,
                },
            ),
        ] {
            live.insert(it.name.clone());
            table.insert(it.name.clone(), it);
        }
        let mut funcs: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::new();
        funcs.insert(JsName::from("entry"), Ok(eb.finish()));
        funcs.insert(JsName::from("probe"), Ok(pb.finish()));

        let drop_glue = DropGlueIndex::default();
        let opts = Opts::for_profile(mires_object::opts::Profile::ReleaseSpeed);
        let heap = HeapPlan::default();
        let cx = ReprCx {
            opts: &opts,
            heap: &heap,
            drop_glue: &drop_glue,
        };
        plan_and_commit(&table, &funcs, &live, &cx)
            .committed_collections
            .contains_key(&hm_ty)
    };

    assert!(
        run(Case::RcIndirectionInMaybeUninitArraySafe),
        "RawView on [MaybeUninit<Child {{ Rc<VNode> }}>; 4] must stop at Rc indirection and commit HashMap"
    );
    assert!(
        !run(Case::InlineMapInMaybeUninitArrayDisqualifies),
        "RawView on [MaybeUninit<Child {{ HashMap }}>; 4] MUST disqualify inline HashMap"
    );
    assert!(
        run(Case::FromRefPtrIdentitySafe),
        "immutable RawView([Deref]) used only for addr() + HashSet<*const VNode>::insert must commit VNode's HashMap"
    );
    assert!(
        !run(Case::FromRefMutableDisqualifies),
        "mutable RawView([Deref]) on VNode MUST disqualify VNode's HashMap"
    );
    assert!(
        !run(Case::FromRefByteCastDisqualifies),
        "byte-cast dereferenced RawView([Deref]) on VNode MUST disqualify VNode's HashMap"
    );
    assert!(
        !run(Case::FromRefOffsetDisqualifies),
        "pointer-offset RawView([Deref]) on VNode MUST disqualify VNode's HashMap"
    );
    assert!(
        !run(Case::FromRefEscapesReturnDisqualifies),
        "escaping returned RawView([Deref]) on VNode MUST disqualify VNode's HashMap"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "covers rust-call FnOnce::call_once forwarding shim, OnceLock static UnsafeCell<MaybeUninit<HashMap>>, and fail-closed open shim"
)]
fn rust_call_once_lock_and_forwarding_shim_unlock_and_fail_closed() {
    use mires_object::jir::semantic::{LocalId, SpreadArgument, StaticBody};
    use mires_object::jir::types::{SigAbi, SigDescriptor};

    #[derive(Clone, Copy, Debug, Eq, PartialEq)]
    enum Mode {
        ClosedCallOnceAndStaticOnceLock,
        ExportedCallOnceFailsClosed,
    }

    let run = |mode: Mode| -> bool {
        let mut interns = Interns::new();
        let std_crate = 10u64;
        let s_hm = interns.intern_str("HashMap");
        let s_rs = interns.intern_str("RandomState");
        let s_uc = interns.intern_str("UnsafeCell");
        let s_mu = interns.intern_str("MaybeUninit");
        let s_f0 = interns.intern_str("value");
        let s_hm_new = interns.intern_str("std::collections::hash_map::HashMap::new");
        let s_call_once = interns.intern_str("core::ops::function::FnOnce::call_once");
        let l_hm_new = interns.intern_str("hm_new");
        let l_call_once = interns.intern_str("call_once_shim");
        let l_init_fn = interns.intern_str("init_map");

        let unit = TypeId(1);
        let u32_ty = TypeId(2);
        let rs_ty = TypeId(3);
        let hm_ty = TypeId(4);
        let mu_hm = TypeId(5);
        let uc_mu_hm = TypeId(6);
        let fn_def_ty = TypeId(7);
        let fn_ptr_ty = TypeId(8);
        let empty_tup = TypeId(9);

        let id_init = ItemId {
            definition: DefinitionId {
                crate_id: 2,
                local_hash: 303,
            },
            instantiation: 303,
        };
        let init_ref = mires_object::jir::semantic::DirectItemRef {
            item: id_init,
            link_name: l_init_fn,
        };

        interns
            .types
            .insert(mk_desc(1, TypeKind::Tuple(Vec::new()), 0, false));
        interns.types.insert(mk_desc(
            2,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            4,
            false,
        ));
        interns.types.insert(mk_desc(
            3,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: std_crate,
                    local_hash: 3,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_rs,
                    fields: IndexVec::new(),
                    meta: StructMeta::default(),
                },
            },
            16,
            true,
        ));
        interns.types.insert(mk_desc(
            4,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: std_crate,
                    local_hash: 4,
                },
                args: vec![u32_ty, u32_ty, rs_ty],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_hm,
                    fields: IndexVec::new(),
                    meta: StructMeta {
                        boundary_kind: StructBoundaryKind::StdHashMap,
                        ..StructMeta::default()
                    },
                },
            },
            24,
            true,
        ));
        let mut mu_d = mk_desc(
            5,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 5,
                },
                args: vec![hm_ty],
                abi: NominalAbi::Transparent,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Union {
                    name: s_mu,
                    opaque: false,
                    fields: IndexVec::from(vec![
                        FieldDescriptor {
                            key: FieldKey::Name(s_f0),
                            ty: unit,
                            offset: 0,
                        },
                        FieldDescriptor {
                            key: FieldKey::Name(s_f0),
                            ty: hm_ty,
                            offset: 0,
                        },
                    ]),
                },
            },
            24,
            true,
        );
        mu_d.js.crosses_transparent_union = true;
        interns.types.insert(mu_d);
        interns.types.insert(mk_desc(
            6,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 6,
                },
                args: vec![mu_hm],
                abi: NominalAbi::Transparent,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_uc,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_f0),
                        ty: mu_hm,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            24,
            true,
        ));
        let fn_sig_id = interns.intern_sig(SigDescriptor {
            inputs: vec![],
            output: hm_ty,
            abi: SigAbi::Rust,
            track_caller: false,
            unwind: false,
        });
        interns.types.insert(mk_desc(
            7,
            TypeKind::FnDef {
                def: id_init.definition,
                sig: fn_sig_id,
                instance: Some(init_ref),
            },
            0,
            false,
        ));
        interns
            .types
            .insert(mk_desc(8, TypeKind::FnPtr { sig: fn_sig_id }, 4, false));
        interns
            .types
            .insert(mk_desc(9, TypeKind::Tuple(Vec::new()), 0, false));

        let id_hm_new = ItemId {
            definition: DefinitionId {
                crate_id: std_crate,
                local_hash: 301,
            },
            instantiation: 301,
        };
        let id_call_once = ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 302,
            },
            instantiation: 302,
        };
        let id_entry = ItemId {
            definition: DefinitionId {
                crate_id: 2,
                local_hash: 300,
            },
            instantiation: 300,
        };

        // `init_map() -> HashMap<u32, u32>`
        let mut ib = FuncBuilder::new(id_init, mk_sig(vec![], hm_ty));
        let m_new = ib.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: id_hm_new,
                    link_name: l_hm_new,
                },
                args: vec![],
                semantic: CallSemantic::Ordinary,
                track_caller: CallerLocation::NotTracked,
            },
            hm_ty,
            O,
        );
        ib.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(m_new)));

        // `extern "rust-call" fn call_once_shim(f: fn() -> HashMap, args: ()) -> HashMap`
        let call_once_sig = Signature {
            abi: AbiSignature {
                parameters: 2,
                spread: Some(SpreadArgument {
                    local: LocalId(2),
                    arity: 0,
                }),
                ..AbiSignature::default()
            },
            arguments: vec![fn_ptr_ty, empty_tup],
            result: hm_ty,
        };
        let mut cb = FuncBuilder::new(id_call_once, call_once_sig.clone());
        let cf = cb.param(fn_ptr_ty, O);
        let _ca = cb.param(empty_tup, O);
        let cres = cb.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Indirect {
                    function: cf,
                    signature: fn_ptr_ty,
                },
                args: vec![],
                semantic: CallSemantic::Ordinary,
                track_caller: CallerLocation::NotTracked,
            },
            hm_ty,
            O,
        );
        cb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(cres)));

        // `entry()` coerces `init_map` -> `fn() -> HashMap` and calls `call_once_shim(fp, ())`.
        // Also tests tainted FnPtrAudit via unrelated Transmute so ONLY `ForwardingShimIndex`
        // unlocks `call_once_shim` in Closed mode and fails closed in Exported mode!
        let mut eb = FuncBuilder::new(id_entry, mk_sig(vec![], unit));
        let zst_fn = eb.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Unit),
            fn_def_ty,
            O,
        );
        let fp = eb.op(
            FuncBuilder::ENTRY,
            OpKind::Cast {
                kind: CastKind::PointerCoercion,
                v: zst_fn,
                from: fn_def_ty,
                to: fn_ptr_ty,
            },
            fn_ptr_ty,
            O,
        );
        let raw0 = eb.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            u32_ty,
            O,
        );
        let _taint = eb.op(
            FuncBuilder::ENTRY,
            OpKind::Cast {
                kind: CastKind::Transmute,
                v: raw0,
                from: u32_ty,
                to: fn_ptr_ty,
            },
            fn_ptr_ty,
            O,
        );
        let args_tup = eb.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Unit),
            empty_tup,
            O,
        );
        let _m = eb.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: id_call_once,
                    link_name: l_call_once,
                },
                args: vec![fp, args_tup],
                semantic: CallSemantic::Ordinary,
                track_caller: CallerLocation::NotTracked,
            },
            hm_ty,
            O,
        );
        eb.terminate(FuncBuilder::ENTRY, RTerm::Return(None));

        // Static `UnsafeCell<MaybeUninit<HashMap>>` initialized with `Aggregate([Unit])`.
        let static_id = ItemId {
            definition: DefinitionId {
                crate_id: 2,
                local_hash: 304,
            },
            instantiation: 304,
        };
        let static_item = LinkItem {
            name: JsName::from("once_lock_static"),
            kind: ItemKind::Static,
            js: String::new(),
            refs: BTreeSet::new(),
            zombies: Vec::new(),
            linkage: ItemLinkage::internal(),
            debug_path: "ONCE_LOCK_STATIC".to_owned(),
            crate_name: "user".to_owned(),
            synthesized: None,
            map: crate::item::ItemMap::default(),
            dts: None,
            optimization: Default::default(),
            allocator_provider: Default::default(),
            jir: crate::item::LinkJir::from_decoded(
                crate::jir::summary::ItemSummary::synthetic_available(
                    JsName::from("once_lock_static"),
                    Some(static_id),
                ),
                Body::Static(StaticBody {
                    item: static_id,
                    ty: uc_mu_hm,
                    init: ConstTree::Aggregate(vec![ConstTree::Unit]),
                    mutable: false,
                }),
                crate::jir::origin::OriginTable::empty(s_uc),
                std::sync::Arc::new(interns.clone()),
            ),
        };

        let mut call_once_item = mk_item_with_path(
            &interns,
            ItemPathSpec {
                name: "call_once_shim",
                crate_id: 1,
                id_hash: 302,
                debug_path: "core::ops::function::FnOnce::call_once",
                path_id: s_call_once,
                semantic: BodySemantic::Ordinary,
                sig: call_once_sig,
                refs: vec![],
                root: mode == Mode::ExportedCallOnceFailsClosed,
            },
        );
        if mode == Mode::ExportedCallOnceFailsClosed {
            call_once_item.linkage = ItemLinkage::exported(JsName::from("call_once_shim"));
        }

        let mut table = BTreeMap::new();
        let mut live = BTreeSet::new();
        for it in [
            mk_item(
                "entry",
                300,
                &interns,
                BodySemantic::Ordinary,
                mk_sig(vec![], unit),
                vec!["call_once_shim", "init_map", "once_lock_static"],
                true,
            ),
            mk_item_with_path(
                &interns,
                ItemPathSpec {
                    name: "hm_new",
                    crate_id: std_crate,
                    id_hash: 301,
                    debug_path: "std::collections::hash_map::HashMap::new",
                    path_id: s_hm_new,
                    semantic: BodySemantic::Ordinary,
                    sig: mk_sig(vec![], hm_ty),
                    refs: vec![],
                    root: false,
                },
            ),
            call_once_item,
            mk_item(
                "init_map",
                303,
                &interns,
                BodySemantic::Ordinary,
                mk_sig(vec![], hm_ty),
                vec!["hm_new"],
                false,
            ),
            static_item,
        ] {
            live.insert(it.name.clone());
            table.insert(it.name.clone(), it);
        }
        let mut funcs: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::new();
        funcs.insert(JsName::from("entry"), Ok(eb.finish()));
        funcs.insert(JsName::from("call_once_shim"), Ok(cb.finish()));
        funcs.insert(JsName::from("init_map"), Ok(ib.finish()));

        let drop_glue = DropGlueIndex::default();
        let opts = Opts::for_profile(mires_object::opts::Profile::ReleaseSpeed);
        let heap = HeapPlan::default();
        let cx = ReprCx {
            opts: &opts,
            heap: &heap,
            drop_glue: &drop_glue,
        };
        plan_and_commit(&table, &funcs, &live, &cx)
            .committed_collections
            .contains_key(&hm_ty)
    };

    assert!(
        run(Mode::ClosedCallOnceAndStaticOnceLock),
        "closed rust-call FnOnce::call_once + UnsafeCell<MaybeUninit<HashMap>> static must commit HashMap"
    );
    assert!(
        !run(Mode::ExportedCallOnceFailsClosed),
        "exported rust-call FnOnce::call_once with tainted FnPtr MUST fail closed"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "covers ObjIdRawPtrMode DirectObj, UnwrapSlotToObj, and all adversarial fail-closed cases"
)]
fn obj_id_raw_ptr_direct_and_unwrap_slot_and_adversarial_fail_closed() {
    use crate::lower::semantic_ops::map::ObjIdRawPtrMode;

    #[derive(Clone, Copy, Debug, Eq, PartialEq)]
    enum Case {
        DirectObjFromNativeRcAsPtr,
        DirectObjDisabledWithoutNativeRc,
        UnwrapSlotFromImmutableFromRef,
        NullConstKeyFailsClosed,
        MutatedPointeeStoreThroughFailsClosed,
        BorrowedAndMovedLocalCellFailsClosed,
    }

    let run = |case: Case| -> (
        Option<ObjIdRawPtrMode>,
        Option<(MapStorage, MapLowerConfig)>,
    ) {
        let mut interns = Interns::new();
        let std_crate = 10u64;
        let alloc_crate = 3u64;
        let s_hm = interns.intern_str("HashMap");
        let s_rs = interns.intern_str("RandomState");
        let s_item = interns.intern_str("LayoutItem");
        let s_rc = interns.intern_str("Rc");
        let s_fx = interns.intern_str("x");
        let s_hm_new = interns.intern_str("std::collections::hash_map::HashMap::new");
        let s_hm_ins = interns.intern_str("std::collections::hash_map::HashMap::insert");
        let s_hm_keys = interns.intern_str("std::collections::hash_map::HashMap::keys");
        let s_keys = interns.intern_str("Keys");
        let l_hm_new = interns.intern_str("hm_new");
        let l_hm_ins = interns.intern_str("hm_ins");
        let l_hm_keys = interns.intern_str("hm_keys");
        let l_rc_as_ptr = interns.intern_str("rc_as_ptr");

        let unit = TypeId(1);
        let u32_ty = TypeId(2);
        let item_ty = TypeId(3);
        let ptr_item = TypeId(4);
        let ref_item = TypeId(5);
        let mut_item = TypeId(6);
        let rc_item = TypeId(7);
        let ref_rc = TypeId(8);
        let rs_ty = TypeId(9);
        let hm_ty = TypeId(10);
        let ref_hm = TypeId(11);
        let mut_hm = TypeId(12);
        let keys_ty = TypeId(13);
        let opt_u32 = mk_option(&mut interns, 14, u32_ty);

        interns
            .types
            .insert(mk_desc(1, TypeKind::Tuple(Vec::new()), 0, false));
        interns.types.insert(mk_desc(
            2,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            4,
            false,
        ));
        interns.types.insert(mk_desc(
            3,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 3,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_item,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_fx),
                        ty: u32_ty,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            4,
            true,
        ));
        let mut ptr_item_d = mk_desc(
            4,
            TypeKind::RawPointer {
                pointee: item_ty,
                mutable: false,
            },
            4,
            false,
        );
        ptr_item_d.js.shape = JsShape::Pointer(PointerForm::Slot);
        interns.types.insert(ptr_item_d);
        interns.types.insert(mk_desc(
            5,
            TypeKind::Reference {
                pointee: item_ty,
                mutable: false,
            },
            4,
            false,
        ));
        interns.types.insert(mk_desc(
            6,
            TypeKind::Reference {
                pointee: item_ty,
                mutable: true,
            },
            4,
            false,
        ));
        interns.types.insert(mk_desc(
            7,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: alloc_crate,
                    local_hash: 7,
                },
                args: vec![item_ty],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_rc,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_fx),
                        ty: ptr_item,
                        offset: 0,
                    }]),
                    meta: StructMeta {
                        candidate: StructCandidate::Rc(HeapAllocator::Global),
                        ..StructMeta::default()
                    },
                },
            },
            4,
            true,
        ));
        interns.types.insert(mk_desc(
            8,
            TypeKind::Reference {
                pointee: rc_item,
                mutable: false,
            },
            4,
            false,
        ));
        interns.types.insert(mk_desc(
            9,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: std_crate,
                    local_hash: 9,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_rs,
                    fields: IndexVec::new(),
                    meta: StructMeta::default(),
                },
            },
            16,
            true,
        ));
        interns.types.insert(mk_desc(
            10,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: std_crate,
                    local_hash: 10,
                },
                args: vec![ptr_item, u32_ty, rs_ty],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_hm,
                    fields: IndexVec::new(),
                    meta: StructMeta {
                        boundary_kind: StructBoundaryKind::StdHashMap,
                        ..StructMeta::default()
                    },
                },
            },
            24,
            true,
        ));
        interns.types.insert(mk_desc(
            11,
            TypeKind::Reference {
                pointee: hm_ty,
                mutable: false,
            },
            4,
            false,
        ));
        interns.types.insert(mk_desc(
            12,
            TypeKind::Reference {
                pointee: hm_ty,
                mutable: true,
            },
            4,
            false,
        ));
        interns.types.insert(mk_desc(
            13,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: std_crate,
                    local_hash: 13,
                },
                args: vec![ptr_item, u32_ty],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_keys,
                    fields: IndexVec::new(),
                    meta: StructMeta::default(),
                },
            },
            16,
            true,
        ));

        let id_hm_new = ItemId {
            definition: DefinitionId {
                crate_id: std_crate,
                local_hash: 401,
            },
            instantiation: 401,
        };
        let id_hm_ins = ItemId {
            definition: DefinitionId {
                crate_id: std_crate,
                local_hash: 402,
            },
            instantiation: 402,
        };
        let id_hm_keys = ItemId {
            definition: DefinitionId {
                crate_id: std_crate,
                local_hash: 403,
            },
            instantiation: 403,
        };
        let id_rc_as_ptr = ItemId {
            definition: DefinitionId {
                crate_id: alloc_crate,
                local_hash: 404,
            },
            instantiation: 404,
        };
        let id_entry = ItemId {
            definition: DefinitionId {
                crate_id: 2,
                local_hash: 400,
            },
            instantiation: 400,
        };

        let entry_args = match case {
            Case::DirectObjFromNativeRcAsPtr | Case::DirectObjDisabledWithoutNativeRc => {
                vec![ref_rc]
            }
            Case::UnwrapSlotFromImmutableFromRef | Case::NullConstKeyFailsClosed => vec![ref_item],
            Case::MutatedPointeeStoreThroughFailsClosed => vec![ref_item, mut_item, item_ty],
            Case::BorrowedAndMovedLocalCellFailsClosed => vec![item_ty],
        };
        let entry_sig = mk_sig(entry_args.clone(), unit);
        let mut eb = FuncBuilder::new(id_entry, entry_sig.clone());
        let params: Vec<ValueId> = entry_args.iter().map(|&t| eb.param(t, O)).collect();
        let m = eb.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: id_hm_new,
                    link_name: l_hm_new,
                },
                args: vec![],
                semantic: CallSemantic::Ordinary,
                track_caller: CallerLocation::NotTracked,
            },
            hm_ty,
            O,
        );
        let key_ptr = match case {
            Case::DirectObjFromNativeRcAsPtr | Case::DirectObjDisabledWithoutNativeRc => eb.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: id_rc_as_ptr,
                        link_name: l_rc_as_ptr,
                    },
                    args: vec![params[0]],
                    semantic: CallSemantic::Standard(StandardOperation::NativeRcAsPtr),
                    track_caller: CallerLocation::NotTracked,
                },
                ptr_item,
                O,
            ),
            Case::UnwrapSlotFromImmutableFromRef => eb.op(
                FuncBuilder::ENTRY,
                OpKind::RawView {
                    root: Root::Value(params[0]),
                    path: vec![Proj::Deref],
                    mutable: false,
                },
                ptr_item,
                O,
            ),
            Case::NullConstKeyFailsClosed => eb.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Address(0)),
                ptr_item,
                O,
            ),
            Case::MutatedPointeeStoreThroughFailsClosed => {
                eb.effect(
                    FuncBuilder::ENTRY,
                    OpKind::StoreThrough {
                        ptr: params[1],
                        v: params[2],
                    },
                    O,
                );
                eb.op(
                    FuncBuilder::ENTRY,
                    OpKind::RawView {
                        root: Root::Value(params[0]),
                        path: vec![Proj::Deref],
                        mutable: false,
                    },
                    ptr_item,
                    O,
                )
            }
            Case::BorrowedAndMovedLocalCellFailsClosed => {
                let c = eb.cell(item_ty, false, O);
                eb.effect(
                    FuncBuilder::ENTRY,
                    OpKind::CellStore {
                        cell: c,
                        v: params[0],
                    },
                    O,
                );
                let r = eb.op(
                    FuncBuilder::ENTRY,
                    OpKind::BorrowView {
                        root: Root::Cell(c),
                        path: vec![],
                        mutable: false,
                    },
                    ref_item,
                    O,
                );
                let p = eb.op(
                    FuncBuilder::ENTRY,
                    OpKind::RawView {
                        root: Root::Value(r),
                        path: vec![Proj::Deref],
                        mutable: false,
                    },
                    ptr_item,
                    O,
                );
                let _moved = eb.op(FuncBuilder::ENTRY, OpKind::CellLoad(c), item_ty, O);
                p
            }
        };
        let rm = eb.op(
            FuncBuilder::ENTRY,
            OpKind::BorrowView {
                root: Root::Value(m),
                path: vec![],
                mutable: true,
            },
            mut_hm,
            O,
        );
        let val0 = eb.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            u32_ty,
            O,
        );
        let _ = eb.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: id_hm_ins,
                    link_name: l_hm_ins,
                },
                args: vec![rm, key_ptr, val0],
                semantic: CallSemantic::Ordinary,
                track_caller: CallerLocation::NotTracked,
            },
            opt_u32,
            O,
        );
        if case == Case::DirectObjFromNativeRcAsPtr {
            let rm_ref = eb.op(
                FuncBuilder::ENTRY,
                OpKind::BorrowView {
                    root: Root::Value(m),
                    path: vec![],
                    mutable: false,
                },
                ref_hm,
                O,
            );
            let _ = eb.op(
                FuncBuilder::ENTRY,
                OpKind::Call {
                    callee: RCallee::Direct {
                        item: id_hm_keys,
                        link_name: l_hm_keys,
                    },
                    args: vec![rm_ref],
                    semantic: CallSemantic::Ordinary,
                    track_caller: CallerLocation::NotTracked,
                },
                keys_ty,
                O,
            );
        }
        eb.terminate(FuncBuilder::ENTRY, RTerm::Return(None));

        let mut entry_refs = vec!["hm_new", "hm_ins", "rc_as_ptr"];
        if case == Case::DirectObjFromNativeRcAsPtr {
            entry_refs.push("hm_keys");
        }
        let mut table = BTreeMap::new();
        let mut live = BTreeSet::new();
        for it in [
            mk_item(
                "entry",
                400,
                &interns,
                BodySemantic::Ordinary,
                entry_sig,
                entry_refs,
                true,
            ),
            mk_item_with_path(
                &interns,
                ItemPathSpec {
                    name: "hm_new",
                    crate_id: std_crate,
                    id_hash: 401,
                    debug_path: "std::collections::hash_map::HashMap::new",
                    path_id: s_hm_new,
                    semantic: BodySemantic::Ordinary,
                    sig: mk_sig(vec![], hm_ty),
                    refs: vec![],
                    root: false,
                },
            ),
            mk_item_with_path(
                &interns,
                ItemPathSpec {
                    name: "hm_ins",
                    crate_id: std_crate,
                    id_hash: 402,
                    debug_path: "std::collections::hash_map::HashMap::insert",
                    path_id: s_hm_ins,
                    semantic: BodySemantic::Ordinary,
                    sig: mk_sig(vec![mut_hm, ptr_item, u32_ty], opt_u32),
                    refs: vec![],
                    root: false,
                },
            ),
            mk_item_with_path(
                &interns,
                ItemPathSpec {
                    name: "hm_keys",
                    crate_id: std_crate,
                    id_hash: 403,
                    debug_path: "std::collections::hash_map::HashMap::keys",
                    path_id: s_hm_keys,
                    semantic: BodySemantic::Ordinary,
                    sig: mk_sig(vec![ref_hm], keys_ty),
                    refs: vec![],
                    root: false,
                },
            ),
            mk_item(
                "rc_as_ptr",
                404,
                &interns,
                BodySemantic::Standard(StandardOperation::NativeRcAsPtr),
                mk_sig(vec![ref_rc], ptr_item),
                vec![],
                false,
            ),
        ] {
            live.insert(it.name.clone());
            table.insert(it.name.clone(), it);
        }
        let mut funcs: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::new();
        funcs.insert(JsName::from("entry"), Ok(eb.finish()));

        let drop_glue = DropGlueIndex::default();
        let opts = Opts::for_profile(mires_object::opts::Profile::ReleaseSpeed);
        let heap =
            HeapPlan::default().with_native_rc(case != Case::DirectObjDisabledWithoutNativeRc);
        let cx = ReprCx {
            opts: &opts,
            heap: &heap,
            drop_glue: &drop_glue,
        };
        let out = plan_and_commit(&table, &funcs, &live, &cx);
        (
            out.committed_map_proofs
                .get(&hm_ty)
                .and_then(|p| p.obj_id_raw_ptr),
            out.committed_map_configs.get(&hm_ty).copied(),
        )
    };

    let (direct_mode, direct_cfg) = run(Case::DirectObjFromNativeRcAsPtr);
    assert_eq!(
        direct_mode,
        Some(ObjIdRawPtrMode::DirectObj),
        "Rc::as_ptr with native_rc_enabled must prove ObjIdRawPtrMode::DirectObj"
    );
    let (direct_storage, direct_lcfg) = direct_cfg.expect("DirectObj map must commit");
    assert!(
        matches!(direct_storage, MapStorage::JsMap { .. }),
        "DirectObj must select Tier-2 JsMap, not Tier-1: {direct_storage:?}"
    );
    assert!(
        !direct_lcfg.preserve_key,
        "DirectObj must not require preserve_key even when keys() is reachable"
    );

    let (unwrap_mode, unwrap_cfg) = run(Case::UnwrapSlotFromImmutableFromRef);
    assert_eq!(
        unwrap_mode,
        Some(ObjIdRawPtrMode::UnwrapSlotToObj),
        "immutable from_ref on slot-stable pointee must prove ObjIdRawPtrMode::UnwrapSlotToObj"
    );
    assert!(
        matches!(unwrap_cfg.map(|(s, _)| s), Some(MapStorage::JsMap { .. })),
        "UnwrapSlotToObj must select Tier-2 JsMap, not Tier-1"
    );

    for bad in [
        Case::DirectObjDisabledWithoutNativeRc,
        Case::NullConstKeyFailsClosed,
        Case::MutatedPointeeStoreThroughFailsClosed,
        Case::BorrowedAndMovedLocalCellFailsClosed,
    ] {
        let (mode, cfg) = run(bad);
        assert_eq!(
            mode, None,
            "adversarial case {bad:?} MUST fail closed (obj_id_raw_ptr == None)"
        );
        assert!(
            matches!(cfg.map(|(s, _)| s), Some(MapStorage::Tier1(_))),
            "adversarial case {bad:?} must fall back to Tier-1 IntMap + __rt.addr, got {cfg:?}"
        );
    }
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "covers AdaptiveStrMap storage selection and HashSet::from_iter fast path vs arbitrary iterator fallback"
)]
fn adaptive_str_map_and_hashset_from_iter_fast_path_and_custom_iter_fallback() {
    let mut interns = Interns::new();
    let std_crate = 10u64;
    let s_hs = interns.intern_str("HashSet");
    let s_rs = interns.intern_str("RandomState");
    let s_custom = interns.intern_str("CustomIter");
    let s_from_iter = interns.intern_str(
        "<std::collections::hash_set::HashSet as core::iter::traits::collect::FromIterator<&str>>::from_iter",
    );
    let s_from_arr = interns.intern_str(
        "<std::collections::hash_set::HashSet as core::convert::From<[&str; 4]>>::from",
    );
    let s_hs_new = interns.intern_str("std::collections::hash_set::HashSet::new");
    let l_from_arr = interns.intern_str("hs_from_arr");
    let l_from_custom = interns.intern_str("hs_from_custom");
    let l_hs_new = interns.intern_str("hs_new");

    let unit = TypeId(1);
    let str_ty = TypeId(2);
    let ref_str = TypeId(3);
    let rs_ty = TypeId(4);
    let hs_ty = TypeId(5);
    let arr4 = TypeId(6);
    let custom_iter = TypeId(7);

    interns
        .types
        .insert(mk_desc(1, TypeKind::Tuple(Vec::new()), 0, false));
    let mut str_d = mk_desc(2, TypeKind::Str, 0, false);
    str_d.layout = LayoutFacts::unsized_layout(0, std::num::NonZeroU64::MIN);
    interns.types.insert(str_d);
    interns.types.insert(mk_desc(
        3,
        TypeKind::Reference {
            pointee: str_ty,
            mutable: false,
        },
        8,
        false,
    ));
    interns.types.insert(mk_desc(
        4,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: std_crate,
                local_hash: 4,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_rs,
                fields: IndexVec::new(),
                meta: StructMeta::default(),
            },
        },
        16,
        true,
    ));
    interns.types.insert(mk_desc(
        5,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: std_crate,
                local_hash: 5,
            },
            args: vec![ref_str, rs_ty],
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_hs,
                fields: IndexVec::new(),
                meta: StructMeta {
                    boundary_kind: StructBoundaryKind::StdHashSet,
                    ..StructMeta::default()
                },
            },
        },
        24,
        true,
    ));
    interns.types.insert(mk_desc(
        6,
        TypeKind::Array {
            element: ref_str,
            length: 4,
        },
        32,
        true,
    ));
    interns.types.insert(mk_desc(
        7,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 2,
                local_hash: 7,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_custom,
                fields: IndexVec::new(),
                meta: StructMeta::default(),
            },
        },
        4,
        true,
    ));

    let id_from_arr = ItemId {
        definition: DefinitionId {
            crate_id: std_crate,
            local_hash: 501,
        },
        instantiation: 501,
    };
    let id_from_custom = ItemId {
        definition: DefinitionId {
            crate_id: std_crate,
            local_hash: 502,
        },
        instantiation: 502,
    };
    let id_hs_new = ItemId {
        definition: DefinitionId {
            crate_id: std_crate,
            local_hash: 503,
        },
        instantiation: 503,
    };
    let id_entry = ItemId {
        definition: DefinitionId {
            crate_id: 2,
            local_hash: 500,
        },
        instantiation: 500,
    };

    // Custom iterator `from_iter` simply calls `HashSet::new()` (ordinary Rust body, NOT replaced).
    let mut cb = FuncBuilder::new(id_from_custom, mk_sig(vec![custom_iter], hs_ty));
    let _p = cb.param(custom_iter, O);
    let cm = cb.op(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: id_hs_new,
                link_name: l_hs_new,
            },
            args: vec![],
            semantic: CallSemantic::Ordinary,
            track_caller: CallerLocation::NotTracked,
        },
        hs_ty,
        O,
    );
    cb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(cm)));

    let mut eb = FuncBuilder::new(id_entry, mk_sig(vec![arr4, custom_iter], unit));
    let pa = eb.param(arr4, O);
    let pc = eb.param(custom_iter, O);
    let _s1 = eb.op(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: id_from_arr,
                link_name: l_from_arr,
            },
            args: vec![pa],
            semantic: CallSemantic::Ordinary,
            track_caller: CallerLocation::NotTracked,
        },
        hs_ty,
        O,
    );
    let _s2 = eb.op(
        FuncBuilder::ENTRY,
        OpKind::Call {
            callee: RCallee::Direct {
                item: id_from_custom,
                link_name: l_from_custom,
            },
            args: vec![pc],
            semantic: CallSemantic::Ordinary,
            track_caller: CallerLocation::NotTracked,
        },
        hs_ty,
        O,
    );
    eb.terminate(FuncBuilder::ENTRY, RTerm::Return(None));

    let mut table = BTreeMap::new();
    let mut live = BTreeSet::new();
    for it in [
        mk_item(
            "entry",
            500,
            &interns,
            BodySemantic::Ordinary,
            mk_sig(vec![arr4, custom_iter], unit),
            vec!["hs_from_arr", "hs_from_custom"],
            true,
        ),
        mk_item_with_path(
            &interns,
            ItemPathSpec {
                name: "hs_from_arr",
                crate_id: std_crate,
                id_hash: 501,
                debug_path: "<std::collections::hash_set::HashSet as core::convert::From<[&str; 4]>>::from",
                path_id: s_from_arr,
                semantic: BodySemantic::Ordinary,
                sig: mk_sig(vec![arr4], hs_ty),
                refs: vec![],
                root: false,
            },
        ),
        mk_item_with_path(
            &interns,
            ItemPathSpec {
                name: "hs_from_custom",
                crate_id: std_crate,
                id_hash: 502,
                debug_path: "<std::collections::hash_set::HashSet as core::iter::traits::collect::FromIterator<&str>>::from_iter",
                path_id: s_from_iter,
                semantic: BodySemantic::Ordinary,
                sig: mk_sig(vec![custom_iter], hs_ty),
                refs: vec!["hs_new"],
                root: false,
            },
        ),
        mk_item_with_path(
            &interns,
            ItemPathSpec {
                name: "hs_new",
                crate_id: std_crate,
                id_hash: 503,
                debug_path: "std::collections::hash_set::HashSet::new",
                path_id: s_hs_new,
                semantic: BodySemantic::Ordinary,
                sig: mk_sig(vec![], hs_ty),
                refs: vec![],
                root: false,
            },
        ),
    ] {
        live.insert(it.name.clone());
        table.insert(it.name.clone(), it);
    }
    let mut funcs: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::new();
    funcs.insert(JsName::from("entry"), Ok(eb.finish()));
    funcs.insert(JsName::from("hs_from_custom"), Ok(cb.finish()));

    let drop_glue = DropGlueIndex::default();
    let opts = Opts::for_profile(mires_object::opts::Profile::ReleaseSpeed);
    let heap = HeapPlan::default();
    let cx = ReprCx {
        opts: &opts,
        heap: &heap,
        drop_glue: &drop_glue,
    };
    let out = plan_and_commit(&table, &funcs, &live, &cx);
    let (storage, _) = out
        .committed_map_configs
        .get(&hs_ty)
        .expect("HashSet<&str> must commit");
    assert!(
        matches!(storage, MapStorage::AdaptiveStrMap { .. }),
        "StdHashSet<&str> must select MapStorage::AdaptiveStrMap, got {storage:?}"
    );
    let from_arr_body = out
        .bodies
        .get(&JsName::from("hs_from_arr"))
        .expect("HashSet::from([&str; 4]) must be replaced with MapOp::FromIter fast path");
    let from_arr_js = mires_jsast::jsast::stmt_to_string(&mires_jsast::jsast::function(
        "hs_from_arr",
        from_arr_body.parameters.clone(),
        from_arr_body.statements.clone(),
    ));
    assert!(
        from_arr_js.contains("new Set("),
        "HashSet::from([&str; 4]) must construct Set via `new Set($native0)`:\n{from_arr_js}"
    );
    assert!(
        !out.bodies.contains_key(&JsName::from("hs_from_custom")),
        "arbitrary custom iterator from_iter must stay unclassified without disqualifying HashSet"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "covers AdaptiveStrMap classification for Vec<u16>, &[u16], Vec<u8>, JsString and exclusion of non-string/HostHashMap keys"
)]
fn adaptive_str_map_commits_for_vec_u16_vec_u8_and_js_string_keys() {
    use mires_object::jir::types::{StructBoundaryKind, StructCandidate, StructMeta};

    let mut interns = Interns::new();
    let std_crate = 10u64;
    let alloc_crate = 3u64;
    let s_hm = interns.intern_str("HashMap");
    let s_hs = interns.intern_str("HashSet");
    let s_vec = interns.intern_str("Vec");
    let s_rs = interns.intern_str("RandomState");
    let s_js_str = interns.intern_str("JsString");
    let s_host_hm = interns.intern_str("HostHashMap");
    let s_hm_new = interns.intern_str("std::collections::hash_map::HashMap::new");
    let s_hs_new = interns.intern_str("std::collections::hash_set::HashSet::new");
    let l_hm_u16_new = interns.intern_str("hm_u16_new");
    let l_hs_u16_new = interns.intern_str("hs_u16_new");
    let l_hm_u8_new = interns.intern_str("hm_u8_new");
    let l_hm_jstr_new = interns.intern_str("hm_jstr_new");

    let unit = TypeId(1);
    let u16_ty = TypeId(2);
    let u8_ty = TypeId(3);
    let u32_ty = TypeId(4);
    let vec_u16_ty = TypeId(5);
    let vec_u8_ty = TypeId(6);
    let slice_u16_ty = TypeId(7);
    let ref_slice_u16_ty = TypeId(8);
    let js_str_ty = TypeId(9);
    let rs_ty = TypeId(10);
    let hm_u16_ty = TypeId(11);
    let hs_u16_ty = TypeId(12);
    let hm_u8_ty = TypeId(13);
    let hm_jstr_ty = TypeId(14);
    let host_hm_ty = TypeId(15);

    interns
        .types
        .insert(mk_desc(1, TypeKind::Tuple(Vec::new()), 0, false));
    interns.types.insert(mk_desc(
        2,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W16,
        },
        2,
        false,
    ));
    interns.types.insert(mk_desc(
        3,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W8,
        },
        1,
        false,
    ));
    interns.types.insert(mk_desc(
        4,
        TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        4,
        false,
    ));
    let mut vec_u16_d = mk_desc(
        5,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: alloc_crate,
                local_hash: 5,
            },
            args: vec![u16_ty],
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
    );
    vec_u16_d.layout = vec_u16_d
        .layout
        .with_drop(mires_object::jir::types::DropKind::Own);
    interns.types.insert(vec_u16_d);
    let mut vec_u8_d = mk_desc(
        6,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: alloc_crate,
                local_hash: 6,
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
    );
    vec_u8_d.layout = vec_u8_d
        .layout
        .with_drop(mires_object::jir::types::DropKind::Own);
    interns.types.insert(vec_u8_d);
    let mut slice_u16_d = mk_desc(7, TypeKind::Slice(u16_ty), 0, true);
    slice_u16_d.layout = LayoutFacts::unknown(false);
    interns.types.insert(slice_u16_d);
    interns.types.insert(mk_desc(
        8,
        TypeKind::Reference {
            pointee: slice_u16_ty,
            mutable: false,
        },
        8,
        false,
    ));
    interns.types.insert(mk_desc(
        9,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 20,
                local_hash: 9,
            },
            args: Vec::new(),
            abi: NominalAbi::Transparent,
            boundary: PinnedBoundary::Host,
            kind: AdtKind::Struct {
                name: s_js_str,
                fields: IndexVec::new(),
                meta: StructMeta {
                    boundary_kind: StructBoundaryKind::JsString,
                    ..StructMeta::default()
                },
            },
        },
        4,
        false,
    ));
    interns.types.insert(mk_desc(
        10,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: std_crate,
                local_hash: 10,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_rs,
                fields: IndexVec::new(),
                meta: StructMeta::default(),
            },
        },
        16,
        true,
    ));
    let mk_std_map = |id: u128, args: Vec<TypeId>, is_set: bool| {
        mk_desc(
            id,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: std_crate,
                    local_hash: id as u64,
                },
                args,
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: if is_set { s_hs } else { s_hm },
                    fields: IndexVec::new(),
                    meta: StructMeta {
                        boundary_kind: if is_set {
                            StructBoundaryKind::StdHashSet
                        } else {
                            StructBoundaryKind::StdHashMap
                        },
                        ..StructMeta::default()
                    },
                },
            },
            24,
            true,
        )
    };
    interns
        .types
        .insert(mk_std_map(11, vec![vec_u16_ty, u32_ty, rs_ty], false));
    interns
        .types
        .insert(mk_std_map(12, vec![vec_u16_ty, rs_ty], true));
    interns
        .types
        .insert(mk_std_map(13, vec![vec_u8_ty, u32_ty, rs_ty], false));
    interns
        .types
        .insert(mk_std_map(14, vec![js_str_ty, u32_ty, rs_ty], false));
    interns.types.insert(mk_desc(
        15,
        TypeKind::Adt {
            def: DefinitionId {
                crate_id: 20,
                local_hash: 15,
            },
            args: vec![js_str_ty, u32_ty],
            abi: NominalAbi::Transparent,
            boundary: PinnedBoundary::Host,
            kind: AdtKind::Struct {
                name: s_host_hm,
                fields: IndexVec::new(),
                meta: StructMeta {
                    boundary_kind: StructBoundaryKind::HostHashMap,
                    ..StructMeta::default()
                },
            },
        },
        8,
        true,
    ));

    // Direct predicate checks for all extended string key kinds + negative non-string / HostMap.
    assert!(map::key_ty_is_adaptive_str(
        &interns.types,
        &interns,
        vec_u16_ty
    ));
    assert!(map::key_ty_is_adaptive_str(
        &interns.types,
        &interns,
        ref_slice_u16_ty
    ));
    assert!(map::key_ty_is_adaptive_str(
        &interns.types,
        &interns,
        vec_u8_ty
    ));
    assert!(map::key_ty_is_adaptive_str(
        &interns.types,
        &interns,
        js_str_ty
    ));
    assert!(!map::key_ty_is_adaptive_str(
        &interns.types,
        &interns,
        u32_ty
    ));
    assert!(!map::is_adaptive_str_map_meta(
        &interns.types,
        &interns,
        mires_jir_ssa::repr::NativeMapMeta {
            map_ty: host_hm_ty,
            key_ty: js_str_ty,
            storage: mires_jir_ssa::repr::NativeMapStorage::JsMap {
                val_ty: u32_ty,
                unboxed_values: true,
                preserve_key: false,
                is_btree_str: false,
            },
            checks_hash_capacity: false,
        }
    ));

    let id_entry = ItemId {
        definition: DefinitionId {
            crate_id: 2,
            local_hash: 700,
        },
        instantiation: 700,
    };
    let mut eb = FuncBuilder::new(id_entry, mk_sig(vec![], unit));
    for (hash, link, ty) in [
        (701u64, l_hm_u16_new, hm_u16_ty),
        (702, l_hs_u16_new, hs_u16_ty),
        (703, l_hm_u8_new, hm_u8_ty),
        (704, l_hm_jstr_new, hm_jstr_ty),
    ] {
        let _ = eb.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: std_crate,
                            local_hash: hash,
                        },
                        instantiation: u128::from(hash),
                    },
                    link_name: link,
                },
                args: Vec::new(),
                semantic: CallSemantic::Ordinary,
                track_caller: CallerLocation::NotTracked,
            },
            ty,
            O,
        );
    }
    eb.terminate(FuncBuilder::ENTRY, RTerm::Return(None));

    let mut table = BTreeMap::new();
    let mut live = BTreeSet::new();
    for it in [
        mk_item(
            "entry",
            700,
            &interns,
            BodySemantic::Ordinary,
            mk_sig(vec![], unit),
            vec!["hm_u16_new", "hs_u16_new", "hm_u8_new", "hm_jstr_new"],
            true,
        ),
        mk_item_with_path(
            &interns,
            ItemPathSpec {
                name: "hm_u16_new",
                crate_id: std_crate,
                id_hash: 701,
                debug_path: "std::collections::hash_map::HashMap::new",
                path_id: s_hm_new,
                semantic: BodySemantic::Ordinary,
                sig: mk_sig(vec![], hm_u16_ty),
                refs: vec![],
                root: false,
            },
        ),
        mk_item_with_path(
            &interns,
            ItemPathSpec {
                name: "hs_u16_new",
                crate_id: std_crate,
                id_hash: 702,
                debug_path: "std::collections::hash_set::HashSet::new",
                path_id: s_hs_new,
                semantic: BodySemantic::Ordinary,
                sig: mk_sig(vec![], hs_u16_ty),
                refs: vec![],
                root: false,
            },
        ),
        mk_item_with_path(
            &interns,
            ItemPathSpec {
                name: "hm_u8_new",
                crate_id: std_crate,
                id_hash: 703,
                debug_path: "std::collections::hash_map::HashMap::new",
                path_id: s_hm_new,
                semantic: BodySemantic::Ordinary,
                sig: mk_sig(vec![], hm_u8_ty),
                refs: vec![],
                root: false,
            },
        ),
        mk_item_with_path(
            &interns,
            ItemPathSpec {
                name: "hm_jstr_new",
                crate_id: std_crate,
                id_hash: 704,
                debug_path: "std::collections::hash_map::HashMap::new",
                path_id: s_hm_new,
                semantic: BodySemantic::Ordinary,
                sig: mk_sig(vec![], hm_jstr_ty),
                refs: vec![],
                root: false,
            },
        ),
    ] {
        live.insert(it.name.clone());
        table.insert(it.name.clone(), it);
    }
    let mut funcs: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::new();
    funcs.insert(JsName::from("entry"), Ok(eb.finish()));

    let drop_glue = DropGlueIndex::default();
    let opts = Opts::for_profile(mires_object::opts::Profile::ReleaseSpeed);
    let heap = HeapPlan::default();
    let cx = ReprCx {
        opts: &opts,
        heap: &heap,
        drop_glue: &drop_glue,
    };
    let out = plan_and_commit(&table, &funcs, &live, &cx);
    for (ty, label) in [
        (hm_u16_ty, "StdHashMap<Vec<u16>, u32>"),
        (hs_u16_ty, "StdHashSet<Vec<u16>>"),
        (hm_u8_ty, "StdHashMap<Vec<u8>, u32>"),
        (hm_jstr_ty, "StdHashMap<JsString, u32>"),
    ] {
        let (storage, _) = out
            .committed_map_configs
            .get(&ty)
            .unwrap_or_else(|| panic!("{label} must commit"));
        assert!(
            matches!(storage, MapStorage::AdaptiveStrMap { .. }),
            "{label} must select MapStorage::AdaptiveStrMap, got {storage:?}"
        );
    }
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "covers FnPtrConstAuditor audited statics (LazyLock, StaticField, static mut), ZST/empty addresses, and fail-closed adversarial cases"
)]
fn fn_ptr_const_auditor_admits_audited_statics_and_zst_empty_addresses_and_fails_closed() {
    use mires_object::jir::semantic::{
        ConstTree, DirectItemRef, GlobalReference, NonEmpty, StaticBody, StaticRef, StaticStep,
    };
    use mires_object::jir::types::{SigAbi, SigDescriptor, StructBoundaryKind, StructMeta};

    #[derive(Clone, Copy, Debug, Eq, PartialEq)]
    enum Case {
        LazyLockStaticGlobal,
        LazyLockStaticField,
        MutableStaticOptions,
        ExportedStaticFailsClosed,
        RootStaticFailsClosed,
        BodylessExternStaticFailsClosed,
        TypePunnedStaticFailsClosed,
        NonZeroStaticOffsetFailsClosed,
        MutableStaticWithUnauditedWriteFailsClosed,
        ZstArrayAddressAllowed,
        EmptySliceAddressAllowed,
        NonZstAddressFailsClosed,
        NonEmptySliceAddressFailsClosed,
    }

    let run = |case: Case| -> bool {
        let mut interns = Interns::new();
        let std_crate = 10u64;
        let s_hm = interns.intern_str("HashMap");
        let s_rs = interns.intern_str("RandomState");
        let s_holder = interns.intern_str("LazyHolder");
        let s_f_cb = interns.intern_str("cb");
        let s_hm_new = interns.intern_str("std::collections::hash_map::HashMap::new");
        let l_hm_new = interns.intern_str("hm_new");
        let l_init = interns.intern_str("init_cb");
        let l_foreign = interns.intern_str("foreign_cb");
        let l_static = interns.intern_str("LAZY_STATIC");
        let l_bytes_static = interns.intern_str("BYTES_STATIC");

        let unit = TypeId(1);
        let u32_ty = TypeId(2);
        let rs_ty = TypeId(3);
        let hm_ty = TypeId(4);
        let fn_sig_id = interns.intern_sig(SigDescriptor {
            abi: SigAbi::Rust,
            inputs: vec![],
            output: hm_ty,
            track_caller: false,
            unwind: false,
        });
        let fn_ptr_ty = TypeId(5);
        let holder_ty = TypeId(6);
        let ref_holder_ty = TypeId(7);
        let ref_fn_ptr_ty = TypeId(8);
        let zst_arr_ty = TypeId(9);
        let ref_zst_arr_ty = TypeId(10);
        let slice_holder_ty = TypeId(11);
        let ref_slice_holder_ty = TypeId(12);
        let bytes_arr_ty = TypeId(13);
        let raw_ptr_fn_ty = TypeId(14);
        let mut_ref_holder_ty = TypeId(15);

        interns
            .types
            .insert(mk_desc(1, TypeKind::Tuple(Vec::new()), 0, false));
        interns.types.insert(mk_desc(
            2,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            4,
            false,
        ));
        interns.types.insert(mk_desc(
            3,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: std_crate,
                    local_hash: 3,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_rs,
                    fields: IndexVec::new(),
                    meta: StructMeta::default(),
                },
            },
            16,
            true,
        ));
        interns.types.insert(mk_desc(
            4,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: std_crate,
                    local_hash: 4,
                },
                args: vec![u32_ty, u32_ty, rs_ty],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_hm,
                    fields: IndexVec::new(),
                    meta: StructMeta {
                        boundary_kind: StructBoundaryKind::StdHashMap,
                        ..StructMeta::default()
                    },
                },
            },
            24,
            true,
        ));
        interns
            .types
            .insert(mk_desc(5, TypeKind::FnPtr { sig: fn_sig_id }, 4, false));
        interns.types.insert(mk_desc(
            6,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 6,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_holder,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_f_cb),
                        ty: fn_ptr_ty,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            4,
            true,
        ));
        let _ = mk_ref(&mut interns, 7, holder_ty, false);
        let _ = mk_ref(&mut interns, 8, fn_ptr_ty, false);
        interns.types.insert(mk_desc(
            9,
            TypeKind::Array {
                element: holder_ty,
                length: 0,
            },
            0,
            true,
        ));
        let _ = mk_ref(&mut interns, 10, zst_arr_ty, true);
        let mut slice_d = mk_desc(11, TypeKind::Slice(holder_ty), 0, true);
        slice_d.layout = LayoutFacts::unknown(false);
        interns.types.insert(slice_d);
        let _ = mk_ref(&mut interns, 12, slice_holder_ty, false);
        interns.types.insert(mk_desc(
            13,
            TypeKind::Array {
                element: u32_ty,
                length: 2,
            },
            8,
            true,
        ));
        interns.types.insert(mk_desc(
            14,
            TypeKind::RawPointer {
                pointee: fn_ptr_ty,
                mutable: false,
            },
            4,
            false,
        ));
        let _ = mk_ref(&mut interns, 15, holder_ty, true);

        let id_hm_new = ItemId {
            definition: DefinitionId {
                crate_id: std_crate,
                local_hash: 801,
            },
            instantiation: 801,
        };
        let id_init = ItemId {
            definition: DefinitionId {
                crate_id: 2,
                local_hash: 802,
            },
            instantiation: 802,
        };
        let id_entry = ItemId {
            definition: DefinitionId {
                crate_id: 2,
                local_hash: 800,
            },
            instantiation: 800,
        };
        let static_id = ItemId {
            definition: DefinitionId {
                crate_id: 2,
                local_hash: 803,
            },
            instantiation: 803,
        };
        let bytes_static_id = ItemId {
            definition: DefinitionId {
                crate_id: 2,
                local_hash: 804,
            },
            instantiation: 804,
        };
        let id_foreign = ItemId {
            definition: DefinitionId {
                crate_id: 2,
                local_hash: 805,
            },
            instantiation: 805,
        };

        let init_ref = DirectItemRef {
            item: id_init,
            link_name: l_init,
        };
        let foreign_ref = DirectItemRef {
            item: id_foreign,
            link_name: l_foreign,
        };
        let static_ref = StaticRef {
            definition: static_id.definition,
            link_name: l_static,
        };
        let bytes_static_ref = StaticRef {
            definition: bytes_static_id.definition,
            link_name: l_bytes_static,
        };

        // `init_cb() -> HashMap<u32, u32>`
        let mut ib = FuncBuilder::new(id_init, mk_sig(vec![], hm_ty));
        let m_new = ib.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: id_hm_new,
                    link_name: l_hm_new,
                },
                args: Vec::new(),
                semantic: CallSemantic::Ordinary,
                track_caller: CallerLocation::NotTracked,
            },
            hm_ty,
            O,
        );
        ib.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(m_new)));

        let mut eb = FuncBuilder::new(id_entry, mk_sig(vec![], unit));
        // Always reference the audited `init_cb` in a valid static (unless testing static cases)
        // so `fn() -> HashMap` is in `audited` and ONLY a taint into `unaudited` fails the test.
        let load_fp_from_static = |eb: &mut FuncBuilder| {
            let s_ptr = eb.op(
                FuncBuilder::ENTRY,
                OpKind::Const(ConstTree::Global {
                    target: GlobalReference::Static(static_ref),
                    offset: 0,
                }),
                ref_holder_ty,
                O,
            );
            let h = eb.op(FuncBuilder::ENTRY, OpKind::Deref(s_ptr), holder_ty, O);
            eb.op(
                FuncBuilder::ENTRY,
                OpKind::Field {
                    base: h,
                    variant: None,
                    field: 0,
                },
                fn_ptr_ty,
                O,
            )
        };
        let fp = match case {
            Case::LazyLockStaticGlobal
            | Case::ExportedStaticFailsClosed
            | Case::RootStaticFailsClosed
            | Case::BodylessExternStaticFailsClosed => load_fp_from_static(&mut eb),
            Case::LazyLockStaticField => {
                let f_ptr = eb.op(
                    FuncBuilder::ENTRY,
                    OpKind::Const(ConstTree::StaticField {
                        target: static_ref,
                        path: NonEmpty::single(StaticStep::Field(s_f_cb)),
                    }),
                    ref_fn_ptr_ty,
                    O,
                );
                eb.op(FuncBuilder::ENTRY, OpKind::Deref(f_ptr), fn_ptr_ty, O)
            }
            Case::MutableStaticOptions | Case::MutableStaticWithUnauditedWriteFailsClosed => {
                let s_ptr = eb.op(
                    FuncBuilder::ENTRY,
                    OpKind::Const(ConstTree::Global {
                        target: GlobalReference::Static(static_ref),
                        offset: 0,
                    }),
                    mut_ref_holder_ty,
                    O,
                );
                if case == Case::MutableStaticWithUnauditedWriteFailsClosed {
                    let bad_fp = eb.op(
                        FuncBuilder::ENTRY,
                        OpKind::Const(ConstTree::Global {
                            target: GlobalReference::Function(foreign_ref),
                            offset: 0,
                        }),
                        fn_ptr_ty,
                        O,
                    );
                    let new_h = eb.op(
                        FuncBuilder::ENTRY,
                        OpKind::Aggregate {
                            ty: holder_ty,
                            variant: 0,
                            fields: vec![bad_fp],
                            active_field: None,
                        },
                        holder_ty,
                        O,
                    );
                    eb.effect(
                        FuncBuilder::ENTRY,
                        OpKind::StoreThrough {
                            ptr: s_ptr,
                            v: new_h,
                        },
                        O,
                    );
                }
                let h = eb.op(FuncBuilder::ENTRY, OpKind::Deref(s_ptr), holder_ty, O);
                eb.op(
                    FuncBuilder::ENTRY,
                    OpKind::Field {
                        base: h,
                        variant: None,
                        field: 0,
                    },
                    fn_ptr_ty,
                    O,
                )
            }
            Case::TypePunnedStaticFailsClosed => {
                let _pun = eb.op(
                    FuncBuilder::ENTRY,
                    OpKind::Const(ConstTree::Global {
                        target: GlobalReference::Static(bytes_static_ref),
                        offset: 0,
                    }),
                    raw_ptr_fn_ty,
                    O,
                );
                load_fp_from_static(&mut eb)
            }
            Case::NonZeroStaticOffsetFailsClosed => {
                let _off = eb.op(
                    FuncBuilder::ENTRY,
                    OpKind::Const(ConstTree::Global {
                        target: GlobalReference::Static(static_ref),
                        offset: 4,
                    }),
                    ref_holder_ty,
                    O,
                );
                load_fp_from_static(&mut eb)
            }
            Case::ZstArrayAddressAllowed => {
                let _empty = eb.op(
                    FuncBuilder::ENTRY,
                    OpKind::Const(ConstTree::Address(4)),
                    ref_zst_arr_ty,
                    O,
                );
                load_fp_from_static(&mut eb)
            }
            Case::EmptySliceAddressAllowed => {
                let _empty = eb.op(
                    FuncBuilder::ENTRY,
                    OpKind::Const(ConstTree::SliceAddress {
                        address: 4,
                        length: 0,
                    }),
                    ref_slice_holder_ty,
                    O,
                );
                load_fp_from_static(&mut eb)
            }
            Case::NonZstAddressFailsClosed => {
                let _bad = eb.op(
                    FuncBuilder::ENTRY,
                    OpKind::Const(ConstTree::Address(4)),
                    ref_holder_ty,
                    O,
                );
                load_fp_from_static(&mut eb)
            }
            Case::NonEmptySliceAddressFailsClosed => {
                let _bad = eb.op(
                    FuncBuilder::ENTRY,
                    OpKind::Const(ConstTree::SliceAddress {
                        address: 4,
                        length: 1,
                    }),
                    ref_slice_holder_ty,
                    O,
                );
                load_fp_from_static(&mut eb)
            }
        };
        let _res = eb.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Indirect {
                    function: fp,
                    signature: fn_ptr_ty,
                },
                args: Vec::new(),
                semantic: CallSemantic::Ordinary,
                track_caller: CallerLocation::NotTracked,
            },
            hm_ty,
            O,
        );
        eb.terminate(FuncBuilder::ENTRY, RTerm::Return(None));

        let static_linkage = match case {
            Case::ExportedStaticFailsClosed => ItemLinkage::exported(JsName::from("LAZY_STATIC")),
            Case::RootStaticFailsClosed => ItemLinkage::rooted(JsName::from("LAZY_STATIC")),
            Case::LazyLockStaticGlobal
            | Case::LazyLockStaticField
            | Case::MutableStaticOptions
            | Case::BodylessExternStaticFailsClosed
            | Case::TypePunnedStaticFailsClosed
            | Case::NonZeroStaticOffsetFailsClosed
            | Case::MutableStaticWithUnauditedWriteFailsClosed
            | Case::ZstArrayAddressAllowed
            | Case::EmptySliceAddressAllowed
            | Case::NonZstAddressFailsClosed
            | Case::NonEmptySliceAddressFailsClosed => ItemLinkage::internal(),
        };
        let static_jir = if case == Case::BodylessExternStaticFailsClosed {
            crate::item::LinkJir::Synthesized
        } else {
            crate::item::LinkJir::from_decoded(
                crate::jir::summary::ItemSummary::synthetic_available(
                    JsName::from("LAZY_STATIC"),
                    Some(static_id),
                ),
                Body::Static(StaticBody {
                    item: static_id,
                    ty: holder_ty,
                    init: ConstTree::Aggregate(vec![ConstTree::Global {
                        target: GlobalReference::Function(init_ref),
                        offset: 0,
                    }]),
                    mutable: matches!(
                        case,
                        Case::MutableStaticOptions
                            | Case::MutableStaticWithUnauditedWriteFailsClosed
                    ),
                }),
                crate::jir::origin::OriginTable::empty(s_holder),
                std::sync::Arc::new(interns.clone()),
            )
        };
        let static_item = LinkItem {
            name: JsName::from("LAZY_STATIC"),
            kind: ItemKind::Static,
            js: String::new(),
            refs: BTreeSet::from([JsName::from("init_cb")]),
            zombies: Vec::new(),
            linkage: static_linkage,
            debug_path: "LAZY_STATIC".to_owned(),
            crate_name: "user".to_owned(),
            synthesized: None,
            map: crate::item::ItemMap::default(),
            dts: None,
            optimization: Default::default(),
            allocator_provider: Default::default(),
            jir: static_jir,
        };
        let bytes_static_item = LinkItem {
            name: JsName::from("BYTES_STATIC"),
            kind: ItemKind::Static,
            js: String::new(),
            refs: BTreeSet::new(),
            zombies: Vec::new(),
            linkage: ItemLinkage::internal(),
            debug_path: "BYTES_STATIC".to_owned(),
            crate_name: "user".to_owned(),
            synthesized: None,
            map: crate::item::ItemMap::default(),
            dts: None,
            optimization: Default::default(),
            allocator_provider: Default::default(),
            jir: crate::item::LinkJir::from_decoded(
                crate::jir::summary::ItemSummary::synthetic_available(
                    JsName::from("BYTES_STATIC"),
                    Some(bytes_static_id),
                ),
                Body::Static(StaticBody {
                    item: bytes_static_id,
                    ty: bytes_arr_ty,
                    init: ConstTree::Aggregate(vec![
                        ConstTree::Scalar {
                            bits: 0,
                            width: IntWidth::W32,
                        },
                        ConstTree::Scalar {
                            bits: 0,
                            width: IntWidth::W32,
                        },
                    ]),
                    mutable: false,
                }),
                crate::jir::origin::OriginTable::empty(s_holder),
                std::sync::Arc::new(interns.clone()),
            ),
        };
        let mut entry_refs = vec!["init_cb", "LAZY_STATIC"];
        if case == Case::TypePunnedStaticFailsClosed {
            entry_refs.push("BYTES_STATIC");
        }
        if case == Case::MutableStaticWithUnauditedWriteFailsClosed {
            entry_refs.push("foreign_cb");
        }
        let mut table = BTreeMap::new();
        let mut live = BTreeSet::new();
        let mut items = vec![
            mk_item(
                "entry",
                800,
                &interns,
                BodySemantic::Ordinary,
                mk_sig(vec![], unit),
                entry_refs,
                true,
            ),
            mk_item_with_path(
                &interns,
                ItemPathSpec {
                    name: "hm_new",
                    crate_id: std_crate,
                    id_hash: 801,
                    debug_path: "std::collections::hash_map::HashMap::new",
                    path_id: s_hm_new,
                    semantic: BodySemantic::Ordinary,
                    sig: mk_sig(vec![], hm_ty),
                    refs: vec![],
                    root: false,
                },
            ),
            mk_item(
                "init_cb",
                802,
                &interns,
                BodySemantic::Ordinary,
                mk_sig(vec![], hm_ty),
                vec!["hm_new"],
                false,
            ),
            static_item,
        ];
        if case == Case::TypePunnedStaticFailsClosed {
            items.push(bytes_static_item);
        }
        if case == Case::MutableStaticWithUnauditedWriteFailsClosed {
            items.push(LinkItem {
                name: JsName::from("foreign_cb"),
                kind: ItemKind::Fn,
                js: String::new(),
                refs: BTreeSet::new(),
                zombies: Vec::new(),
                linkage: ItemLinkage::internal(),
                debug_path: "foreign_cb".to_owned(),
                crate_name: "user".to_owned(),
                synthesized: None,
                map: crate::item::ItemMap::default(),
                dts: None,
                optimization: Default::default(),
                allocator_provider: Default::default(),
                jir: crate::item::LinkJir::Synthesized,
            });
        }
        for it in items {
            live.insert(it.name.clone());
            table.insert(it.name.clone(), it);
        }
        let mut funcs: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::new();
        funcs.insert(JsName::from("entry"), Ok(eb.finish()));
        funcs.insert(JsName::from("init_cb"), Ok(ib.finish()));

        let drop_glue = DropGlueIndex::default();
        let opts = Opts::for_profile(mires_object::opts::Profile::ReleaseSpeed);
        let heap = HeapPlan::default();
        let cx = ReprCx {
            opts: &opts,
            heap: &heap,
            drop_glue: &drop_glue,
        };
        plan_and_commit(&table, &funcs, &live, &cx)
            .committed_collections
            .contains_key(&hm_ty)
    };

    assert!(
        run(Case::LazyLockStaticGlobal),
        "reachable internal Body::Static Global must not taint audited FnPtr"
    );
    assert!(
        run(Case::LazyLockStaticField),
        "reachable internal Body::Static StaticField must not taint audited FnPtr"
    );
    assert!(
        run(Case::MutableStaticOptions),
        "reachable internal static mut with audited init/writes must not taint FnPtr"
    );
    assert!(
        run(Case::ZstArrayAddressAllowed),
        "ConstTree::Address on ZST pointee (&mut [T; 0]) must not taint FnPtr"
    );
    assert!(
        run(Case::EmptySliceAddressAllowed),
        "ConstTree::SliceAddress length=0 must not taint FnPtr"
    );

    assert!(
        !run(Case::ExportedStaticFailsClosed),
        "exported Body::Static must fail closed and taint FnPtr"
    );
    assert!(
        !run(Case::RootStaticFailsClosed),
        "root Body::Static must fail closed and taint FnPtr"
    );
    assert!(
        !run(Case::BodylessExternStaticFailsClosed),
        "bodyless external static must fail closed and taint FnPtr"
    );
    assert!(
        !run(Case::TypePunnedStaticFailsClosed),
        "type-punned static Global (*const fn() to [u32; 2]) must fail closed"
    );
    assert!(
        !run(Case::NonZeroStaticOffsetFailsClosed),
        "non-zero offset static Global must fail closed"
    );
    assert!(
        !run(Case::MutableStaticWithUnauditedWriteFailsClosed),
        "static mut written with unaudited fn ptr must fail closed"
    );
    assert!(
        !run(Case::NonZstAddressFailsClosed),
        "ConstTree::Address on non-ZST pointee must fail closed"
    );
    assert!(
        !run(Case::NonEmptySliceAddressFailsClosed),
        "ConstTree::SliceAddress length>0 must fail closed"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "covers HostHashMap<String, Rc<Element>> UnboxedDirect with get_mut shared reborrow + RcDrop + StoreThrough, values fold tuple, and fail-closed mutable escape"
)]
fn host_hashmap_rc_value_unboxed_with_shared_reborrow_get_mut_and_values_fold_and_fails_closed() {
    use mires_object::jir::semantic::{DirectItemRef, DropGlue, StandardOperation};
    use mires_object::jir::types::{StructBoundaryKind, StructCandidate, StructMeta};

    #[derive(Clone, Copy, Debug, Eq, PartialEq)]
    enum Case {
        UnboxedSharedReborrowAndValuesFold,
        EscapingMutRefFailsClosed,
        MapMutatingBarrierFailsClosed,
    }

    let run = |case: Case| -> bool {
        let mut interns = Interns::new();
        let host_crate = 20u64;
        let alloc_crate = 3u64;
        let s_host_hm = interns.intern_str("HashMap");
        let s_rc = interns.intern_str("Rc");
        let s_elem = interns.intern_str("Element");
        let s_ptr = interns.intern_str("ptr");
        let s_fx = interns.intern_str("x");
        let s_vals = interns.intern_str("Values");
        let s_hm_new = interns.intern_str("mires::collections::map::HostHashMap::new");
        let s_hm_gm = interns.intern_str("mires::collections::map::HostHashMap::get_mut");
        let s_hm_rm = interns.intern_str("mires::collections::map::HostHashMap::remove");
        let s_hm_vals = interns.intern_str("mires::collections::map::HostHashMap::values");
        let s_vals_next = interns.intern_str(
            "<mires::collections::map::Values as core::iter::traits::iterator::Iterator>::next",
        );
        let l_hm_new = interns.intern_str("hm_new");
        let l_hm_gm = interns.intern_str("hm_gm");
        let l_hm_rm = interns.intern_str("hm_rm");
        let l_hm_vals = interns.intern_str("hm_vals");
        let l_vals_next = interns.intern_str("vals_next");
        let l_rc_deref = interns.intern_str("rc_deref");
        let l_rc_clone = interns.intern_str("rc_clone");
        let l_rc_drop = interns.intern_str("rc_drop");
        let l_delta_apply = interns.intern_str("delta_apply");
        let l_fold_step = interns.intern_str("fold_step");
        let l_mut_sink = interns.intern_str("mut_sink");

        let unit = TypeId(1);
        let u32_ty = TypeId(2);
        let elem_ty = TypeId(3);
        let ref_elem = TypeId(4);
        let ptr_elem = TypeId(5);
        let rc_ty = TypeId(6);
        let ref_rc = TypeId(7);
        let mut_rc = TypeId(8);
        let opt_rc_ref = mk_option(&mut interns, 9, ref_rc);
        let opt_rc_mut = mk_option(&mut interns, 10, mut_rc);
        let hm_ty = TypeId(11);
        let ref_hm = TypeId(12);
        let mut_hm = TypeId(13);
        let ref_u32 = TypeId(14);
        let vals_ty = TypeId(15);
        let mut_vals = TypeId(16);
        let fold_tup = TypeId(17);
        let opt_rc = mk_option(&mut interns, 18, rc_ty);

        interns
            .types
            .insert(mk_desc(1, TypeKind::Tuple(Vec::new()), 0, false));
        interns.types.insert(mk_desc(
            2,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            4,
            false,
        ));
        interns.types.insert(mk_desc(
            3,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 3,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_elem,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_fx),
                        ty: u32_ty,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            4,
            true,
        ));
        let _ = mk_ref(&mut interns, 4, elem_ty, false);
        interns.types.insert(mk_desc(
            5,
            TypeKind::RawPointer {
                pointee: elem_ty,
                mutable: false,
            },
            4,
            false,
        ));
        // Direct (newtype-erased) `Rc<Element>` (`is_indirect = false`), matching real NativeRc.
        let mut rc_d = mk_desc(
            6,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: alloc_crate,
                    local_hash: 6,
                },
                args: vec![elem_ty],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_rc,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_ptr),
                        ty: ptr_elem,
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
        rc_d.layout = rc_d
            .layout
            .with_drop(mires_object::jir::types::DropKind::Own);
        interns.types.insert(rc_d);
        let _ = mk_ref(&mut interns, 7, rc_ty, false);
        let _ = mk_ref(&mut interns, 8, rc_ty, true);
        interns.types.insert(mk_desc(
            11,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: host_crate,
                    local_hash: 11,
                },
                args: vec![u32_ty, rc_ty],
                abi: NominalAbi::Transparent,
                boundary: PinnedBoundary::Host,
                kind: AdtKind::Struct {
                    name: s_host_hm,
                    fields: IndexVec::new(),
                    meta: StructMeta {
                        boundary_kind: StructBoundaryKind::HostHashMap,
                        ..StructMeta::default()
                    },
                },
            },
            8,
            true,
        ));
        let _ = mk_ref(&mut interns, 12, hm_ty, false);
        let _ = mk_ref(&mut interns, 13, hm_ty, true);
        let _ = mk_ref(&mut interns, 14, u32_ty, false);
        interns.types.insert(mk_desc(
            15,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: host_crate,
                    local_hash: 15,
                },
                args: vec![u32_ty, rc_ty],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_vals,
                    fields: IndexVec::new(),
                    meta: StructMeta::default(),
                },
            },
            8,
            true,
        ));
        let _ = mk_ref(&mut interns, 16, vals_ty, true);
        interns
            .types
            .insert(mk_desc(17, TypeKind::Tuple(vec![u32_ty, ref_rc]), 8, true));

        let id_entry = ItemId {
            definition: DefinitionId {
                crate_id: 2,
                local_hash: 900,
            },
            instantiation: 900,
        };
        let id_new = ItemId {
            definition: DefinitionId {
                crate_id: host_crate,
                local_hash: 901,
            },
            instantiation: 901,
        };
        let id_gm = ItemId {
            definition: DefinitionId {
                crate_id: host_crate,
                local_hash: 902,
            },
            instantiation: 902,
        };
        let id_rm = ItemId {
            definition: DefinitionId {
                crate_id: host_crate,
                local_hash: 903,
            },
            instantiation: 903,
        };
        let id_vals = ItemId {
            definition: DefinitionId {
                crate_id: host_crate,
                local_hash: 904,
            },
            instantiation: 904,
        };
        let id_vals_next = ItemId {
            definition: DefinitionId {
                crate_id: host_crate,
                local_hash: 905,
            },
            instantiation: 905,
        };
        let id_rc_deref = ItemId {
            definition: DefinitionId {
                crate_id: alloc_crate,
                local_hash: 906,
            },
            instantiation: 906,
        };
        let id_rc_clone = ItemId {
            definition: DefinitionId {
                crate_id: alloc_crate,
                local_hash: 907,
            },
            instantiation: 907,
        };
        let id_rc_drop = ItemId {
            definition: DefinitionId {
                crate_id: alloc_crate,
                local_hash: 908,
            },
            instantiation: 908,
        };
        let id_delta_apply = ItemId {
            definition: DefinitionId {
                crate_id: 2,
                local_hash: 909,
            },
            instantiation: 909,
        };
        let id_fold_step = ItemId {
            definition: DefinitionId {
                crate_id: 2,
                local_hash: 910,
            },
            instantiation: 910,
        };
        let id_mut_sink = ItemId {
            definition: DefinitionId {
                crate_id: 2,
                local_hash: 911,
            },
            instantiation: 911,
        };

        // `delta_apply(el: &Rc<Element>) -> Rc<Element>` calls NativeRcDeref + NativeRcClone.
        let mut db = FuncBuilder::new(id_delta_apply, mk_sig(vec![ref_rc], rc_ty));
        let dp = db.param(ref_rc, O);
        let _ = db.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: id_rc_deref,
                    link_name: l_rc_deref,
                },
                args: vec![dp],
                semantic: CallSemantic::Standard(StandardOperation::NativeRcDeref),
                track_caller: CallerLocation::NotTracked,
            },
            ref_elem,
            O,
        );
        let cloned_rc = db.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: id_rc_clone,
                    link_name: l_rc_clone,
                },
                args: vec![dp],
                semantic: CallSemantic::Standard(StandardOperation::NativeRcClone),
                track_caller: CallerLocation::NotTracked,
            },
            rc_ty,
            O,
        );
        db.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(cloned_rc)));

        // `fold_step(acc_and_el: (u32, &Rc<Element>)) -> Rc<Element>`: extracts field 1 & clones.
        let mut fb = FuncBuilder::new(id_fold_step, mk_sig(vec![fold_tup], rc_ty));
        let fp = fb.param(fold_tup, O);
        let fel = fb.op(
            FuncBuilder::ENTRY,
            OpKind::Field {
                base: fp,
                variant: None,
                field: 1,
            },
            ref_rc,
            O,
        );
        let frc = fb.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: id_rc_clone,
                    link_name: l_rc_clone,
                },
                args: vec![fel],
                semantic: CallSemantic::Ordinary,
                track_caller: CallerLocation::NotTracked,
            },
            rc_ty,
            O,
        );
        fb.terminate(FuncBuilder::ENTRY, RTerm::Return(Some(frc)));

        // `mut_sink(_: &mut Rc<Element>)`
        let mut sb = FuncBuilder::new(id_mut_sink, mk_sig(vec![mut_rc], unit));
        let _ = sb.param(mut_rc, O);
        sb.terminate(FuncBuilder::ENTRY, RTerm::Return(None));

        // `entry(k: &u32)`: exercises `values().next()` + WrapperTuple AND `get_mut()`.
        let mut eb = FuncBuilder::new(id_entry, mk_sig(vec![ref_u32], unit));
        let pk = eb.param(ref_u32, O);
        let m = eb.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: id_new,
                    link_name: l_hm_new,
                },
                args: Vec::new(),
                semantic: CallSemantic::Ordinary,
                track_caller: CallerLocation::NotTracked,
            },
            hm_ty,
            O,
        );
        let rm = eb.op(
            FuncBuilder::ENTRY,
            OpKind::BorrowView {
                root: Root::Value(m),
                path: Vec::new(),
                mutable: false,
            },
            ref_hm,
            O,
        );
        let vals = eb.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: id_vals,
                    link_name: l_hm_vals,
                },
                args: vec![rm],
                semantic: CallSemantic::Ordinary,
                track_caller: CallerLocation::NotTracked,
            },
            vals_ty,
            O,
        );
        let mvals = eb.op(
            FuncBuilder::ENTRY,
            OpKind::BorrowView {
                root: Root::Value(vals),
                path: Vec::new(),
                mutable: true,
            },
            mut_vals,
            O,
        );
        let v_opt = eb.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: id_vals_next,
                    link_name: l_vals_next,
                },
                args: vec![mvals],
                semantic: CallSemantic::Ordinary,
                track_caller: CallerLocation::NotTracked,
            },
            opt_rc_ref,
            O,
        );
        let v_ref = eb.op(
            FuncBuilder::ENTRY,
            OpKind::Field {
                base: v_opt,
                variant: Some(1),
                field: 0,
            },
            ref_rc,
            O,
        );
        let acc = eb.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Scalar {
                bits: 0,
                width: IntWidth::W32,
            }),
            u32_ty,
            O,
        );
        let tup = eb.op(
            FuncBuilder::ENTRY,
            OpKind::Aggregate {
                ty: fold_tup,
                variant: 0,
                fields: vec![acc, v_ref],
                active_field: None,
            },
            fold_tup,
            O,
        );
        let _ = eb.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: id_fold_step,
                    link_name: l_fold_step,
                },
                args: vec![tup],
                semantic: CallSemantic::Ordinary,
                track_caller: CallerLocation::NotTracked,
            },
            rc_ty,
            O,
        );
        let mm = eb.op(
            FuncBuilder::ENTRY,
            OpKind::BorrowView {
                root: Root::Value(m),
                path: Vec::new(),
                mutable: true,
            },
            mut_hm,
            O,
        );
        let gm_opt = eb.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: id_gm,
                    link_name: l_hm_gm,
                },
                args: vec![mm, pk],
                semantic: CallSemantic::Ordinary,
                track_caller: CallerLocation::NotTracked,
            },
            opt_rc_mut,
            O,
        );
        let gm_ref = eb.op(
            FuncBuilder::ENTRY,
            OpKind::Field {
                base: gm_opt,
                variant: Some(1),
                field: 0,
            },
            mut_rc,
            O,
        );
        match case {
            Case::UnboxedSharedReborrowAndValuesFold | Case::MapMutatingBarrierFailsClosed => {
                let reborrow = eb.op(
                    FuncBuilder::ENTRY,
                    OpKind::BorrowView {
                        root: Root::Value(gm_ref),
                        path: vec![Proj::Deref],
                        mutable: false,
                    },
                    ref_rc,
                    O,
                );
                let new_rc = eb.op(
                    FuncBuilder::ENTRY,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: id_delta_apply,
                            link_name: l_delta_apply,
                        },
                        args: vec![reborrow],
                        semantic: CallSemantic::Ordinary,
                        track_caller: CallerLocation::NotTracked,
                    },
                    rc_ty,
                    O,
                );
                if case == Case::MapMutatingBarrierFailsClosed {
                    let _ = eb.op(
                        FuncBuilder::ENTRY,
                        OpKind::Call {
                            callee: RCallee::Direct {
                                item: id_rm,
                                link_name: l_hm_rm,
                            },
                            args: vec![mm, pk],
                            semantic: CallSemantic::Ordinary,
                            track_caller: CallerLocation::NotTracked,
                        },
                        opt_rc,
                        O,
                    );
                }
                eb.effect(
                    FuncBuilder::ENTRY,
                    OpKind::Drop {
                        root: Root::Value(gm_ref),
                        path: vec![Proj::Deref],
                        glue: DropGlue::Direct(DirectItemRef {
                            item: id_rc_drop,
                            link_name: l_rc_drop,
                        }),
                    },
                    O,
                );
                eb.effect(
                    FuncBuilder::ENTRY,
                    OpKind::StoreThrough {
                        ptr: gm_ref,
                        v: new_rc,
                    },
                    O,
                );
            }
            Case::EscapingMutRefFailsClosed => {
                eb.effect(
                    FuncBuilder::ENTRY,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: id_mut_sink,
                            link_name: l_mut_sink,
                        },
                        args: vec![gm_ref],
                        semantic: CallSemantic::Ordinary,
                        track_caller: CallerLocation::NotTracked,
                    },
                    O,
                );
            }
        }
        eb.terminate(FuncBuilder::ENTRY, RTerm::Return(None));

        let mut entry_refs = vec![
            "hm_new",
            "hm_vals",
            "vals_next",
            "fold_step",
            "hm_gm",
            "delta_apply",
            "rc_drop",
        ];
        if case == Case::EscapingMutRefFailsClosed {
            entry_refs.push("mut_sink");
        }
        if case == Case::MapMutatingBarrierFailsClosed {
            entry_refs.push("hm_rm");
        }
        let mut table = BTreeMap::new();
        let mut live = BTreeSet::new();
        let mut items = vec![
            mk_item(
                "entry",
                900,
                &interns,
                BodySemantic::Ordinary,
                mk_sig(vec![ref_u32], unit),
                entry_refs,
                true,
            ),
            mk_item_with_path(
                &interns,
                ItemPathSpec {
                    name: "hm_new",
                    crate_id: host_crate,
                    id_hash: 901,
                    debug_path: "mires::collections::map::HostHashMap::new",
                    path_id: s_hm_new,
                    semantic: BodySemantic::Ordinary,
                    sig: mk_sig(vec![], hm_ty),
                    refs: vec![],
                    root: false,
                },
            ),
            mk_item_with_path(
                &interns,
                ItemPathSpec {
                    name: "hm_gm",
                    crate_id: host_crate,
                    id_hash: 902,
                    debug_path: "mires::collections::map::HostHashMap::get_mut",
                    path_id: s_hm_gm,
                    semantic: BodySemantic::Ordinary,
                    sig: mk_sig(vec![mut_hm, ref_u32], opt_rc_mut),
                    refs: vec![],
                    root: false,
                },
            ),
            mk_item_with_path(
                &interns,
                ItemPathSpec {
                    name: "hm_vals",
                    crate_id: host_crate,
                    id_hash: 904,
                    debug_path: "mires::collections::map::HostHashMap::values",
                    path_id: s_hm_vals,
                    semantic: BodySemantic::Ordinary,
                    sig: mk_sig(vec![ref_hm], vals_ty),
                    refs: vec![],
                    root: false,
                },
            ),
            mk_item_with_path(
                &interns,
                ItemPathSpec {
                    name: "vals_next",
                    crate_id: host_crate,
                    id_hash: 905,
                    debug_path: "<mires::collections::map::Values as core::iter::traits::iterator::Iterator>::next",
                    path_id: s_vals_next,
                    semantic: BodySemantic::Ordinary,
                    sig: mk_sig(vec![mut_vals], opt_rc_ref),
                    refs: vec![],
                    root: false,
                },
            ),
            mk_item(
                "rc_deref",
                906,
                &interns,
                BodySemantic::Standard(StandardOperation::NativeRcDeref),
                mk_sig(vec![ref_rc], ref_elem),
                vec![],
                false,
            ),
            mk_item(
                "rc_clone",
                907,
                &interns,
                BodySemantic::Standard(StandardOperation::NativeRcClone),
                mk_sig(vec![ref_rc], rc_ty),
                vec![],
                false,
            ),
            mk_item(
                "rc_drop",
                908,
                &interns,
                BodySemantic::Standard(StandardOperation::NativeRcDrop),
                mk_sig(vec![mut_rc], unit),
                vec![],
                false,
            ),
            mk_item(
                "delta_apply",
                909,
                &interns,
                BodySemantic::Ordinary,
                mk_sig(vec![ref_rc], rc_ty),
                vec!["rc_deref", "rc_clone"],
                false,
            ),
            mk_item(
                "fold_step",
                910,
                &interns,
                BodySemantic::Ordinary,
                mk_sig(vec![fold_tup], rc_ty),
                vec!["rc_clone"],
                false,
            ),
        ];
        if case == Case::EscapingMutRefFailsClosed {
            items.push(mk_item(
                "mut_sink",
                911,
                &interns,
                BodySemantic::Ordinary,
                mk_sig(vec![mut_rc], unit),
                vec![],
                false,
            ));
        }
        if case == Case::MapMutatingBarrierFailsClosed {
            items.push(mk_item_with_path(
                &interns,
                ItemPathSpec {
                    name: "hm_rm",
                    crate_id: host_crate,
                    id_hash: 903,
                    debug_path: "mires::collections::map::HostHashMap::remove",
                    path_id: s_hm_rm,
                    semantic: BodySemantic::Ordinary,
                    sig: mk_sig(vec![mut_hm, ref_u32], opt_rc),
                    refs: vec![],
                    root: false,
                },
            ));
        }
        for it in items {
            live.insert(it.name.clone());
            table.insert(it.name.clone(), it);
        }
        let mut funcs: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::new();
        funcs.insert(JsName::from("entry"), Ok(eb.finish()));
        funcs.insert(JsName::from("delta_apply"), Ok(db.finish()));
        funcs.insert(JsName::from("fold_step"), Ok(fb.finish()));
        if case == Case::EscapingMutRefFailsClosed {
            funcs.insert(JsName::from("mut_sink"), Ok(sb.finish()));
        }

        let mut drop_glue = DropGlueIndex::default();
        let dg_item = mk_item(
            "dg_rc",
            912,
            &interns,
            BodySemantic::DropGlue {
                ty: rc_ty,
                loop_bound: DropGlueLoop::General,
            },
            mk_sig(vec![mut_rc], unit),
            vec![],
            false,
        );
        let mut dgb = FuncBuilder::new(
            ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 912,
                },
                instantiation: 912,
            },
            mk_sig(vec![mut_rc], unit),
        );
        let _ = dgb.param(mut_rc, O);
        dgb.terminate(FuncBuilder::ENTRY, RTerm::Return(None));
        live.insert(dg_item.name.clone());
        table.insert(dg_item.name.clone(), dg_item);
        funcs.insert(JsName::from("dg_rc"), Ok(dgb.finish()));
        drop_glue.insert(rc_ty, "dg_rc".to_owned());

        let opts = Opts::for_profile(mires_object::opts::Profile::ReleaseSpeed);
        let heap = HeapPlan::default().with_native_rc(true);
        let cx = ReprCx {
            opts: &opts,
            heap: &heap,
            drop_glue: &drop_glue,
        };
        let out = plan_and_commit(&table, &funcs, &live, &cx);
        let (storage, _) = out
            .committed_map_configs
            .get(&hm_ty)
            .expect("HostHashMap<u32, Rc<Element>> must commit");
        storage.is_unboxed_js_map()
    };

    assert!(
        run(Case::UnboxedSharedReborrowAndValuesFold),
        "HostHashMap<u32, Rc<Element>> with identity-free get_mut shared reborrow + RcDrop + values fold must select UnboxedDirect"
    );
    assert!(
        !run(Case::EscapingMutRefFailsClosed),
        "escaping &mut Rc<Element> from get_mut must fail closed to BoxedSlot"
    );
    assert!(
        !run(Case::MapMutatingBarrierFailsClosed),
        "map-mutating call between get_mut and StoreThrough must fail closed to BoxedSlot"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "covers ObjIdRawPtrMode with interior SetField, multi-branch unborrowed CellStore, Rc<T> WriteViaMove/RefCell, and all inline-overwrite fail-closed cases"
)]
fn obj_id_raw_ptr_admits_interior_mutability_and_rc_vec_ops_and_fails_closed_on_inline_overwrite() {
    use crate::lower::semantic_ops::map::ObjIdRawPtrMode;
    use mires_jir_ssa::repr::{BlockTarget, SwitchCase};
    use mires_object::jir::semantic::StandardOperation;
    use mires_object::jir::types::{StructBoundaryKind, StructCandidate, StructMeta};

    #[derive(Clone, Copy, Debug, Eq, PartialEq)]
    enum Case {
        InteriorMutAndRcContainerOpsAllowed,
        SetFieldInlinePointeeFailsClosed,
        BorrowedMultiStoreCellFailsClosed,
        WriteViaMoveInlinePointeeFailsClosed,
        RefCellInlinePointeeFailsClosed,
        RcGetMutFailsClosed,
    }

    let run = |case: Case| -> Option<ObjIdRawPtrMode> {
        let mut interns = Interns::new();
        let std_crate = 10u64;
        let alloc_crate = 3u64;
        let s_hm = interns.intern_str("HashMap");
        let s_rs = interns.intern_str("RandomState");
        let s_schema = interns.intern_str("Schema");
        let s_outer = interns.intern_str("Outer");
        let s_rc = interns.intern_str("Rc");
        let s_refcell = interns.intern_str("RefCell");
        let s_fx = interns.intern_str("flag");
        let s_fi = interns.intern_str("inner");
        let s_hm_new = interns.intern_str("std::collections::hash_map::HashMap::new");
        let s_hm_ins = interns.intern_str("std::collections::hash_map::HashMap::insert");
        let l_hm_new = interns.intern_str("hm_new");
        let l_hm_ins = interns.intern_str("hm_ins");
        let l_write_via_move = interns.intern_str("write_via_move");
        let l_refcell_bm = interns.intern_str("refcell_borrow_mut");
        let l_rc_get_mut = interns.intern_str("rc_get_mut");

        let unit = TypeId(1);
        let u32_ty = TypeId(2);
        let schema_ty = TypeId(3);
        let ptr_schema = TypeId(4);
        let ref_schema = TypeId(5);
        let rc_schema = TypeId(6);
        let mut_ptr_rc = TypeId(7);
        let mut_ptr_schema = TypeId(8);
        let mut_ptr_ptr_schema = TypeId(9);
        let outer_ty = TypeId(10);
        let refcell_rc = TypeId(11);
        let ref_refcell_rc = TypeId(12);
        let refcell_schema = TypeId(13);
        let ref_refcell_schema = TypeId(14);
        let mut_rc_schema = TypeId(15);
        let rs_ty = TypeId(16);
        let hm_ty = TypeId(17);
        let mut_hm = TypeId(18);
        let opt_u32 = mk_option(&mut interns, 19, u32_ty);
        let bool_ty = TypeId(20);

        interns
            .types
            .insert(mk_desc(1, TypeKind::Tuple(Vec::new()), 0, false));
        interns.types.insert(mk_desc(
            2,
            TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            4,
            false,
        ));
        interns.types.insert(mk_desc(
            3,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 3,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_schema,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_fx),
                        ty: u32_ty,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            4,
            true,
        ));
        let mut ptr_schema_d = mk_desc(
            4,
            TypeKind::RawPointer {
                pointee: schema_ty,
                mutable: false,
            },
            4,
            false,
        );
        ptr_schema_d.js.shape = JsShape::Pointer(PointerForm::Slot);
        interns.types.insert(ptr_schema_d);
        let _ = mk_ref(&mut interns, 5, schema_ty, false);
        interns.types.insert(mk_desc(
            6,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: alloc_crate,
                    local_hash: 6,
                },
                args: vec![schema_ty],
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
            false,
        ));
        interns.types.insert(mk_desc(
            7,
            TypeKind::RawPointer {
                pointee: rc_schema,
                mutable: true,
            },
            4,
            false,
        ));
        interns.types.insert(mk_desc(
            8,
            TypeKind::RawPointer {
                pointee: schema_ty,
                mutable: true,
            },
            4,
            false,
        ));
        interns.types.insert(mk_desc(
            9,
            TypeKind::RawPointer {
                pointee: ptr_schema,
                mutable: true,
            },
            4,
            false,
        ));
        interns.types.insert(mk_desc(
            10,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 2,
                    local_hash: 10,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_outer,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_fi),
                        ty: schema_ty,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            4,
            true,
        ));
        interns.types.insert(mk_desc(
            11,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 11,
                },
                args: vec![rc_schema],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_refcell,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_fi),
                        ty: rc_schema,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            8,
            true,
        ));
        let _ = mk_ref(&mut interns, 12, refcell_rc, false);
        interns.types.insert(mk_desc(
            13,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 13,
                },
                args: vec![schema_ty],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_refcell,
                    fields: IndexVec::from(vec![FieldDescriptor {
                        key: FieldKey::Name(s_fi),
                        ty: schema_ty,
                        offset: 0,
                    }]),
                    meta: StructMeta::default(),
                },
            },
            8,
            true,
        ));
        let _ = mk_ref(&mut interns, 14, refcell_schema, false);
        let _ = mk_ref(&mut interns, 15, rc_schema, true);
        interns.types.insert(mk_desc(
            16,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: std_crate,
                    local_hash: 16,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_rs,
                    fields: IndexVec::new(),
                    meta: StructMeta::default(),
                },
            },
            16,
            true,
        ));
        interns.types.insert(mk_desc(
            17,
            TypeKind::Adt {
                def: DefinitionId {
                    crate_id: std_crate,
                    local_hash: 17,
                },
                args: vec![ptr_schema, u32_ty, rs_ty],
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: s_hm,
                    fields: IndexVec::new(),
                    meta: StructMeta {
                        boundary_kind: StructBoundaryKind::StdHashMap,
                        ..StructMeta::default()
                    },
                },
            },
            24,
            true,
        ));
        let _ = mk_ref(&mut interns, 18, hm_ty, true);
        interns.types.insert(mk_desc(20, TypeKind::Bool, 1, false));

        let id_entry = ItemId {
            definition: DefinitionId {
                crate_id: 2,
                local_hash: 950,
            },
            instantiation: 950,
        };
        let id_new = ItemId {
            definition: DefinitionId {
                crate_id: std_crate,
                local_hash: 951,
            },
            instantiation: 951,
        };
        let id_ins = ItemId {
            definition: DefinitionId {
                crate_id: std_crate,
                local_hash: 952,
            },
            instantiation: 952,
        };
        let id_refcell_bm = ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 953,
            },
            instantiation: 953,
        };
        let id_rc_get_mut = ItemId {
            definition: DefinitionId {
                crate_id: alloc_crate,
                local_hash: 954,
            },
            instantiation: 954,
        };

        let entry_sig = mk_sig(
            vec![
                ref_schema,
                bool_ty,
                rc_schema,
                mut_ptr_rc,
                mut_ptr_schema,
                mut_ptr_ptr_schema,
                outer_ty,
                ref_refcell_rc,
                ref_refcell_schema,
                mut_rc_schema,
            ],
            unit,
        );
        let mut eb = FuncBuilder::new(id_entry, entry_sig.clone());
        let p_sref = eb.param(ref_schema, O);
        let p_cond = eb.param(bool_ty, O);
        let p_rc = eb.param(rc_schema, O);
        let p_dst_rc = eb.param(mut_ptr_rc, O);
        let p_dst_s = eb.param(mut_ptr_schema, O);
        let p_dst_p = eb.param(mut_ptr_ptr_schema, O);
        let p_outer = eb.param(outer_ty, O);
        let p_refcell_rc = eb.param(ref_refcell_rc, O);
        let p_refcell_s = eb.param(ref_refcell_schema, O);
        let p_mut_rc = eb.param(mut_rc_schema, O);

        // Store `&Schema` in a local cell and extract `*const Schema` via `RawView { Root::Cell, [Deref] }`.
        let ref_cell = eb.cell(ref_schema, false, O);
        eb.effect(
            FuncBuilder::ENTRY,
            OpKind::CellStore {
                cell: ref_cell,
                v: p_sref,
            },
            O,
        );
        let raw_k = eb.op(
            FuncBuilder::ENTRY,
            OpKind::RawView {
                root: Root::Cell(ref_cell),
                path: vec![Proj::Deref],
                mutable: false,
            },
            ptr_schema,
            O,
        );
        let m = eb.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: id_new,
                    link_name: l_hm_new,
                },
                args: Vec::new(),
                semantic: CallSemantic::Ordinary,
                track_caller: CallerLocation::NotTracked,
            },
            hm_ty,
            O,
        );
        let mm = eb.op(
            FuncBuilder::ENTRY,
            OpKind::BorrowView {
                root: Root::Value(m),
                path: Vec::new(),
                mutable: true,
            },
            mut_hm,
            O,
        );
        let one = eb.op(
            FuncBuilder::ENTRY,
            OpKind::Const(ConstTree::Scalar {
                bits: 1,
                width: IntWidth::W32,
            }),
            u32_ty,
            O,
        );
        let _ = eb.op(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: id_ins,
                    link_name: l_hm_ins,
                },
                args: vec![mm, raw_k, one],
                semantic: CallSemantic::Ordinary,
                track_caller: CallerLocation::NotTracked,
            },
            opt_u32,
            O,
        );

        // Positive operations that preserve `Schema` slot stability:
        // 1) Interior `SetField` mutating non-`Schema` field `flag: u32` inside `Schema`.
        let s_val1 = eb.op(
            FuncBuilder::ENTRY,
            OpKind::Aggregate {
                ty: schema_ty,
                variant: 0,
                fields: vec![one],
                active_field: None,
            },
            schema_ty,
            O,
        );
        let s_val2 = eb.op(
            FuncBuilder::ENTRY,
            OpKind::Aggregate {
                ty: schema_ty,
                variant: 0,
                fields: vec![one],
                active_field: None,
            },
            schema_ty,
            O,
        );
        eb.effect(
            FuncBuilder::ENTRY,
            OpKind::SetField {
                base: s_val1,
                variant: None,
                field: 0,
                v: one,
            },
            O,
        );
        // 2) `WriteViaMove` on `*mut Rc<Schema>` + `Rc<Schema>` and `*mut *const Schema` + `*const Schema`.
        eb.effect(
            FuncBuilder::ENTRY,
            OpKind::Intrinsic {
                name: l_write_via_move,
                types: vec![rc_schema],
                args: vec![p_dst_rc, p_rc],
                fallback: None,
                track_caller: CallerLocation::NotTracked,
            },
            O,
        );
        eb.effect(
            FuncBuilder::ENTRY,
            OpKind::Intrinsic {
                name: l_write_via_move,
                types: vec![ptr_schema],
                args: vec![p_dst_p, raw_k],
                fallback: None,
                track_caller: CallerLocation::NotTracked,
            },
            O,
        );
        // 3) `RefCellBorrowMut` on `&RefCell<Rc<Schema>>`.
        eb.effect(
            FuncBuilder::ENTRY,
            OpKind::Call {
                callee: RCallee::Direct {
                    item: id_refcell_bm,
                    link_name: l_refcell_bm,
                },
                args: vec![p_refcell_rc],
                semantic: CallSemantic::Standard(StandardOperation::RefCellBorrowMut),
                track_caller: CallerLocation::NotTracked,
            },
            O,
        );
        // 4) Multi-branch `CellStore` on an unborrowed local `Cell<Schema>` (or borrowed in fail case).
        let local_s_cell = eb.cell(schema_ty, false, O);
        let bb_t = eb.block();
        let bb_f = eb.block();
        let bb_j = eb.block();
        eb.terminate(
            FuncBuilder::ENTRY,
            RTerm::Switch {
                scrut: p_cond,
                scrut_ty: bool_ty,
                cases: vec![SwitchCase {
                    value: 1,
                    target: BlockTarget::bare(bb_t),
                }],
                default: BlockTarget::bare(bb_f),
            },
        );
        eb.effect(
            bb_t,
            OpKind::CellStore {
                cell: local_s_cell,
                v: s_val1,
            },
            O,
        );
        eb.terminate(bb_t, RTerm::Goto(BlockTarget::bare(bb_j)));
        eb.effect(
            bb_f,
            OpKind::CellStore {
                cell: local_s_cell,
                v: s_val2,
            },
            O,
        );
        eb.terminate(bb_f, RTerm::Goto(BlockTarget::bare(bb_j)));

        match case {
            Case::InteriorMutAndRcContainerOpsAllowed => {}
            Case::SetFieldInlinePointeeFailsClosed => {
                eb.effect(
                    bb_j,
                    OpKind::SetField {
                        base: p_outer,
                        variant: None,
                        field: 0,
                        v: s_val1,
                    },
                    O,
                );
            }
            Case::BorrowedMultiStoreCellFailsClosed => {
                let _ = eb.op(
                    bb_j,
                    OpKind::BorrowView {
                        root: Root::Cell(local_s_cell),
                        path: Vec::new(),
                        mutable: false,
                    },
                    ref_schema,
                    O,
                );
            }
            Case::WriteViaMoveInlinePointeeFailsClosed => {
                eb.effect(
                    bb_j,
                    OpKind::Intrinsic {
                        name: l_write_via_move,
                        types: vec![schema_ty],
                        args: vec![p_dst_s, s_val1],
                        fallback: None,
                        track_caller: CallerLocation::NotTracked,
                    },
                    O,
                );
            }
            Case::RefCellInlinePointeeFailsClosed => {
                eb.effect(
                    bb_j,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: id_refcell_bm,
                            link_name: l_refcell_bm,
                        },
                        args: vec![p_refcell_s],
                        semantic: CallSemantic::Standard(StandardOperation::RefCellBorrowMut),
                        track_caller: CallerLocation::NotTracked,
                    },
                    O,
                );
            }
            Case::RcGetMutFailsClosed => {
                eb.effect(
                    bb_j,
                    OpKind::Call {
                        callee: RCallee::Direct {
                            item: id_rc_get_mut,
                            link_name: l_rc_get_mut,
                        },
                        args: vec![p_mut_rc],
                        semantic: CallSemantic::Standard(StandardOperation::RcGetMut),
                        track_caller: CallerLocation::NotTracked,
                    },
                    O,
                );
            }
        }
        eb.terminate(bb_j, RTerm::Return(None));

        let mut table = BTreeMap::new();
        let mut live = BTreeSet::new();
        for it in [
            mk_item(
                "entry",
                950,
                &interns,
                BodySemantic::Ordinary,
                entry_sig,
                vec!["hm_new", "hm_ins"],
                true,
            ),
            mk_item_with_path(
                &interns,
                ItemPathSpec {
                    name: "hm_new",
                    crate_id: std_crate,
                    id_hash: 951,
                    debug_path: "std::collections::hash_map::HashMap::new",
                    path_id: s_hm_new,
                    semantic: BodySemantic::Ordinary,
                    sig: mk_sig(vec![], hm_ty),
                    refs: vec![],
                    root: false,
                },
            ),
            mk_item_with_path(
                &interns,
                ItemPathSpec {
                    name: "hm_ins",
                    crate_id: std_crate,
                    id_hash: 952,
                    debug_path: "std::collections::hash_map::HashMap::insert",
                    path_id: s_hm_ins,
                    semantic: BodySemantic::Ordinary,
                    sig: mk_sig(vec![mut_hm, ptr_schema, u32_ty], opt_u32),
                    refs: vec![],
                    root: false,
                },
            ),
        ] {
            live.insert(it.name.clone());
            table.insert(it.name.clone(), it);
        }
        let mut funcs: BTreeMap<JsName, Result<Func, Decline>> = BTreeMap::new();
        funcs.insert(JsName::from("entry"), Ok(eb.finish()));

        let drop_glue = DropGlueIndex::default();
        let opts = Opts::for_profile(mires_object::opts::Profile::ReleaseSpeed);
        let heap = HeapPlan::default();
        let cx = ReprCx {
            opts: &opts,
            heap: &heap,
            drop_glue: &drop_glue,
        };
        let out = plan_and_commit(&table, &funcs, &live, &cx);
        out.committed_map_proofs
            .get(&hm_ty)
            .and_then(|p| p.obj_id_raw_ptr)
    };

    assert_eq!(
        run(Case::InteriorMutAndRcContainerOpsAllowed),
        Some(ObjIdRawPtrMode::UnwrapSlotToObj),
        "interior non-pointee SetField, multi-branch unborrowed CellStore, and Rc/ptr container ops must prove UnwrapSlotToObj"
    );
    assert_eq!(
        run(Case::SetFieldInlinePointeeFailsClosed),
        None,
        "SetField overwriting an inline pointee field must fail closed"
    );
    assert_eq!(
        run(Case::BorrowedMultiStoreCellFailsClosed),
        None,
        "borrowed local Cell with multiple stores must fail closed"
    );
    assert_eq!(
        run(Case::WriteViaMoveInlinePointeeFailsClosed),
        None,
        "WriteViaMove overwriting inline pointee slot must fail closed"
    );
    assert_eq!(
        run(Case::RefCellInlinePointeeFailsClosed),
        None,
        "RefCell::borrow_mut on inline RefCell<pointee> must fail closed"
    );
    assert_eq!(
        run(Case::RcGetMutFailsClosed),
        None,
        "Rc::get_mut on &mut Rc<pointee> must fail closed"
    );
}
