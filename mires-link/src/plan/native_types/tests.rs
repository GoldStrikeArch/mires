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
    for name in ["m_new", "m_insert", "m_drop"] {
        assert!(
            out_ok
                .ssa_bodies
                .contains_key(&JsName::new(name.to_owned())),
            "expected SSA native map body for {name}"
        );
    }
    for name in ["m_iter", "it_next", "it_size_hint", "it_len", "m_clone"] {
        assert!(
            out_ok.bodies.contains_key(&JsName::new(name.to_owned())),
            "expected native body for {name}"
        );
    }
    let insert_func = &out_ok.ssa_bodies[&JsName::new("m_insert".to_owned())];
    let has_preserve_insert = insert_func.blocks.iter().any(|b| {
        b.plain_ops.iter().any(|op| {
            matches!(
                &op.kind,
                OpKind::NativeMap(m)
                    if m.meta.preserve_key()
                        && matches!(
                            &m.action,
                            mires_jir_ssa::repr::NativeMapAction::Insert { key, .. }
                                if key.preserve_orig().is_some()
                        )
            )
        })
    });
    assert!(
        has_preserve_insert,
        "ordered OwnedString map SSA insert must set preserve_key and preserve_orig"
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
    let audited_traits = BTreeSet::new();
    let unaudited_traits = BTreeSet::new();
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
        let shared = SharedFuncAudit {
            table: &table,
            core_crate_id: None,
            supported_map_items: &supported,
            active_maps: &active_maps,
            active_iter_types: &active_iters,
            audited_vtables: &audited_vtables,
            audited_traits: &audited_traits,
            unaudited_traits: &unaudited_traits,
            fn_ptr_audit: &fn_ptr_audit,
            is_audited_fn: &is_audited_fn,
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
