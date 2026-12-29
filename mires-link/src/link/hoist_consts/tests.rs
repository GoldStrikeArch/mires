#![allow(
    clippy::too_many_lines,
    reason = "unit tests build multi-item link fixtures inline"
)]

use std::collections::{BTreeMap, BTreeSet};

use crate::item::{ItemKind, JsName, LinkItem, Linkage};
use crate::jir::semantic::{CallSemantic, Callee, HostPayload, Terminator};
use crate::jir::types::{FieldKey, TypeId, TypeKind};
use crate::jir::{DefinitionId, Interns, ItemId};
use crate::jsast::{self, ArrowBody, AssignTarget, BinOp, Expr, Stmt, SwitchCase, UnOp};
use crate::lower::LoweredItem;
use crate::opt::OptStats;
use crate::opts::{EcmaTarget, Opts};
use crate::sourcemap::item_map;

use super::exclusions::{collect_js_text_tokens_and_strings, collect_program_exclusions};
use super::{run, LoweredRow};

type TestRunOutput = (
    BTreeMap<JsName, LinkItem>,
    Vec<LoweredRow>,
    BTreeSet<JsName>,
    BTreeSet<JsName>,
    bool,
);

fn test_run(opts: Opts, items: Vec<(&str, Stmt)>) -> TestRunOutput {
    let mut table = BTreeMap::new();
    let mut defined = BTreeSet::new();
    let mut live = BTreeSet::new();
    let mut lowered = Vec::new();
    for (name, decl) in items {
        let js_name = JsName::new(name.to_owned());
        let refs = super::super::compile::refs_of(&decl, &js_name);
        defined.insert(js_name.clone());
        live.insert(js_name.clone());
        lowered.push((
            js_name,
            Ok(LoweredItem {
                decl,
                refs,
                zombies: Vec::new(),
                loc: None,
                names: Vec::new(),
                dts: None,
                js_alloc_origins: Vec::new(),
                bigints: BTreeSet::new(),
                hoisted_consts: BTreeMap::new(),
            }),
            OptStats::default(),
            None,
        ));
    }
    let added = run(
        &mut table,
        &mut lowered,
        &mut defined,
        &mut live,
        &opts,
        false,
    );
    (table, lowered, defined, live, added)
}

#[test]
fn hoists_nested_loop_lookup_table_to_module_const() {
    // `function crc(i) { while (true) { let t = [0,1,2,3,4,5,6,7]; return t[i]; } }`
    let table_elems: Vec<Expr> = (0..8).map(|n| Expr::Num(n as f64)).collect();
    let fn_stmt = jsast::function(
        "crc",
        vec!["i".to_owned()],
        vec![Stmt::LoopForever(vec![
            Stmt::Let("t".to_owned(), Some(jsast::array(table_elems))),
            Stmt::Return(Some(Expr::Index(
                Box::new(Expr::Ident("t".to_owned())),
                Box::new(Expr::Ident("i".to_owned())),
            ))),
        ])],
    );
    let opts = crate::opts::Opts::default().with_optimizer(crate::opts::OptimizerConfig::on());
    let (table, lowered, defined, live, added) = test_run(opts, vec![("crc", fn_stmt)]);
    assert!(added);
    assert_eq!(table.len(), 1);
    let (hc_name, hc_item) = table.iter().next().unwrap();
    assert_eq!(hc_item.kind, ItemKind::Const);
    assert!(
        hc_item.js.contains("[0, 1, 2, 3, 4, 5, 6, 7]") || hc_item.js.contains("[0,1,2,3,4,5,6,7]")
    );
    assert!(defined.contains(hc_name) && live.contains(hc_name));
    let Ok(item) = &lowered[0].1 else {
        unreachable!()
    };
    assert!(item.refs.contains(hc_name));
    let rendered = jsast::program_to_string_styled_for_target(
        std::slice::from_ref(&item.decl),
        jsast::Style::compact(),
        EcmaTarget::Latest,
    );
    assert!(
        !rendered.contains("let t"),
        "hoisted local declaration stripped: {rendered}"
    );
    assert!(rendered.contains(hc_name.as_str()));
}

#[test]
fn hoists_in_loop_location_bigint_es2018_and_shared_unreachable_helper() {
    let loc = jsast::object(vec![
        ("filename".to_owned(), Expr::Str("lib.rs".to_owned())),
        ("line".to_owned(), Expr::Num(42.0)),
        ("col".to_owned(), Expr::Num(7.0)),
    ]);
    let unreachable_throw = || {
        Stmt::Throw(jsast::call(
            jsast::member(jsast::id("__rt"), "abort_error"),
            vec![jsast::new(
                jsast::id("Error"),
                vec![Expr::Str("mires: entered unreachable code".to_owned())],
            )],
        ))
    };
    let fn_stmt = jsast::function(
        "demo",
        vec!["c".to_owned()],
        vec![Stmt::LoopForever(vec![
            Stmt::ExprStmt(jsast::call(
                jsast::id("use_vals"),
                vec![loc, Expr::BigInt("12345678901234567890".to_owned())],
            )),
            Stmt::If(
                Expr::Ident("c".to_owned()),
                vec![unreachable_throw()],
                Some(vec![unreachable_throw()]),
            ),
        ])],
    );
    let opts = crate::opts::Opts::default()
        .with_optimizer(crate::opts::OptimizerConfig::on())
        .with_ecma_target(EcmaTarget::Es2018);
    let (table, lowered, _, _, added) = test_run(opts, vec![("demo", fn_stmt.clone())]);
    assert!(added);
    // Expect 1 constant (loc) and 1 unreachable helper function ($ur_0); BigInt constants are
    // left for `lower::bigint::hoist` so they get load-safe `$BI_ok`/`$BI_no()` guards.
    assert_eq!(table.len(), 2);
    assert_eq!(
        table.values().filter(|i| i.kind == ItemKind::Const).count(),
        1
    );
    assert_eq!(table.values().filter(|i| i.kind == ItemKind::Fn).count(), 1);
    let Ok(item) = &lowered[0].1 else {
        unreachable!()
    };
    let rendered = jsast::program_to_string_styled_for_target(
        std::slice::from_ref(&item.decl),
        jsast::Style::compact(),
        EcmaTarget::Es2018,
    );
    assert!(
        !rendered.contains("entered unreachable code"),
        "throws outlined: {rendered}"
    );
    assert!(
        rendered.contains("BigInt(\"12345678901234567890\")"),
        "BigInt left for lower::bigint::hoist on Es2018: {rendered}"
    );
    assert!(
        !rendered.contains("lib.rs"),
        "in-loop Location hoisted: {rendered}"
    );

    // Optimizer off must NOT hoist anything.
    let off_opts =
        crate::opts::Opts::default().with_optimizer(crate::opts::OptimizerConfig::default());
    let (off_table, _, _, _, off_added) = test_run(off_opts, vec![("demo", fn_stmt)]);
    assert!(!off_added);
    assert!(off_table.is_empty());
}

#[test]
fn hoists_capture_free_zero_factory_arrows_to_module_const() {
    let zero_factory = Expr::Arrow(
        Vec::new(),
        ArrowBody::Expr(Box::new(jsast::object(vec![
            ("_0".to_owned(), Expr::Str(String::new())),
            ("_1".to_owned(), Expr::Num(0.0)),
        ]))),
    );
    let fn_stmt = jsast::function(
        "push",
        vec!["p".to_owned()],
        vec![Stmt::Return(Some(jsast::call(
            jsast::member(jsast::id("__rt"), "unscale"),
            vec![Expr::Ident("p".to_owned()), Expr::Num(4.0), zero_factory],
        )))],
    );
    let opts = crate::opts::Opts::default().with_optimizer(crate::opts::OptimizerConfig::on());
    let (table, lowered, _, _, added) = test_run(opts, vec![("push", fn_stmt.clone())]);
    assert!(added);
    assert_eq!(table.len(), 1);
    let (hc_name, hc_item) = table.iter().next().unwrap();
    assert!(
        hc_item.js.contains("() => ({ _0: \"\", _1: 0 })"),
        "expected hoisted zero factory, got:\n{}",
        hc_item.js
    );
    let Ok(item) = &lowered[0].1 else {
        unreachable!()
    };
    let rendered = jsast::stmt_to_string(&item.decl);
    assert!(rendered.contains(hc_name.as_str()));
    assert!(!rendered.contains("=>"));

    let off_opts =
        crate::opts::Opts::default().with_optimizer(crate::opts::OptimizerConfig::default());
    let (off_table, _, _, _, off_added) = test_run(off_opts, vec![("push", fn_stmt)]);
    assert!(!off_added);
    assert!(off_table.is_empty());
}

#[test]
fn splits_internal_bigint_struct_properties_including_materialized_temps() {
    let pack = |lo: Expr, hi: Expr| {
        Expr::Binary(
            BinOp::BitOr,
            Box::new(Expr::Binary(
                BinOp::Shl,
                Box::new(jsast::call(
                    jsast::id("BigInt"),
                    vec![Expr::Binary(
                        BinOp::UShr,
                        Box::new(hi),
                        Box::new(Expr::Num(0.0)),
                    )],
                )),
                Box::new(Expr::BigInt("32".to_owned())),
            )),
            Box::new(jsast::call(
                jsast::id("BigInt"),
                vec![Expr::Binary(
                    BinOp::UShr,
                    Box::new(lo),
                    Box::new(Expr::Num(0.0)),
                )],
            )),
        )
    };
    let unpack_lo = |src: Expr| {
        Expr::Binary(
            BinOp::BitOr,
            Box::new(jsast::call(
                jsast::id("Number"),
                vec![jsast::method_call(
                    jsast::id("BigInt"),
                    "asIntN",
                    vec![Expr::Num(32.0), src],
                )],
            )),
            Box::new(Expr::Num(0.0)),
        )
    };
    let unpack_hi = |src: Expr| {
        unpack_lo(Expr::Binary(
            BinOp::Shr,
            Box::new(src),
            Box::new(Expr::BigInt("32".to_owned())),
        ))
    };

    let make_fn = jsast::function(
        "make_searcher",
        vec!["lo".to_owned(), "hi".to_owned()],
        vec![Stmt::Return(Some(jsast::object(vec![
            ("needle".to_owned(), Expr::Str("ab".to_owned())),
            (
                "byteset".to_owned(),
                pack(Expr::Ident("lo".to_owned()), Expr::Ident("hi".to_owned())),
            ),
            ("raw_prop".to_owned(), Expr::BigInt("7".to_owned())),
            ("escaped".to_owned(), Expr::BigInt("9".to_owned())),
        ])))],
    );
    let read_fn = jsast::function(
        "read_searcher",
        vec!["s".to_owned()],
        vec![
            Stmt::Lets(vec![("$t0".to_owned(), None)]),
            Stmt::ExprStmt(Expr::Assign(
                AssignTarget::ident("$t0"),
                Box::new(Expr::Member(
                    Box::new(Expr::Ident("s".to_owned())),
                    "byteset".to_owned(),
                )),
            )),
            Stmt::Return(Some(Expr::Binary(
                BinOp::BitXor,
                Box::new(unpack_lo(Expr::Ident("$t0".to_owned()))),
                Box::new(unpack_hi(Expr::Ident("$t0".to_owned()))),
            ))),
        ],
    );
    let escape_fn = jsast::function(
        "escape_other",
        vec!["s".to_owned()],
        vec![Stmt::Return(Some(Expr::Member(
            Box::new(Expr::Ident("s".to_owned())),
            "escaped".to_owned(),
        )))],
    );

    let mut table = BTreeMap::new();
    let mut defined = BTreeSet::new();
    let mut live = BTreeSet::new();
    let mut lowered = Vec::new();
    for (name, decl) in [
        ("make_searcher", make_fn),
        ("read_searcher", read_fn),
        ("escape_other", escape_fn),
    ] {
        let js_name = JsName::new(name.to_owned());
        let refs = super::super::compile::refs_of(&decl, &js_name);
        defined.insert(js_name.clone());
        live.insert(js_name.clone());
        lowered.push((
            js_name,
            Ok(LoweredItem {
                decl,
                refs,
                zombies: Vec::new(),
                loc: None,
                names: Vec::new(),
                dts: None,
                js_alloc_origins: Vec::new(),
                bigints: BTreeSet::new(),
                hoisted_consts: BTreeMap::new(),
            }),
            OptStats::default(),
            None,
        ));
    }
    let raw_name = JsName::new("raw_reader".to_owned());
    defined.insert(raw_name.clone());
    live.insert(raw_name.clone());
    table.insert(
        raw_name.clone(),
        LinkItem {
            name: raw_name,
            kind: ItemKind::Fn,
            js: "function raw_reader(x) { return x.raw_prop; }".to_owned(),
            refs: BTreeSet::new(),
            zombies: Vec::new(),
            linkage: Linkage::internal(),
            debug_path: String::new(),
            crate_name: String::new(),
            synthesized: None,
            map: item_map(Vec::new()),
            dts: None,
            optimization: Default::default(),
            allocator_provider: Default::default(),
            jir: Default::default(),
        },
    );

    let opts = crate::opts::Opts::default()
        .with_optimizer(crate::opts::OptimizerConfig::on())
        .with_ecma_target(EcmaTarget::Es2018);
    let _ = run(
        &mut table,
        &mut lowered,
        &mut defined,
        &mut live,
        &opts,
        false,
    );

    let make_js = jsast::stmt_to_string(&lowered[0].1.as_ref().unwrap().decl);
    let read_js = jsast::stmt_to_string(&lowered[1].1.as_ref().unwrap().decl);
    assert!(make_js.contains("byteset$lo: lo | 0"), "{make_js}");
    assert!(make_js.contains("byteset$hi: hi | 0"), "{make_js}");
    assert!(!make_js.contains("byteset:"), "{make_js}");
    assert!(make_js.contains("raw_prop:"), "{make_js}");
    assert!(make_js.contains("escaped:"), "{make_js}");
    assert!(read_js.contains("$t0$lo"), "{read_js}");
    assert!(read_js.contains("$t0$hi"), "{read_js}");
    assert!(!read_js.contains("BigInt"), "{read_js}");
    assert!(!read_js.contains(".byteset\n"), "{read_js}");
}

#[test]
fn encodes_internal_enum_tags_as_dense_ints_while_respecting_exclusions() {
    let fn_a = jsast::function(
        "use_internal",
        vec!["s".to_owned()],
        vec![
            Stmt::Let(
                "v".to_owned(),
                Some(jsast::object(vec![(
                    "TAG".to_owned(),
                    Expr::Str("Alpha".to_owned()),
                )])),
            ),
            Stmt::ExprStmt(Expr::Assign(
                AssignTarget::member(Expr::Ident("v".to_owned()), "TAG"),
                Box::new(Expr::Str("Beta".to_owned())),
            )),
            Stmt::ExprStmt(Expr::Binary(
                BinOp::StrictEq,
                Box::new(Expr::Member(
                    Box::new(Expr::Ident("s".to_owned())),
                    "TAG".to_owned(),
                )),
                Box::new(Expr::Str("Some".to_owned())),
            )),
            Stmt::Switch(
                Expr::Member(Box::new(Expr::Ident("s".to_owned())), "TAG".to_owned()),
                vec![
                    SwitchCase::single(
                        Expr::Str("Alpha".to_owned()),
                        vec![Stmt::Return(Some(Expr::Num(10.0)))],
                    ),
                    SwitchCase::single(
                        Expr::Str("Leaked".to_owned()),
                        vec![Stmt::Return(Some(Expr::Str("Leaked".to_owned())))],
                    ),
                    SwitchCase::single(
                        Expr::Str("FromRaw".to_owned()),
                        vec![Stmt::Return(Some(Expr::Num(30.0)))],
                    ),
                ],
            ),
        ],
    );

    let mut table = BTreeMap::new();
    let mut defined = BTreeSet::new();
    let mut live = BTreeSet::new();
    let js_name = JsName::new("use_internal".to_owned());
    let refs = super::super::compile::refs_of(&fn_a, &js_name);
    defined.insert(js_name.clone());
    live.insert(js_name.clone());
    let mut lowered = vec![(
        js_name,
        Ok(LoweredItem {
            decl: fn_a.clone(),
            refs,
            zombies: Vec::new(),
            loc: None,
            names: Vec::new(),
            dts: None,
            js_alloc_origins: Vec::new(),
            bigints: BTreeSet::new(),
            hoisted_consts: BTreeMap::new(),
        }),
        OptStats::default(),
        None,
    )];
    let raw_name = JsName::new("raw_fn".to_owned());
    defined.insert(raw_name.clone());
    live.insert(raw_name.clone());
    table.insert(
        raw_name.clone(),
        LinkItem {
            name: raw_name,
            kind: ItemKind::Fn,
            js: "function raw_fn(x) { return x.TAG === \"FromRaw\"; }".to_owned(),
            refs: BTreeSet::new(),
            zombies: Vec::new(),
            linkage: Linkage::internal(),
            debug_path: String::new(),
            crate_name: String::new(),
            synthesized: None,
            map: item_map(Vec::new()),
            dts: None,
            optimization: Default::default(),
            allocator_provider: Default::default(),
            jir: Default::default(),
        },
    );

    let opts = crate::opts::Opts::default().with_optimizer(crate::opts::OptimizerConfig::on());
    let _ = run(
        &mut table,
        &mut lowered,
        &mut defined,
        &mut live,
        &opts,
        false,
    );
    let rendered = jsast::stmt_to_string(&lowered[0].1.as_ref().unwrap().decl);
    assert!(rendered.contains("{ TAG: 0 }"), "{rendered}");
    assert!(rendered.contains("v.TAG = 1;"), "{rendered}");
    assert!(rendered.contains("case 0:"), "{rendered}");
    assert!(rendered.contains("s.TAG === 2"), "{rendered}");
    assert!(!rendered.contains("\"Some\""), "{rendered}");
    assert!(rendered.contains("case \"Leaked\":"), "{rendered}");
    assert!(rendered.contains("case \"FromRaw\":"), "{rendered}");

    let off_opts =
        crate::opts::Opts::default().with_optimizer(crate::opts::OptimizerConfig::default());
    let (_, off_lowered, _, _, _) = test_run(off_opts, vec![("use_internal", fn_a)]);
    let off_js = jsast::stmt_to_string(&off_lowered[0].1.as_ref().unwrap().decl);
    assert!(off_js.contains("\"Alpha\""), "{off_js}");
    assert!(off_js.contains("\"Beta\""), "{off_js}");
    assert!(off_js.contains("\"Some\""), "{off_js}");
}

#[test]
fn collect_program_exclusions_protects_js_extern_host_call_and_closure_types() {
    use crate::item::LinkJir;
    use crate::jir::semantic::{
        AbiSignature, BasicBlock, BlockId, BodySemantic, Call, Constant, Local, LocalId, LocalRole,
        Operand, OperandKind, Place, Signature, Unwind,
    };
    use crate::jir::types::{
        FieldDescriptor, IntFacts, JsFacts, LayoutFacts, TypeDescriptor, VariantDescriptor,
    };
    use crate::jir::{Body, BytesId, CallerLocation, FnBody};
    use mires_object::index_vec::IndexVec;

    let mut interns = Interns::default();
    let u64_ty = TypeId(1);
    let struct_ty = TypeId(2);
    let enum_ty = TypeId(3);
    let closure_ty = TypeId(4);
    let cb_struct_ty = TypeId(5);
    let cb_enum_ty = TypeId(6);
    let unit_ty = TypeId(7);
    let fn_ty = TypeId(8);

    let def_of = |n: u64| DefinitionId {
        crate_id: 1,
        local_hash: n,
    };
    let mk_desc = |id: TypeId, kind: TypeKind, size: u64| TypeDescriptor {
        id,
        name: None,
        kind,
        layout: LayoutFacts::sized(size, std::num::NonZeroU64::new(size.clamp(1, 4)).unwrap()),
        js: JsFacts {
            is_indirect: size == 0,
            ..JsFacts::plain(id)
        },
    };
    interns.intern_type(mk_desc(unit_ty, TypeKind::Tuple(Vec::new()), 0));
    let mut u64_desc = mk_desc(
        u64_ty,
        TypeKind::Integer {
            signed: false,
            width: mires_object::jir::types::IntWidth::W64,
        },
        8,
    );
    u64_desc.js.shape = mires_object::jir::types::JsShape::Int(IntFacts {
        signed: false,
        width: mires_object::jir::types::IntWidth::W64,
    });
    interns.intern_type(u64_desc);
    interns.intern_type(mk_desc(fn_ty, TypeKind::Opaque, 0));

    let ts_key = interns.intern_str("ext_ts");
    let cb_ts_key = interns.intern_str("cb_ts");
    let go_key = interns.intern_str("Go");
    let stop_key = interns.intern_str("Stop");
    let cb_done_key = interns.intern_str("CbDone");
    let extern_struct_key = interns.intern_str("ExternStruct");
    let cb_struct_key = interns.intern_str("CbStruct");

    interns.intern_type(mk_desc(
        struct_ty,
        TypeKind::Adt {
            def: def_of(10),
            args: Vec::new(),
            abi: mires_object::jir::types::NominalAbi::Rust,
            boundary: mires_object::jir::types::PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Struct {
                name: extern_struct_key,
                fields: mires_object::index_vec::IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Name(ts_key),
                    ty: u64_ty,
                    offset: 0,
                }]),
                meta: mires_object::jir::types::StructMeta::default(),
            },
        },
        8,
    ));
    let mut enum_desc = mk_desc(
        enum_ty,
        TypeKind::Adt {
            def: def_of(11),
            args: Vec::new(),
            abi: mires_object::jir::types::NominalAbi::Rust,
            boundary: mires_object::jir::types::PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Enum {
                variants: mires_object::index_vec::IndexVec::from(vec![
                    VariantDescriptor {
                        name: go_key,
                        fields: mires_object::index_vec::IndexVec::new(),
                        logical_discr: 0,
                    },
                    VariantDescriptor {
                        name: stop_key,
                        fields: mires_object::index_vec::IndexVec::new(),
                        logical_discr: 1,
                    },
                ]),
                tag_layout: mires_object::jir::types::EnumTagLayout::Direct(
                    mires_object::jir::types::IntWidth::W8,
                ),
                result_ok_variant: None,
                tag_key: None,
                meta: mires_object::jir::types::EnumMeta::default(),
            },
        },
        1,
    );
    enum_desc.js.shape =
        mires_object::jir::types::JsShape::Enum(mires_object::jir::types::WireEnumRepr::Tag {
            fieldless: true,
        });
    interns.intern_type(enum_desc);
    interns.intern_type(mk_desc(
        cb_struct_ty,
        TypeKind::Adt {
            def: def_of(12),
            args: Vec::new(),
            abi: mires_object::jir::types::NominalAbi::Rust,
            boundary: mires_object::jir::types::PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Struct {
                name: cb_struct_key,
                fields: mires_object::index_vec::IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Name(cb_ts_key),
                    ty: u64_ty,
                    offset: 0,
                }]),
                meta: mires_object::jir::types::StructMeta::default(),
            },
        },
        8,
    ));
    interns.intern_type(mk_desc(
        cb_enum_ty,
        TypeKind::Adt {
            def: def_of(13),
            args: Vec::new(),
            abi: mires_object::jir::types::NominalAbi::Rust,
            boundary: mires_object::jir::types::PinnedBoundary::None,
            kind: mires_object::jir::types::AdtKind::Enum {
                variants: mires_object::index_vec::IndexVec::from(vec![VariantDescriptor {
                    name: cb_done_key,
                    fields: mires_object::index_vec::IndexVec::new(),
                    logical_discr: 0,
                }]),
                tag_layout: mires_object::jir::types::EnumTagLayout::Direct(
                    mires_object::jir::types::IntWidth::W8,
                ),
                result_ok_variant: None,
                tag_key: None,
                meta: mires_object::jir::types::EnumMeta::default(),
            },
        },
        1,
    ));

    let closure_def = def_of(20);
    let closure_item_id = ItemId {
        definition: closure_def,
        instantiation: closure_ty.0,
    };
    interns.intern_type(mk_desc(
        closure_ty,
        TypeKind::Closure {
            def: closure_def,
            upvars: Vec::new(),
            fn_pointer_shim: None,
        },
        8,
    ));

    let caller_item_id = ItemId {
        definition: def_of(30),
        instantiation: 1,
    };
    let host_section = interns.intern_str("mires.host.callback0");
    let caller_body = Body::Function(FnBody {
        item: caller_item_id,
        locals: IndexVec::from(vec![Local {
            role: LocalRole::Return,
            ty: enum_ty,
        }]),
        blocks: IndexVec::from(vec![
            BasicBlock {
                cleanup: false,
                statements: Vec::new(),
                terminator: Terminator::Call(Call {
                    callee: Callee::Indirect {
                        function: Box::new(Operand {
                            ty: fn_ty,
                            kind: OperandKind::Constant(Constant::ZeroSized),
                        }),
                        signature: fn_ty,
                    },
                    semantic: CallSemantic::Host(HostPayload::Extern(BytesId(0))),
                    arguments: vec![Operand {
                        ty: struct_ty,
                        kind: OperandKind::Constant(Constant::ZeroSized),
                    }],
                    destination: Place {
                        local: LocalId(0),
                        projection: Vec::new(),
                        ty: enum_ty,
                    },
                    target: Some(BlockId(1)),
                    unwind: Unwind::Continue,
                    track_caller: CallerLocation::None,
                }),
            },
            BasicBlock {
                cleanup: false,
                statements: Vec::new(),
                terminator: Terminator::Call(Call {
                    callee: Callee::Indirect {
                        function: Box::new(Operand {
                            ty: fn_ty,
                            kind: OperandKind::Constant(Constant::ZeroSized),
                        }),
                        signature: fn_ty,
                    },
                    semantic: CallSemantic::Host(HostPayload::Marker {
                        section: host_section,
                        def: def_of(40),
                        helpers: Vec::new(),
                    }),
                    arguments: vec![Operand {
                        ty: closure_ty,
                        kind: OperandKind::Constant(Constant::ZeroSized),
                    }],
                    destination: Place {
                        local: LocalId(0),
                        projection: Vec::new(),
                        ty: unit_ty,
                    },
                    target: Some(BlockId(2)),
                    unwind: Unwind::Continue,
                    track_caller: CallerLocation::None,
                }),
            },
            BasicBlock {
                cleanup: false,
                statements: Vec::new(),
                terminator: Terminator::Return,
            },
        ]),
        semantic: BodySemantic::Ordinary,
        signature: Signature {
            arguments: Vec::new(),
            result: unit_ty,
            abi: AbiSignature::default(),
        },
    });

    let closure_body = Body::Function(FnBody {
        item: closure_item_id,
        locals: IndexVec::new(),
        blocks: IndexVec::new(),
        semantic: BodySemantic::Ordinary,
        signature: Signature {
            arguments: vec![cb_struct_ty],
            result: cb_enum_ty,
            abi: AbiSignature::default(),
        },
    });

    let caller_name = JsName::new("internal_caller".to_owned());
    let closure_name = JsName::new("cb_closure".to_owned());
    let mut table = BTreeMap::new();
    for (name, body) in [
        (caller_name.clone(), caller_body),
        (closure_name.clone(), closure_body),
    ] {
        let jir = LinkJir::from_decoded(
            mires_object::jir::summary::ItemSummary::synthetic_available(
                name.clone(),
                Some(body.item()),
            ),
            body,
            mires_object::jir::origin::OriginTable::empty(mires_object::jir::interns::StrId(0)),
            std::sync::Arc::new(interns.clone()),
        );
        table.insert(
            name.clone(),
            LinkItem {
                name,
                kind: ItemKind::Fn,
                js: String::new(),
                refs: BTreeSet::new(),
                zombies: Vec::new(),
                linkage: Linkage::internal(),
                debug_path: String::new(),
                crate_name: String::new(),
                synthesized: None,
                map: item_map(Vec::new()),
                dts: None,
                optimization: Default::default(),
                allocator_provider: Default::default(),
                jir,
            },
        );
    }
    let live: BTreeSet<JsName> = [caller_name.clone(), closure_name].into_iter().collect();
    let lowered = vec![(
        caller_name,
        Ok(LoweredItem {
            decl: Stmt::Comment(String::new()),
            refs: BTreeSet::new(),
            zombies: Vec::new(),
            loc: None,
            names: Vec::new(),
            dts: None,
            js_alloc_origins: Vec::new(),
            bigints: BTreeSet::new(),
            hoisted_consts: BTreeMap::new(),
        }),
        OptStats::default(),
        None,
    )];

    let exclusions = collect_program_exclusions(&table, &lowered, &live);
    assert!(exclusions.boundary_fields.contains("ext_ts"));
    assert!(exclusions.boundary_fields.contains("cb_ts"));
    assert!(exclusions.boundary_variants.contains("Go"));
    assert!(exclusions.boundary_variants.contains("Stop"));
    assert!(exclusions.boundary_variants.contains("CbDone"));
}

#[test]
fn collect_js_text_tokens_and_strings_handles_comments_templates_escapes_and_lo_hi() {
    let mut tokens = BTreeSet::new();
    let mut strings = BTreeSet::new();
    let text = r#"
        // caller's frame shouldn't open a fake single-quoted string
        /* another's 'block' comment */
        const tpl = `TplOnly`;
        const interp = `head ${fn(inner_tok, "QuotedInTpl")}`;
        const s1 = "\u0046oo";
        const s2 = "a\"b";
        const x = { foo$lo: 1, after_comment: 2 };
    "#;
    collect_js_text_tokens_and_strings(text, &mut tokens, &mut strings);
    assert!(tokens.contains("after_comment"));
    assert!(tokens.contains("inner_tok"));
    assert!(tokens.contains("foo$lo"));
    assert!(strings.contains("Foo"));
    assert!(strings.contains("a\"b"));
    assert!(strings.contains("TplOnly"));
    assert!(strings.contains("QuotedInTpl"));

    // Ensure `foo$lo` exclusion also blocks splitting `foo`.
    let make_fn = jsast::function(
        "mk",
        vec![],
        vec![Stmt::Return(Some(jsast::object(vec![
            ("foo".to_owned(), Expr::BigInt("42".to_owned())),
            ("bar".to_owned(), Expr::BigInt("42".to_owned())),
        ])))],
    );
    let (_, lowered, _, _, _) = test_run(
        crate::opts::Opts::default()
            .with_optimizer(crate::opts::OptimizerConfig::on())
            .with_ecma_target(EcmaTarget::Es2018),
        vec![
            ("mk", make_fn),
            (
                "guard",
                jsast::function(
                    "guard",
                    vec![],
                    vec![Stmt::Return(Some(Expr::Str("foo$lo".to_owned())))],
                ),
            ),
        ],
    );
    let mk_js = jsast::stmt_to_string(&lowered[0].1.as_ref().unwrap().decl);
    assert!(
        mk_js.contains("foo:"),
        "foo$lo must block splitting foo:\n{mk_js}"
    );
    assert!(
        mk_js.contains("bar$lo:"),
        "unrelated bar should still split:\n{mk_js}"
    );
}

#[test]
fn bigint_split_ignores_captured_arrow_locals_and_signed_lo_packs() {
    let unpack_lo = |src: Expr| {
        Expr::Binary(
            BinOp::BitOr,
            Box::new(jsast::call(
                jsast::id("Number"),
                vec![jsast::method_call(
                    jsast::id("BigInt"),
                    "asIntN",
                    vec![Expr::Num(32.0), src],
                )],
            )),
            Box::new(Expr::Num(0.0)),
        )
    };
    let signed_pack = Expr::Binary(
        BinOp::BitOr,
        Box::new(Expr::Binary(
            BinOp::Shl,
            Box::new(jsast::call(
                jsast::id("BigInt"),
                vec![Expr::Ident("hi".to_owned())],
            )),
            Box::new(Expr::BigInt("32".to_owned())),
        )),
        Box::new(jsast::call(jsast::id("BigInt"), vec![Expr::Num(-1.0)])),
    );
    let valid_pack = Expr::Binary(
        BinOp::BitOr,
        Box::new(Expr::Binary(
            BinOp::Shl,
            Box::new(jsast::call(
                jsast::id("BigInt"),
                vec![Expr::Ident("hi".to_owned())],
            )),
            Box::new(Expr::BigInt("32".to_owned())),
        )),
        Box::new(jsast::call(
            jsast::id("BigInt"),
            vec![Expr::Binary(
                BinOp::UShr,
                Box::new(Expr::Ident("lo".to_owned())),
                Box::new(Expr::Num(0.0)),
            )],
        )),
    );

    let fn_maker = jsast::function(
        "mk",
        vec!["lo".to_owned(), "hi".to_owned()],
        vec![Stmt::Return(Some(jsast::object(vec![
            ("signed_bad".to_owned(), signed_pack),
            ("split_ok".to_owned(), valid_pack),
            ("byteset".to_owned(), Expr::BigInt("1".to_owned())),
        ])))],
    );
    let fn_capture = jsast::function(
        "capture_temp",
        vec!["obj".to_owned()],
        vec![
            Stmt::Lets(vec![("$t0".to_owned(), None)]),
            Stmt::ExprStmt(Expr::Assign(
                AssignTarget::ident("$t0"),
                Box::new(Expr::Member(
                    Box::new(Expr::Ident("obj".to_owned())),
                    "byteset".to_owned(),
                )),
            )),
            Stmt::Return(Some(Expr::Arrow(
                Vec::new(),
                ArrowBody::Expr(Box::new(unpack_lo(Expr::Ident("$t0".to_owned())))),
            ))),
        ],
    );

    let (_, lowered, _, _, _) = test_run(
        crate::opts::Opts::default()
            .with_optimizer(crate::opts::OptimizerConfig::on())
            .with_ecma_target(EcmaTarget::Es2018),
        vec![("mk", fn_maker), ("capture_temp", fn_capture)],
    );
    let mk_js = jsast::stmt_to_string(&lowered[0].1.as_ref().unwrap().decl);
    let cap_js = jsast::stmt_to_string(&lowered[1].1.as_ref().unwrap().decl);
    assert!(
        mk_js.contains("signed_bad:"),
        "negative lo_arg must NOT split:\n{mk_js}"
    );
    assert!(
        !mk_js.contains("signed_bad$lo"),
        "negative lo_arg must NOT emit signed_bad$lo:\n{mk_js}"
    );
    assert!(
        mk_js.contains("split_ok$lo:") && mk_js.contains("split_ok$hi:"),
        "unsigned lo_arg pack should still split:\n{mk_js}"
    );
    assert!(
        mk_js.contains("byteset:") && !mk_js.contains("byteset$lo"),
        "captured temp reading obj.byteset must prevent splitting byteset:\n{mk_js}"
    );
    assert!(
        cap_js.contains("let $t0;") && !cap_js.contains("$t0$lo"),
        "captured temp inside arrow must stay declared as $t0:\n{cap_js}"
    );
}

#[test]
fn read_only_nested_const_slice_hoists_and_mutated_slice_does_not() {
    let make_slice = || {
        jsast::object(vec![
            (
                "$b".to_owned(),
                jsast::array(
                    (0..4)
                        .map(|i| {
                            jsast::array(vec![Expr::Num(i as f64), Expr::Num((i * 10) as f64)])
                        })
                        .collect(),
                ),
            ),
            ("$o".to_owned(), Expr::Num(0.0)),
            ("$l".to_owned(), Expr::Num(4.0)),
        ])
    };

    // Positive: `s = { $b: [[0,0], ...], $o: 0, $l: 4 }; return s.$b[s.$o + i][0];`
    let fn_ro = jsast::function(
        "read_iota",
        vec!["i".to_owned()],
        vec![
            Stmt::Lets(vec![("s".to_owned(), None)]),
            Stmt::ExprStmt(Expr::Assign(
                AssignTarget::ident("s"),
                Box::new(make_slice()),
            )),
            Stmt::Return(Some(Expr::Index(
                Box::new(Expr::Index(
                    Box::new(Expr::Member(
                        Box::new(Expr::Ident("s".to_owned())),
                        "$b".to_owned(),
                    )),
                    Box::new(Expr::Binary(
                        BinOp::Add,
                        Box::new(Expr::Member(
                            Box::new(Expr::Ident("s".to_owned())),
                            "$o".to_owned(),
                        )),
                        Box::new(Expr::Ident("i".to_owned())),
                    )),
                )),
                Box::new(Expr::Num(0.0)),
            ))),
        ],
    );

    // Negative: mutates `s.$b[0][0] = 99` -> MUST NOT hoist!
    let fn_mut = jsast::function(
        "write_iota",
        vec![],
        vec![
            Stmt::Lets(vec![("s".to_owned(), None)]),
            Stmt::ExprStmt(Expr::Assign(
                AssignTarget::ident("s"),
                Box::new(make_slice()),
            )),
            Stmt::ExprStmt(Expr::Assign(
                AssignTarget::index(
                    Expr::Index(
                        Box::new(Expr::Member(
                            Box::new(Expr::Ident("s".to_owned())),
                            "$b".to_owned(),
                        )),
                        Box::new(Expr::Num(0.0)),
                    ),
                    Expr::Num(0.0),
                ),
                Box::new(Expr::Num(99.0)),
            )),
            Stmt::Return(Some(Expr::Member(
                Box::new(Expr::Ident("s".to_owned())),
                "$l".to_owned(),
            ))),
        ],
    );

    let (consts, lowered, _, _, _) = test_run(
        crate::opts::Opts::default().with_optimizer(crate::opts::OptimizerConfig::on()),
        vec![("read_iota", fn_ro), ("write_iota", fn_mut)],
    );
    let ro_js = jsast::stmt_to_string(&lowered[0].1.as_ref().unwrap().decl);
    let mut_js = jsast::stmt_to_string(&lowered[1].1.as_ref().unwrap().decl);
    assert!(
        !consts.is_empty() && ro_js.contains("$hc_"),
        "read-only nested const slice should hoist:\nconsts={consts:?}\nro={ro_js}"
    );
    assert!(
        !mut_js.contains("$hc_") && mut_js.contains("$b:"),
        "mutated nested slice must NOT hoist:\nmut={mut_js}"
    );
}

#[test]
fn speed_profile_wraps_readonly_hoisted_and_static_int_tables_in_typed_arrays() {
    let crc_vals: Vec<Expr> = vec![
        0.0,
        1996959894.0,
        3993919788.0,
        2567524794.0,
        124634137.0,
        1886057615.0,
        3915621685.0,
        2657392035.0,
    ]
    .into_iter()
    .map(Expr::Num)
    .collect();
    let small_vals: Vec<Expr> = (0..8).map(|n| Expr::Num(f64::from(n))).collect();

    let static_ro = Stmt::Let("CRCT".to_owned(), Some(jsast::array(crc_vals)));
    let static_mut = Stmt::Let("MUT_T".to_owned(), Some(jsast::array(small_vals.clone())));
    let fn_use = jsast::function(
        "use_tables",
        vec!["i".to_owned()],
        vec![
            Stmt::Let("local_t".to_owned(), Some(jsast::array(small_vals))),
            Stmt::ExprStmt(Expr::Assign(
                AssignTarget::index(Expr::Ident("MUT_T".to_owned()), Expr::Ident("i".to_owned())),
                Box::new(Expr::Num(7.0)),
            )),
            Stmt::Return(Some(Expr::Binary(
                BinOp::BitXor,
                Box::new(Expr::Index(
                    Box::new(Expr::Ident("CRCT".to_owned())),
                    Box::new(Expr::Ident("i".to_owned())),
                )),
                Box::new(Expr::Index(
                    Box::new(Expr::Ident("local_t".to_owned())),
                    Box::new(Expr::Ident("i".to_owned())),
                )),
            ))),
        ],
    );

    let speed_opts = crate::opts::Opts::default()
        .with_optimizer(crate::opts::OptimizerConfig::on())
        .with_profile(Some(crate::opts::Profile::ReleaseSpeed));
    let (table, lowered, _, _, _) = test_run(
        speed_opts,
        vec![
            ("CRCT", static_ro),
            ("MUT_T", static_mut),
            ("use_tables", fn_use),
        ],
    );

    let hc_item = table
        .values()
        .find(|it| it.name.as_str().starts_with("$hc_"))
        .expect("local_t hoisted");
    assert!(
        hc_item.js.contains("new Uint8Array("),
        "expected local small-int table wrapped in Uint8Array under ReleaseSpeed: {}",
        hc_item.js
    );

    let crct_js = jsast::stmt_to_string(&lowered[0].1.as_ref().unwrap().decl);
    assert!(
        crct_js.starts_with("const CRCT = new Uint32Array("),
        "expected read-only static CRCT upgraded to const Uint32Array: {crct_js}"
    );

    let mut_js = jsast::stmt_to_string(&lowered[1].1.as_ref().unwrap().decl);
    assert!(
        mut_js.starts_with("let MUT_T = ["),
        "mutated static array must stay plain let Array: {mut_js}"
    );
}

#[test]
fn speed_profile_hoists_small_loop_const_arrays_and_skips_mutable_or_escaping() {
    // Exact `minisearch::text::tokenize` 4-word ASCII bitmask allocated inside a loop, plus
    // a 4-element Float64 lookup table, alongside a mutable `[0, 0, 0, 0]` and an escaping
    // `[1, 2, 3, 4]` that MUST NOT be hoisted.
    let mask_vals: Vec<Expr> = [9216.0, 2348873711.0, 3087007745.0, 671088640.0]
        .into_iter()
        .map(Expr::Num)
        .collect();
    let float_vals: Vec<Expr> = [
        Expr::Num(0.5),
        Expr::Num(1.5),
        Expr::Unary(UnOp::Neg, Box::new(Expr::Num(2.5))),
        Expr::Num(3.5),
    ]
    .into_iter()
    .collect();
    let zero4: Vec<Expr> = vec![Expr::Num(0.0); 4];
    let esc4: Vec<Expr> = [1.0, 2.0, 3.0, 4.0].into_iter().map(Expr::Num).collect();

    let fn_tokenize = jsast::function(
        "tokenize",
        vec!["j".to_owned(), "n".to_owned()],
        vec![
            Stmt::Lets(vec![
                ("ar".to_owned(), None),
                ("fl".to_owned(), None),
                ("mut_a".to_owned(), None),
                ("esc_a".to_owned(), None),
                ("i".to_owned(), Some(Expr::Num(0.0))),
                ("acc".to_owned(), Some(Expr::Num(0.0))),
            ]),
            Stmt::While(
                Expr::Binary(
                    BinOp::Lt,
                    Box::new(Expr::Ident("i".to_owned())),
                    Box::new(Expr::Ident("n".to_owned())),
                ),
                vec![
                    Stmt::ExprStmt(Expr::Assign(
                        AssignTarget::ident("ar"),
                        Box::new(jsast::array(mask_vals)),
                    )),
                    Stmt::ExprStmt(Expr::Assign(
                        AssignTarget::ident("fl"),
                        Box::new(jsast::array(float_vals)),
                    )),
                    Stmt::ExprStmt(Expr::Assign(
                        AssignTarget::ident("mut_a"),
                        Box::new(jsast::array(zero4)),
                    )),
                    Stmt::ExprStmt(Expr::Assign(
                        AssignTarget::index(Expr::Ident("mut_a".to_owned()), Expr::Num(0.0)),
                        Box::new(Expr::Num(1.0)),
                    )),
                    Stmt::ExprStmt(Expr::Assign(
                        AssignTarget::ident("esc_a"),
                        Box::new(jsast::array(esc4)),
                    )),
                    Stmt::ExprStmt(jsast::call(
                        jsast::id("sink"),
                        vec![Expr::Ident("esc_a".to_owned())],
                    )),
                    Stmt::ExprStmt(Expr::Assign(
                        AssignTarget::ident("acc"),
                        Box::new(Expr::Binary(
                            BinOp::Add,
                            Box::new(Expr::Index(
                                Box::new(Expr::Ident("ar".to_owned())),
                                Box::new(Expr::Ident("j".to_owned())),
                            )),
                            Box::new(Expr::Binary(
                                BinOp::Add,
                                Box::new(Expr::Index(
                                    Box::new(Expr::Ident("fl".to_owned())),
                                    Box::new(Expr::Ident("j".to_owned())),
                                )),
                                Box::new(Expr::Index(
                                    Box::new(Expr::Ident("mut_a".to_owned())),
                                    Box::new(Expr::Ident("j".to_owned())),
                                )),
                            )),
                        )),
                    )),
                    Stmt::ExprStmt(Expr::Assign(
                        AssignTarget::ident("i"),
                        Box::new(Expr::Binary(
                            BinOp::Add,
                            Box::new(Expr::Ident("i".to_owned())),
                            Box::new(Expr::Num(1.0)),
                        )),
                    )),
                ],
            ),
            Stmt::Return(Some(Expr::Ident("acc".to_owned()))),
        ],
    );

    let speed_opts = crate::opts::Opts::default()
        .with_optimizer(crate::opts::OptimizerConfig::on())
        .with_profile(Some(crate::opts::Profile::ReleaseSpeed));
    let (table, lowered, _, _, added) = test_run(speed_opts, vec![("tokenize", fn_tokenize)]);
    assert!(added, "expected hoisted const items");
    let fn_js = jsast::stmt_to_string(&lowered[0].1.as_ref().unwrap().decl);

    let all_consts: String = table
        .values()
        .map(|it| it.js.as_str())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(
        all_consts.contains("new Uint32Array([9216, 2348873711, 3087007745, 671088640])"),
        "expected 4-element u32 mask hoisted as Uint32Array:\n{all_consts}"
    );
    assert!(
        all_consts.contains("new Float64Array([0.5, 1.5, -2.5, 3.5])"),
        "expected 4-element float table hoisted as Float64Array:\n{all_consts}"
    );
    assert!(
        !fn_js.contains("9216") && !fn_js.contains("2348873711") && !fn_js.contains("-2.5"),
        "hoisted array literals must be stripped from loop body:\n{fn_js}"
    );
    assert!(
        fn_js.contains("mut_a = [0, 0, 0, 0];"),
        "mutated [0, 0, 0, 0] must NOT be hoisted:\n{fn_js}"
    );
    assert!(
        fn_js.contains("esc_a = [1, 2, 3, 4];"),
        "escaping [1, 2, 3, 4] passed to call must NOT be hoisted:\n{fn_js}"
    );
}

#[test]
fn hoists_and_deduplicates_inline_u8_luts_to_module_scope() {
    let mut lut_elems = vec![Expr::Num(0.0); 128];
    for &b in &[33usize, 42, 60, 91, 92, 95, 96, 126] {
        lut_elems[b] = Expr::Num(1.0);
    }
    let mk_lut = || {
        jsast::new(
            jsast::id("Uint8Array"),
            vec![jsast::array(lut_elems.clone())],
        )
    };
    let fn_a = jsast::function(
        "scan_a",
        vec!["c".to_owned()],
        vec![Stmt::Return(Some(Expr::Binary(
            BinOp::StrictEq,
            Box::new(Expr::Index(
                Box::new(mk_lut()),
                Box::new(Expr::Ident("c".to_owned())),
            )),
            Box::new(Expr::Num(1.0)),
        )))],
    );
    let fn_b = jsast::function(
        "scan_b",
        vec!["c".to_owned()],
        vec![Stmt::Return(Some(Expr::Binary(
            BinOp::StrictEq,
            Box::new(Expr::Index(
                Box::new(mk_lut()),
                Box::new(Expr::Ident("c".to_owned())),
            )),
            Box::new(Expr::Num(1.0)),
        )))],
    );
    // Shadowed `Uint8Array` param MUST NOT be hoisted.
    let fn_shadowed = jsast::function(
        "scan_shadowed",
        vec!["Uint8Array".to_owned(), "c".to_owned()],
        vec![Stmt::Return(Some(Expr::Binary(
            BinOp::StrictEq,
            Box::new(Expr::Index(
                Box::new(mk_lut()),
                Box::new(Expr::Ident("c".to_owned())),
            )),
            Box::new(Expr::Num(1.0)),
        )))],
    );
    // Assignment target `new Uint8Array([...])[c] = 1` MUST NOT be hoisted.
    let fn_write = jsast::function(
        "write_lut",
        vec!["c".to_owned()],
        vec![Stmt::ExprStmt(Expr::Assign(
            AssignTarget::index(mk_lut(), Expr::Ident("c".to_owned())),
            Box::new(Expr::Num(1.0)),
        ))],
    );

    let speed_opts = crate::opts::Opts::default()
        .with_optimizer(crate::opts::OptimizerConfig::on())
        .with_profile(Some(crate::opts::Profile::ReleaseSpeed));
    let (table, lowered, _, _, added) = test_run(
        speed_opts,
        vec![
            ("scan_a", fn_a),
            ("scan_b", fn_b),
            ("scan_shadowed", fn_shadowed),
            ("write_lut", fn_write),
        ],
    );
    assert!(added, "expected hoisted Uint8Array LUT item");
    let hc_items: Vec<&LinkItem> = table
        .values()
        .filter(|it| it.name.as_str().starts_with("$hc_"))
        .collect();
    assert_eq!(
        hc_items.len(),
        1,
        "expected identical 128-byte LUTs deduplicated into 1 module const: {:?}",
        hc_items.iter().map(|i| &i.js).collect::<Vec<_>>()
    );
    assert!(
        hc_items[0].js.contains("new Uint8Array("),
        "expected module const initialized with new Uint8Array: {}",
        hc_items[0].js
    );

    let a_js = jsast::stmt_to_string(&lowered[0].1.as_ref().unwrap().decl);
    let b_js = jsast::stmt_to_string(&lowered[1].1.as_ref().unwrap().decl);
    let sh_js = jsast::stmt_to_string(&lowered[2].1.as_ref().unwrap().decl);
    let wr_js = jsast::stmt_to_string(&lowered[3].1.as_ref().unwrap().decl);
    let hc_name = hc_items[0].name.as_str();
    assert!(
        !a_js.contains("new Uint8Array") && a_js.contains(&format!("{hc_name}[c] === 1")),
        "scan_a should index hoisted LUT: {a_js}"
    );
    assert!(
        !b_js.contains("new Uint8Array") && b_js.contains(&format!("{hc_name}[c] === 1")),
        "scan_b should share deduplicated LUT: {b_js}"
    );
    assert!(
        sh_js.contains("new Uint8Array(") && !sh_js.contains(hc_name),
        "shadowed Uint8Array param must NOT hoist: {sh_js}"
    );
    assert!(
        wr_js.contains("new Uint8Array(") && !wr_js.contains(hc_name),
        "assign-target LUT write must NOT hoist: {wr_js}"
    );
}

fn make_link_item(name: &str, kind: ItemKind, js: &str) -> LinkItem {
    LinkItem {
        name: JsName::new(name.to_owned()),
        kind,
        js: js.to_owned(),
        refs: BTreeSet::new(),
        zombies: Vec::new(),
        linkage: Linkage::internal(),
        debug_path: String::new(),
        crate_name: String::new(),
        synthesized: None,
        map: item_map(Vec::new()),
        dts: None,
        optimization: Default::default(),
        allocator_provider: Default::default(),
        jir: Default::default(),
    }
}

fn make_lowered_row(name: &str, decl: Stmt) -> LoweredRow {
    let js_name = JsName::new(name.to_owned());
    let refs = super::super::compile::refs_of(&decl, &js_name);
    (
        js_name,
        Ok(LoweredItem {
            decl,
            refs,
            zombies: Vec::new(),
            loc: None,
            names: Vec::new(),
            dts: None,
            js_alloc_origins: Vec::new(),
            bigints: BTreeSet::new(),
            hoisted_consts: BTreeMap::new(),
        }),
        OptStats::default(),
        None,
    )
}

fn make_entities_table_expr(buf_names: &[String]) -> Expr {
    jsast::array(
        buf_names
            .iter()
            .enumerate()
            .map(|(i, buf)| {
                jsast::array(vec![
                    jsast::object(vec![
                        ("$b".to_owned(), Expr::Ident(buf.clone())),
                        ("$o".to_owned(), Expr::Num(0.0)),
                        ("$l".to_owned(), Expr::Num((i + 3) as f64)),
                    ]),
                    Expr::Str(format!("ent{i}")),
                ])
            })
            .collect(),
    )
}

#[test]
fn hoists_nested_const_ref_table_like_pulldown_entities_and_orders_deps_before_table() {
    let mut table = BTreeMap::new();
    let mut defined = BTreeSet::new();
    let mut live = BTreeSet::new();
    let mut lowered = Vec::new();

    // 8 module-level `ItemKind::Const` byte arrays (`$ms$h*`) installed in both `table` and
    // `lowered`, mirroring `driver.rs` (`lowering.hoisted_consts`).
    let mut buf_names = Vec::new();
    for i in 0..8usize {
        let name = format!("$ms$h{i:016x}");
        let js_name = JsName::new(name.clone());
        let elems: Vec<Expr> = (65..65 + i + 4).map(|b| Expr::Num(b as f64)).collect();
        let decl = jsast::const_(name.as_str(), jsast::array(elems));
        let js = jsast::stmt_to_string(&decl);
        defined.insert(js_name.clone());
        live.insert(js_name.clone());
        table.insert(js_name, make_link_item(&name, ItemKind::Const, &js));
        lowered.push(make_lowered_row(&name, decl));
        buf_names.push(name);
    }

    let entities_lit = make_entities_table_expr(&buf_names);

    // Mirrors `pulldown-cmark`'s `entities.rs` (`$Vk`):
    // - `t = [[{$b: $ms$h..., $o: 0, $l: ...}, "ent..."], ...]`
    // - `m = t[i][0]; d = m.$l; n = __rt.compare_bytes(m, a, d);`
    // - `if (n === 0) { z = <identical table>; q = z[i][1]; } else { q = null; }`
    let fn_lookup = jsast::function(
        "lookup_entity",
        vec!["a".to_owned(), "i".to_owned()],
        vec![
            Stmt::Lets(vec![
                ("t".to_owned(), None),
                ("m".to_owned(), None),
                ("d".to_owned(), None),
                ("n".to_owned(), None),
                ("z".to_owned(), None),
                ("q".to_owned(), None),
            ]),
            Stmt::ExprStmt(Expr::Assign(
                AssignTarget::ident("t"),
                Box::new(entities_lit.clone()),
            )),
            Stmt::ExprStmt(Expr::Assign(
                AssignTarget::ident("m"),
                Box::new(Expr::Index(
                    Box::new(Expr::Index(
                        Box::new(Expr::Ident("t".to_owned())),
                        Box::new(Expr::Ident("i".to_owned())),
                    )),
                    Box::new(Expr::Num(0.0)),
                )),
            )),
            Stmt::ExprStmt(Expr::Assign(
                AssignTarget::ident("d"),
                Box::new(Expr::Member(
                    Box::new(Expr::Ident("m".to_owned())),
                    "$l".to_owned(),
                )),
            )),
            Stmt::ExprStmt(Expr::Assign(
                AssignTarget::ident("n"),
                Box::new(jsast::call(
                    jsast::member(jsast::id("__rt"), "compare_bytes"),
                    vec![
                        Expr::Ident("m".to_owned()),
                        Expr::Ident("a".to_owned()),
                        Expr::Ident("d".to_owned()),
                    ],
                )),
            )),
            Stmt::If(
                Expr::Binary(
                    BinOp::StrictEq,
                    Box::new(Expr::Ident("n".to_owned())),
                    Box::new(Expr::Num(0.0)),
                ),
                vec![
                    Stmt::ExprStmt(Expr::Assign(
                        AssignTarget::ident("z"),
                        Box::new(entities_lit.clone()),
                    )),
                    Stmt::ExprStmt(Expr::Assign(
                        AssignTarget::ident("q"),
                        Box::new(Expr::Index(
                            Box::new(Expr::Index(
                                Box::new(Expr::Ident("z".to_owned())),
                                Box::new(Expr::Ident("i".to_owned())),
                            )),
                            Box::new(Expr::Num(1.0)),
                        )),
                    )),
                ],
                Some(vec![Stmt::ExprStmt(Expr::Assign(
                    AssignTarget::ident("q"),
                    Box::new(Expr::Null),
                ))]),
            ),
            Stmt::Return(Some(Expr::Ident("q".to_owned()))),
        ],
    );

    // Second function wrapping `t` into a read-only slice `{ $b: t, $o: 0, $l: 8 }`.
    let fn_via_slice = jsast::function(
        "lookup_via_slice",
        vec!["a".to_owned(), "i".to_owned()],
        vec![
            Stmt::Let("t".to_owned(), Some(entities_lit)),
            Stmt::Let(
                "s".to_owned(),
                Some(jsast::object(vec![
                    ("$b".to_owned(), Expr::Ident("t".to_owned())),
                    ("$o".to_owned(), Expr::Num(0.0)),
                    ("$l".to_owned(), Expr::Num(8.0)),
                ])),
            ),
            Stmt::Let(
                "m".to_owned(),
                Some(Expr::Index(
                    Box::new(Expr::Index(
                        Box::new(Expr::Member(
                            Box::new(Expr::Ident("s".to_owned())),
                            "$b".to_owned(),
                        )),
                        Box::new(Expr::Binary(
                            BinOp::Add,
                            Box::new(Expr::Member(
                                Box::new(Expr::Ident("s".to_owned())),
                                "$o".to_owned(),
                            )),
                            Box::new(Expr::Ident("i".to_owned())),
                        )),
                    )),
                    Box::new(Expr::Num(0.0)),
                )),
            ),
            Stmt::Return(Some(jsast::call(
                jsast::member(jsast::id("__rt"), "compare_bytes"),
                vec![
                    Expr::Ident("m".to_owned()),
                    Expr::Ident("a".to_owned()),
                    Expr::Member(Box::new(Expr::Ident("m".to_owned())), "$l".to_owned()),
                ],
            ))),
        ],
    );

    for (name, decl) in [
        ("lookup_entity", fn_lookup),
        ("lookup_via_slice", fn_via_slice),
    ] {
        let js_name = JsName::new(name.to_owned());
        defined.insert(js_name.clone());
        live.insert(js_name);
        lowered.push(make_lowered_row(name, decl));
    }

    let opts = crate::opts::Opts::default()
        .with_optimizer(crate::opts::OptimizerConfig::on())
        .with_profile(Some(crate::opts::Profile::ReleaseSpeed));
    let added = run(
        &mut table,
        &mut lowered,
        &mut defined,
        &mut live,
        &opts,
        false,
    );
    assert!(added, "expected hoisted nested const table");

    let hc_items: Vec<&LinkItem> = table
        .values()
        .filter(|it| it.name.as_str().starts_with("$hc_"))
        .collect();
    assert_eq!(
        hc_items.len(),
        1,
        "identical `t`, `z`, and slice-wrapped tables should deduplicate into one const: {:?}",
        hc_items.iter().map(|i| &i.name).collect::<Vec<_>>()
    );
    let hc = hc_items[0];
    assert_eq!(hc.kind, ItemKind::Const);
    for buf in &buf_names {
        assert!(
            hc.refs.contains(buf.as_str()),
            "hoisted table refs must contain `{buf}`: {:?}",
            hc.refs
        );
    }

    // Verify Pass 3 did NOT wrongly re-wrap any referenced `$ms$h*` backing array into a TypedArray.
    for row in &lowered[..8] {
        let js = jsast::stmt_to_string(&row.1.as_ref().unwrap().decl);
        assert!(
            !js.contains("Uint8Array"),
            "referenced $ms$h* backing array must not be wrapped into TypedArray by Pass 3: {js}"
        );
    }

    let lookup_item = lowered[8].1.as_ref().unwrap();
    let slice_item = lowered[9].1.as_ref().unwrap();
    assert!(lookup_item.refs.contains(&hc.name));
    assert!(slice_item.refs.contains(&hc.name));
    let lookup_js = jsast::stmt_to_string(&lookup_item.decl);
    let slice_js = jsast::stmt_to_string(&slice_item.decl);
    assert!(
        !lookup_js.contains("ent0")
            && !lookup_js.contains("$ms$h")
            && lookup_js.contains(hc.name.as_str()),
        "both `t` and `z` should be stripped and replaced with hoisted const:\n{lookup_js}"
    );
    assert!(
        !slice_js.contains("ent0")
            && !slice_js.contains("$ms$h")
            && slice_js.contains(hc.name.as_str()),
        "slice-wrapped `t` should be stripped and replaced with hoisted const:\n{slice_js}"
    );

    // Verify linker topological ordering emits EVERY `$ms$h*` const BEFORE `$hc_0` (no TDZ).
    let mut reachable: Vec<JsName> = buf_names.iter().cloned().map(JsName::new).collect();
    reachable.push(hc.name.clone());
    let ordered = super::super::order(&table, &reachable);
    let hc_pos = ordered
        .iter()
        .position(|it| it.name == hc.name)
        .expect("hoisted const in ordered output");
    for buf in &buf_names {
        let dep_pos = ordered
            .iter()
            .position(|it| it.name.as_str() == buf)
            .expect("const dep in ordered output");
        assert!(
            dep_pos < hc_pos,
            "dependency `{buf}` (pos {dep_pos}) must be emitted before `{}` (pos {hc_pos})",
            hc.name
        );
    }
}

#[test]
fn nested_const_table_rejects_mutable_static_local_and_shadowed_const_refs() {
    let mut table = BTreeMap::new();
    let mut defined = BTreeSet::new();
    let mut live = BTreeSet::new();
    let mut lowered = Vec::new();

    let const_name = "s$h0000000000000001";
    let static_name = "MUT_STATIC";
    for (name, kind, js) in [
        (
            const_name,
            ItemKind::Const,
            "const s$h0000000000000001 = [65, 66];\n",
        ),
        (
            static_name,
            ItemKind::Static,
            "let MUT_STATIC = [65, 66];\n",
        ),
    ] {
        let js_name = JsName::new(name.to_owned());
        defined.insert(js_name.clone());
        live.insert(js_name.clone());
        table.insert(js_name, make_link_item(name, kind, js));
    }

    let mk_table = |ident: &str| make_entities_table_expr(&vec![ident.to_owned(); 8]);

    let fn_ref_static = jsast::function(
        "ref_static",
        vec!["i".to_owned()],
        vec![
            Stmt::Let("t".to_owned(), Some(mk_table(static_name))),
            Stmt::Return(Some(Expr::Index(
                Box::new(Expr::Index(
                    Box::new(Expr::Ident("t".to_owned())),
                    Box::new(Expr::Ident("i".to_owned())),
                )),
                Box::new(Expr::Num(1.0)),
            ))),
        ],
    );
    let fn_ref_local = jsast::function(
        "ref_local",
        vec!["loc_buf".to_owned(), "i".to_owned()],
        vec![
            Stmt::Let("t".to_owned(), Some(mk_table("loc_buf"))),
            Stmt::Return(Some(Expr::Index(
                Box::new(Expr::Index(
                    Box::new(Expr::Ident("t".to_owned())),
                    Box::new(Expr::Ident("i".to_owned())),
                )),
                Box::new(Expr::Num(1.0)),
            ))),
        ],
    );
    let fn_shadow_param = jsast::function(
        "shadow_param",
        vec![const_name.to_owned(), "i".to_owned()],
        vec![
            Stmt::Let("t".to_owned(), Some(mk_table(const_name))),
            Stmt::Return(Some(Expr::Index(
                Box::new(Expr::Index(
                    Box::new(Expr::Ident("t".to_owned())),
                    Box::new(Expr::Ident("i".to_owned())),
                )),
                Box::new(Expr::Num(1.0)),
            ))),
        ],
    );
    let fn_shadow_let = jsast::function(
        "shadow_let",
        vec!["i".to_owned()],
        vec![
            Stmt::Let(
                const_name.to_owned(),
                Some(jsast::array(vec![Expr::Num(1.0)])),
            ),
            Stmt::Let("t".to_owned(), Some(mk_table(const_name))),
            Stmt::Return(Some(Expr::Index(
                Box::new(Expr::Index(
                    Box::new(Expr::Ident("t".to_owned())),
                    Box::new(Expr::Ident("i".to_owned())),
                )),
                Box::new(Expr::Num(1.0)),
            ))),
        ],
    );
    let fn_valid_const = jsast::function(
        "valid_const",
        vec!["i".to_owned()],
        vec![
            Stmt::Let("t".to_owned(), Some(mk_table(const_name))),
            Stmt::Return(Some(Expr::Index(
                Box::new(Expr::Index(
                    Box::new(Expr::Ident("t".to_owned())),
                    Box::new(Expr::Ident("i".to_owned())),
                )),
                Box::new(Expr::Num(1.0)),
            ))),
        ],
    );

    for (name, decl) in [
        ("ref_static", fn_ref_static),
        ("ref_local", fn_ref_local),
        ("shadow_param", fn_shadow_param),
        ("shadow_let", fn_shadow_let),
        ("valid_const", fn_valid_const),
    ] {
        let js_name = JsName::new(name.to_owned());
        defined.insert(js_name.clone());
        live.insert(js_name);
        lowered.push(make_lowered_row(name, decl));
    }

    let opts = crate::opts::Opts::default().with_optimizer(crate::opts::OptimizerConfig::on());
    let added = run(
        &mut table,
        &mut lowered,
        &mut defined,
        &mut live,
        &opts,
        false,
    );
    assert!(added, "valid_const should hoist");

    let hc_items: Vec<&LinkItem> = table
        .values()
        .filter(|it| it.name.as_str().starts_with("$hc_"))
        .collect();
    assert_eq!(hc_items.len(), 1);
    assert!(hc_items[0].refs.contains(const_name));

    for (idx, label) in [
        (0, "ref_static"),
        (1, "ref_local"),
        (2, "shadow_param"),
        (3, "shadow_let"),
    ] {
        let js = jsast::stmt_to_string(&lowered[idx].1.as_ref().unwrap().decl);
        assert!(
            !js.contains("$hc_") && js.contains("ent0"),
            "`{label}` must NOT hoist:\n{js}"
        );
    }
    let valid_js = jsast::stmt_to_string(&lowered[4].1.as_ref().unwrap().decl);
    assert!(
        valid_js.contains("$hc_") && !valid_js.contains("ent0"),
        "`valid_const` should hoist:\n{valid_js}"
    );
}

#[test]
fn nested_const_table_rejects_mutations_method_calls_and_container_escapes() {
    let mut table = BTreeMap::new();
    let mut defined = BTreeSet::new();
    let mut live = BTreeSet::new();
    let mut lowered = Vec::new();

    let const_name = "s$h0000000000000002";
    let const_js_name = JsName::new(const_name.to_owned());
    defined.insert(const_js_name.clone());
    live.insert(const_js_name.clone());
    table.insert(
        const_js_name,
        make_link_item(
            const_name,
            ItemKind::Const,
            "const s$h0000000000000002 = [65, 66, 67];\n",
        ),
    );

    let mk_table = || make_entities_table_expr(&vec![const_name.to_owned(); 8]);
    let t_i = || {
        Expr::Index(
            Box::new(Expr::Ident("t".to_owned())),
            Box::new(Expr::Ident("i".to_owned())),
        )
    };
    let t_i_0 = || Expr::Index(Box::new(t_i()), Box::new(Expr::Num(0.0)));
    let t_i_1 = || Expr::Index(Box::new(t_i()), Box::new(Expr::Num(1.0)));

    let cases: Vec<(&str, Vec<String>, Vec<Stmt>)> = vec![
        // 1. Direct outer element write: `t[i] = ...`
        (
            "mut_outer",
            vec!["i".to_owned()],
            vec![
                Stmt::Let("t".to_owned(), Some(mk_table())),
                Stmt::ExprStmt(Expr::Assign(
                    AssignTarget::index(Expr::Ident("t".to_owned()), Expr::Ident("i".to_owned())),
                    Box::new(jsast::array(vec![])),
                )),
                Stmt::Return(Some(t_i_1())),
            ],
        ),
        // 2. Nested tuple slot write: `t[i][0] = ...`
        (
            "mut_inner_elem",
            vec!["i".to_owned()],
            vec![
                Stmt::Let("t".to_owned(), Some(mk_table())),
                Stmt::ExprStmt(Expr::Assign(
                    AssignTarget::index(t_i(), Expr::Num(0.0)),
                    Box::new(Expr::Null),
                )),
                Stmt::Return(Some(t_i_1())),
            ],
        ),
        // 3. Deep object property write: `t[i][0].$o = 99`
        (
            "mut_deep_prop",
            vec!["i".to_owned()],
            vec![
                Stmt::Let("t".to_owned(), Some(mk_table())),
                Stmt::ExprStmt(Expr::Assign(
                    AssignTarget::member(t_i_0(), "$o"),
                    Box::new(Expr::Num(99.0)),
                )),
                Stmt::Return(Some(t_i_1())),
            ],
        ),
        // 4. Deep property write through alias: `let m = t[i][0]; m.$o = 99;`
        (
            "mut_alias_prop",
            vec!["i".to_owned()],
            vec![
                Stmt::Let("t".to_owned(), Some(mk_table())),
                Stmt::Let("m".to_owned(), Some(t_i_0())),
                Stmt::ExprStmt(Expr::Assign(
                    AssignTarget::member(Expr::Ident("m".to_owned()), "$o"),
                    Box::new(Expr::Num(99.0)),
                )),
                Stmt::Return(Some(t_i_1())),
            ],
        ),
        // 5. Compound assignment through alias: `let m = t[i][0]; m.$o += 1;`
        (
            "mut_alias_compound",
            vec!["i".to_owned()],
            vec![
                Stmt::Let("t".to_owned(), Some(mk_table())),
                Stmt::Let("m".to_owned(), Some(t_i_0())),
                Stmt::ExprStmt(Expr::CompoundAssign(
                    jsast::CompoundOp::Add,
                    AssignTarget::member(Expr::Ident("m".to_owned()), "$o"),
                    Box::new(Expr::Num(1.0)),
                )),
                Stmt::Return(Some(t_i_1())),
            ],
        ),
        // 6. Mutating method call on inner array: `t[i].push("x")`
        (
            "mut_method_call",
            vec!["i".to_owned()],
            vec![
                Stmt::Let("t".to_owned(), Some(mk_table())),
                Stmt::ExprStmt(jsast::method_call(
                    t_i(),
                    "push",
                    vec![Expr::Str("x".to_owned())],
                )),
                Stmt::Return(Some(t_i_1())),
            ],
        ),
        // 7. Escaping nested container via return: `return t[i][0]`
        (
            "escape_return_container",
            vec!["i".to_owned()],
            vec![
                Stmt::Let("t".to_owned(), Some(mk_table())),
                Stmt::Return(Some(t_i_0())),
            ],
        ),
        // 8. Escaping nested container via arbitrary call: `let m = t[i][0]; return sink(m);`
        (
            "escape_call_alias",
            vec!["i".to_owned()],
            vec![
                Stmt::Let("t".to_owned(), Some(mk_table())),
                Stmt::Let("m".to_owned(), Some(t_i_0())),
                Stmt::Return(Some(jsast::call(
                    jsast::id("sink"),
                    vec![Expr::Ident("m".to_owned())],
                ))),
            ],
        ),
        // 9. Dynamic index that could select a nested container: `return t[i][k]`
        (
            "escape_dynamic_idx",
            vec!["i".to_owned(), "k".to_owned()],
            vec![
                Stmt::Let("t".to_owned(), Some(mk_table())),
                Stmt::Return(Some(Expr::Index(
                    Box::new(t_i()),
                    Box::new(Expr::Ident("k".to_owned())),
                ))),
            ],
        ),
    ];

    for (name, params, body) in cases {
        let js_name = JsName::new(name.to_owned());
        defined.insert(js_name.clone());
        live.insert(js_name);
        lowered.push(make_lowered_row(name, jsast::function(name, params, body)));
    }

    let opts = crate::opts::Opts::default().with_optimizer(crate::opts::OptimizerConfig::on());
    let added = run(
        &mut table,
        &mut lowered,
        &mut defined,
        &mut live,
        &opts,
        false,
    );
    assert!(
        !added,
        "none of the mutating/escaping nested tables should hoist: {:?}",
        table.keys().collect::<Vec<_>>()
    );
    for (name, res, _, _) in &lowered {
        let js = jsast::stmt_to_string(&res.as_ref().unwrap().decl);
        assert!(
            !js.contains("$hc_") && js.contains("ent0"),
            "`{name}` must NOT hoist:\n{js}"
        );
    }
}

#[test]
fn nested_const_table_encodes_internal_tags_before_hoisting() {
    let mut table = BTreeMap::new();
    let mut defined = BTreeSet::new();
    let mut live = BTreeSet::new();
    let mut lowered = Vec::new();

    let const_name = "s$h0000000000000003";
    let const_js_name = JsName::new(const_name.to_owned());
    defined.insert(const_js_name.clone());
    live.insert(const_js_name.clone());
    table.insert(
        const_js_name,
        make_link_item(
            const_name,
            ItemKind::Const,
            "const s$h0000000000000003 = \"payload\";\n",
        ),
    );

    let tagged_table = jsast::array(
        (0..8)
            .map(|i| {
                jsast::object(vec![
                    (
                        "TAG".to_owned(),
                        Expr::Str(if i % 2 == 0 { "Alpha" } else { "Beta" }.to_owned()),
                    ),
                    ("_0".to_owned(), Expr::Ident(const_name.to_owned())),
                ])
            })
            .collect(),
    );
    let fn_tagged = jsast::function(
        "check_tag",
        vec!["i".to_owned()],
        vec![
            Stmt::Let("t".to_owned(), Some(tagged_table)),
            Stmt::Return(Some(Expr::Binary(
                BinOp::StrictEq,
                Box::new(Expr::Member(
                    Box::new(Expr::Index(
                        Box::new(Expr::Ident("t".to_owned())),
                        Box::new(Expr::Ident("i".to_owned())),
                    )),
                    "TAG".to_owned(),
                )),
                Box::new(Expr::Str("Alpha".to_owned())),
            ))),
        ],
    );
    let fn_name = JsName::new("check_tag".to_owned());
    defined.insert(fn_name.clone());
    live.insert(fn_name);
    lowered.push(make_lowered_row("check_tag", fn_tagged));

    let opts = crate::opts::Opts::default().with_optimizer(crate::opts::OptimizerConfig::on());
    let added = run(
        &mut table,
        &mut lowered,
        &mut defined,
        &mut live,
        &opts,
        false,
    );
    assert!(added);
    let hc = table
        .values()
        .find(|it| it.name.as_str().starts_with("$hc_"))
        .expect("hoisted tagged table");
    let fn_js = jsast::stmt_to_string(&lowered[0].1.as_ref().unwrap().decl);
    assert!(
        hc.js.contains("TAG: 0") && hc.js.contains("TAG: 1") && !hc.js.contains("\"Alpha\""),
        "hoisted table must contain encoded integer tags:\n{}",
        hc.js
    );
    assert!(
        fn_js.contains("=== 0") && !fn_js.contains("\"Alpha\""),
        "reader must compare against encoded integer tag:\n{fn_js}"
    );
}

#[test]
fn location_hoists_with_bstr_bytes_const() {
    let opts = crate::opts::Opts::default().with_optimizer(crate::opts::OptimizerConfig::on());
    let loc_expr = jsast::object(vec![
        (
            "filename".to_owned(),
            jsast::rt_call("bstr_bytes", vec![jsast::string("src/main.rs")]),
        ),
        ("line".to_owned(), Expr::Num(42.0)),
        ("col".to_owned(), Expr::Num(5.0)),
    ]);
    let fn_loc = jsast::function("panic_site", vec![], vec![Stmt::Return(Some(loc_expr))]);
    let (consts, _, _, _, _) = test_run(opts, vec![("panic_site", fn_loc)]);
    let loc_hc = consts
        .iter()
        .find(|(_, item)| item.js.contains("filename"))
        .expect("hoisted location");
    assert!(
        loc_hc
            .1
            .js
            .contains("__rt.bstr_bytes_const(\"src/main.rs\")"),
        "expected hoisted Location to use bstr_bytes_const: {}",
        loc_hc.1.js
    );
}

#[test]
fn fold_readonly_bigint_tables_folds_direct_es2018_alias_and_skips_mutated() {
    let unpack_lo = |e: Expr| {
        jsast::call(
            jsast::id("Number"),
            vec![jsast::method_call(
                jsast::id("BigInt"),
                "asIntN",
                vec![jsast::num(32.0), e],
            )],
        )
    };
    let unpack_hi = |e: Expr| {
        jsast::call(
            jsast::id("Number"),
            vec![jsast::method_call(
                jsast::id("BigInt"),
                "asIntN",
                vec![
                    jsast::num(32.0),
                    jsast::binary(BinOp::Shr, e, Expr::BigInt("32".to_owned())),
                ],
            )],
        )
    };
    // 0x428a2f98d728ae22u64 => lo = -685199838, hi = 1116352408
    let k0_dec = "4794697086780616226";
    // 0x7137449123ef65cdu64 => lo = 602891725, hi = 1899447441
    let k1_dec = "8158064640168781261";

    let tbl_plain = jsast::const_(
        "$ms$k64",
        jsast::array(vec![
            Expr::BigInt(k0_dec.to_owned()),
            Expr::BigInt(k1_dec.to_owned()),
        ]),
    );
    let tbl_es2018 = jsast::const_(
        "$ms$k64_es18",
        jsast::cond(
            jsast::binary(
                BinOp::StrictEq,
                jsast::unary(UnOp::TypeOf, jsast::id("BigInt")),
                jsast::string("function"),
            ),
            jsast::array(vec![
                jsast::call(jsast::id("BigInt"), vec![jsast::string(k0_dec)]),
                jsast::call(jsast::id("BigInt"), vec![jsast::string(k1_dec)]),
            ]),
            jsast::array(Vec::new()),
        ),
    );
    let tbl_mut = jsast::const_(
        "$ms$mut_bi",
        jsast::array(vec![
            Expr::BigInt(k0_dec.to_owned()),
            Expr::BigInt(k1_dec.to_owned()),
        ]),
    );

    let fn_user = jsast::function(
        "use_tables",
        vec![],
        vec![
            jsast::lets(vec![
                ("al".to_owned(), None),
                ("t0".to_owned(), None),
                ("t1".to_owned(), None),
                ("t2".to_owned(), None),
                ("a".to_owned(), None),
                ("b".to_owned(), None),
                ("c".to_owned(), None),
                ("d".to_owned(), None),
            ]),
            jsast::assign_stmt(jsast::AssignTarget::ident("al"), jsast::id("$ms$k64")),
            jsast::assign_stmt(
                jsast::AssignTarget::ident("t0"),
                jsast::index(jsast::id("al"), jsast::num(0.0)),
            ),
            jsast::assign_stmt(jsast::AssignTarget::ident("a"), unpack_lo(jsast::id("t0"))),
            jsast::assign_stmt(jsast::AssignTarget::ident("b"), unpack_hi(jsast::id("t0"))),
            jsast::assign_stmt(
                jsast::AssignTarget::ident("t1"),
                jsast::index(jsast::id("$ms$k64_es18"), jsast::num(1.0)),
            ),
            jsast::assign_stmt(jsast::AssignTarget::ident("c"), unpack_lo(jsast::id("t1"))),
            // Mutated table must NOT fold:
            jsast::assign_stmt(
                jsast::AssignTarget::index(jsast::id("$ms$mut_bi"), jsast::num(0.0)),
                Expr::BigInt("0".to_owned()),
            ),
            jsast::assign_stmt(
                jsast::AssignTarget::ident("t2"),
                jsast::index(jsast::id("$ms$mut_bi"), jsast::num(1.0)),
            ),
            jsast::assign_stmt(jsast::AssignTarget::ident("d"), unpack_lo(jsast::id("t2"))),
            Stmt::Return(Some(jsast::binary(
                BinOp::Add,
                jsast::binary(BinOp::Add, jsast::id("a"), jsast::id("b")),
                jsast::binary(BinOp::Add, jsast::id("c"), jsast::id("d")),
            ))),
        ],
    );

    let opts = crate::opts::Opts::default().with_optimizer(crate::opts::OptimizerConfig::on());
    let (_, lowered, _, _, _) = test_run(
        opts,
        vec![
            ("$ms$k64", tbl_plain),
            ("$ms$k64_es18", tbl_es2018),
            ("$ms$mut_bi", tbl_mut),
            ("use_tables", fn_user),
        ],
    );
    let user_item = lowered
        .iter()
        .find(|(n, _, _, _)| n.as_str() == "use_tables")
        .and_then(|(_, r, _, _)| r.as_ref().ok())
        .expect("use_tables");
    let js = jsast::stmt_to_string(&user_item.decl);
    assert!(
        js.contains("-685199838") && js.contains("1116352408") && js.contains("602891725"),
        "expected plain + ES2018 read-only BigInt tables folded to signed Int32 literals:\n{js}"
    );
    assert!(
        !js.contains("$ms$k64") && !js.contains("$ms$k64_es18"),
        "expected dead table refs and aliases stripped so tables tree-shake out:\n{js}"
    );
    assert!(
        js.contains("$ms$mut_bi[1]"),
        "mutated BigInt table must NOT fold:\n{js}"
    );
}

#[test]
fn local_binding_state_transitions_enforce_single_write_consistent_and_read_order() {
    use super::LocalBindingState;

    // Loop read-before-write reaches `VerifiedRead`.
    let mut loop_read_first = LocalBindingState::<&str>::Declared;
    loop_read_first.record_read();
    assert_eq!(loop_read_first, LocalBindingState::DeclaredRead);
    loop_read_first.bind_consistent("prop");
    assert_eq!(loop_read_first.verified_read(), Some(&"prop"));
    loop_read_first.bind_consistent("prop");
    assert_eq!(loop_read_first.verified_read(), Some(&"prop"));
    loop_read_first.bind_consistent("other");
    assert!(loop_read_first.is_disqualified());
    assert_eq!(loop_read_first.into_bound(), None);
}

#[test]
fn bigint_props_block_arrow_unpack_temp_does_not_poison_property() {
    let pack = |lo: Expr, hi: Expr| {
        Expr::Binary(
            BinOp::BitOr,
            Box::new(Expr::Binary(
                BinOp::Shl,
                Box::new(jsast::call(
                    jsast::id("BigInt"),
                    vec![Expr::Binary(
                        BinOp::UShr,
                        Box::new(hi),
                        Box::new(Expr::Num(0.0)),
                    )],
                )),
                Box::new(Expr::BigInt("32".to_owned())),
            )),
            Box::new(jsast::call(
                jsast::id("BigInt"),
                vec![Expr::Binary(
                    BinOp::UShr,
                    Box::new(lo),
                    Box::new(Expr::Num(0.0)),
                )],
            )),
        )
    };
    let unpack_lo = |src: Expr| {
        Expr::Binary(
            BinOp::BitOr,
            Box::new(jsast::call(
                jsast::id("Number"),
                vec![jsast::method_call(
                    jsast::id("BigInt"),
                    "asIntN",
                    vec![Expr::Num(32.0), src],
                )],
            )),
            Box::new(Expr::Num(0.0)),
        )
    };
    let unpack_hi = |src: Expr| {
        unpack_lo(Expr::Binary(
            BinOp::Shr,
            Box::new(src),
            Box::new(Expr::BigInt("32".to_owned())),
        ))
    };

    let make_fn = jsast::function(
        "make_builder",
        vec!["lo".to_owned(), "hi".to_owned()],
        vec![Stmt::Return(Some(jsast::object(vec![
            (
                "fold_seed".to_owned(),
                pack(Expr::Ident("lo".to_owned()), Expr::Ident("hi".to_owned())),
            ),
            (
                "escaped_seed".to_owned(),
                pack(Expr::Ident("lo".to_owned()), Expr::Ident("hi".to_owned())),
            ),
        ])))],
    );
    // Outlined switch-arm style block-bodied `Expr::Arrow` unpacking `b.fold_seed` via a local.
    let outlined_arrow = jsast::const_(
        "$ol_arm_0",
        Expr::Arrow(
            vec!["b".to_owned()],
            ArrowBody::Block(vec![
                Stmt::Lets(vec![("$t0".to_owned(), None)]),
                Stmt::ExprStmt(Expr::Assign(
                    AssignTarget::ident("$t0"),
                    Box::new(Expr::Member(
                        Box::new(Expr::Ident("b".to_owned())),
                        "fold_seed".to_owned(),
                    )),
                )),
                Stmt::Return(Some(Expr::Binary(
                    BinOp::BitXor,
                    Box::new(unpack_lo(Expr::Ident("$t0".to_owned()))),
                    Box::new(unpack_hi(Expr::Ident("$t0".to_owned()))),
                ))),
            ]),
        ),
    );
    // Nested block-bodied arrow inside a function: unpacks `fold_seed` via a `let` initializer
    // and escapes `escaped_seed` directly (verifying escaping arrows still disqualify).
    let nested_arrow_fn = jsast::function(
        "with_closures",
        vec!["b".to_owned()],
        vec![
            Stmt::Let(
                "f".to_owned(),
                Some(Expr::Arrow(
                    vec!["x".to_owned()],
                    ArrowBody::Block(vec![
                        Stmt::Let(
                            "$v".to_owned(),
                            Some(Expr::Member(
                                Box::new(Expr::Ident("x".to_owned())),
                                "fold_seed".to_owned(),
                            )),
                        ),
                        Stmt::Return(Some(unpack_lo(Expr::Ident("$v".to_owned())))),
                    ]),
                )),
            ),
            Stmt::Let(
                "g".to_owned(),
                Some(Expr::Arrow(
                    vec!["x".to_owned()],
                    ArrowBody::Block(vec![Stmt::Return(Some(Expr::Member(
                        Box::new(Expr::Ident("x".to_owned())),
                        "escaped_seed".to_owned(),
                    )))]),
                )),
            ),
            Stmt::Return(Some(jsast::array(vec![
                jsast::call(jsast::id("f"), vec![jsast::id("b")]),
                jsast::call(jsast::id("g"), vec![jsast::id("b")]),
            ]))),
        ],
    );

    let opts = crate::opts::Opts::default()
        .with_optimizer(crate::opts::OptimizerConfig::on())
        .with_ecma_target(EcmaTarget::Es2018);
    let (_, lowered, _, _, _) = test_run(
        opts,
        vec![
            ("make_builder", make_fn),
            ("$ol_arm_0", outlined_arrow),
            ("with_closures", nested_arrow_fn),
        ],
    );

    let make_js = jsast::stmt_to_string(&lowered[0].1.as_ref().unwrap().decl);
    let arrow_js = jsast::stmt_to_string(&lowered[1].1.as_ref().unwrap().decl);
    let nested_js = jsast::stmt_to_string(&lowered[2].1.as_ref().unwrap().decl);

    assert!(
        make_js.contains("fold_seed$lo:")
            && make_js.contains("fold_seed$hi:")
            && !make_js.contains("fold_seed:"),
        "block-bodied arrow unpacking must not disqualify `fold_seed`:\n{make_js}"
    );
    assert!(
        make_js.contains("escaped_seed:"),
        "escaping arrow read must still disqualify `escaped_seed`:\n{make_js}"
    );
    assert!(
        arrow_js.contains("$t0$lo")
            && arrow_js.contains("$t0$hi")
            && arrow_js.contains("b.fold_seed$lo")
            && arrow_js.contains("b.fold_seed$hi")
            && !arrow_js.contains("BigInt")
            && !arrow_js.contains("b.fold_seed;"),
        "outlined block-bodied arrow must rewrite temp unpacks cleanly:\n{arrow_js}"
    );
    assert!(
        nested_js.contains("$v$lo")
            && nested_js.contains("x.fold_seed$lo")
            && !nested_js.contains("x.fold_seed;")
            && nested_js.contains("x.escaped_seed"),
        "nested block-bodied arrow must rewrite `fold_seed` while preserving `escaped_seed`:\n{nested_js}"
    );
}

#[test]
fn deduplicates_pure_const_items_and_seeds_table_dedup_respecting_exports_and_mutations() {
    let mut table = BTreeMap::new();
    let mut defined = BTreeSet::new();
    let mut live = BTreeSet::new();
    let mut lowered = Vec::new();

    let pair_arr = || {
        jsast::array(vec![
            jsast::array(vec![Expr::Num(65.0), Expr::Num(90.0)]),
            jsast::array(vec![Expr::Num(97.0), Expr::Num(122.0)]),
            jsast::array(vec![Expr::Num(48.0), Expr::Num(57.0)]),
            jsast::array(vec![Expr::Num(95.0), Expr::Num(95.0)]),
            jsast::array(vec![Expr::Num(45.0), Expr::Num(45.0)]),
            jsast::array(vec![Expr::Num(46.0), Expr::Num(46.0)]),
            jsast::array(vec![Expr::Num(58.0), Expr::Num(58.0)]),
            jsast::array(vec![Expr::Num(47.0), Expr::Num(47.0)]),
        ])
    };
    let int_arr = || jsast::array((0..8).map(|i| Expr::Num(f64::from(i))).collect());

    let register_const = |name: &str,
                          decl: Stmt,
                          kind: ItemKind,
                          exported: bool,
                          table: &mut BTreeMap<JsName, LinkItem>,
                          defined: &mut BTreeSet<JsName>,
                          live: &mut BTreeSet<JsName>,
                          lowered: &mut Vec<LoweredRow>| {
        let js_name = JsName::new(name.to_owned());
        let mut item = make_link_item(name, kind, "");
        item.refs = super::super::compile::refs_of(&decl, &js_name);
        if exported {
            item.linkage = Linkage::exported(js_name.clone());
        }
        table.insert(js_name.clone(), item);
        defined.insert(js_name.clone());
        live.insert(js_name);
        lowered.push(make_lowered_row(name, decl));
    };

    // Two identical pure internal `ItemKind::Const` nested tables (`$cr$h_a` and `$cr$h_b`), plus
    // two outer tables referencing them (`$cr$h_outer_1` and `$cr$h_outer_2`) to test fixpoint dedup.
    register_const(
        "$cr$h_a",
        jsast::const_("$cr$h_a", pair_arr()),
        ItemKind::Const,
        false,
        &mut table,
        &mut defined,
        &mut live,
        &mut lowered,
    );
    register_const(
        "$cr$h_b",
        jsast::const_("$cr$h_b", pair_arr()),
        ItemKind::Const,
        false,
        &mut table,
        &mut defined,
        &mut live,
        &mut lowered,
    );
    register_const(
        "$cr$h_outer_1",
        jsast::const_(
            "$cr$h_outer_1",
            jsast::object(vec![
                ("$b".to_owned(), jsast::id("$cr$h_a")),
                ("$o".to_owned(), Expr::Num(0.0)),
                ("$l".to_owned(), Expr::Num(8.0)),
            ]),
        ),
        ItemKind::Const,
        false,
        &mut table,
        &mut defined,
        &mut live,
        &mut lowered,
    );
    register_const(
        "$cr$h_outer_2",
        jsast::const_(
            "$cr$h_outer_2",
            jsast::object(vec![
                ("$b".to_owned(), jsast::id("$cr$h_b")),
                ("$o".to_owned(), Expr::Num(0.0)),
                ("$l".to_owned(), Expr::Num(8.0)),
            ]),
        ),
        ItemKind::Const,
        false,
        &mut table,
        &mut defined,
        &mut live,
        &mut lowered,
    );
    // Exported const and mutated const with identical RHS must NOT be redirected away.
    register_const(
        "$cr$h_exp",
        jsast::const_("$cr$h_exp", pair_arr()),
        ItemKind::Const,
        true,
        &mut table,
        &mut defined,
        &mut live,
        &mut lowered,
    );
    register_const(
        "$ms$h_ro",
        jsast::const_("$ms$h_ro", int_arr()),
        ItemKind::Const,
        false,
        &mut table,
        &mut defined,
        &mut live,
        &mut lowered,
    );
    register_const(
        "$ms$h_mut",
        jsast::const_("$ms$h_mut", int_arr()),
        ItemKind::Const,
        false,
        &mut table,
        &mut defined,
        &mut live,
        &mut lowered,
    );

    // Function using `$cr$h_outer_2` (should redirect to `$cr$h_outer_1`), `$cr$h_exp` (kept),
    // mutating `$ms$h_mut` (kept), AND declaring local read-only copies of both `pair_arr()` and
    // `int_arr()` (both should reuse seeded `$cr$h_a` / `$ms$h_ro` instead of emitting `$hc_*`!).
    let user_fn = jsast::function(
        "use_all",
        vec!["i".to_owned()],
        vec![
            Stmt::Let("local_pairs".to_owned(), Some(pair_arr())),
            Stmt::Let("local_ints".to_owned(), Some(int_arr())),
            Stmt::ExprStmt(Expr::Assign(
                AssignTarget::index(jsast::id("$ms$h_mut"), Expr::Num(0.0)),
                Box::new(Expr::Num(99.0)),
            )),
            Stmt::Return(Some(jsast::array(vec![
                jsast::id("$cr$h_outer_2"),
                jsast::id("$cr$h_exp"),
                jsast::index(
                    jsast::index(jsast::id("local_pairs"), jsast::id("i")),
                    Expr::Num(0.0),
                ),
                jsast::index(jsast::id("local_ints"), jsast::id("i")),
                jsast::index(jsast::id("$ms$h_mut"), jsast::id("i")),
            ]))),
        ],
    );
    let user_name = JsName::new("use_all".to_owned());
    table.insert(
        user_name.clone(),
        make_link_item("use_all", ItemKind::Fn, ""),
    );
    defined.insert(user_name.clone());
    live.insert(user_name);
    lowered.push(make_lowered_row("use_all", user_fn));

    let opts = crate::opts::Opts::default().with_optimizer(crate::opts::OptimizerConfig::on());
    let added = run(
        &mut table,
        &mut lowered,
        &mut defined,
        &mut live,
        &opts,
        false,
    );
    assert!(
        added,
        "const deduplication must signal reachability recomputation"
    );

    let hc_count = table
        .keys()
        .filter(|name| name.as_str().starts_with("$hc_"))
        .count();
    assert_eq!(
        hc_count, 0,
        "seeded table_dedup must reuse `$cr$h_a` and `$ms$h_ro` instead of synthesizing `$hc_*`:\n{:?}",
        table.keys().collect::<Vec<_>>()
    );

    let user_item = lowered.last().unwrap().1.as_ref().unwrap();
    let user_js = jsast::stmt_to_string(&user_item.decl);
    assert!(
        user_js.contains("$cr$h_outer_1")
            && !user_js.contains("$cr$h_outer_2")
            && !user_js.contains("$cr$h_b"),
        "expected fixpoint dedup `$cr$h_outer_2 -> $cr$h_outer_1`:\n{user_js}"
    );
    assert!(
        user_js.contains("$cr$h_a[i][0]") && user_js.contains("$ms$h_ro[i]"),
        "expected local tables to reuse seeded `$cr$h_a` and `$ms$h_ro`:\n{user_js}"
    );
    assert!(
        user_js.contains("$cr$h_exp") && user_js.contains("$ms$h_mut"),
        "exported and mutated const bindings must remain distinct:\n{user_js}"
    );
    assert!(user_item.refs.contains("$cr$h_outer_1"));
    assert!(user_item.refs.contains("$cr$h_a"));
    assert!(user_item.refs.contains("$ms$h_ro"));
    assert!(!user_item.refs.contains("$cr$h_outer_2"));
}

#[test]
fn deduplicates_shared_location_filenames_into_single_fn_const() {
    let mk_loc = |path: &str, line: f64, col: f64| {
        jsast::object(vec![
            (
                "filename".to_owned(),
                jsast::rt_call("bstr_bytes", vec![jsast::string(path)]),
            ),
            ("line".to_owned(), Expr::Num(line)),
            ("col".to_owned(), Expr::Num(col)),
        ])
    };
    let fn_sites = jsast::function(
        "panic_sites",
        vec!["k".to_owned()],
        vec![Stmt::Return(Some(jsast::array(vec![
            mk_loc("crates/regex/src/pikevm.rs", 10.0, 5.0),
            mk_loc("crates/regex/src/pikevm.rs", 25.0, 9.0),
            mk_loc("crates/regex/src/pikevm.rs", 40.0, 12.0),
            mk_loc("crates/regex/src/unique.rs", 7.0, 1.0),
        ])))],
    );
    let opts = crate::opts::Opts::default().with_optimizer(crate::opts::OptimizerConfig::on());
    let (table, lowered, defined, live, added) = test_run(opts, vec![("panic_sites", fn_sites)]);
    assert!(added);

    let fn_consts: Vec<&LinkItem> = table
        .values()
        .filter(|it| it.name.as_str().starts_with("$fn_"))
        .collect();
    assert_eq!(
        fn_consts.len(),
        1,
        "expected exactly 1 shared `$fn_0` const for repeated filename (unique stays inline): {:?}",
        fn_consts
            .iter()
            .map(|i| (&i.name, &i.js))
            .collect::<Vec<_>>()
    );
    let shared_fn = fn_consts[0];
    assert!(
        shared_fn
            .js
            .contains("__rt.bstr_bytes_const(\"crates/regex/src/pikevm.rs\")"),
        "expected shared filename const to use bstr_bytes_const:\n{}",
        shared_fn.js
    );
    assert!(defined.contains(&shared_fn.name) && live.contains(&shared_fn.name));

    let hc_locs: Vec<&LinkItem> = table
        .values()
        .filter(|it| it.name.as_str().starts_with("$hc_"))
        .collect();
    assert_eq!(hc_locs.len(), 4, "expected 4 distinct Location consts");

    let shared_users: Vec<&LinkItem> = hc_locs
        .iter()
        .copied()
        .filter(|it| it.refs.contains(&shared_fn.name))
        .collect();
    assert_eq!(
        shared_users.len(),
        3,
        "all 3 pikevm.rs locations must reference `{}`",
        shared_fn.name
    );
    for loc in &shared_users {
        assert!(
            loc.js
                .contains(&format!("filename: {}", shared_fn.name.as_str()))
                && !loc.js.contains("pikevm.rs"),
            "location record must reference shared filename const:\n{}",
            loc.js
        );
    }

    let unique_loc = hc_locs
        .iter()
        .copied()
        .find(|it| it.js.contains("unique.rs"))
        .expect("unique location stays inline");
    assert!(
        unique_loc
            .js
            .contains("__rt.bstr_bytes_const(\"crates/regex/src/unique.rs\")"),
        "unique location filename must stay inline with bstr_bytes_const:\n{}",
        unique_loc.js
    );

    // Linker topological ordering must emit `$fn_0` BEFORE every `$hc_*` referencing it (no TDZ).
    let reachable: Vec<JsName> = table.keys().cloned().collect();
    let ordered = super::super::order(&table, &reachable);
    let fn_pos = ordered
        .iter()
        .position(|it| it.name == shared_fn.name)
        .expect("$fn_0 in ordered output");
    for loc in &shared_users {
        let loc_pos = ordered
            .iter()
            .position(|it| it.name == loc.name)
            .expect("$hc_* in ordered output");
        assert!(
            fn_pos < loc_pos,
            "`{}` (pos {fn_pos}) must precede `{}` (pos {loc_pos})",
            shared_fn.name,
            loc.name
        );
    }

    let fn_js = jsast::stmt_to_string(&lowered[0].1.as_ref().unwrap().decl);
    assert!(!fn_js.contains("pikevm.rs") && !fn_js.contains("unique.rs"));
}

fn run_node_check(script: &str) {
    let out = test_node::run(test_node::Node::Stdin(script)).expect("spawn node");
    assert!(
        out.status.success(),
        "node check failed (status={:?}):\nstdout:\n{}\nstderr:\n{}\nscript:\n{}",
        out.status,
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr),
        script,
    );
}

#[test]
fn compact_encoders_roundtrip_bit_for_bit_in_node_against_runtime_shim() {
    use super::tables::{encode_av46_pairs, encode_hex_u64, encode_hex_u8};
    use mires_runtime::rt_helper::ShimHelper;

    let all_bytes: Vec<u8> = (0u8..=255).collect();
    let hex_all = encode_hex_u8(&all_bytes);
    assert_eq!(hex_all.len(), 512);
    assert!(hex_all
        .bytes()
        .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)));

    let tuples_k2: Vec<[u8; 2]> = (0..24)
        .map(|i| [((i * 19 + 7) & 0xff) as u8, ((i * 37 + 13) & 0xff) as u8])
        .collect();
    let flat_k2: Vec<u8> = tuples_k2.iter().flatten().copied().collect();
    let hex_k2 = encode_hex_u8(&flat_k2);

    let tuples_k4: Vec<[u8; 4]> = (0..18)
        .map(|i| {
            [
                (i * 11) as u8,
                (255 - i * 7) as u8,
                (i * 29 + 3) as u8,
                ((i * 53) & 0xff) as u8,
            ]
        })
        .collect();
    let flat_k4: Vec<u8> = tuples_k4.iter().flatten().copied().collect();
    let hex_k4 = encode_hex_u8(&flat_k4);

    let u64_vals: Vec<u64> = vec![
        0,
        1,
        0xff,
        0xffff,
        u64::from(u32::MAX),
        1u64 << 32,
        0x0123_4567_89ab_cdef,
        0x428a_2f98_d728_ae22,
        1u64 << 63,
        i64::MAX as u64,
        u64::MAX - 1,
        u64::MAX,
    ];
    let hex_u64 = encode_hex_u64(&u64_vals);
    assert_eq!(hex_u64.len(), u64_vals.len() * 16);

    // Covers monotonic Unicode ranges, negative/non-monotonic deltas, every alphabet boundary
    // around `"` (0x22) and `\` (0x5C), base-46 digit boundaries (45/46/46^2), and full 32-bit
    // signed/unsigned extremes.
    let pairs: Vec<(i64, i64)> = vec![
        (0, 0),
        (1, 22),
        (23, 45),
        (46, 68),
        (69, 91),
        (65, 90),
        (97, 122),
        (122, 122),
        (122 - 23, 122 - 24),
        (0x0370, 0x03ff),
        (0x0370, 0x0370 + 57),
        (0x0370 + 58, 0x0370 + 91),
        (0x10000, 0x10ffff),
        (2161, 0),
        (1000, 50),
        (i64::from(i32::MIN), i64::from(i32::MAX)),
        (0, i64::from(u32::MAX)),
        (i64::from(u32::MAX), 0),
    ];
    let av46 = encode_av46_pairs(&pairs);
    assert!(
        av46.bytes()
            .all(|b| (0x21..=0x7E).contains(&b) && b != b'"' && b != b'\\'),
        "av46 must emit only unescaped printable ASCII excluding '\"' and '\\\\': {av46}"
    );

    let used = BTreeSet::from([
        ShimHelper::HexU8.js_name().to_owned(),
        ShimHelper::HexU8Tuples.js_name().to_owned(),
        ShimHelper::HexU64.js_name().to_owned(),
        ShimHelper::Av46Pairs.js_name().to_owned(),
    ]);
    let shim =
        crate::runtime_emit::emit_minimal_shim(&used, crate::runtime_emit::RuntimeFormat::Script)
            .expect("emit minimal shim");
    let expected_k2_json = format!(
        "[{}]",
        tuples_k2
            .iter()
            .map(|r| format!("[{},{}]", r[0], r[1]))
            .collect::<Vec<_>>()
            .join(",")
    );
    let expected_k4_json = format!(
        "[{}]",
        tuples_k4
            .iter()
            .map(|r| format!("[{},{},{},{}]", r[0], r[1], r[2], r[3]))
            .collect::<Vec<_>>()
            .join(",")
    );
    let expected_u64_js = format!(
        "[{}]",
        u64_vals
            .iter()
            .map(|v| format!("{v}n"))
            .collect::<Vec<_>>()
            .join(",")
    );
    let expected_pairs_json = format!(
        "[{}]",
        pairs
            .iter()
            .map(|(lo, hi)| format!("[{lo},{hi}]"))
            .collect::<Vec<_>>()
            .join(",")
    );

    let script = format!(
        r#"{shim}
const assert = require("assert");
const u8 = globalThis.__rt.hex_u8({hex_all:?});
assert.ok(u8 instanceof Uint8Array);
assert.strictEqual(u8.length, 256);
for (let i = 0; i < 256; i++) assert.strictEqual(u8[i], i);

const k2 = globalThis.__rt.hex_u8_tuples({hex_k2:?}, 2);
assert.ok(Array.isArray(k2) && k2.every(Array.isArray));
assert.deepStrictEqual(k2, {expected_k2_json});

const k4 = globalThis.__rt.hex_u8_tuples({hex_k4:?}, 4);
assert.ok(Array.isArray(k4) && k4.every(Array.isArray));
assert.deepStrictEqual(k4, {expected_k4_json});

const u64s = globalThis.__rt.hex_u64({hex_u64:?});
assert.ok(Array.isArray(u64s) && u64s.every((x) => typeof x === "bigint"));
assert.deepStrictEqual(u64s, {expected_u64_js});

const pairs = globalThis.__rt.av46_pairs({av46:?});
assert.ok(Array.isArray(pairs) && pairs.every(Array.isArray));
assert.deepStrictEqual(pairs, {expected_pairs_json});
"#
    );
    run_node_check(&script);
}

#[test]
fn compacts_immutable_const_tables_and_nested_struct_fields_preserving_runtime_types_in_node() {
    use mires_runtime::rt_helper::ShimHelper;

    // 1. Nested immutable static struct with unsorted [[u8; 2]; 20] (prefers hex_u8_tuples),
    //    [[u8; 4]; 16] (hex_u8_tuples), and sorted [[u8; 2]; 20] (prefers av46_pairs).
    let unsorted_pairs: Vec<Expr> = (0..20)
        .map(|i| {
            let a = if i % 2 == 0 { 240 - i * 3 } else { 10 + i * 2 };
            let b = if i % 2 == 0 { 15 + i * 2 } else { 235 - i * 3 };
            jsast::array(vec![Expr::Num(a as f64), Expr::Num(b as f64)])
        })
        .collect();
    let sorted_u8_pairs: Vec<Expr> = (0..20)
        .map(|i| {
            let lo = 10 + i * 6;
            let hi = lo + 4;
            jsast::array(vec![Expr::Num(lo as f64), Expr::Num(hi as f64)])
        })
        .collect();
    let tuples4: Vec<Expr> = (0..16)
        .map(|i| {
            jsast::array(vec![
                Expr::Num((100 + i) as f64),
                Expr::Num((120 + i) as f64),
                Expr::Num((140 + i) as f64),
                Expr::Num((160 + i) as f64),
            ])
        })
        .collect();
    let static_struct_aa = Stmt::Let(
        "$aa".to_owned(),
        Some(jsast::object(vec![
            (
                "trie".to_owned(),
                jsast::object(vec![("tag".to_owned(), Expr::Num(1.0))]),
            ),
            (
                "scalars16".to_owned(),
                jsast::object(vec![
                    ("$b".to_owned(), jsast::array(unsorted_pairs)),
                    ("$o".to_owned(), Expr::Num(0.0)),
                    ("$l".to_owned(), Expr::Num(20.0)),
                ]),
            ),
            ("u8_sorted".to_owned(), jsast::array(sorted_u8_pairs)),
            ("quads".to_owned(), jsast::array(tuples4)),
        ])),
    );

    // 2. Nested immutable static struct with [u64; 16] (compacts via hex_u64) alongside small
    //    [0n..12n] (must NOT expand when plain is smaller on Latest).
    let large_u64s: Vec<Expr> = (0..16u64)
        .map(|i| Expr::BigInt((0x1000_0000_0000_0000u64 + i * 0x0123_4567_89ab_cdef).to_string()))
        .collect();
    let small_u64s: Vec<Expr> = (0..12u64).map(|i| Expr::BigInt(i.to_string())).collect();
    let static_struct_d8 = Stmt::Let(
        "$d8".to_owned(),
        Some(jsast::object(vec![
            ("pow10".to_owned(), jsast::array(large_u64s.clone())),
            ("small".to_owned(), jsast::array(small_u64s)),
        ])),
    );

    // 3. ES2018-guarded BigInt array preserves the `typeof BigInt === "function"` guard.
    let guarded_bi = jsast::const_(
        "$bi_es18",
        jsast::cond(
            jsast::binary(
                BinOp::StrictEq,
                jsast::unary(UnOp::TypeOf, jsast::id("BigInt")),
                jsast::string("function"),
            ),
            jsast::array(large_u64s),
            jsast::array(Vec::new()),
        ),
    );

    // 4. Unicode range table (> 255 values) compacts via `av46_pairs`.
    let unicode_ranges: Vec<Expr> = (0..20)
        .map(|i| {
            let lo = 0x0370 + i * 16;
            let hi = lo + 7;
            jsast::array(vec![Expr::Num(lo as f64), Expr::Num(hi as f64)])
        })
        .collect();
    let const_ranges = jsast::const_("$ranges", jsast::array(unicode_ranges));

    // 5. Read-only static `[u8; 40]` upgraded by Pass 3 -> `Uint8Array` -> compacted to `hex_u8`.
    let ro_bytes_arr: Vec<Expr> = (0..40).map(|i| Expr::Num((100 + i * 3) as f64)).collect();
    let static_ro_u8 = Stmt::Let(
        "$ro_u8".to_owned(),
        Some(jsast::array(ro_bytes_arr.clone())),
    );

    // 6. Large unpooled proven-`u8` slice-only `$msb$h*` (40 bytes) -> compacted to `hex_u8`.
    let large_slice_name = format!(
        "{}00000000000000aa",
        crate::lower::js::constant::U8_MEMORY_SLOT_PREFIX
    );
    let large_slice_const = jsast::const_(&large_slice_name, jsast::array(ro_bytes_arr));

    let reader_fn = jsast::function(
        "read_all",
        vec!["i".to_owned()],
        vec![Stmt::Return(Some(jsast::array(vec![
            jsast::index(jsast::id("$ro_u8"), jsast::id("i")),
            jsast::object(vec![
                ("$b".to_owned(), jsast::id(&large_slice_name)),
                ("$o".to_owned(), Expr::Num(0.0)),
                ("$l".to_owned(), Expr::Num(40.0)),
            ]),
            jsast::id("$aa"),
            jsast::id("$d8"),
            jsast::id("$bi_es18"),
            jsast::id("$ranges"),
        ])))],
    );

    let mut table = BTreeMap::new();
    let mut defined = BTreeSet::new();
    let mut live = BTreeSet::new();
    let mut lowered = Vec::new();

    // Register `__rt` as an external ESM shim import in `defined` (NOT yet in `live`) to verify
    // `hoist_consts::run` activates `__rt` in `live` and signals reachability recomputation.
    let rt_name = JsName::new("__rt".to_owned());
    defined.insert(rt_name.clone());
    table.insert(
        rt_name,
        make_link_item(
            "__rt",
            ItemKind::Import,
            "import * as __rt from './shim.mjs';",
        ),
    );

    for (name, kind, decl) in [
        ("$aa", ItemKind::Static, static_struct_aa),
        ("$d8", ItemKind::Static, static_struct_d8),
        ("$bi_es18", ItemKind::Const, guarded_bi),
        ("$ranges", ItemKind::Const, const_ranges),
        ("$ro_u8", ItemKind::Static, static_ro_u8),
        (
            large_slice_name.as_str(),
            ItemKind::Const,
            large_slice_const,
        ),
        ("read_all", ItemKind::Fn, reader_fn),
    ] {
        let js_name = JsName::new(name.to_owned());
        let mut item = make_link_item(name, kind, "");
        item.refs = super::super::compile::refs_of(&decl, &js_name);
        table.insert(js_name.clone(), item);
        defined.insert(js_name.clone());
        live.insert(js_name);
        lowered.push(make_lowered_row(name, decl));
    }

    let opts = crate::opts::Opts::default()
        .with_optimizer(crate::opts::OptimizerConfig::on())
        .with_profile(Some(crate::opts::Profile::ReleaseSize))
        .with_ecma_target(EcmaTarget::Latest);
    let added = run(
        &mut table,
        &mut lowered,
        &mut defined,
        &mut live,
        &opts,
        false,
    );
    assert!(
        added,
        "introducing __rt must signal reachability recomputation"
    );
    assert!(
        live.contains("__rt"),
        "introducing __rt.* compact decoders must mark external __rt live"
    );

    let js_of = |name: &str| {
        let item = lowered
            .iter()
            .find(|(n, _, _, _)| n.as_str() == name)
            .and_then(|(_, r, _, _)| r.as_ref().ok())
            .unwrap();
        assert!(
            item.refs.contains("__rt"),
            "compacted item `{name}` must include `__rt` in refs: {:?}",
            item.refs
        );
        jsast::stmt_to_string(&item.decl)
    };

    let aa_js = js_of("$aa");
    assert!(
        aa_js.contains("__rt.hex_u8_tuples(")
            && aa_js.contains(", 2)")
            && aa_js.contains(", 4)")
            && aa_js.contains("__rt.av46_pairs("),
        "expected unsorted u8 pairs -> hex_u8_tuples(2), quads -> hex_u8_tuples(4), sorted u8 pairs -> av46_pairs:\n{aa_js}"
    );
    let d8_js = js_of("$d8");
    assert!(
        d8_js.contains("pow10: __rt.hex_u64(") && d8_js.contains("small: [0n, 1n,"),
        "expected large u64 array compacted and small u64 array kept plain on Latest:\n{d8_js}"
    );
    let bi_es18_js = js_of("$bi_es18");
    assert!(
        bi_es18_js.contains("typeof BigInt === \"function\" ? __rt.hex_u64("),
        "expected ES2018 BigInt guard preserved:\n{bi_es18_js}"
    );
    let ranges_js = js_of("$ranges");
    assert!(
        ranges_js.contains("__rt.av46_pairs("),
        "expected Unicode range table compacted via av46_pairs:\n{ranges_js}"
    );
    let ro_u8_js = js_of("$ro_u8");
    assert!(
        ro_u8_js.starts_with("const $ro_u8 = __rt.hex_u8("),
        "expected Pass-3-upgraded read-only [u8; 40] compacted via hex_u8:\n{ro_u8_js}"
    );
    let large_slice_js = js_of(&large_slice_name);
    assert!(
        large_slice_js.contains("__rt.hex_u8("),
        "expected large unpooled proven-u8 slice-only $msb$h* compacted via hex_u8:\n{large_slice_js}"
    );

    // Execute all compacted declarations in Node against real `runtime/shim.js` decoders.
    let used = BTreeSet::from([
        ShimHelper::HexU8.js_name().to_owned(),
        ShimHelper::HexU8Tuples.js_name().to_owned(),
        ShimHelper::HexU64.js_name().to_owned(),
        ShimHelper::Av46Pairs.js_name().to_owned(),
    ]);
    let shim =
        crate::runtime_emit::emit_minimal_shim(&used, crate::runtime_emit::RuntimeFormat::Script)
            .expect("emit minimal shim");
    let script = format!(
        r#"{shim}
const assert = require("assert");
{aa_js}
{d8_js}
{bi_es18_js}
{ranges_js}
{ro_u8_js}
{large_slice_js}
assert.ok(Array.isArray($aa.scalars16.$b) && $aa.scalars16.$b.length === 20);
assert.deepStrictEqual($aa.scalars16.$b[0], [240, 15]);
assert.deepStrictEqual($aa.scalars16.$b[1], [12, 232]);
assert.deepStrictEqual($aa.u8_sorted[0], [10, 14]);
assert.deepStrictEqual($aa.u8_sorted[19], [124, 128]);
assert.deepStrictEqual($aa.quads[15], [115, 135, 155, 175]);
assert.ok(Array.isArray($d8.pow10) && $d8.pow10.length === 16);
assert.strictEqual($d8.pow10[0], 0x1000000000000000n);
assert.strictEqual($d8.pow10[1], 0x1123456789abcdefn);
assert.deepStrictEqual($bi_es18, $d8.pow10);
assert.ok(Array.isArray($ranges) && $ranges.length === 20);
assert.deepStrictEqual($ranges[0], [0x0370, 0x0377]);
assert.deepStrictEqual($ranges[19], [0x0370 + 19 * 16, 0x0370 + 19 * 16 + 7]);
assert.ok($ro_u8 instanceof Uint8Array && $ro_u8.length === 40 && $ro_u8[0] === 100 && $ro_u8[39] === 217);
assert.ok({large_slice_name} instanceof Uint8Array && {large_slice_name}[39] === 217);
"#
    );
    run_node_check(&script);
}

#[test]
fn compact_const_tables_rejects_mutated_static_mut_exported_raw_and_preserves_plain_array_type() {
    use crate::item::LinkJir;
    use crate::jir::semantic::{ConstTree, StaticBody};
    use crate::jir::Body;

    let pairs_20 = || {
        jsast::array(
            (0..20)
                .map(|i| {
                    jsast::array(vec![
                        Expr::Num((20 + i * 2) as f64),
                        Expr::Num((21 + i * 2) as f64),
                    ])
                })
                .collect(),
        )
    };
    let bytes_40 = || jsast::array((0..40).map(|i| Expr::Num((100 + i * 3) as f64)).collect());
    let zero_one_64 = || {
        jsast::new(
            jsast::id("Uint8Array"),
            vec![jsast::array(
                (0..64)
                    .map(|i| Expr::Num(if i % 16 == 0 { 1.0 } else { 0.0 }))
                    .collect(),
            )],
        )
    };
    let u128_12 = || {
        jsast::array(
            (0..12)
                .map(|i| Expr::BigInt(format!("3402823669209384634633746074317682114{i:02}")))
                .collect(),
        )
    };
    let neg_bi_12 = || {
        jsast::array(
            (0..12)
                .map(|i| {
                    Expr::Unary(
                        UnOp::Neg,
                        Box::new(Expr::BigInt(format!("184467440737095516{i:02}"))),
                    )
                })
                .collect(),
        )
    };

    let mut table = BTreeMap::new();
    let mut defined = BTreeSet::new();
    let mut live = BTreeSet::new();
    let mut lowered = Vec::new();

    let mut add_item = |name: &str, kind: ItemKind, decl: Stmt, exported: bool, jir: LinkJir| {
        let js_name = JsName::new(name.to_owned());
        let mut item = make_link_item(name, kind, "");
        item.refs = super::super::compile::refs_of(&decl, &js_name);
        if exported {
            item.linkage = Linkage::exported(js_name.clone());
        }
        item.jir = jir;
        table.insert(js_name.clone(), item);
        defined.insert(js_name.clone());
        live.insert(js_name);
        lowered.push(make_lowered_row(name, decl));
    };

    // 1. Mutated static array.
    add_item(
        "MUT_PAIRS",
        ItemKind::Static,
        Stmt::Let("MUT_PAIRS".to_owned(), Some(pairs_20())),
        false,
        LinkJir::default(),
    );
    // 2. `static mut` item (mutable: true in JIR StaticBody, no direct AST mutation).
    let mut_static_jir = LinkJir::from_decoded(
        mires_object::jir::summary::ItemSummary::synthetic_available(
            JsName::new("STATIC_MUT".to_owned()),
            None,
        ),
        Body::Static(StaticBody {
            item: ItemId {
                definition: DefinitionId {
                    crate_id: 1,
                    local_hash: 99,
                },
                instantiation: 1,
            },
            ty: TypeId(1),
            init: ConstTree::Unit,
            mutable: true,
        }),
        mires_object::jir::origin::OriginTable::empty(mires_object::jir::interns::StrId(0)),
        std::sync::Arc::new(Interns::default()),
    );
    add_item(
        "STATIC_MUT",
        ItemKind::Static,
        Stmt::Let("STATIC_MUT".to_owned(), Some(pairs_20())),
        false,
        mut_static_jir,
    );
    // 3. Exported const.
    add_item(
        "EXP_PAIRS",
        ItemKind::Const,
        jsast::const_("EXP_PAIRS", pairs_20()),
        true,
        LinkJir::default(),
    );
    // 4. Raw-JS referenced const.
    add_item(
        "RAW_PAIRS",
        ItemKind::Const,
        jsast::const_("RAW_PAIRS", pairs_20()),
        false,
        LinkJir::default(),
    );
    // 5. Plain `[u8; 40]` escaping bare (must preserve `Array.isArray === true`).
    add_item(
        "ESC_U8",
        ItemKind::Const,
        jsast::const_("ESC_U8", bytes_40()),
        false,
        LinkJir::default(),
    );
    // 6. 0/1 Uint8Array LUT (insufficient savings vs hex_u8).
    add_item(
        "LUT_01",
        ItemKind::Const,
        jsast::const_("LUT_01", zero_one_64()),
        false,
        LinkJir::default(),
    );
    // 7. u128 (> u64::MAX) and negative BigInt arrays.
    add_item(
        "U128_ARR",
        ItemKind::Const,
        jsast::const_("U128_ARR", u128_12()),
        false,
        LinkJir::default(),
    );
    add_item(
        "NEG_BI_ARR",
        ItemKind::Const,
        jsast::const_("NEG_BI_ARR", neg_bi_12()),
        false,
        LinkJir::default(),
    );
    // 8. Function mutating MUT_PAIRS, returning ESC_U8 bare, and touching RAW_PAIRS in Raw JS.
    add_item(
        "driver_fn",
        ItemKind::Fn,
        jsast::function(
            "driver_fn",
            vec![],
            vec![
                Stmt::ExprStmt(Expr::Assign(
                    AssignTarget::index(
                        jsast::index(jsast::id("MUT_PAIRS"), Expr::Num(0.0)),
                        Expr::Num(0.0),
                    ),
                    Box::new(Expr::Num(99.0)),
                )),
                Stmt::ExprStmt(Expr::Raw("void RAW_PAIRS".to_owned())),
                Stmt::Return(Some(jsast::array(vec![
                    jsast::id("ESC_U8"),
                    jsast::id("STATIC_MUT"),
                    jsast::id("EXP_PAIRS"),
                    jsast::id("LUT_01"),
                    jsast::id("U128_ARR"),
                    jsast::id("NEG_BI_ARR"),
                ]))),
            ],
        ),
        false,
        LinkJir::default(),
    );

    let opts = crate::opts::Opts::default()
        .with_optimizer(crate::opts::OptimizerConfig::on())
        .with_profile(Some(crate::opts::Profile::ReleaseSize));
    let _ = run(
        &mut table,
        &mut lowered,
        &mut defined,
        &mut live,
        &opts,
        false,
    );

    for name in [
        "MUT_PAIRS",
        "STATIC_MUT",
        "EXP_PAIRS",
        "RAW_PAIRS",
        "ESC_U8",
        "LUT_01",
        "U128_ARR",
        "NEG_BI_ARR",
    ] {
        let item = lowered
            .iter()
            .find(|(n, _, _, _)| n.as_str() == name)
            .and_then(|(_, r, _, _)| r.as_ref().ok())
            .unwrap();
        let js = jsast::stmt_to_string(&item.decl);
        assert!(
            !js.contains("__rt."),
            "ineligible item `{name}` must NOT be compacted:\n{js}"
        );
    }
}

#[test]
fn pools_small_immutable_byte_and_int_slice_backing_arrays_in_use_order_with_dedup_and_node_exec() {
    use mires_runtime::rt_helper::ShimHelper;

    let mut table = BTreeMap::new();
    let mut defined = BTreeSet::new();
    let mut live = BTreeSet::new();
    let mut lowered = Vec::new();

    let u8_prefix = crate::lower::js::constant::U8_MEMORY_SLOT_PREFIX;
    let mut byte_names = Vec::new();
    let mut byte_data: Vec<Vec<u8>> = Vec::new();
    // 18 proven-u8 slice backing arrays (`$msb$h*`) with distinct lengths 2..=5.
    for i in 0..18usize {
        let name = format!("{u8_prefix}{i:016x}");
        let len = 2 + (i % 4);
        let bytes: Vec<u8> = (0..len).map(|j| (65 + ((i * 3 + j) % 26)) as u8).collect();
        let decl = jsast::const_(
            &name,
            jsast::array(bytes.iter().map(|&b| Expr::Num(f64::from(b))).collect()),
        );
        let js_name = JsName::new(name.clone());
        table.insert(js_name.clone(), make_link_item(&name, ItemKind::Const, ""));
        defined.insert(js_name.clone());
        live.insert(js_name);
        lowered.push(make_lowered_row(&name, decl));
        byte_names.push(name);
        byte_data.push(bytes);
    }

    // 20 general integer slice backing arrays (`$ms$h*`): 1-elem u32/char values (including <= 255
    // AND > 255) plus a negative signed int slice to prove plain JS Array preservation.
    let mut int_names = Vec::new();
    let mut int_data: Vec<Vec<i64>> = Vec::new();
    for i in 0..20usize {
        let name = format!("$ms$h{i:016x}");
        let vals: Vec<i64> = if i == 0 {
            vec![65] // <= 255 non-u8 slice must stay in plain JS Array `$sp_i`!
        } else if i == 19 {
            vec![-17, 7919]
        } else {
            vec![7900 + i as i64]
        };
        let decl = jsast::const_(
            &name,
            jsast::array(vals.iter().map(|&v| Expr::Num(v as f64)).collect()),
        );
        let js_name = JsName::new(name.clone());
        table.insert(js_name.clone(), make_link_item(&name, ItemKind::Const, ""));
        defined.insert(js_name.clone());
        live.insert(js_name);
        lowered.push(make_lowered_row(&name, decl));
        int_names.push(name);
        int_data.push(vals);
    }

    // Reference byte slices in reverse-ish order (including repeated use of byte_names[0]) inside
    // a function's read-only nested table (so Pass 1 hoists it after pooling!).
    let mut use_indices: Vec<usize> = (0..18).rev().collect();
    use_indices.push(0); // repeated reference shares the same offset
    let byte_table_expr = jsast::array(
        use_indices
            .iter()
            .map(|&idx| {
                jsast::array(vec![
                    jsast::object(vec![
                        ("$b".to_owned(), jsast::id(&byte_names[idx])),
                        ("$o".to_owned(), Expr::Num(0.0)),
                        ("$l".to_owned(), Expr::Num(byte_data[idx].len() as f64)),
                    ]),
                    Expr::Num(idx as f64),
                ])
            })
            .collect(),
    );
    let fn_entities = jsast::function(
        "lookup_byte_slice",
        vec!["a".to_owned(), "i".to_owned()],
        vec![
            Stmt::Let("t".to_owned(), Some(byte_table_expr)),
            Stmt::Let(
                "m".to_owned(),
                Some(jsast::index(
                    jsast::index(jsast::id("t"), jsast::id("i")),
                    Expr::Num(0.0),
                )),
            ),
            Stmt::Return(Some(jsast::rt_call(
                "compare_bytes",
                vec![
                    jsast::id("m"),
                    jsast::id("a"),
                    jsast::member(jsast::id("m"), "$l"),
                ],
            ))),
        ],
    );
    // Reference all 20 int slices sequentially in a module-level const table.
    let int_table_decl = jsast::const_(
        "$int_slices",
        jsast::array(
            (0..20)
                .map(|i| {
                    jsast::object(vec![
                        ("$b".to_owned(), jsast::id(&int_names[i])),
                        ("$o".to_owned(), Expr::Num(0.0)),
                        ("$l".to_owned(), Expr::Num(int_data[i].len() as f64)),
                    ])
                })
                .collect(),
        ),
    );
    for (name, kind, decl) in [
        ("lookup_byte_slice", ItemKind::Fn, fn_entities),
        ("$int_slices", ItemKind::Const, int_table_decl),
    ] {
        let js_name = JsName::new(name.to_owned());
        let mut item = make_link_item(name, kind, "");
        item.refs = super::super::compile::refs_of(&decl, &js_name);
        table.insert(js_name.clone(), item);
        defined.insert(js_name.clone());
        live.insert(js_name);
        lowered.push(make_lowered_row(name, decl));
    }

    let opts = crate::opts::Opts::default()
        .with_optimizer(crate::opts::OptimizerConfig::on())
        .with_profile(Some(crate::opts::Profile::ReleaseSize));
    let added = run(
        &mut table,
        &mut lowered,
        &mut defined,
        &mut live,
        &opts,
        false,
    );
    assert!(added, "slice pooling must report added items");

    let sp_b = table
        .get("$sp_b")
        .expect("expected shared byte pool `$sp_b`");
    let sp_i = table
        .get("$sp_i")
        .expect("expected shared int pool `$sp_i`");
    assert!(
        sp_b.js.contains("__rt.hex_u8("),
        "expected `$sp_b` initialized via __rt.hex_u8:\n{}",
        sp_b.js
    );
    assert!(
        sp_i.js.contains("const $sp_i = [65, 7901, 7902,") && sp_i.js.contains("-17, 7919]"),
        "expected `$sp_i` initialized as plain JS Array in use-order:\n{}",
        sp_i.js
    );

    // Every dead individual backing const must be removed from table, defined, and live.
    for name in byte_names.iter().chain(int_names.iter()) {
        assert!(!table.contains_key(name.as_str()), "dead `{name}` in table");
        assert!(!defined.contains(name.as_str()), "dead `{name}` in defined");
        assert!(!live.contains(name.as_str()), "dead `{name}` in live");
    }

    // Pass 1 must still have hoisted `lookup_byte_slice`'s table into `$hc_0`, referencing `$sp_b`.
    let hc = table
        .values()
        .find(|it| it.name.as_str().starts_with("$hc_"))
        .expect("expected Pass 1 to hoist table referencing `$sp_b`");
    assert!(
        hc.refs.contains("$sp_b"),
        "hoisted table must reference `$sp_b`: {:?}",
        hc.refs
    );

    // Int table must have monotonically increasing offsets `$o: 0, 1, 2, ..., 19`.
    let int_slices_item = lowered
        .iter()
        .find(|(n, _, _, _)| n.as_str() == "$int_slices")
        .and_then(|(_, r, _, _)| r.as_ref().ok())
        .unwrap();
    let int_slices_js = jsast::stmt_to_string(&int_slices_item.decl);
    assert!(int_slices_item.refs.contains("$sp_i"));
    for off in 0..20 {
        let needle = format!("{{ $b: $sp_i, $o: {off},");
        assert!(
            int_slices_js.contains(&needle),
            "expected monotonic offset `{needle}` in:\n{int_slices_js}"
        );
    }

    // Linker topological ordering emits `$sp_b` before `$hc_*` (no TDZ).
    let reachable: Vec<JsName> = table.keys().cloned().collect();
    let ordered = super::super::order(&table, &reachable);
    let sp_b_pos = ordered
        .iter()
        .position(|it| it.name.as_str() == "$sp_b")
        .unwrap();
    let hc_pos = ordered.iter().position(|it| it.name == hc.name).unwrap();
    assert!(sp_b_pos < hc_pos, "`$sp_b` must precede `{}`", hc.name);

    // Execute in Node against real `runtime/shim.js` (`hex_u8`, `compare_bytes`, `slice_ptr_eq`).
    let used = BTreeSet::from([
        ShimHelper::HexU8.js_name().to_owned(),
        ShimHelper::CompareBytes.js_name().to_owned(),
        ShimHelper::SlicePtrEq.js_name().to_owned(),
    ]);
    let shim =
        crate::runtime_emit::emit_minimal_shim(&used, crate::runtime_emit::RuntimeFormat::Script)
            .expect("emit minimal shim");
    let fn_js = jsast::stmt_to_string(
        &lowered
            .iter()
            .find(|(n, _, _, _)| n.as_str() == "lookup_byte_slice")
            .unwrap()
            .1
            .as_ref()
            .unwrap()
            .decl,
    );
    let first_bytes = &byte_data[17]; // `use_indices[0] == 17`
    let last_bytes = &byte_data[0]; // `use_indices[17] == 0` and `use_indices[18] == 0`
    let script = format!(
        r#"{shim}
const assert = require("assert");
{}
{}
{}
{int_slices_js}
{fn_js}
assert.ok($sp_b instanceof Uint8Array);
assert.ok(Array.isArray($sp_i));
assert.strictEqual(lookup_byte_slice({{ $b: {first_bytes:?}, $o: 0, $l: {} }}, 0), 0);
assert.strictEqual(lookup_byte_slice({{ $b: {last_bytes:?}, $o: 0, $l: {} }}, 17), 0);
assert.strictEqual(lookup_byte_slice({{ $b: {last_bytes:?}, $o: 0, $l: {} }}, 18), 0);
assert.strictEqual(globalThis.__rt.slice_ptr_eq({}[17][0], {}[18][0]), true);
assert.strictEqual(globalThis.__rt.slice_ptr_eq({}[0][0], {}[1][0]), false);
assert.strictEqual($int_slices[0].$b[$int_slices[0].$o], 65);
assert.strictEqual($int_slices[10].$b[$int_slices[10].$o], 7910);
assert.strictEqual($int_slices[19].$b[$int_slices[19].$o], -17);
assert.strictEqual($int_slices[19].$b[$int_slices[19].$o + 1], 7919);
"#,
        sp_b.js,
        sp_i.js,
        hc.js,
        first_bytes.len(),
        last_bytes.len(),
        last_bytes.len(),
        hc.name.as_str(),
        hc.name.as_str(),
        hc.name.as_str(),
        hc.name.as_str(),
    );
    run_node_check(&script);
}

#[test]
fn slice_pooling_rejects_mutated_bare_escape_nonzero_off_mismatched_len_exported_shadowed_and_chunked(
) {
    let u8_prefix = crate::lower::js::constant::U8_MEMORY_SLOT_PREFIX;

    let build_fixture = |count: usize, include_bad: bool| {
        let mut table = BTreeMap::new();
        let mut defined = BTreeSet::new();
        let mut live = BTreeSet::new();
        let mut lowered = Vec::new();
        let mut good_names = Vec::new();

        for i in 0..count {
            let name = format!("{u8_prefix}{i:016x}");
            let decl = jsast::const_(
                &name,
                jsast::array(vec![
                    Expr::Num((65 + i) as f64),
                    Expr::Num((97 + i) as f64),
                    Expr::Num((48 + (i % 10)) as f64),
                ]),
            );
            let js_name = JsName::new(name.clone());
            table.insert(js_name.clone(), make_link_item(&name, ItemKind::Const, ""));
            defined.insert(js_name.clone());
            live.insert(js_name);
            lowered.push(make_lowered_row(&name, decl));
            good_names.push(name);
        }

        let mut uses: Vec<Expr> = good_names
            .iter()
            .map(|name| {
                jsast::object(vec![
                    ("$b".to_owned(), jsast::id(name)),
                    ("$o".to_owned(), Expr::Num(0.0)),
                    ("$l".to_owned(), Expr::Num(3.0)),
                ])
            })
            .collect();

        let mut stmts = Vec::new();
        if include_bad {
            let bad_specs = [
                (format!("{u8_prefix}000000000000bad0"), false), // mutated
                (format!("{u8_prefix}000000000000bad1"), false), // bare escape
                (format!("{u8_prefix}000000000000bad2"), false), // $o != 0
                (format!("{u8_prefix}000000000000bad3"), false), // $l != array.len()
                (format!("{u8_prefix}000000000000bad4"), true),  // exported
                (format!("{u8_prefix}000000000000bad5"), false), // shadowed by param
                (format!("{u8_prefix}000000000000bad6"), false), // assign target slice
                (format!("{u8_prefix}000000000000bad7"), false), // raw JS ref
            ];
            for (i, (name, exported)) in bad_specs.iter().enumerate() {
                let decl = jsast::const_(
                    name,
                    jsast::array(vec![
                        Expr::Num((10 + i) as f64),
                        Expr::Num((20 + i) as f64),
                        Expr::Num((30 + i) as f64),
                    ]),
                );
                let js_name = JsName::new(name.clone());
                let mut item = make_link_item(name, ItemKind::Const, "");
                if *exported {
                    item.linkage = Linkage::exported(js_name.clone());
                }
                table.insert(js_name.clone(), item);
                defined.insert(js_name.clone());
                live.insert(js_name);
                lowered.push(make_lowered_row(name, decl));
            }
            // Mutate bad0.
            stmts.push(Stmt::ExprStmt(Expr::Assign(
                AssignTarget::index(jsast::id(&bad_specs[0].0), Expr::Num(0.0)),
                Box::new(Expr::Num(99.0)),
            )));
            uses.push(jsast::object(vec![
                ("$b".to_owned(), jsast::id(&bad_specs[0].0)),
                ("$o".to_owned(), Expr::Num(0.0)),
                ("$l".to_owned(), Expr::Num(3.0)),
            ]));
            // Bare escape bad1.
            uses.push(jsast::id(&bad_specs[1].0));
            // $o != 0 on bad2.
            uses.push(jsast::object(vec![
                ("$b".to_owned(), jsast::id(&bad_specs[2].0)),
                ("$o".to_owned(), Expr::Num(1.0)),
                ("$l".to_owned(), Expr::Num(3.0)),
            ]));
            // $l != 3 on bad3.
            uses.push(jsast::object(vec![
                ("$b".to_owned(), jsast::id(&bad_specs[3].0)),
                ("$o".to_owned(), Expr::Num(0.0)),
                ("$l".to_owned(), Expr::Num(2.0)),
            ]));
            // Exported bad4.
            uses.push(jsast::object(vec![
                ("$b".to_owned(), jsast::id(&bad_specs[4].0)),
                ("$o".to_owned(), Expr::Num(0.0)),
                ("$l".to_owned(), Expr::Num(3.0)),
            ]));
            // Shadowed bad5 inside a separate function with param of same name.
            let shadow_fn = jsast::function(
                "shadow_user",
                vec![bad_specs[5].0.clone()],
                vec![Stmt::Return(Some(jsast::object(vec![
                    ("$b".to_owned(), jsast::id(&bad_specs[5].0)),
                    ("$o".to_owned(), Expr::Num(0.0)),
                    ("$l".to_owned(), Expr::Num(3.0)),
                ])))],
            );
            let sh_name = JsName::new("shadow_user".to_owned());
            table.insert(
                sh_name.clone(),
                make_link_item("shadow_user", ItemKind::Fn, ""),
            );
            defined.insert(sh_name.clone());
            live.insert(sh_name);
            lowered.push(make_lowered_row("shadow_user", shadow_fn));
            uses.push(jsast::object(vec![
                ("$b".to_owned(), jsast::id(&bad_specs[5].0)),
                ("$o".to_owned(), Expr::Num(0.0)),
                ("$l".to_owned(), Expr::Num(3.0)),
            ]));
            // Assign target slice on bad6.
            stmts.push(Stmt::ExprStmt(Expr::Assign(
                AssignTarget::index(
                    jsast::member(
                        jsast::object(vec![
                            ("$b".to_owned(), jsast::id(&bad_specs[6].0)),
                            ("$o".to_owned(), Expr::Num(0.0)),
                            ("$l".to_owned(), Expr::Num(3.0)),
                        ]),
                        "$b",
                    ),
                    Expr::Num(0.0),
                ),
                Box::new(Expr::Num(1.0)),
            )));
            // Raw JS ref on bad7.
            stmts.push(Stmt::ExprStmt(Expr::Raw(format!(
                "void {}",
                bad_specs[7].0
            ))));
            uses.push(jsast::object(vec![
                ("$b".to_owned(), jsast::id(&bad_specs[7].0)),
                ("$o".to_owned(), Expr::Num(0.0)),
                ("$l".to_owned(), Expr::Num(3.0)),
            ]));
        }

        stmts.push(Stmt::Return(Some(jsast::array(uses))));
        let user_fn = jsast::function("use_slices", vec![], stmts);
        let u_name = JsName::new("use_slices".to_owned());
        let mut u_item = make_link_item("use_slices", ItemKind::Fn, "");
        u_item.refs = super::super::compile::refs_of(&user_fn, &u_name);
        table.insert(u_name.clone(), u_item);
        defined.insert(u_name.clone());
        live.insert(u_name);
        lowered.push(make_lowered_row("use_slices", user_fn));

        (table, lowered, defined, live, good_names)
    };

    // Case 1: 16 good + 8 bad -> only the 16 good pool into `$sp_b`, ALL 8 bad stay intact!
    let (mut table, mut lowered, mut defined, mut live, good_names) = build_fixture(16, true);
    let opts = crate::opts::Opts::default()
        .with_optimizer(crate::opts::OptimizerConfig::on())
        .with_profile(Some(crate::opts::Profile::ReleaseSize));
    assert!(run(
        &mut table,
        &mut lowered,
        &mut defined,
        &mut live,
        &opts,
        false,
    ));
    assert!(table.contains_key("$sp_b"), "16 good bindings must pool");
    for good in &good_names {
        assert!(
            !table.contains_key(good.as_str()),
            "`{good}` should be pooled"
        );
    }
    for bad_idx in 0..8 {
        let bad_name = format!("{u8_prefix}000000000000bad{bad_idx}");
        assert!(
            table.contains_key(bad_name.as_str()),
            "ineligible `{bad_name}` must NOT be pooled or removed"
        );
    }

    // Case 2: Below threshold (15 < 16) -> no `$sp_b` created.
    let (mut table_small, mut lowered_small, mut defined_small, mut live_small, _) =
        build_fixture(15, false);
    let _ = run(
        &mut table_small,
        &mut lowered_small,
        &mut defined_small,
        &mut live_small,
        &opts,
        false,
    );
    assert!(
        !table_small.contains_key("$sp_b"),
        "15 < 16 eligible slices must NOT create a pool"
    );

    // Case 3: Chunked build -> pooling must be disabled.
    let (mut table_chunk, mut lowered_chunk, mut defined_chunk, mut live_chunk, _) =
        build_fixture(16, false);
    let chunked_opts = crate::opts::Opts::default()
        .with_optimizer(crate::opts::OptimizerConfig::on())
        .with_profile(Some(crate::opts::Profile::ReleaseSize))
        .try_with_chunks(vec![(
            mires_object::opts::ChunkName::parse("lazy").unwrap(),
            "use_slices".to_owned(),
        )])
        .unwrap();
    let _ = run(
        &mut table_chunk,
        &mut lowered_chunk,
        &mut defined_chunk,
        &mut live_chunk,
        &chunked_opts,
        false,
    );
    assert!(
        !table_chunk.contains_key("$sp_b"),
        "chunked builds must NOT pool slice backing arrays across chunk boundaries"
    );
}

#[test]
fn hoists_and_deduplicates_pod_dag_literals_across_helpers_and_functions() {
    let dag_a = jsast::array(vec![
        jsast::num(0.0),
        jsast::array(vec![
            jsast::string("s"),
            jsast::array(vec![]),
            jsast::array(vec![
                jsast::num(0.0),
                jsast::string("a"),
                jsast::num(0.0),
                jsast::num(1.0),
            ]),
            jsast::array(vec![
                jsast::num(1.0),
                jsast::string("b"),
                jsast::num(0.0),
                jsast::num(1.0),
            ]),
        ]),
    ]);
    let dag_b = jsast::array(vec![
        jsast::string("u32"),
        jsast::array(vec![
            jsast::string("s"),
            jsast::array(vec![]),
            jsast::array(vec![
                jsast::num(0.0),
                jsast::string("x"),
                jsast::num(0.0),
                jsast::num(4.0),
            ]),
        ]),
    ]);

    // Function 1: nested `pod_unbyte_view(pod_byte_view(..., dag_a, false), 2, dag_b)` + `pod_init_ref`
    let fn1 = jsast::function(
        "f1",
        vec!["p".to_owned()],
        vec![
            Stmt::ExprStmt(jsast::rt_call(
                "pod_init_ref",
                vec![jsast::id("p"), dag_a.clone()],
            )),
            Stmt::Return(Some(jsast::rt_call(
                "pod_unbyte_view",
                vec![
                    jsast::rt_call(
                        "pod_byte_view",
                        vec![
                            jsast::id("p"),
                            jsast::num(2.0),
                            dag_a.clone(),
                            Expr::Bool(false),
                        ],
                    ),
                    jsast::num(4.0),
                    dag_b,
                ],
            ))),
        ],
    );
    // Function 2: reuses `dag_a` via `unscale_pod_scalar` (arg 4) and `pod_byte_array_ref` (arg 2)
    let fn2 = jsast::function(
        "f2",
        vec!["q".to_owned()],
        vec![
            Stmt::ExprStmt(jsast::rt_call(
                "unscale_pod_scalar",
                vec![
                    jsast::id("q"),
                    jsast::num(1.0),
                    jsast::num(2.0),
                    jsast::string("u8"),
                    dag_a.clone(),
                ],
            )),
            Stmt::Return(Some(jsast::rt_call(
                "pod_byte_array_ref",
                vec![jsast::id("q"), jsast::num(2.0), dag_a, Expr::Bool(false)],
            ))),
        ],
    );

    let mut table = BTreeMap::new();
    let mut defined = BTreeSet::new();
    let mut live = BTreeSet::new();
    let mut lowered = Vec::new();
    for (name, decl) in [("f1", fn1), ("f2", fn2)] {
        let js_name = JsName::new(name.to_owned());
        let mut item = make_link_item(name, ItemKind::Fn, "");
        item.refs = super::super::compile::refs_of(&decl, &js_name);
        table.insert(js_name.clone(), item);
        defined.insert(js_name.clone());
        live.insert(js_name);
        lowered.push(make_lowered_row(name, decl));
    }

    let opts = crate::opts::Opts::default()
        .with_optimizer(crate::opts::OptimizerConfig::on())
        .with_profile(Some(crate::opts::Profile::ReleaseSpeed));
    let added = run(
        &mut table,
        &mut lowered,
        &mut defined,
        &mut live,
        &opts,
        false,
    );
    assert!(added, "POD DAG literals must be hoisted to module consts");

    let hoisted_dags: Vec<(&JsName, &LinkItem)> = table
        .iter()
        .filter(|(n, it)| it.kind == ItemKind::Const && n.as_str().starts_with("$hc_"))
        .collect();
    assert_eq!(
        hoisted_dags.len(),
        2,
        "expected exactly 2 deduplicated hoisted POD DAG consts, got: {:?}",
        hoisted_dags
            .iter()
            .map(|(n, it)| (n.as_str(), it.js.as_str()))
            .collect::<Vec<_>>()
    );

    let f1_item = lowered[0].1.as_ref().expect("f1 ok");
    let f2_item = lowered[1].1.as_ref().expect("f2 ok");
    let f1_js = jsast::stmt_to_string(&f1_item.decl);
    let f2_js = jsast::stmt_to_string(&f2_item.decl);
    assert!(
        !f1_js.contains("[\"s\"") && !f2_js.contains("[\"s\""),
        "no inline POD DAG literals may remain after hoisting:\nf1:\n{f1_js}\nf2:\n{f2_js}"
    );
    assert!(
        f1_js.contains("$hc_0") && f1_js.contains("$hc_1") && f2_js.contains("$hc_1"),
        "expected hoisted `$hc_*` refs across both functions:\nf1:\n{f1_js}\nf2:\n{f2_js}"
    );
    assert!(
        f1_item.refs.contains("$hc_0")
            && f1_item.refs.contains("$hc_1")
            && f2_item.refs.contains("$hc_1"),
        "lowered item refs must record hoisted POD DAG consts"
    );
}

#[test]
fn fold_readonly_bigint_tables_handles_outlined_arrows_es2018_and_coalesced_locals() {
    let unpack_lo = |e: Expr| {
        jsast::binary(
            BinOp::BitOr,
            jsast::call(
                jsast::id("Number"),
                vec![jsast::method_call(
                    jsast::id("BigInt"),
                    "asIntN",
                    vec![jsast::num(32.0), e],
                )],
            ),
            jsast::num(0.0),
        )
    };
    let unpack_hi =
        |e: Expr| unpack_lo(jsast::binary(BinOp::Shr, e, Expr::BigInt("32".to_owned())));
    let unpack_hi_es18 = |e: Expr| {
        unpack_lo(jsast::binary(
            BinOp::Shr,
            e,
            jsast::call(jsast::id("BigInt"), vec![jsast::string("32")]),
        ))
    };

    // 0x428a2f98d728ae22u64 => lo = -685199838, hi = 1116352408
    let k0_dec = 0x428a_2f98_d728_ae22_u64.to_string();
    // 0x7137449123ef65cdu64 => lo = 602891725, hi = 1899447441
    let k1_dec = 0x7137_4491_23ef_65cd_u64.to_string();
    // 0xb5c0fbcfec4d3b2fu64 => lo = -330482897, hi = -1245643825
    let k2_dec = 0xb5c0_fbcf_ec4d_3b2f_u64.to_string();

    let tbl = jsast::const_(
        "$b",
        jsast::array(vec![
            Expr::BigInt(k0_dec),
            Expr::BigInt(k1_dec),
            Expr::BigInt(k2_dec),
        ]),
    );

    // Outlined straight-line arrow chunk with coalesced self-overwriting `A` and reused `y`:
    //   A = $b; A = A[0]; lo0 = unpack_lo(A); hi0 = unpack_hi(A);
    //   A = $b; A = A[1]; lo1 = unpack_lo(A); hi1 = unpack_hi(A);
    //   y = $b[1]; ... y = $b[2]; ...
    //   A = (p0 + p1) | 0; return (lo0 + hi0 + lo1 + hi1 + y_sum + A) | 0;
    let outlined_arrow = jsast::const_(
        "$W",
        Expr::Arrow(
            vec!["p0".to_owned(), "p1".to_owned()],
            ArrowBody::Block(vec![
                jsast::lets(vec![
                    ("A".to_owned(), None),
                    ("y".to_owned(), None),
                    ("acc".to_owned(), None),
                ]),
                jsast::assign_stmt(AssignTarget::ident("A"), jsast::id("$b")),
                jsast::assign_stmt(
                    AssignTarget::ident("A"),
                    jsast::index(jsast::id("A"), jsast::num(0.0)),
                ),
                jsast::assign_stmt(
                    AssignTarget::ident("acc"),
                    jsast::binary(
                        BinOp::Add,
                        unpack_lo(jsast::id("A")),
                        unpack_hi(jsast::id("A")),
                    ),
                ),
                jsast::assign_stmt(AssignTarget::ident("A"), jsast::id("$b")),
                jsast::assign_stmt(
                    AssignTarget::ident("A"),
                    jsast::index(jsast::id("A"), jsast::num(1.0)),
                ),
                jsast::assign_stmt(
                    AssignTarget::ident("acc"),
                    jsast::binary(BinOp::Add, jsast::id("acc"), unpack_lo(jsast::id("A"))),
                ),
                jsast::assign_stmt(
                    AssignTarget::ident("y"),
                    jsast::index(jsast::id("$b"), jsast::num(1.0)),
                ),
                jsast::assign_stmt(
                    AssignTarget::ident("acc"),
                    jsast::binary(BinOp::Add, jsast::id("acc"), unpack_hi(jsast::id("y"))),
                ),
                jsast::assign_stmt(
                    AssignTarget::ident("y"),
                    jsast::index(jsast::id("$b"), jsast::num(2.0)),
                ),
                jsast::assign_stmt(
                    AssignTarget::ident("acc"),
                    jsast::binary(
                        BinOp::Add,
                        jsast::id("acc"),
                        jsast::binary(
                            BinOp::BitXor,
                            unpack_lo(jsast::id("y")),
                            unpack_hi(jsast::id("y")),
                        ),
                    ),
                ),
                // Reuse coalesced `A` for a completely unrelated non-table value.
                jsast::assign_stmt(
                    AssignTarget::ident("A"),
                    jsast::binary(BinOp::Add, jsast::id("p0"), jsast::id("p1")),
                ),
                Stmt::Return(Some(jsast::binary(
                    BinOp::Add,
                    jsast::id("acc"),
                    jsast::id("A"),
                ))),
            ]),
        ),
    );

    // ES2018-guarded outlined arrow helper `const $W_es18 = typeof BigInt === "function" ? (...) => { ... } : undefined;`
    let outlined_arrow_es18 = jsast::const_(
        "$W_es18",
        jsast::cond(
            jsast::binary(
                BinOp::StrictEq,
                jsast::unary(UnOp::TypeOf, jsast::id("BigInt")),
                jsast::string("function"),
            ),
            Expr::Arrow(
                vec!["p0".to_owned()],
                ArrowBody::Block(vec![
                    jsast::lets(vec![("A".to_owned(), None)]),
                    jsast::assign_stmt(AssignTarget::ident("A"), jsast::id("$b")),
                    jsast::assign_stmt(
                        AssignTarget::ident("A"),
                        jsast::index(jsast::id("A"), jsast::num(2.0)),
                    ),
                    Stmt::Return(Some(jsast::binary(
                        BinOp::Add,
                        jsast::id("p0"),
                        unpack_hi_es18(jsast::id("A")),
                    ))),
                ]),
            ),
            Expr::Undefined,
        ),
    );

    let opts = crate::opts::Opts::default().with_optimizer(crate::opts::OptimizerConfig::on());
    let (_, lowered, _, _, _) = test_run(
        opts,
        vec![
            ("$b", tbl),
            ("$W", outlined_arrow),
            ("$W_es18", outlined_arrow_es18),
        ],
    );

    let w_item = lowered
        .iter()
        .find(|(n, _, _, _)| n.as_str() == "$W")
        .and_then(|(_, r, _, _)| r.as_ref().ok())
        .expect("$W");
    let w_js = jsast::stmt_to_string(&w_item.decl);
    for lit in [
        "-685199838",
        "1116352408",
        "602891725",
        "1899447441",
        "-330482897",
        "-1245643825",
    ] {
        assert!(
            w_js.contains(lit),
            "expected folded signed i32 literal `{lit}` in outlined arrow:\n{w_js}"
        );
    }
    assert!(
        !w_js.contains("$b") && !w_js.contains("BigInt") && !w_item.refs.contains("$b"),
        "expected dead table refs & BigInt unpacks completely eliminated from `$W`:\n{w_js}"
    );
    assert!(
        w_js.contains("A = p0 + p1;"),
        "unrelated coalesced reuse of `A` must remain intact:\n{w_js}"
    );

    let es18_item = lowered
        .iter()
        .find(|(n, _, _, _)| n.as_str() == "$W_es18")
        .and_then(|(_, r, _, _)| r.as_ref().ok())
        .expect("$W_es18");
    let es18_js = jsast::stmt_to_string(&es18_item.decl);
    assert!(
        es18_js.contains("-1245643825")
            && !es18_js.contains("$b")
            && !es18_item.refs.contains("$b"),
        "expected ES2018-guarded outlined arrow folded with zero `$b` refs:\n{es18_js}"
    );
}

#[test]
fn fold_readonly_bigint_tables_invalidates_loops_branches_try_catch_and_arrow_escapes() {
    let unpack_lo = |e: Expr| {
        jsast::binary(
            BinOp::BitOr,
            jsast::call(
                jsast::id("Number"),
                vec![jsast::method_call(
                    jsast::id("BigInt"),
                    "asIntN",
                    vec![jsast::num(32.0), e],
                )],
            ),
            jsast::num(0.0),
        )
    };
    let k0_dec = "4794697086780616226"; // lo = -685199838
    let k1_dec = "8158064640168781261"; // lo = 602891725
    let mk_tbl = |name: &str| {
        jsast::const_(
            name,
            jsast::array(vec![
                Expr::BigInt(k0_dec.to_owned()),
                Expr::BigInt(k1_dec.to_owned()),
            ]),
        )
    };

    // 1. Mutated via coalesced alias inside an outlined arrow -> `$tbl_mut_arrow` MUST NOT fold.
    let arrow_mut = jsast::const_(
        "$arr_mut",
        Expr::Arrow(
            vec![],
            ArrowBody::Block(vec![
                jsast::lets(vec![("A".to_owned(), None), ("t".to_owned(), None)]),
                jsast::assign_stmt(AssignTarget::ident("A"), jsast::id("$tbl_mut_arrow")),
                jsast::assign_stmt(
                    AssignTarget::index(jsast::id("A"), jsast::num(0.0)),
                    Expr::BigInt("0".to_owned()),
                ),
                jsast::assign_stmt(
                    AssignTarget::ident("t"),
                    jsast::index(jsast::id("$tbl_mut_arrow"), jsast::num(1.0)),
                ),
                Stmt::Return(Some(unpack_lo(jsast::id("t")))),
            ]),
        ),
    );

    // 2. Conditional alias escape (`A = $tbl_esc; if (c) { A = 1; } sink(A);`) -> MUST NOT fold.
    let arrow_esc = jsast::const_(
        "$arr_esc",
        Expr::Arrow(
            vec!["c".to_owned()],
            ArrowBody::Block(vec![
                jsast::lets(vec![("A".to_owned(), None)]),
                jsast::assign_stmt(AssignTarget::ident("A"), jsast::id("$tbl_esc")),
                Stmt::If(
                    jsast::id("c"),
                    vec![jsast::assign_stmt(
                        AssignTarget::ident("A"),
                        jsast::num(1.0),
                    )],
                    None,
                ),
                Stmt::ExprStmt(jsast::call(jsast::id("sink"), vec![jsast::id("A")])),
                Stmt::Return(Some(unpack_lo(jsast::index(
                    jsast::id("$tbl_esc"),
                    jsast::num(0.0),
                )))),
            ]),
        ),
    );

    // 3. Control-flow hazards on a genuinely read-only table `$tbl_ok`:
    //    - loop back-edge mutation (`y = $tbl_ok[0]; while (c) { r = unpack_lo(y); y = $tbl_ok[1]; }`)
    //    - branch join with differing indices (`if (c) { b = $tbl_ok[0]; } else { b = $tbl_ok[1]; } unpack_lo(b)`)
    //    - try/catch exception before overwrite (`z = $tbl_ok[0]; try { boom(); z = $tbl_ok[1]; } catch (e) { unpack_lo(z); }`)
    //    - live-out value after loop (`while (c) { L = $tbl_ok; L = L[0]; folded = unpack_lo(L); } return L;`)
    let fn_cfg = jsast::function(
        "cfg_soundness",
        vec!["c".to_owned()],
        vec![
            jsast::lets(vec![
                ("y".to_owned(), None),
                ("r".to_owned(), None),
                ("b".to_owned(), None),
                ("z".to_owned(), None),
                ("L".to_owned(), None),
                ("folded".to_owned(), None),
            ]),
            // Loop mutation: MUST NOT fold `unpack_lo(y)`!
            jsast::assign_stmt(
                AssignTarget::ident("y"),
                jsast::index(jsast::id("$tbl_ok"), jsast::num(0.0)),
            ),
            Stmt::While(
                jsast::id("c"),
                vec![
                    jsast::assign_stmt(AssignTarget::ident("r"), unpack_lo(jsast::id("y"))),
                    jsast::assign_stmt(
                        AssignTarget::ident("y"),
                        jsast::index(jsast::id("$tbl_ok"), jsast::num(1.0)),
                    ),
                ],
            ),
            // Branch join with differing values: MUST NOT fold `unpack_lo(b)`!
            Stmt::If(
                jsast::id("c"),
                vec![jsast::assign_stmt(
                    AssignTarget::ident("b"),
                    jsast::index(jsast::id("$tbl_ok"), jsast::num(0.0)),
                )],
                Some(vec![jsast::assign_stmt(
                    AssignTarget::ident("b"),
                    jsast::index(jsast::id("$tbl_ok"), jsast::num(1.0)),
                )]),
            ),
            jsast::assign_stmt(AssignTarget::ident("r"), unpack_lo(jsast::id("b"))),
            // Try/catch exception before overwrite: MUST NOT fold `unpack_lo(z)` in catch!
            jsast::assign_stmt(
                AssignTarget::ident("z"),
                jsast::index(jsast::id("$tbl_ok"), jsast::num(0.0)),
            ),
            Stmt::TryCatch {
                body: vec![
                    Stmt::ExprStmt(jsast::call(jsast::id("boom"), vec![])),
                    jsast::assign_stmt(
                        AssignTarget::ident("z"),
                        jsast::index(jsast::id("$tbl_ok"), jsast::num(1.0)),
                    ),
                ],
                binding: "e".to_owned(),
                handler: vec![jsast::assign_stmt(
                    AssignTarget::ident("r"),
                    unpack_lo(jsast::id("z")),
                )],
            },
            // Live-out after loop: `folded = unpack_lo(L)` folds to `-685199838`, `L = $tbl_ok`
            // is dead-eliminated, AND `L = $tbl_ok[0]` MUST be preserved because `return L` reads it!
            Stmt::While(
                jsast::id("c"),
                vec![
                    jsast::assign_stmt(AssignTarget::ident("L"), jsast::id("$tbl_ok")),
                    jsast::assign_stmt(
                        AssignTarget::ident("L"),
                        jsast::index(jsast::id("L"), jsast::num(0.0)),
                    ),
                    jsast::assign_stmt(AssignTarget::ident("folded"), unpack_lo(jsast::id("L"))),
                ],
            ),
            Stmt::Return(Some(jsast::array(vec![
                jsast::id("r"),
                jsast::id("folded"),
                jsast::id("L"),
            ]))),
        ],
    );

    let opts = crate::opts::Opts::default().with_optimizer(crate::opts::OptimizerConfig::on());
    let (_, lowered, _, _, _) = test_run(
        opts,
        vec![
            ("$tbl_mut_arrow", mk_tbl("$tbl_mut_arrow")),
            ("$tbl_esc", mk_tbl("$tbl_esc")),
            ("$tbl_ok", mk_tbl("$tbl_ok")),
            ("$arr_mut", arrow_mut),
            ("$arr_esc", arrow_esc),
            ("cfg_soundness", fn_cfg),
        ],
    );

    let mut_js = jsast::stmt_to_string(
        &lowered
            .iter()
            .find(|(n, _, _, _)| n.as_str() == "$arr_mut")
            .and_then(|(_, r, _, _)| r.as_ref().ok())
            .expect("$arr_mut")
            .decl,
    );
    assert!(
        mut_js.contains("$tbl_mut_arrow[1]") && !mut_js.contains("602891725"),
        "table mutated through alias in outlined arrow must NOT fold:\n{mut_js}"
    );

    let esc_js = jsast::stmt_to_string(
        &lowered
            .iter()
            .find(|(n, _, _, _)| n.as_str() == "$arr_esc")
            .and_then(|(_, r, _, _)| r.as_ref().ok())
            .expect("$arr_esc")
            .decl,
    );
    assert!(
        esc_js.contains("$tbl_esc[0]") && !esc_js.contains("-685199838"),
        "table conditionally escaping through alias must NOT fold:\n{esc_js}"
    );

    let cfg_js = jsast::stmt_to_string(
        &lowered
            .iter()
            .find(|(n, _, _, _)| n.as_str() == "cfg_soundness")
            .and_then(|(_, r, _, _)| r.as_ref().ok())
            .expect("cfg_soundness")
            .decl,
    );
    assert!(
        cfg_js.contains("BigInt.asIntN(32, y)"),
        "loop-mutated temp `y` must NOT fold:\n{cfg_js}"
    );
    assert!(
        cfg_js.contains("BigInt.asIntN(32, b)"),
        "differing-branch temp `b` must NOT fold:\n{cfg_js}"
    );
    assert!(
        cfg_js.contains("BigInt.asIntN(32, z)"),
        "try/catch temp `z` overwritten after throwing call must NOT fold:\n{cfg_js}"
    );
    assert!(
        cfg_js.contains("folded = -685199838;"),
        "straight-line loop-local unpack of `L` must fold:\n{cfg_js}"
    );
    assert!(
        !cfg_js.contains("L = $tbl_ok;") && cfg_js.contains("L = $tbl_ok[0];"),
        "dead alias `L = $tbl_ok` should strip while live-out `L = $tbl_ok[0]` is preserved:\n{cfg_js}"
    );
}

#[test]
fn hoists_const_bstr_bytes_data_slot_out_of_loop() {
    let mk_slot = |lit: &str| {
        mires_jsast::ptr::slot(
            mires_jsast::ptr::slot_buf(jsast::rt_call(
                "bstr_bytes_const",
                vec![jsast::string(lit)],
            )),
            jsast::num(0.0),
        )
    };
    let mk_const_bytes = |lit: &str| jsast::rt_call("bstr_bytes_const", vec![jsast::string(lit)]);

    // 1. In-loop `{ $b: __rt.bstr_bytes_const(" ").$b, $o: 0 }` hoists to module `const $hc_*`.
    // 2. Repeated `__rt.bstr_bytes_const("sep")` (`count >= 2`) hoists to module `const $hc_*`.
    // 3. Single non-loop `__rt.bstr_bytes_const("once")` and single non-loop slot stay inline.
    let loop_fn = jsast::function(
        "scan",
        vec!["c".to_owned()],
        vec![
            Stmt::While(
                jsast::id("c"),
                vec![Stmt::ExprStmt(jsast::call(
                    jsast::id("sink"),
                    vec![mk_slot(" ")],
                ))],
            ),
            Stmt::ExprStmt(jsast::call(jsast::id("sink"), vec![mk_const_bytes("sep")])),
            Stmt::ExprStmt(jsast::call(jsast::id("sink"), vec![mk_const_bytes("sep")])),
            Stmt::ExprStmt(jsast::call(jsast::id("sink"), vec![mk_const_bytes("once")])),
            Stmt::Return(Some(mk_slot("cold"))),
        ],
    );

    let opts = Opts::default().with_optimizer(crate::opts::OptimizerConfig::on());
    let (table, lowered, defined, live, added) = test_run(opts, vec![("scan", loop_fn)]);
    assert!(added);

    let slot_hc = table
        .values()
        .find(|item| {
            item.js
                .contains("{ $b: __rt.bstr_bytes_const(\" \").$b, $o: 0 }")
        })
        .expect("expected hoisted bstr_const_slot const");
    assert_eq!(slot_hc.kind, ItemKind::Const);
    assert!(defined.contains(&slot_hc.name) && live.contains(&slot_hc.name));

    let bytes_hc = table
        .values()
        .find(|item| item.js.contains("= __rt.bstr_bytes_const(\"sep\");"))
        .expect("expected hoisted bstr_bytes_const const");
    assert_eq!(bytes_hc.kind, ItemKind::Const);
    assert!(defined.contains(&bytes_hc.name) && live.contains(&bytes_hc.name));
    assert_eq!(
        table.len(),
        2,
        "only loop slot and repeated bstr_bytes_const should hoist:\n{:?}",
        table.values().map(|i| &i.js).collect::<Vec<_>>()
    );

    let scan_item = lowered[0].1.as_ref().expect("scan item");
    assert!(scan_item.refs.contains(&slot_hc.name));
    assert!(scan_item.refs.contains(&bytes_hc.name));
    let scan_js = jsast::stmt_to_string(&scan_item.decl);
    assert!(
        scan_js.contains(&format!("sink({})", slot_hc.name.as_str())),
        "loop body must reference hoisted slot const:\n{scan_js}"
    );
    assert!(
        !scan_js.contains("bstr_bytes_const(\" \")"),
        "loop slot literal must be replaced:\n{scan_js}"
    );
    assert!(
        scan_js.matches(bytes_hc.name.as_str()).count() == 2
            && !scan_js.contains("bstr_bytes_const(\"sep\")"),
        "repeated bstr_bytes_const must be replaced:\n{scan_js}"
    );
    assert!(
        scan_js.contains("__rt.bstr_bytes_const(\"once\")")
            && scan_js.contains("__rt.bstr_bytes_const(\"cold\")"),
        "single non-loop occurrences must remain inline:\n{scan_js}"
    );

    // Verify `slice_len(str_to_bytes("abc"))` still folds to `3` after emitting `bstr_bytes_const`.
    let mut interns = Interns::new();
    let unit = TypeId(1);
    interns.intern_type(crate::jir::types::TypeDescriptor {
        id: unit,
        name: None,
        kind: TypeKind::Tuple(Vec::new()),
        layout: crate::jir::types::LayoutFacts::sized(0, std::num::NonZeroU64::new(1).unwrap()),
        js: crate::jir::types::JsFacts::plain(unit),
    });
    let item = ItemId {
        definition: DefinitionId {
            crate_id: 1,
            local_hash: 1,
        },
        instantiation: 1,
    };
    let sig = crate::jir::semantic::Signature {
        abi: crate::jir::semantic::AbiSignature {
            parameters: 0,
            spread: None,
            caller_location: false,
            inline: crate::jir::semantic::InlineHint::None,
        },
        arguments: Vec::new(),
        result: unit,
    };
    let func = mires_jir_ssa::repr::FuncBuilder::new(item, sig).finish();
    let plan = crate::lower::plan::Plan::default();
    let default_opts = Opts::default();
    let summary = crate::jir::summary::ItemSummary::synthetic_available(
        JsName::new("len_fold".to_owned()),
        None,
    );
    let cx = crate::lower::js::JsCx::new(
        &func,
        &plan,
        &interns.types,
        &interns,
        &default_opts,
        &summary,
        None,
    );
    let bytes_expr = cx.str_to_bytes(jsast::string("abc"));
    assert_eq!(
        jsast::expr_to_string(&bytes_expr),
        "__rt.bstr_bytes_const(\"abc\")"
    );
    assert_eq!(jsast::expr_to_string(&cx.slice_len(bytes_expr)), "3");
}

#[test]
fn sparse_hoist_consts_matches_full_batch_bit_for_bit() {
    use super::{
        item_may_be_rewritten_by_hoist_consts, prescan_item_for_hoist_consts, run_sparse,
        HoistPreScan, HoistSkippedSummary,
    };

    let mk_fn_link = |name: &str, refs: BTreeSet<JsName>| LinkItem {
        name: JsName::new(name.to_owned()),
        kind: ItemKind::Fn,
        js: String::new(),
        refs,
        zombies: Vec::new(),
        linkage: Linkage::internal(),
        debug_path: name.to_owned(),
        crate_name: "test".to_owned(),
        synthesized: None,
        map: item_map(Vec::new()),
        dts: None,
        optimization: Default::default(),
        allocator_provider: Default::default(),
        jir: Default::default(),
    };
    let mk_const_link = |name: &str, kind: ItemKind, refs: BTreeSet<JsName>| LinkItem {
        name: JsName::new(name.to_owned()),
        kind,
        js: String::new(),
        refs,
        zombies: Vec::new(),
        linkage: Linkage::internal(),
        debug_path: name.to_owned(),
        crate_name: "test".to_owned(),
        synthesized: None,
        map: item_map(Vec::new()),
        dts: None,
        optimization: Default::default(),
        allocator_provider: Default::default(),
        jir: Default::default(),
    };
    let mk_row = |name: &str, decl: Stmt| -> LoweredRow {
        let js_name = JsName::new(name.to_owned());
        let refs = super::super::compile::refs_of(&decl, &js_name);
        (
            js_name,
            Ok(LoweredItem {
                decl,
                refs,
                zombies: Vec::new(),
                loc: None,
                names: Vec::new(),
                dts: None,
                js_alloc_origins: Vec::new(),
                bigints: BTreeSet::new(),
                hoisted_consts: BTreeMap::new(),
            }),
            OptStats::default(),
            None,
        )
    };
    let unreachable_throw = || {
        Stmt::Throw(jsast::rt_call(
            "abort_error",
            vec![jsast::new(
                jsast::id("Error"),
                vec![Expr::Str("mires: entered unreachable code".to_owned())],
            )],
        ))
    };
    let bstr_const = |s: &str| jsast::rt_call("bstr_bytes_const", vec![jsast::string(s)]);
    let bstr_slot = |s: &str| {
        jsast::object(vec![
            (
                mires_jsast::ptr::BUF.to_owned(),
                Expr::Member(Box::new(bstr_const(s)), mires_jsast::ptr::BUF.to_owned()),
            ),
            (mires_jsast::ptr::OFF.to_owned(), Expr::Num(0.0)),
        ])
    };
    let unpack_lo = |src: Expr| {
        Expr::Binary(
            BinOp::BitOr,
            Box::new(jsast::call(
                jsast::id("Number"),
                vec![jsast::method_call(
                    jsast::id("BigInt"),
                    "asIntN",
                    vec![Expr::Num(32.0), src],
                )],
            )),
            Box::new(Expr::Num(0.0)),
        )
    };

    for (ecma_target, fat_str) in [
        (EcmaTarget::Latest, false),
        (EcmaTarget::Es2018, false),
        (EcmaTarget::Latest, true),
    ] {
        let opts = Opts::default()
            .with_optimizer(crate::opts::OptimizerConfig::on())
            .with_ecma_target(ecma_target);

        let clone_helper_name = format!("{}demo", crate::lower::js::value::LARGE_ENUM_CLONE_PREFIX);

        // Build a rich mixed batch exercising hoist-free items AND every sub-pass of
        // `hoist_consts::run` (shared consts, loops, BigInt prop split + excluded field in
        // skipped fn, internal enum tags + leaked tag in skipped fn, static int array upgrade +
        // shadowed param in skipped fn, bstr_bytes_const/bstr_const_slot, Locations, unreachable
        // throw outlining, ES2018 BigInt literal, and large-enum clone helper).
        let items: Vec<(String, ItemKind, Stmt)> = vec![
            // 1. Duplicate pure consts.
            (
                "$cr$h_a".to_owned(),
                ItemKind::Const,
                jsast::const_(
                    "$cr$h_a",
                    jsast::array(vec![Expr::Num(1.0), Expr::Num(2.0), Expr::Num(3.0)]),
                ),
            ),
            (
                "$cr$h_b".to_owned(),
                ItemKind::Const,
                jsast::const_(
                    "$cr$h_b",
                    jsast::array(vec![Expr::Num(1.0), Expr::Num(2.0), Expr::Num(3.0)]),
                ),
            ),
            // 2. Read-only static int arrays: one clean (upgrades), one shadowed by a skipped fn.
            (
                "clean_arr".to_owned(),
                ItemKind::Static,
                Stmt::Let(
                    "clean_arr".to_owned(),
                    Some(jsast::array(vec![
                        Expr::Num(5.0),
                        Expr::Num(6.0),
                        Expr::Num(7.0),
                        Expr::Num(8.0),
                    ])),
                ),
            ),
            (
                "shadowed_arr".to_owned(),
                ItemKind::Static,
                Stmt::Let(
                    "shadowed_arr".to_owned(),
                    Some(jsast::array(vec![
                        Expr::Num(9.0),
                        Expr::Num(10.0),
                        Expr::Num(11.0),
                        Expr::Num(12.0),
                    ])),
                ),
            ),
            // 3. Hoist-free functions (must be classified as `Skip` and dropped before `run_sparse`).
            (
                "pure_arith".to_owned(),
                ItemKind::Fn,
                jsast::function(
                    "pure_arith",
                    vec!["a".to_owned(), "b".to_owned()],
                    vec![Stmt::Return(Some(Expr::Binary(
                        BinOp::Add,
                        Box::new(Expr::Ident("a".to_owned())),
                        Box::new(Expr::Ident("b".to_owned())),
                    )))],
                ),
            ),
            (
                "pure_tuple_slice_copy".to_owned(),
                ItemKind::Fn,
                jsast::function(
                    "pure_tuple_slice_copy",
                    vec!["x".to_owned(), "s".to_owned()],
                    vec![Stmt::Return(Some(jsast::object(vec![
                        (
                            "_0".to_owned(),
                            Expr::Member(Box::new(Expr::Ident("x".to_owned())), "_0".to_owned()),
                        ),
                        (
                            mires_jsast::ptr::BUF.to_owned(),
                            Expr::Member(
                                Box::new(Expr::Ident("s".to_owned())),
                                mires_jsast::ptr::BUF.to_owned(),
                            ),
                        ),
                        (
                            mires_jsast::ptr::OFF.to_owned(),
                            Expr::Member(
                                Box::new(Expr::Ident("s".to_owned())),
                                mires_jsast::ptr::OFF.to_owned(),
                            ),
                        ),
                        (
                            mires_jsast::ptr::LEN.to_owned(),
                            Expr::Member(
                                Box::new(Expr::Ident("s".to_owned())),
                                mires_jsast::ptr::LEN.to_owned(),
                            ),
                        ),
                    ])))],
                ),
            ),
            (
                "pure_clone_caller".to_owned(),
                ItemKind::Fn,
                jsast::function(
                    "pure_clone_caller",
                    vec!["v".to_owned()],
                    vec![Stmt::Return(Some(jsast::call(
                        jsast::id(&clone_helper_name),
                        vec![Expr::Ident("v".to_owned())],
                    )))],
                ),
            ),
            (
                "pure_int_tag_switch".to_owned(),
                ItemKind::Fn,
                jsast::function(
                    "pure_int_tag_switch",
                    vec!["v".to_owned()],
                    vec![Stmt::Switch(
                        Expr::Member(Box::new(Expr::Ident("v".to_owned())), "TAG".to_owned()),
                        vec![
                            SwitchCase::single(
                                Expr::Num(0.0),
                                vec![Stmt::Return(Some(Expr::Num(1.0)))],
                            ),
                            SwitchCase::single(
                                Expr::Num(1.0),
                                vec![Stmt::Return(Some(Expr::Num(2.0)))],
                            ),
                        ],
                    )],
                ),
            ),
            // Skipped fn that leaks `"LeakedTag"` (must prevent tag encoding of `"LeakedTag"`).
            (
                "skipped_tag_leaker".to_owned(),
                ItemKind::Fn,
                jsast::function(
                    "skipped_tag_leaker",
                    Vec::new(),
                    vec![Stmt::Return(Some(Expr::Str("LeakedTag".to_owned())))],
                ),
            ),
            // Skipped fn that reads `obj.leaked_bi_prop` plainly (must prevent BigInt split of it).
            (
                "skipped_prop_reader".to_owned(),
                ItemKind::Fn,
                jsast::function(
                    "skipped_prop_reader",
                    vec!["obj".to_owned()],
                    vec![Stmt::Return(Some(Expr::Member(
                        Box::new(Expr::Ident("obj".to_owned())),
                        "leaked_bi_prop".to_owned(),
                    )))],
                ),
            ),
            // Skipped fn whose param shadows `shadowed_arr` (must prevent TypedArray upgrade).
            (
                "skipped_arr_shadower".to_owned(),
                ItemKind::Fn,
                jsast::function(
                    "skipped_arr_shadower",
                    vec!["shadowed_arr".to_owned()],
                    vec![Stmt::Return(Some(Expr::Ident("shadowed_arr".to_owned())))],
                ),
            ),
            // 4. Retained hoist-candidate functions.
            (
                "const_and_arr_user".to_owned(),
                ItemKind::Fn,
                jsast::function(
                    "const_and_arr_user",
                    vec!["i".to_owned()],
                    vec![Stmt::Return(Some(Expr::Binary(
                        BinOp::Add,
                        Box::new(Expr::Index(
                            Box::new(Expr::Ident("$cr$h_b".to_owned())),
                            Box::new(Expr::Ident("i".to_owned())),
                        )),
                        Box::new(Expr::Binary(
                            BinOp::Add,
                            Box::new(Expr::Index(
                                Box::new(Expr::Ident("clean_arr".to_owned())),
                                Box::new(Expr::Ident("i".to_owned())),
                            )),
                            Box::new(Expr::Index(
                                Box::new(Expr::Ident("shadowed_arr".to_owned())),
                                Box::new(Expr::Ident("i".to_owned())),
                            )),
                        )),
                    )))],
                ),
            ),
            (
                "local_table_fn".to_owned(),
                ItemKind::Fn,
                jsast::function(
                    "local_table_fn",
                    vec!["i".to_owned()],
                    vec![
                        Stmt::Let(
                            "tbl".to_owned(),
                            Some(jsast::array(vec![
                                Expr::Num(10.0),
                                Expr::Num(20.0),
                                Expr::Num(30.0),
                                Expr::Num(40.0),
                            ])),
                        ),
                        Stmt::Return(Some(Expr::Index(
                            Box::new(Expr::Ident("tbl".to_owned())),
                            Box::new(Expr::Ident("i".to_owned())),
                        ))),
                    ],
                ),
            ),
            (
                "shared_const_a".to_owned(),
                ItemKind::Fn,
                jsast::function(
                    "shared_const_a",
                    vec!["c".to_owned()],
                    vec![
                        Stmt::If(Expr::Ident("c".to_owned()), vec![unreachable_throw()], None),
                        Stmt::ExprStmt(jsast::call(
                            jsast::id("pure_arith"),
                            vec![
                                bstr_const("sep"),
                                jsast::object(vec![
                                    ("filename".to_owned(), Expr::Str("src/common.rs".to_owned())),
                                    ("line".to_owned(), Expr::Num(10.0)),
                                    ("col".to_owned(), Expr::Num(1.0)),
                                ]),
                            ],
                        )),
                    ],
                ),
            ),
            (
                "shared_const_b".to_owned(),
                ItemKind::Fn,
                jsast::function(
                    "shared_const_b",
                    vec!["c".to_owned()],
                    vec![
                        Stmt::If(Expr::Ident("c".to_owned()), vec![unreachable_throw()], None),
                        Stmt::LoopForever(vec![Stmt::Return(Some(jsast::call(
                            jsast::id("pure_arith"),
                            vec![
                                bstr_const("sep"),
                                bstr_slot(" "),
                                jsast::object(vec![
                                    ("filename".to_owned(), Expr::Str("src/common.rs".to_owned())),
                                    ("line".to_owned(), Expr::Num(20.0)),
                                    ("col".to_owned(), Expr::Num(2.0)),
                                ]),
                            ],
                        )))]),
                    ],
                ),
            ),
            (
                "bigint_prop_fn".to_owned(),
                ItemKind::Fn,
                jsast::function(
                    "bigint_prop_fn",
                    vec!["s".to_owned()],
                    vec![
                        Stmt::Let(
                            "o".to_owned(),
                            Some(jsast::object(vec![
                                ("clean_bi".to_owned(), Expr::BigInt("11".to_owned())),
                                ("leaked_bi_prop".to_owned(), Expr::BigInt("22".to_owned())),
                            ])),
                        ),
                        Stmt::Return(Some(Expr::Binary(
                            BinOp::Add,
                            Box::new(unpack_lo(Expr::Member(
                                Box::new(Expr::Ident("o".to_owned())),
                                "clean_bi".to_owned(),
                            ))),
                            Box::new(unpack_lo(Expr::Member(
                                Box::new(Expr::Ident("s".to_owned())),
                                "leaked_bi_prop".to_owned(),
                            ))),
                        ))),
                    ],
                ),
            ),
            (
                "bigint_lit_only".to_owned(),
                ItemKind::Fn,
                jsast::function(
                    "bigint_lit_only",
                    Vec::new(),
                    vec![Stmt::Return(Some(Expr::BigInt(
                        "12345678901234567890".to_owned(),
                    )))],
                ),
            ),
            (
                clone_helper_name.clone(),
                ItemKind::Fn,
                jsast::function(
                    &clone_helper_name,
                    vec!["v".to_owned()],
                    vec![Stmt::Switch(
                        Expr::Member(Box::new(Expr::Ident("v".to_owned())), "TAG".to_owned()),
                        vec![
                            SwitchCase::single(
                                Expr::Str("EncodedTag".to_owned()),
                                vec![Stmt::Return(Some(jsast::object(vec![(
                                    "TAG".to_owned(),
                                    Expr::Str("EncodedTag".to_owned()),
                                )])))],
                            ),
                            SwitchCase::single(
                                Expr::Str("LeakedTag".to_owned()),
                                vec![Stmt::Return(Some(jsast::object(vec![(
                                    "TAG".to_owned(),
                                    Expr::Str("LeakedTag".to_owned()),
                                )])))],
                            ),
                        ],
                    )],
                ),
            ),
        ];

        // Build identical initial `(table, defined, live, lowered)` for both full and sparse runs.
        let mut full_table = BTreeMap::new();
        let mut full_defined = BTreeSet::new();
        let mut full_live = BTreeSet::new();
        let mut full_lowered = Vec::new();
        for (name, kind, decl) in &items {
            let row = mk_row(name, decl.clone());
            let refs = row.1.as_ref().unwrap().refs.clone();
            let js_name = JsName::new(name.clone());
            full_defined.insert(js_name.clone());
            full_live.insert(js_name.clone());
            let link_item = if *kind == ItemKind::Fn {
                mk_fn_link(name, refs)
            } else {
                mk_const_link(name, *kind, refs)
            };
            full_table.insert(js_name, link_item);
            full_lowered.push(row);
        }

        let mut sparse_table = full_table.clone();
        let mut sparse_defined = full_defined.clone();
        let mut sparse_live = full_live.clone();
        let mut skipped_summary = HoistSkippedSummary::default();
        let mut sparse_rows: Vec<crate::link::compile::PhaseCRow<()>> =
            Vec::with_capacity(items.len());
        // Snapshot the pre-dropped JS text and refs of every skipped item, just as Wave 3 streams
        // hoist-free items to JS strings and drops their `jsast::Stmt` trees before Stage 6.
        let mut streamed_snapshots: BTreeMap<JsName, (String, BTreeSet<JsName>)> = BTreeMap::new();

        for (name, _, decl) in &items {
            let row = mk_row(name, decl.clone());
            let item = row.1.as_ref().unwrap();
            let may_rewrite = item_may_be_rewritten_by_hoist_consts(
                &row.0,
                &item.decl,
                &item.refs,
                !item.hoisted_consts.is_empty(),
                &sparse_table,
                &opts,
                fat_str,
            );
            match prescan_item_for_hoist_consts(
                &row.0,
                &item.decl,
                &item.refs,
                !item.hoisted_consts.is_empty(),
                &sparse_table,
                &opts,
                fat_str,
            ) {
                HoistPreScan::Retain => {
                    assert!(may_rewrite);
                    let (js_name, result, stats, alloc) = row;
                    sparse_rows.push(crate::link::compile::PhaseCRow::Retained(Box::new(
                        crate::link::compile::LoweredRow {
                            name: js_name,
                            result: result.map(|item| {
                                crate::link::compile::LoweredBody::from_item(item, false)
                            }),
                            stats,
                            alloc,
                        },
                    )));
                }
                HoistPreScan::Skip(facts) => {
                    assert!(!may_rewrite);
                    let is_live = sparse_live.contains(&row.0);
                    let mut worker_summary = HoistSkippedSummary::default();
                    worker_summary.absorb(facts, is_live);
                    skipped_summary.merge(worker_summary);
                    let rendered = jsast::stmt_to_string(&item.decl);
                    let refs = item.refs.clone();
                    let has_dts = item.dts.is_some();
                    let (js_name, lowered_res, _, _) = row;
                    // Drop `lowered_res` (`LoweredItem` + `jsast::Stmt`) immediately!
                    drop(lowered_res);
                    streamed_snapshots.insert(js_name.clone(), (rendered, refs));
                    sparse_rows.push(crate::link::compile::PhaseCRow::Streamed {
                        name: js_name,
                        has_dts,
                        commit: (),
                        facts: None,
                    });
                }
            }
        }

        // Verify the expected hoist-free items were actually dropped before `run_sparse`.
        for expected_skipped in [
            "pure_arith",
            "pure_tuple_slice_copy",
            "pure_clone_caller",
            "pure_int_tag_switch",
            "skipped_tag_leaker",
            "skipped_prop_reader",
            "skipped_arr_shadower",
        ] {
            assert!(
                streamed_snapshots.contains_key(expected_skipped),
                "expected `{expected_skipped}` to be proven hoist-free and dropped"
            );
        }
        // Under ES2018, `bigint_lit_only` must be retained for Stage 6 BigInt hoisting; under
        // Latest, it has no hoistable construct and is safely skipped.
        assert_eq!(
            streamed_snapshots.contains_key("bigint_lit_only"),
            ecma_target == EcmaTarget::Latest
        );

        let full_added = run(
            &mut full_table,
            &mut full_lowered,
            &mut full_defined,
            &mut full_live,
            &opts,
            fat_str,
        );
        let sparse_added = run_sparse(
            &mut sparse_table,
            &mut sparse_rows,
            &skipped_summary,
            &mut sparse_defined,
            &mut sparse_live,
            &opts,
            fat_str,
        );

        // 1. Exact same return flag, `defined`, `live`, and synthesized `table` items.
        assert_eq!(sparse_added, full_added);
        assert_eq!(sparse_defined, full_defined);
        assert_eq!(sparse_live, full_live);
        assert_eq!(
            sparse_table.keys().collect::<Vec<_>>(),
            full_table.keys().collect::<Vec<_>>()
        );
        for (name, full_item) in &full_table {
            let sparse_item = &sparse_table[name];
            assert_eq!(sparse_item.kind, full_item.kind, "kind mismatch for {name}");
            assert_eq!(sparse_item.js, full_item.js, "js mismatch for {name}");
            assert_eq!(sparse_item.refs, full_item.refs, "refs mismatch for {name}");
        }

        // 2. Exact bit-for-bit rendered AST and `refs` for every item (both retained and dropped).
        assert_eq!(sparse_rows.len(), full_lowered.len());
        for (full_row, sparse_row) in full_lowered.iter().zip(sparse_rows.iter()) {
            let full_item = full_row.1.as_ref().unwrap();
            let full_js = jsast::stmt_to_string(&full_item.decl);
            match sparse_row {
                crate::link::compile::PhaseCRow::Retained(row) => {
                    assert_eq!(row.name, full_row.0);
                    let sparse_item = row.result.as_ref().unwrap();
                    assert_eq!(
                        jsast::stmt_to_string(sparse_item.decl.as_stmt()),
                        full_js,
                        "retained AST mismatch for {}",
                        row.name
                    );
                    assert_eq!(
                        sparse_item.refs, full_item.refs,
                        "retained refs mismatch for {}",
                        row.name
                    );
                }
                crate::link::compile::PhaseCRow::Streamed { name, .. } => {
                    assert_eq!(*name, full_row.0);
                    let (streamed_js, streamed_refs) = &streamed_snapshots[name];
                    assert_eq!(
                        *streamed_js, full_js,
                        "streamed item `{name}` was unexpectedly mutated by full hoist_consts::run"
                    );
                    assert_eq!(
                        *streamed_refs, full_item.refs,
                        "streamed item `{name}` refs unexpectedly changed under full hoist_consts::run"
                    );
                }
                crate::link::compile::PhaseCRow::Declined { .. } => {
                    unreachable!("fixture has no declined items")
                }
            }
        }

        // 3. Sanity-check that the skipped items' side-facts actually took effect!
        let clone_full_js = jsast::stmt_to_string(
            &full_lowered
                .iter()
                .find(|r| r.0.as_str() == clone_helper_name)
                .unwrap()
                .1
                .as_ref()
                .unwrap()
                .decl,
        );
        assert!(
            clone_full_js.contains("case 0:") && clone_full_js.contains("case \"LeakedTag\":"),
            "skipped_tag_leaker must exclude LeakedTag while EncodedTag encodes to 0:\n{clone_full_js}"
        );
        let bi_full_js = jsast::stmt_to_string(
            &full_lowered
                .iter()
                .find(|r| r.0.as_str() == "bigint_prop_fn")
                .unwrap()
                .1
                .as_ref()
                .unwrap()
                .decl,
        );
        assert!(
            bi_full_js.contains("clean_bi$lo") && bi_full_js.contains("leaked_bi_prop:"),
            "skipped_prop_reader must exclude leaked_bi_prop while clean_bi splits:\n{bi_full_js}"
        );
        let clean_arr_js = jsast::stmt_to_string(
            &full_lowered
                .iter()
                .find(|r| r.0.as_str() == "clean_arr")
                .unwrap()
                .1
                .as_ref()
                .unwrap()
                .decl,
        );
        let shadowed_arr_js = jsast::stmt_to_string(
            &full_lowered
                .iter()
                .find(|r| r.0.as_str() == "shadowed_arr")
                .unwrap()
                .1
                .as_ref()
                .unwrap()
                .decl,
        );
        assert!(
            clean_arr_js.contains("new Uint8Array("),
            "clean_arr upgrades to TypedArray: {clean_arr_js}"
        );
        assert!(
            !shadowed_arr_js.contains("Uint8Array"),
            "skipped_arr_shadower must block TypedArray upgrade on shadowed_arr: {shadowed_arr_js}"
        );
    }
}

#[test]
fn compact_const_tables_promotes_small_release_speed_u8_slice_consts_to_typed_arrays() {
    let u8_prefix = crate::lower::js::constant::U8_MEMORY_SLOT_PREFIX;
    let small_ok = format!("{u8_prefix}00000000000000a1");
    let tiny_skip = format!("{u8_prefix}00000000000000a2");
    let escaped_skip = format!("{u8_prefix}00000000000000a3");

    let run_case = |profile: mires_object::opts::Profile, shadow_u8: bool| {
        let mut table = BTreeMap::new();
        let mut defined = BTreeSet::new();
        let mut live = BTreeSet::new();
        let mut lowered = Vec::new();

        if shadow_u8 {
            defined.insert(JsName::new("Uint8Array".to_owned()));
        }
        for (name, bytes) in [
            (&small_ok, vec![1u8, 2, 3, 4, 5, 6, 7, 8]),
            (&tiny_skip, vec![9u8, 10, 11]),
            (&escaped_skip, vec![12u8, 13, 14, 15]),
        ] {
            let decl = jsast::const_(
                name,
                jsast::array(bytes.into_iter().map(|b| Expr::Num(f64::from(b))).collect()),
            );
            let js_name = JsName::new(name.clone());
            table.insert(js_name.clone(), make_link_item(name, ItemKind::Const, ""));
            defined.insert(js_name.clone());
            live.insert(js_name);
            lowered.push(make_lowered_row(name, decl));
        }
        let use_fn = jsast::function(
            "use_consts",
            vec![],
            vec![Stmt::Return(Some(jsast::array(vec![
                jsast::object(vec![
                    ("$b".to_owned(), jsast::id(&small_ok)),
                    ("$o".to_owned(), Expr::Num(0.0)),
                    ("$l".to_owned(), Expr::Num(8.0)),
                ]),
                jsast::object(vec![
                    ("$b".to_owned(), jsast::id(&tiny_skip)),
                    ("$o".to_owned(), Expr::Num(0.0)),
                    ("$l".to_owned(), Expr::Num(3.0)),
                ]),
                jsast::id(&escaped_skip),
            ])))],
        );
        let fn_name = JsName::new("use_consts".to_owned());
        table.insert(
            fn_name.clone(),
            make_link_item("use_consts", ItemKind::Fn, ""),
        );
        defined.insert(fn_name.clone());
        live.insert(fn_name);
        lowered.push(make_lowered_row("use_consts", use_fn));

        let opts = Opts::default().with_profile(Some(profile));
        let exclusions = collect_program_exclusions(&table, &lowered, &live);
        let mutated = BTreeSet::new();
        let mut const_items = BTreeSet::new();
        let state = super::HoistProgramState {
            table: &mut table,
            defined: &mut defined,
            live: &mut live,
            const_items: &mut const_items,
            exclusions: &exclusions,
            mutated_idents: &mutated,
        };
        let _ = super::tables::compact_const_tables(&mut lowered, &state, &opts, None, None);
        let find_js = |target: &str| {
            jsast::stmt_to_string(
                &lowered
                    .iter()
                    .find(|r| r.0.as_str() == target)
                    .unwrap()
                    .1
                    .as_ref()
                    .unwrap()
                    .decl,
            )
        };
        (
            find_js(&small_ok),
            find_js(&tiny_skip),
            find_js(&escaped_skip),
        )
    };

    let (ok_js, tiny_js, esc_js) = run_case(mires_object::opts::Profile::ReleaseSpeed, false);
    assert!(
        ok_js.contains("new Uint8Array([1, 2, 3, 4, 5, 6, 7, 8])"),
        "ReleaseSpeed must promote >=4-byte slice-only $msb$h* consts to Uint8Array: {ok_js}"
    );
    assert!(
        !tiny_js.contains("Uint8Array"),
        "<4-byte slice const must stay plain array: {tiny_js}"
    );
    assert!(
        !esc_js.contains("Uint8Array"),
        "bare-escaping $msb$h* const must stay plain array: {esc_js}"
    );

    let (size_ok_js, _, _) = run_case(mires_object::opts::Profile::ReleaseSize, false);
    assert!(
        !size_ok_js.contains("Uint8Array"),
        "ReleaseSize must not expand small slice consts with new Uint8Array(...): {size_ok_js}"
    );

    let (shadowed_ok_js, _, _) = run_case(mires_object::opts::Profile::ReleaseSpeed, true);
    assert!(
        !shadowed_ok_js.contains("Uint8Array"),
        "shadowed Uint8Array binding must block typed-array promotion: {shadowed_ok_js}"
    );
}

#[test]
fn splits_quad_u128_and_typed_mixed_u64_struct_props_preserving_node_semantics() {
    use crate::item::LinkJir;
    use crate::jir::summary::ItemSummary;
    use crate::jir::types::{
        AdtKind, FieldDescriptor, IntFacts, IntWidth, JsFacts, LayoutFacts, TypeDescriptor,
    };
    use std::sync::Arc;

    let mut interns = Interns::new();
    let u64_ty = TypeId(1);
    let u128_ty = TypeId(2);
    let u32_ty = TypeId(3);
    let hasher_ty = TypeId(4);
    let other_ty = TypeId(5);
    let plain_int_js = |id: TypeId, width: IntWidth| JsFacts {
        shape: mires_object::jir::types::JsShape::Int(IntFacts {
            signed: false,
            width,
        }),
        ..JsFacts::plain(id)
    };
    let plain_adt_js = JsFacts::plain;
    interns.intern_type(TypeDescriptor {
        id: u64_ty,
        name: None,
        kind: TypeKind::Integer {
            signed: false,
            width: IntWidth::W64,
        },
        layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(8).unwrap()),
        js: plain_int_js(u64_ty, IntWidth::W64),
    });
    interns.intern_type(TypeDescriptor {
        id: u128_ty,
        name: None,
        kind: TypeKind::Integer {
            signed: false,
            width: IntWidth::W128,
        },
        layout: LayoutFacts::sized(16, std::num::NonZeroU64::new(16).unwrap()),
        js: plain_int_js(u128_ty, IntWidth::W128),
    });
    interns.intern_type(TypeDescriptor {
        id: u32_ty,
        name: None,
        kind: TypeKind::Integer {
            signed: false,
            width: IntWidth::W32,
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: plain_int_js(u32_ty, IntWidth::W32),
    });
    let f_acc = interns.intern_str("acc_u64");
    let f_sponge = interns.intern_str("sponge_u128");
    let f_conflict = interns.intern_str("conflict_prop");
    let s_hasher = interns.intern_str("Hasher");
    let s_other = interns.intern_str("Other");
    interns.intern_type(TypeDescriptor {
        id: hasher_ty,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 1,
            },
            args: Vec::new(),
            abi: mires_object::jir::types::NominalAbi::Rust,
            boundary: mires_object::jir::types::PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_hasher,
                fields: mires_object::index_vec::IndexVec::from(vec![
                    FieldDescriptor {
                        key: FieldKey::Name(f_acc),
                        ty: u64_ty,
                        offset: 0,
                    },
                    FieldDescriptor {
                        key: FieldKey::Name(f_sponge),
                        ty: u128_ty,
                        offset: 8,
                    },
                    FieldDescriptor {
                        key: FieldKey::Name(f_conflict),
                        ty: u64_ty,
                        offset: 24,
                    },
                ]),
                meta: mires_object::jir::types::StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(32, std::num::NonZeroU64::new(16).unwrap()),
        js: plain_adt_js(hasher_ty),
    });
    interns.intern_type(TypeDescriptor {
        id: other_ty,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 2,
            },
            args: Vec::new(),
            abi: mires_object::jir::types::NominalAbi::Rust,
            boundary: mires_object::jir::types::PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: s_other,
                fields: mires_object::index_vec::IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Name(f_conflict),
                    ty: u32_ty,
                    offset: 0,
                }]),
                meta: mires_object::jir::types::StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
        js: plain_adt_js(other_ty),
    });
    let shared_interns = Arc::new(interns);

    let unpack = |var: &str, shift: u32| {
        let arg = if shift == 0 {
            jsast::id(var)
        } else {
            jsast::binary(BinOp::Shr, jsast::id(var), Expr::BigInt(shift.to_string()))
        };
        jsast::call(
            jsast::id("Number"),
            vec![jsast::call(
                jsast::member(jsast::id("BigInt"), "asIntN"),
                vec![Expr::Num(32.0), arg],
            )],
        )
    };
    let pack4 = |l0: Expr, l1: Expr, l2: Expr, l3: Expr| {
        let sh = |e: Expr, bits: &str| {
            jsast::binary(
                BinOp::Shl,
                jsast::to_bigint(jsast::u32_wrap(e)),
                Expr::BigInt(bits.to_owned()),
            )
        };
        jsast::binary(
            BinOp::BitOr,
            jsast::binary(
                BinOp::BitOr,
                jsast::binary(BinOp::BitOr, sh(l3, "96"), sh(l2, "64")),
                sh(l1, "32"),
            ),
            jsast::to_bigint(jsast::u32_wrap(l0)),
        )
    };

    // Exercises:
    // - 4-limb `sponge_u128` init (`0n`), `BigInt(x >>> 0)` widening write, 4-limb pack write,
    //   and temp-materialized 4-limb unpack read.
    // - Typed mixed `acc_u64` plain-BigInt constructor init (with side-effecting call),
    //   2-limb unpack reads, and plain-BigInt read reconstruction.
    // - Conflicting `conflict_prop` (`u64` in one struct, `u32` in another) stays unsplit.
    let f_decl = jsast::function(
        "run_hasher",
        vec!["seed_fn".into(), "x".into()],
        vec![
            jsast::lets(vec![
                ("h".into(), None),
                ("s".into(), None),
                ("a".into(), None),
                ("c".into(), None),
            ]),
            jsast::assign_stmt(
                AssignTarget::ident("h"),
                jsast::object(vec![
                    (
                        "acc_u64".to_owned(),
                        jsast::call(jsast::id("seed_fn"), vec![]),
                    ),
                    ("sponge_u128".to_owned(), Expr::BigInt("0".to_owned())),
                    (
                        "conflict_prop".to_owned(),
                        jsast::call(jsast::id("seed_fn"), vec![]),
                    ),
                ]),
            ),
            jsast::assign_stmt(
                AssignTarget::member(jsast::id("h"), "sponge_u128"),
                jsast::to_bigint(jsast::u32_wrap(jsast::id("x"))),
            ),
            jsast::assign_stmt(
                AssignTarget::ident("s"),
                jsast::member(jsast::id("h"), "sponge_u128"),
            ),
            jsast::assign_stmt(
                AssignTarget::member(jsast::id("h"), "sponge_u128"),
                pack4(
                    jsast::binary(BinOp::BitXor, unpack("s", 0), Expr::Num(1.0)),
                    jsast::binary(BinOp::BitXor, unpack("s", 32), Expr::Num(2.0)),
                    jsast::binary(BinOp::BitXor, unpack("s", 64), Expr::Num(3.0)),
                    jsast::binary(BinOp::BitXor, unpack("s", 96), Expr::Num(4.0)),
                ),
            ),
            jsast::assign_stmt(
                AssignTarget::ident("a"),
                jsast::member(jsast::id("h"), "acc_u64"),
            ),
            jsast::assign_stmt(
                AssignTarget::ident("c"),
                jsast::member(jsast::id("h"), "conflict_prop"),
            ),
            Stmt::Return(Some(jsast::array(vec![
                unpack("a", 0),
                unpack("a", 32),
                jsast::member(jsast::id("h"), "acc_u64"),
                unpack("c", 0),
                unpack("c", 32),
                jsast::binary(
                    BinOp::BitXor,
                    jsast::binary(
                        BinOp::BitXor,
                        unpack("s", 0),
                        jsast::call(
                            jsast::id("Number"),
                            vec![jsast::call(
                                jsast::member(jsast::id("BigInt"), "asIntN"),
                                vec![
                                    Expr::Num(32.0),
                                    jsast::binary(
                                        BinOp::Shr,
                                        jsast::member(jsast::id("h"), "sponge_u128"),
                                        Expr::BigInt("96".to_owned()),
                                    ),
                                ],
                            )],
                        ),
                    ),
                    jsast::call(
                        jsast::id("Number"),
                        vec![jsast::call(
                            jsast::member(jsast::id("BigInt"), "asIntN"),
                            vec![
                                Expr::Num(32.0),
                                jsast::binary(
                                    BinOp::Shr,
                                    jsast::member(jsast::id("h"), "sponge_u128"),
                                    Expr::BigInt("64".to_owned()),
                                ),
                            ],
                        )],
                    ),
                ),
            ]))),
        ],
    );

    let orig_js = jsast::stmt_to_string(&f_decl);
    let mut table = BTreeMap::new();
    let mut defined = BTreeSet::new();
    let mut live = BTreeSet::new();
    let fn_name = JsName::new("run_hasher".to_owned());
    let mut item = make_link_item("run_hasher", ItemKind::Fn, "");
    item.jir = LinkJir::from_summary_with_interns(
        ItemSummary::synthetic_available(fn_name.clone(), None),
        shared_interns,
    );
    table.insert(fn_name.clone(), item);
    defined.insert(fn_name.clone());
    live.insert(fn_name);
    let mut lowered_size = vec![make_lowered_row("run_hasher", f_decl.clone())];
    let mut lowered = vec![make_lowered_row("run_hasher", f_decl)];
    let exclusions = collect_program_exclusions(&table, &lowered, &live);
    let size_opts = Opts::default()
        .with_profile(Some(mires_object::opts::Profile::ReleaseSize))
        .with_ecma_target(EcmaTarget::Es2020);
    super::bigint_props::split_bigint_props(
        &table,
        &live,
        &mut lowered_size,
        &exclusions,
        &size_opts,
    );
    let size_split_js = jsast::stmt_to_string(&lowered_size[0].1.as_ref().unwrap().decl);
    assert!(
        !size_split_js.contains("sponge_u128$l0")
            && !size_split_js.contains("acc_u64$lo")
            && !size_split_js.contains("conflict_prop$lo"),
        "expected ReleaseSize to skip typed mixed properties (sponge_u128 live across write, acc_u64 plain read/write):\n{size_split_js}"
    );

    let opts = Opts::default()
        .with_profile(Some(mires_object::opts::Profile::ReleaseSpeed))
        .with_ecma_target(EcmaTarget::Es2020);
    super::bigint_props::split_bigint_props(&table, &live, &mut lowered, &exclusions, &opts);
    let split_js = jsast::stmt_to_string(&lowered[0].1.as_ref().unwrap().decl);

    assert!(
        split_js.contains("sponge_u128$l0")
            && split_js.contains("sponge_u128$l3")
            && split_js.contains("acc_u64$lo")
            && split_js.contains("acc_u64$hi")
            && !split_js.contains("conflict_prop$lo"),
        "expected sponge_u128 (4-limb) and acc_u64 (typed 2-limb) split, conflict_prop unsplit:\n{split_js}"
    );
    // Execute both original and split versions in Node and assert exact equivalence (including
    // call order of `seed_fn`).
    let script = format!(
        "const orig = (() => {{ {orig_js}; return run_hasher; }})();\n\
         const split = (() => {{ {split_js}; return run_hasher; }})();\n\
         for (const [s1, s2, x] of [\n\
           [0xfeedfacecafebeefn, 0x1122334455667788n, 0xdeadbeef],\n\
           [0xffffffffffffffffn, 0n, 0],\n\
           [0x8000000000000001n, 0x7fffffff80000000n, 42],\n\
         ]) {{\n\
           let c1 = 0, c2 = 0;\n\
           const r1 = orig(() => (++c1 === 1 ? s1 : s2), x);\n\
           const r2 = split(() => (++c2 === 1 ? s1 : s2), x);\n\
           if (c1 !== c2) throw new Error(`call count mismatch ${{c1}} vs ${{c2}}`);\n\
           for (let i = 0; i < r1.length; i++) {{\n\
             if (r1[i] !== r2[i]) throw new Error(`elem ${{i}} mismatch: ${{r1[i]}} vs ${{r2[i]}}`);\n\
           }}\n\
         }}\n"
    );
    run_node_check(&script);
}

#[test]
fn fuses_single_read_packed_temp_into_split_prop_and_fails_closed() {
    use crate::item::LinkJir;
    use crate::jir::ItemSummary;
    use mires_object::index_vec::IndexVec;
    use mires_object::jir::types::{
        AdtKind, FieldDescriptor, FieldKey, IntFacts, IntWidth, JsFacts, JsShape, LayoutFacts,
        NominalAbi, PinnedBoundary, StructMeta, TypeDescriptor,
    };
    use std::num::NonZeroU64;

    let mut interns = Interns::new();
    let u128_ty = TypeId(1);
    let st_ty = TypeId(2);
    let align16 = NonZeroU64::new(16).expect("non-zero");
    let zero_js = |id: TypeId, int: Option<IntFacts>| JsFacts {
        shape: int.map_or(JsShape::Plain, JsShape::Int),
        ..JsFacts::plain(id)
    };
    interns.intern_type(TypeDescriptor {
        id: u128_ty,
        name: None,
        kind: TypeKind::Integer {
            width: IntWidth::W128,
            signed: false,
        },
        layout: LayoutFacts::sized(16, align16),
        js: zero_js(
            u128_ty,
            Some(IntFacts {
                width: IntWidth::W128,
                signed: false,
            }),
        ),
    });
    let sponge_key = interns.intern_str("sponge");
    let st_name = interns.intern_str("Hasher");
    interns.intern_type(TypeDescriptor {
        id: st_ty,
        name: None,
        kind: TypeKind::Adt {
            def: DefinitionId {
                crate_id: 1,
                local_hash: 99,
            },
            args: Vec::new(),
            abi: NominalAbi::Rust,
            boundary: PinnedBoundary::None,
            kind: AdtKind::Struct {
                name: st_name,
                fields: IndexVec::from(vec![FieldDescriptor {
                    key: FieldKey::Name(sponge_key),
                    ty: u128_ty,
                    offset: 0,
                }]),
                meta: StructMeta::default(),
            },
        },
        layout: LayoutFacts::sized(16, align16),
        js: zero_js(st_ty, None),
    });
    let shared_interns = std::sync::Arc::new(interns);

    let pack_expr = |l0: Expr, l1: Expr, l2: Expr, l3: Expr| -> Expr {
        let mk_limb = |e: Expr, sh: u32| -> Expr {
            let bi = jsast::call(
                jsast::id("BigInt"),
                vec![jsast::binary(BinOp::UShr, e, jsast::num(0.0))],
            );
            if sh == 0 {
                bi
            } else {
                jsast::binary(BinOp::Shl, bi, Expr::BigInt(sh.to_string()))
            }
        };
        jsast::binary(
            BinOp::BitOr,
            jsast::binary(
                BinOp::BitOr,
                jsast::binary(BinOp::BitOr, mk_limb(l3, 96), mk_limb(l2, 64)),
                mk_limb(l1, 32),
            ),
            mk_limb(l0, 0),
        )
    };

    // Positive: single-read local `d` assigned pure 4-limb BigInt pack, followed (across a
    // comment/Loc marker) by `a.sponge = d` -> must fuse directly into `a.sponge$l0..l3`.
    let pos_fn = jsast::function(
        "write_pos",
        vec![
            "a".to_owned(),
            "x0".to_owned(),
            "x1".to_owned(),
            "x2".to_owned(),
            "x3".to_owned(),
        ],
        vec![
            Stmt::Lets(vec![("d".to_owned(), None)]),
            Stmt::ExprStmt(jsast::assign(
                AssignTarget::ident("d"),
                pack_expr(
                    jsast::binary(BinOp::BitOr, jsast::id("x0"), jsast::num(1.0)),
                    jsast::id("x1"),
                    jsast::id("x2"),
                    jsast::id("x3"),
                ),
            )),
            Stmt::Comment("marker".to_owned()),
            Stmt::ExprStmt(jsast::assign(
                AssignTarget::member(jsast::id("a"), "sponge"),
                jsast::id("d"),
            )),
            Stmt::Return(Some(jsast::binary(
                BinOp::BitXor,
                jsast::call(
                    jsast::id("Number"),
                    vec![jsast::call(
                        jsast::member(jsast::id("BigInt"), "asIntN"),
                        vec![Expr::Num(32.0), jsast::member(jsast::id("a"), "sponge")],
                    )],
                ),
                jsast::call(
                    jsast::id("Number"),
                    vec![jsast::call(
                        jsast::member(jsast::id("BigInt"), "asIntN"),
                        vec![
                            Expr::Num(32.0),
                            jsast::binary(
                                BinOp::Shr,
                                jsast::member(jsast::id("a"), "sponge"),
                                Expr::BigInt("32".to_owned()),
                            ),
                        ],
                    )],
                ),
            ))),
        ],
    );

    // Negative 1: `d` is read twice (`a.sponge = d; return d;`) -> must NOT drop `d = pack(...)`.
    let neg_multi = jsast::function(
        "write_multi",
        vec![
            "a".to_owned(),
            "x0".to_owned(),
            "x1".to_owned(),
            "x2".to_owned(),
            "x3".to_owned(),
        ],
        vec![
            Stmt::Lets(vec![("d".to_owned(), None)]),
            Stmt::ExprStmt(jsast::assign(
                AssignTarget::ident("d"),
                pack_expr(
                    jsast::id("x0"),
                    jsast::id("x1"),
                    jsast::id("x2"),
                    jsast::id("x3"),
                ),
            )),
            Stmt::ExprStmt(jsast::assign(
                AssignTarget::member(jsast::id("a"), "sponge"),
                jsast::id("d"),
            )),
            Stmt::ExprStmt(jsast::call(
                jsast::id("Number"),
                vec![jsast::call(
                    jsast::member(jsast::id("BigInt"), "asIntN"),
                    vec![Expr::Num(32.0), jsast::member(jsast::id("a"), "sponge")],
                )],
            )),
            Stmt::Return(Some(jsast::id("d"))),
        ],
    );

    // Negative 2: undeclared/outer binding `g` -> must NOT drop `g = pack(...)`.
    let neg_outer = jsast::function(
        "write_outer",
        vec![
            "a".to_owned(),
            "x0".to_owned(),
            "x1".to_owned(),
            "x2".to_owned(),
            "x3".to_owned(),
        ],
        vec![
            Stmt::ExprStmt(jsast::assign(
                AssignTarget::ident("g"),
                pack_expr(
                    jsast::id("x0"),
                    jsast::id("x1"),
                    jsast::id("x2"),
                    jsast::id("x3"),
                ),
            )),
            Stmt::ExprStmt(jsast::assign(
                AssignTarget::member(jsast::id("a"), "sponge"),
                jsast::id("g"),
            )),
            Stmt::Return(Some(jsast::call(
                jsast::id("Number"),
                vec![jsast::call(
                    jsast::member(jsast::id("BigInt"), "asIntN"),
                    vec![Expr::Num(32.0), jsast::member(jsast::id("a"), "sponge")],
                )],
            ))),
        ],
    );

    // Negative 3: pack expression reads a member (`a.other`) -> fails closed.
    let neg_mem = jsast::function(
        "write_mem",
        vec![
            "a".to_owned(),
            "x1".to_owned(),
            "x2".to_owned(),
            "x3".to_owned(),
        ],
        vec![
            Stmt::Lets(vec![("d".to_owned(), None)]),
            Stmt::ExprStmt(jsast::assign(
                AssignTarget::ident("d"),
                pack_expr(
                    jsast::member(jsast::id("a"), "other"),
                    jsast::id("x1"),
                    jsast::id("x2"),
                    jsast::id("x3"),
                ),
            )),
            Stmt::ExprStmt(jsast::assign(
                AssignTarget::member(jsast::id("a"), "sponge"),
                jsast::id("d"),
            )),
            Stmt::Return(Some(jsast::call(
                jsast::id("Number"),
                vec![jsast::call(
                    jsast::member(jsast::id("BigInt"), "asIntN"),
                    vec![Expr::Num(32.0), jsast::member(jsast::id("a"), "sponge")],
                )],
            ))),
        ],
    );

    // Positive 2: block-scoped `let d = pack(...); a.sponge = d;` inside an `else` branch
    // (exact `FoldHasher::write_num` pre-coalescing shape).
    let pos_else_let = jsast::function(
        "write_else_let",
        vec![
            "a".to_owned(),
            "flag".to_owned(),
            "x0".to_owned(),
            "x1".to_owned(),
            "x2".to_owned(),
            "x3".to_owned(),
        ],
        vec![
            Stmt::If(
                jsast::id("flag"),
                vec![Stmt::Return(Some(jsast::num(0.0)))],
                Some(vec![
                    Stmt::Let(
                        "t".to_owned(),
                        Some(pack_expr(
                            jsast::id("x0"),
                            jsast::id("x1"),
                            jsast::id("x2"),
                            jsast::id("x3"),
                        )),
                    ),
                    Stmt::ExprStmt(jsast::assign(
                        AssignTarget::member(jsast::id("a"), "sponge"),
                        jsast::id("t"),
                    )),
                ]),
            ),
            Stmt::Return(Some(jsast::call(
                jsast::id("Number"),
                vec![jsast::call(
                    jsast::member(jsast::id("BigInt"), "asIntN"),
                    vec![Expr::Num(32.0), jsast::member(jsast::id("a"), "sponge")],
                )],
            ))),
        ],
    );

    // Negative 4: `let d = pack(...); a.sponge = d; d = 0n;` has a later assignment to `d` ->
    // dropping `let d` would cause a ReferenceError, so it must fail closed.
    let neg_reassigned_let = jsast::function(
        "write_reassigned_let",
        vec![
            "a".to_owned(),
            "x0".to_owned(),
            "x1".to_owned(),
            "x2".to_owned(),
            "x3".to_owned(),
        ],
        vec![
            Stmt::Let(
                "d".to_owned(),
                Some(pack_expr(
                    jsast::id("x0"),
                    jsast::id("x1"),
                    jsast::id("x2"),
                    jsast::id("x3"),
                )),
            ),
            Stmt::ExprStmt(jsast::assign(
                AssignTarget::member(jsast::id("a"), "sponge"),
                jsast::id("d"),
            )),
            Stmt::ExprStmt(jsast::assign(
                AssignTarget::ident("d"),
                Expr::BigInt("0".to_owned()),
            )),
            Stmt::Return(Some(jsast::call(
                jsast::id("Number"),
                vec![jsast::call(
                    jsast::member(jsast::id("BigInt"), "asIntN"),
                    vec![Expr::Num(32.0), jsast::member(jsast::id("a"), "sponge")],
                )],
            ))),
        ],
    );

    // Positive 3: `tmp = a.sponge; a.sponge = pack(unpack(tmp, 0) | x0, ..., unpack(tmp, 96) | x3)`
    // (exact `FoldHasher::write_num` post-rewrite pack shape where unpack calls become local
    // `tmp$l0..l3` idents after `visit_expr_mut`).
    let unpack_tmp = |shift: u32| -> Expr {
        let arg = if shift == 0 {
            jsast::id("s")
        } else {
            jsast::binary(BinOp::Shr, jsast::id("s"), Expr::BigInt(shift.to_string()))
        };
        jsast::call(
            jsast::id("Number"),
            vec![jsast::call(
                jsast::member(jsast::id("BigInt"), "asIntN"),
                vec![Expr::Num(32.0), arg],
            )],
        )
    };
    let pos_post_rewrite = jsast::function(
        "write_post_rewrite",
        vec![
            "a".to_owned(),
            "x0".to_owned(),
            "x1".to_owned(),
            "x2".to_owned(),
            "x3".to_owned(),
        ],
        vec![
            Stmt::Lets(vec![("s".to_owned(), None)]),
            Stmt::ExprStmt(jsast::assign(
                AssignTarget::ident("s"),
                jsast::member(jsast::id("a"), "sponge"),
            )),
            Stmt::ExprStmt(jsast::assign(
                AssignTarget::member(jsast::id("a"), "sponge"),
                pack_expr(
                    jsast::binary(BinOp::BitOr, unpack_tmp(0), jsast::id("x0")),
                    jsast::binary(BinOp::BitOr, unpack_tmp(32), jsast::id("x1")),
                    jsast::binary(BinOp::BitOr, unpack_tmp(64), jsast::id("x2")),
                    jsast::binary(BinOp::BitOr, unpack_tmp(96), jsast::id("x3")),
                ),
            )),
        ],
    );

    let mut table = BTreeMap::new();
    let mut live = BTreeSet::new();
    let mut lowered = Vec::new();
    for (name, decl) in [
        ("write_pos", pos_fn),
        ("write_else_let", pos_else_let),
        ("write_post_rewrite", pos_post_rewrite),
        ("write_multi", neg_multi),
        ("write_outer", neg_outer),
        ("write_mem", neg_mem),
        ("write_reassigned_let", neg_reassigned_let),
    ] {
        let jname = JsName::new(name.to_owned());
        let mut item = make_link_item(name, ItemKind::Fn, "");
        item.jir = LinkJir::from_summary_with_interns(
            ItemSummary::synthetic_available(jname.clone(), None),
            shared_interns.clone(),
        );
        table.insert(jname.clone(), item);
        live.insert(jname);
        lowered.push(make_lowered_row(name, decl));
    }
    let exclusions = collect_program_exclusions(&table, &lowered, &live);
    let opts = Opts::default()
        .with_profile(Some(mires_object::opts::Profile::ReleaseSpeed))
        .with_ecma_target(EcmaTarget::Es2020);
    super::bigint_props::split_bigint_props(&table, &live, &mut lowered, &exclusions, &opts);

    let js_of = |name: &str| {
        jsast::stmt_to_string(
            &lowered
                .iter()
                .find(|(n, _, _, _)| n.as_str() == name)
                .and_then(|(_, r, _, _)| r.as_ref().ok())
                .expect(name)
                .decl,
        )
    };
    let pos_js = js_of("write_pos");
    assert!(
        pos_js.contains("a.sponge$l0 = x0 | 1 | 0;")
            && pos_js.contains("a.sponge$l3 = x3 | 0;")
            && !pos_js.contains("BigInt.asIntN")
            && !pos_js.contains("d = "),
        "single-read packed temp must fuse directly into split limbs:\n{pos_js}"
    );
    let multi_js = js_of("write_multi");
    assert!(
        multi_js.contains("d = ") && multi_js.contains("BigInt.asIntN(32, d)"),
        "multi-read temp must NOT drop pack assignment:\n{multi_js}"
    );
    let outer_js = js_of("write_outer");
    assert!(
        outer_js.contains("g = ") && outer_js.contains("BigInt.asIntN(32, g)"),
        "outer/undeclared binding must NOT drop pack assignment:\n{outer_js}"
    );
    let mem_js = js_of("write_mem");
    assert!(
        mem_js.contains("d = ") && mem_js.contains("BigInt.asIntN(32, d)"),
        "member-reading pack expression must fail closed:\n{mem_js}"
    );
    let else_let_js = js_of("write_else_let");
    assert!(
        else_let_js.contains("a.sponge$l0 = x0 | 0;")
            && else_let_js.contains("a.sponge$l3 = x3 | 0;")
            && !else_let_js.contains("BigInt.asIntN")
            && !else_let_js.contains("let t"),
        "block-scoped single-read let pack in else branch must fuse directly:\n{else_let_js}"
    );
    let post_rewrite_js = js_of("write_post_rewrite");
    assert!(
        post_rewrite_js.contains("a.sponge$l0 = s$l0 | x0 | 0;")
            && post_rewrite_js.contains("a.sponge$l3 = s$l3 | x3 | 0;")
            && !post_rewrite_js.contains("BigInt(")
            && !post_rewrite_js.contains("$bp"),
        "post-rewrite packed limbs over split temp must emit direct limb writes with zero BigInt:\n{post_rewrite_js}"
    );
    let reassigned_js = js_of("write_reassigned_let");
    assert!(
        reassigned_js.contains("let d = ") && reassigned_js.contains("BigInt.asIntN(32, d)"),
        "later-reassigned let must not be dropped:\n{reassigned_js}"
    );
}

#[test]
fn folds_known_immutable_typed_array_guards_and_fails_closed() {
    use crate::item::LinkJir;
    use crate::jir::semantic::{ConstTree, StaticBody};
    use crate::jir::Body;

    let rt_call = |method: &str, args: Vec<Expr>| -> Expr {
        jsast::call(jsast::member(jsast::id("__rt"), method), args)
    };
    let make_raw_array_guard = |buf_ident: &str, ctor: &str, len: u64| -> Expr {
        let b = || jsast::id(buf_ident);
        let cond = jsast::binary(
            BinOp::And,
            jsast::binary(
                BinOp::And,
                jsast::binary(
                    BinOp::And,
                    jsast::call(jsast::member(jsast::id("ArrayBuffer"), "isView"), vec![b()]),
                    jsast::binary(
                        BinOp::StrictEq,
                        jsast::member(b(), "constructor"),
                        jsast::id(ctor),
                    ),
                ),
                jsast::binary(
                    BinOp::StrictEq,
                    Expr::Unary(UnOp::TypeOf, Box::new(Expr::Num(0.0))),
                    Expr::Str("number".to_owned()),
                ),
            ),
            jsast::binary(
                BinOp::Le,
                Expr::Num(len as f64),
                jsast::member(b(), "length"),
            ),
        );
        let then_e = Expr::Cond(
            Box::new(jsast::binary(
                BinOp::StrictEq,
                jsast::member(b(), "length"),
                Expr::Num(len as f64),
            )),
            Box::new(b()),
            Box::new(jsast::call(
                jsast::member(b(), "subarray"),
                vec![Expr::Num(0.0), Expr::Num(len as f64)],
            )),
        );
        let fb = rt_call(
            "array_ref",
            vec![
                jsast::object(vec![
                    ("$b".to_owned(), b()),
                    ("$o".to_owned(), Expr::Num(0.0)),
                    ("$w".to_owned(), Expr::Num(len as f64)),
                ]),
                Expr::Num(len as f64),
                Expr::Num(1.0),
            ],
        );
        Expr::Cond(Box::new(cond), Box::new(then_e), Box::new(fb))
    };

    let hex_200 = "30".repeat(200);
    let lut_decl = Stmt::Let(
        "dec_lut".to_owned(),
        Some(rt_call("hex_u8", vec![Expr::Str(hex_200)])),
    );
    let small_decl = Stmt::Const(
        "small_lut".to_owned(),
        jsast::new(
            jsast::id("Uint8Array"),
            vec![jsast::array(vec![
                Expr::Num(1.0),
                Expr::Num(2.0),
                Expr::Num(3.0),
                Expr::Num(4.0),
            ])],
        ),
    );
    let mut_static_decl = Stmt::Let(
        "mut_lut".to_owned(),
        Some(jsast::new(jsast::id("Uint8Array"), vec![Expr::Num(16.0)])),
    );
    let exported_decl = Stmt::Const(
        "exp_lut".to_owned(),
        jsast::new(jsast::id("Uint8Array"), vec![Expr::Num(16.0)]),
    );

    // 1. Positive: itoa-style local alias in loop + self-assign collapse + sub-slice fold.
    let fn_pos = jsast::function(
        "fn_pos",
        vec!["out".into(), "x".into()],
        vec![
            Stmt::Let("c".into(), None),
            Stmt::Let("r".into(), None),
            Stmt::Let("m".into(), None),
            Stmt::Let("n".into(), None),
            Stmt::LoopForever(vec![
                Stmt::ExprStmt(Expr::Assign(
                    AssignTarget::Ident("c".into()),
                    Box::new(jsast::id("dec_lut")),
                )),
                Stmt::ExprStmt(Expr::Assign(
                    AssignTarget::Index(Box::new(jsast::id("out")), Box::new(Expr::Num(0.0))),
                    Box::new(Expr::Index(
                        Box::new(Expr::Seq(vec![
                            Expr::Assign(
                                AssignTarget::Ident("r".into()),
                                Box::new(make_raw_array_guard("c", "Uint8Array", 200)),
                            ),
                            Expr::Assign(AssignTarget::Ident("m".into()), Box::new(Expr::Num(0.0))),
                            Expr::Assign(
                                AssignTarget::Ident("n".into()),
                                Box::new(Expr::Num(200.0)),
                            ),
                            jsast::id("r"),
                        ])),
                        Box::new(jsast::binary(BinOp::Add, jsast::id("m"), jsast::id("x"))),
                    )),
                )),
                Stmt::ExprStmt(Expr::Assign(
                    AssignTarget::Index(Box::new(jsast::id("out")), Box::new(Expr::Num(1.0))),
                    Box::new(Expr::Index(
                        Box::new(Expr::Seq(vec![
                            Expr::Assign(
                                AssignTarget::Ident("c".into()),
                                Box::new(make_raw_array_guard("c", "Uint8Array", 200)),
                            ),
                            jsast::id("c"),
                        ])),
                        Box::new(jsast::id("x")),
                    )),
                )),
                Stmt::Return(Some(make_raw_array_guard("small_lut", "Uint8Array", 2))),
            ]),
        ],
    );

    // 2. Negative: static mut, exported, reassigned alias, loop-mutated alias, shadowed ArrayBuffer,
    //    out-of-bounds length (201 > 200), and mismatched ctor (Int32Array vs Uint8Array).
    let fn_neg_mut_exp = jsast::function(
        "fn_neg_mut_exp",
        vec![],
        vec![Stmt::Return(Some(jsast::array(vec![
            make_raw_array_guard("mut_lut", "Uint8Array", 16),
            make_raw_array_guard("exp_lut", "Uint8Array", 16),
        ])))],
    );
    let fn_neg_reassign = jsast::function(
        "fn_neg_reassign",
        vec!["p".into()],
        vec![
            Stmt::Let("c".into(), Some(jsast::id("dec_lut"))),
            Stmt::ExprStmt(Expr::Assign(
                AssignTarget::Ident("c".into()),
                Box::new(jsast::id("p")),
            )),
            Stmt::Return(Some(make_raw_array_guard("c", "Uint8Array", 200))),
        ],
    );
    let fn_neg_loop_mut = jsast::function(
        "fn_neg_loop_mut",
        vec!["p".into(), "flag".into()],
        vec![
            Stmt::Let("c".into(), Some(jsast::id("dec_lut"))),
            Stmt::While(
                jsast::id("flag"),
                vec![
                    Stmt::ExprStmt(make_raw_array_guard("c", "Uint8Array", 200)),
                    Stmt::ExprStmt(Expr::Assign(
                        AssignTarget::Ident("c".into()),
                        Box::new(jsast::id("p")),
                    )),
                ],
            ),
        ],
    );
    let fn_neg_shadow = jsast::function(
        "fn_neg_shadow",
        vec!["ArrayBuffer".into()],
        vec![Stmt::Return(Some(make_raw_array_guard(
            "dec_lut",
            "Uint8Array",
            200,
        )))],
    );
    let fn_neg_oob_and_ctor = jsast::function(
        "fn_neg_oob_and_ctor",
        vec![],
        vec![Stmt::Return(Some(jsast::array(vec![
            make_raw_array_guard("dec_lut", "Uint8Array", 201),
            make_raw_array_guard("dec_lut", "Int32Array", 200),
        ])))],
    );

    let mut table = BTreeMap::new();
    let mut defined = BTreeSet::new();
    let mut live = BTreeSet::new();
    let mut lowered = Vec::new();

    let mut add_item = |name: &str,
                        kind: ItemKind,
                        exported: bool,
                        decl: Stmt,
                        mut_static: bool| {
        let js_name = JsName::new(name.to_owned());
        let mut item = make_link_item(name, kind, "");
        item.refs = super::super::compile::refs_of(&decl, &js_name);
        if exported {
            item.linkage = Linkage::exported(js_name.clone());
        }
        if mut_static {
            item.jir = LinkJir::from_decoded(
                mires_object::jir::summary::ItemSummary::synthetic_available(js_name.clone(), None),
                Body::Static(StaticBody {
                    item: ItemId {
                        definition: DefinitionId {
                            crate_id: 1,
                            local_hash: 999,
                        },
                        instantiation: 1,
                    },
                    ty: TypeId(1),
                    init: ConstTree::Unit,
                    mutable: true,
                }),
                mires_object::jir::origin::OriginTable::empty(mires_object::jir::interns::StrId(0)),
                std::sync::Arc::new(Interns::default()),
            );
        }
        table.insert(js_name.clone(), item);
        defined.insert(js_name.clone());
        live.insert(js_name);
        lowered.push(make_lowered_row(name, decl));
    };

    add_item("dec_lut", ItemKind::Static, false, lut_decl, false);
    add_item("small_lut", ItemKind::Const, false, small_decl, false);
    add_item("mut_lut", ItemKind::Static, false, mut_static_decl, true);
    add_item("exp_lut", ItemKind::Const, true, exported_decl, false);
    for (name, decl) in [
        ("fn_pos", fn_pos),
        ("fn_neg_mut_exp", fn_neg_mut_exp),
        ("fn_neg_reassign", fn_neg_reassign),
        ("fn_neg_loop_mut", fn_neg_loop_mut),
        ("fn_neg_shadow", fn_neg_shadow),
        ("fn_neg_oob_and_ctor", fn_neg_oob_and_ctor),
    ] {
        add_item(name, ItemKind::Fn, false, decl, false);
    }

    let exclusions = collect_program_exclusions(&table, &lowered, &live);
    let mutated = BTreeSet::new();
    let mut const_items = BTreeSet::new();
    let state = super::HoistProgramState {
        table: &mut table,
        defined: &mut defined,
        live: &mut live,
        const_items: &mut const_items,
        exclusions: &exclusions,
        mutated_idents: &mutated,
    };
    super::tables::fold_known_typed_array_guards(&mut lowered, &state, None);

    let js_of = |name: &str| {
        let row = lowered
            .iter()
            .find(|(n, _, _, _)| n.as_str() == name)
            .and_then(|(_, r, _, _)| r.as_ref().ok())
            .expect(name);
        let rendered = jsast::stmt_to_string(&row.decl);
        (rendered, row.refs.clone())
    };

    let (pos_js, pos_refs) = js_of("fn_pos");
    assert!(
        !pos_js.contains("ArrayBuffer.isView")
            && !pos_js.contains("array_ref")
            && !pos_js.contains("c = c")
            && pos_js.contains("r = c")
            && pos_js.contains("out[1] = c[x]")
            && pos_js.contains("return small_lut.subarray(0, 2)"),
        "immutable static LUT alias must eliminate ArrayBuffer.isView, array_ref, and c = c:\n{pos_js}"
    );
    assert!(
        !pos_refs.iter().any(|n| n.as_str() == "__rt"),
        "folding away last __rt.array_ref must refresh item refs: {pos_refs:?}"
    );

    let (mut_exp_js, _) = js_of("fn_neg_mut_exp");
    assert_eq!(
        mut_exp_js.matches("ArrayBuffer.isView").count(),
        2,
        "static mut and exported TypedArrays must fail closed:\n{mut_exp_js}"
    );

    let (reassign_js, _) = js_of("fn_neg_reassign");
    assert!(
        reassign_js.contains("ArrayBuffer.isView(c)"),
        "reassigned local alias must fail closed:\n{reassign_js}"
    );

    let (loop_mut_js, _) = js_of("fn_neg_loop_mut");
    assert!(
        loop_mut_js.contains("ArrayBuffer.isView(c)"),
        "loop-mutated local alias must fail closed:\n{loop_mut_js}"
    );

    let (shadow_js, _) = js_of("fn_neg_shadow");
    assert!(
        shadow_js.contains("ArrayBuffer.isView(dec_lut)"),
        "shadowed ArrayBuffer param must fail closed:\n{shadow_js}"
    );

    let (oob_js, _) = js_of("fn_neg_oob_and_ctor");
    assert!(
        !oob_js.contains("ArrayBuffer.isView") && oob_js.matches("__rt.array_ref").count() == 2,
        "out-of-bounds length and mismatched ctor must take fallback __rt.array_ref:\n{oob_js}"
    );
}

#[test]
fn hoists_and_deduplicates_const_empty_slices_and_fails_closed_on_mutated_slice() {
    let rt_call = |name: &str, args: Vec<Expr>| {
        Expr::Call(
            Box::new(jsast::member(jsast::id("__rt"), name)),
            args.into_iter().map(jsast::ArgOrElem::Value).collect(),
        )
    };
    let fn_a = jsast::function(
        "fn_a",
        vec![],
        vec![Stmt::Return(Some(rt_call(
            "sfp",
            vec![jsast::num(4.0), jsast::num(0.0)],
        )))],
    );
    let fn_b = jsast::function(
        "fn_b",
        vec![],
        vec![Stmt::Return(Some(rt_call(
            "slice_from_parts",
            vec![jsast::num(4.0), jsast::num(0.0)],
        )))],
    );
    // Negative 1: local bound to sfp(4, 0) has in-place `$o` mutation -> MUST fail closed!
    let fn_mut = jsast::function(
        "fn_mut",
        vec![],
        vec![
            Stmt::Let(
                "s".into(),
                Some(rt_call("sfp", vec![jsast::num(4.0), jsast::num(0.0)])),
            ),
            Stmt::ExprStmt(Expr::Assign(
                AssignTarget::member(jsast::id("s"), "$o"),
                Box::new(jsast::num(1.0)),
            )),
            Stmt::Return(Some(jsast::id("s"))),
        ],
    );
    // Negative 2: non-zero length -> MUST NOT hoist!
    let fn_nonzero = jsast::function(
        "fn_nonzero",
        vec![],
        vec![Stmt::Return(Some(rt_call(
            "sfp",
            vec![jsast::num(4.0), jsast::num(2.0)],
        )))],
    );

    let mut table = BTreeMap::new();
    let mut defined = BTreeSet::new();
    let mut live = BTreeSet::new();
    let mut lowered = Vec::new();
    let opts = Opts::default().with_optimized();
    for (name, decl) in [
        ("fn_a", fn_a.clone()),
        ("fn_b", fn_b),
        ("fn_mut", fn_mut),
        ("fn_nonzero", fn_nonzero),
    ] {
        let jn = JsName::new(name.to_owned());
        let mut item = make_link_item(name, ItemKind::Fn, "");
        item.refs = super::super::compile::refs_of(&decl, &jn);
        table.insert(jn.clone(), item);
        defined.insert(jn.clone());
        live.insert(jn);
        lowered.push(make_lowered_row(name, decl));
    }

    // Prescan must retain functions with `__rt.sfp(4, 0)` / `__rt.slice_from_parts(4, 0)`.
    let refs_a = super::super::compile::refs_of(&fn_a, &JsName::new("fn_a".to_owned()));
    assert!(
        super::item_may_be_rewritten_by_hoist_consts(
            &JsName::new("fn_a".to_owned()),
            &fn_a,
            &refs_a,
            false,
            &table,
            &opts,
            false,
        ),
        "prescan_item_for_hoist_consts MUST retain items containing __rt.sfp(4, 0)"
    );

    let added = super::run(
        &mut table,
        &mut lowered,
        &mut defined,
        &mut live,
        &opts,
        false,
    );
    assert!(
        added,
        "hoisting empty slices must synthesize a module const"
    );

    let empty_consts: Vec<(&JsName, &LinkItem)> = table
        .iter()
        .filter(|(n, it)| {
            n.as_str().starts_with("$hc_") && it.js.contains("slice_from_parts(4, 0)")
        })
        .collect();
    assert_eq!(
        empty_consts.len(),
        1,
        "sfp(4, 0) and slice_from_parts(4, 0) must deduplicate into ONE module const: {empty_consts:?}"
    );
    let hoisted_name = empty_consts[0].0.as_str();

    let js_of = |name: &str| {
        let row = lowered
            .iter()
            .find(|(n, _, _, _)| n.as_str() == name)
            .and_then(|(_, r, _, _)| r.as_ref().ok())
            .expect(name);
        jsast::stmt_to_string(&row.decl)
    };
    assert!(
        js_of("fn_a").contains(&format!("return {hoisted_name};"))
            && js_of("fn_b").contains(&format!("return {hoisted_name};")),
        "both fn_a and fn_b must reference the deduplicated empty slice const {hoisted_name}"
    );
    assert!(
        js_of("fn_mut").contains("__rt.sfp(4, 0)"),
        "local slice with in-place $o mutation MUST fail closed:\n{}",
        js_of("fn_mut")
    );
    assert!(
        js_of("fn_nonzero").contains("__rt.sfp(4, 2)"),
        "non-zero length slice MUST NOT hoist:\n{}",
        js_of("fn_nonzero")
    );
}

#[test]
fn hoist_consts_fast_skip_with_cached_ast_handles_shadowing_and_slice_pool_mutated_rows() {
    use std::sync::Arc;

    use crate::link::compile::phase_c_cache::CachedRetainedAst;
    use crate::link::compile::{Decl, LoweredBody, LoweredRow, PhaseCRow};
    use crate::opt::OptStats;

    let u8_prefix = crate::lower::js::constant::U8_MEMORY_SLOT_PREFIX;
    let slice_clean = format!("{u8_prefix}00000000000000b1");
    let slice_shadowed = format!("{u8_prefix}00000000000000b2");
    let arr_clean = "STATIC_CLEAN_ARR$h1";
    let arr_shadowed = "STATIC_SHADOW_ARR$h2";

    let build_decls = || {
        let d_slice_clean = jsast::const_(
            &slice_clean,
            jsast::array((1..=8).map(|n| Expr::Num(f64::from(n))).collect()),
        );
        let d_slice_shadowed = jsast::const_(
            &slice_shadowed,
            jsast::array((10..=17).map(|n| Expr::Num(f64::from(n))).collect()),
        );
        let d_arr_clean = jsast::const_(
            arr_clean,
            jsast::array((0..12).map(|n| Expr::Num(f64::from(n))).collect()),
        );
        let d_arr_shadowed = jsast::const_(
            arr_shadowed,
            jsast::array((20..32).map(|n| Expr::Num(f64::from(n))).collect()),
        );
        // Consumer uses both slice consts in slice-object form and reads both static arrays.
        let d_consumer = jsast::function(
            "consumer$h1",
            vec!["i".to_owned()],
            vec![Stmt::Return(Some(jsast::array(vec![
                jsast::object(vec![
                    ("$b".to_owned(), jsast::id(&slice_clean)),
                    ("$o".to_owned(), Expr::Num(0.0)),
                    ("$l".to_owned(), Expr::Num(8.0)),
                ]),
                jsast::object(vec![
                    ("$b".to_owned(), jsast::id(&slice_shadowed)),
                    ("$o".to_owned(), Expr::Num(0.0)),
                    ("$l".to_owned(), Expr::Num(8.0)),
                ]),
                Expr::Index(Box::new(jsast::id(arr_clean)), Box::new(jsast::id("i"))),
                Expr::Index(Box::new(jsast::id(arr_shadowed)), Box::new(jsast::id("i"))),
            ])))],
        );
        // Shadower has ZERO free references to `slice_shadowed` or `arr_shadowed` (so `item.refs`
        // does NOT contain either!), yet lexically binds `let $msb$h...` and a param matching
        // `arr_shadowed` — the cached `bound_idents` check MUST catch both and fail closed!
        let d_shadower = jsast::function(
            "shadower$h2",
            vec![arr_shadowed.to_owned()],
            vec![
                Stmt::Let(slice_shadowed.clone(), Some(Expr::Num(0.0))),
                Stmt::Return(Some(Expr::Binary(
                    jsast::BinOp::Add,
                    Box::new(jsast::id(&slice_shadowed)),
                    Box::new(jsast::id(arr_shadowed)),
                ))),
            ],
        );
        // Untouched unrelated function with no refs and no matching bound idents: stays CoW-shared!
        let d_untouched = jsast::function(
            "untouched$h3",
            vec!["x".to_owned()],
            vec![Stmt::Return(Some(Expr::Binary(
                jsast::BinOp::Add,
                Box::new(jsast::id("x")),
                Box::new(Expr::Num(1.0)),
            )))],
        );
        vec![
            (slice_clean.clone(), ItemKind::Const, d_slice_clean),
            (slice_shadowed.clone(), ItemKind::Const, d_slice_shadowed),
            (arr_clean.to_owned(), ItemKind::Static, d_arr_clean),
            (arr_shadowed.to_owned(), ItemKind::Static, d_arr_shadowed),
            ("consumer$h1".to_owned(), ItemKind::Fn, d_consumer),
            ("shadower$h2".to_owned(), ItemKind::Fn, d_shadower),
            ("untouched$h3".to_owned(), ItemKind::Fn, d_untouched),
        ]
    };

    let run = |use_cached_ast: bool| {
        let decls = build_decls();
        let mut table = BTreeMap::new();
        let mut defined = BTreeSet::new();
        let mut live = BTreeSet::new();
        let mut rows: Vec<PhaseCRow<()>> = Vec::new();
        let mut untouched_arc: Option<Arc<Stmt>> = None;
        for (name, kind, stmt) in decls {
            let js_name = JsName::new(name.clone());
            let refs = crate::link::compile::refs_of(&stmt, &js_name);
            table.insert(js_name.clone(), make_link_item(&name, kind, ""));
            defined.insert(js_name.clone());
            live.insert(js_name.clone());
            let decl = if use_cached_ast {
                let arc = Arc::new(stmt);
                if name == "untouched$h3" {
                    untouched_arc = Some(Arc::clone(&arc));
                }
                let cached = Arc::new(CachedRetainedAst::build(arc, true, true, true));
                Decl::from_cached_arc(cached, true)
            } else {
                Decl::from_stmt(stmt, true)
            };
            rows.push(PhaseCRow::Retained(Box::new(LoweredRow {
                name: js_name,
                result: Ok(LoweredBody {
                    decl,
                    refs,
                    names: Vec::new(),
                    loc: None,
                    dts: None,
                    zombies: Vec::new(),
                    js_alloc_origins: Vec::new(),
                    bigints: BTreeSet::new(),
                    hoisted_consts: BTreeMap::new(),
                }),
                stats: OptStats::default(),
                alloc: None,
            })));
        }
        let opts = Opts::for_profile(mires_object::opts::Profile::ReleaseSpeed);
        let skipped = super::HoistSkippedSummary::default();
        let changed = super::run_sparse(
            &mut table,
            &mut rows,
            &skipped,
            &mut defined,
            &mut live,
            &opts,
            false,
        );
        let rendered: BTreeMap<String, (String, BTreeSet<JsName>)> = rows
            .iter()
            .filter_map(|r| match r {
                PhaseCRow::Retained(row) => {
                    let b = row.result.as_ref().ok()?;
                    Some((
                        row.name.as_str().to_owned(),
                        (jsast::stmt_to_string(b.decl.as_stmt()), b.refs.clone()),
                    ))
                }
                _ => None,
            })
            .collect();
        let untouched_cow_preserved = untouched_arc.is_some_and(|orig| {
            rows.iter().any(|r| match r {
                PhaseCRow::Retained(row) if row.name.as_str() == "untouched$h3" => row
                    .result
                    .as_ref()
                    .ok()
                    .is_some_and(|b| Arc::ptr_eq(b.decl.as_stmt_arc(), &orig)),
                _ => false,
            })
        });
        (
            changed,
            table,
            defined,
            live,
            rendered,
            untouched_cow_preserved,
        )
    };

    let (ch_plain, tbl_plain, def_plain, live_plain, js_plain, _) = run(false);
    let (ch_cached, tbl_cached, def_cached, live_cached, js_cached, cow_preserved) = run(true);

    assert_eq!(ch_plain, ch_cached);
    assert_eq!(def_plain, def_cached);
    assert_eq!(live_plain, live_cached);
    assert_eq!(js_plain, js_cached);
    assert_eq!(
        tbl_plain.keys().collect::<Vec<_>>(),
        tbl_cached.keys().collect::<Vec<_>>()
    );
    for (k, v) in &tbl_plain {
        assert_eq!(v.js, tbl_cached[k].js, "table mismatch for {k}");
    }
    assert!(
        cow_preserved,
        "untouched row with zero candidate refs/bindings must stay zero-clone CoW Arc"
    );
    // Clean candidates upgraded, while lexically-shadowed candidates were blocked!
    assert!(
        js_cached[&slice_clean].0.contains("Uint8Array"),
        "clean slice const must upgrade: {}",
        js_cached[&slice_clean].0
    );
    assert!(
        !js_cached[&slice_shadowed].0.contains("Uint8Array"),
        "lexically shadowed slice const must NOT upgrade even when shadower has empty free refs: {}",
        js_cached[&slice_shadowed].0
    );
    assert!(
        js_cached[arr_clean].0.contains("Uint8Array"),
        "clean static array must upgrade: {}",
        js_cached[arr_clean].0
    );
    assert!(
        !js_cached[arr_shadowed].0.contains("Uint8Array"),
        "lexically shadowed static array must NOT upgrade even when shadower has empty free refs: {}",
        js_cached[arr_shadowed].0
    );
}

#[test]
fn hoist_consts_cached_scan_bit_exact_with_tag_encode_pass2_and_ta_guards() {
    use crate::link::compile::phase_c_cache::CachedRetainedAst;
    use crate::link::compile::{Decl, LoweredBody, LoweredRow, PhaseCRow};
    use std::sync::Arc;

    let loc_expr = || {
        jsast::object(vec![
            ("filename".to_owned(), Expr::Str("src/parser.rs".to_owned())),
            ("line".to_owned(), Expr::Num(99.0)),
            ("col".to_owned(), Expr::Num(3.0)),
        ])
    };
    let unreachable_throw = || {
        Stmt::Throw(jsast::call(
            jsast::member(jsast::id("__rt"), "abort_error"),
            vec![jsast::new(
                jsast::id("Error"),
                vec![Expr::Str("mires: entered unreachable code".to_owned())],
            )],
        ))
    };

    let build_decls = || {
        // 1. Enum-tag-encoded function WITHOUT PureFactory (tests reusing initial_asts.hoist_scan
        //    in collect_pass2_counts even after encode_internal_tags clears Decl::cached!), plus
        //    an unhoisted 2-elem numeric array `[10, 20][i]` and Location + unreachable throw.
        let fn_tag_and_loc = jsast::function(
            "tag_and_loc$h1",
            vec!["s".to_owned(), "i".to_owned()],
            vec![
                Stmt::Let(
                    "v".to_owned(),
                    Some(jsast::object(vec![(
                        "TAG".to_owned(),
                        Expr::Str("TokIdent".to_owned()),
                    )])),
                ),
                Stmt::Switch(
                    Expr::Member(Box::new(jsast::id("s")), "TAG".to_owned()),
                    vec![
                        SwitchCase::single(
                            Expr::Str("TokIdent".to_owned()),
                            vec![Stmt::Return(Some(jsast::call(
                                jsast::id("report"),
                                vec![
                                    loc_expr(),
                                    Expr::Index(
                                        Box::new(jsast::array(vec![
                                            Expr::Num(10.0),
                                            Expr::Num(20.0),
                                        ])),
                                        Box::new(jsast::id("i")),
                                    ),
                                ],
                            )))],
                        ),
                        SwitchCase::single(
                            Expr::Str("TokNum".to_owned()),
                            vec![unreachable_throw()],
                        ),
                    ],
                ),
                Stmt::Return(Some(jsast::id("v"))),
            ],
        );

        // 2. Enum-tag-encoded function WITH PureFactory `() => ({ TAG: "TokNum" })` (must
        //    invalidate pass2_scan after encode_internal_tags so hoisted factory gets integer TAG!).
        let fn_tag_factory = jsast::function(
            "tag_factory$h2",
            vec!["c".to_owned()],
            vec![
                Stmt::If(jsast::id("c"), vec![unreachable_throw()], None),
                Stmt::Return(Some(jsast::call(
                    jsast::id("make_with"),
                    vec![
                        loc_expr(),
                        Expr::Arrow(
                            Vec::new(),
                            ArrowBody::Expr(Box::new(jsast::object(vec![(
                                "TAG".to_owned(),
                                Expr::Str("TokNum".to_owned()),
                            )]))),
                        ),
                    ],
                ))),
            ],
        );

        // 3. Readonly TypedArray LUT + guarded reader + unguarded reader.
        let lut_const = jsast::const_(
            "LUT_TA$h3",
            jsast::new(
                jsast::id("Uint8Array"),
                vec![jsast::array(
                    (0..16).map(|n| Expr::Num(f64::from(n))).collect(),
                )],
            ),
        );
        let ta_guard_expr = {
            let b = || jsast::id("LUT_TA$h3");
            let cond = jsast::binary(
                BinOp::And,
                jsast::binary(
                    BinOp::And,
                    jsast::binary(
                        BinOp::And,
                        jsast::method_call(jsast::id("ArrayBuffer"), "isView", vec![b()]),
                        jsast::binary(
                            BinOp::StrictEq,
                            jsast::member(b(), "constructor"),
                            jsast::id("Uint8Array"),
                        ),
                    ),
                    jsast::binary(
                        BinOp::StrictEq,
                        Expr::Unary(UnOp::TypeOf, Box::new(Expr::Num(0.0))),
                        Expr::Str("number".to_owned()),
                    ),
                ),
                jsast::binary(BinOp::Le, Expr::Num(16.0), jsast::member(b(), "length")),
            );
            let then_e = Expr::Cond(
                Box::new(jsast::binary(
                    BinOp::StrictEq,
                    jsast::member(b(), "length"),
                    Expr::Num(16.0),
                )),
                Box::new(b()),
                Box::new(jsast::call(
                    jsast::member(b(), "subarray"),
                    vec![Expr::Num(0.0), Expr::Num(16.0)],
                )),
            );
            let fb = jsast::call(
                jsast::member(jsast::id("__rt"), "array_ref"),
                vec![
                    jsast::object(vec![
                        ("$b".to_owned(), b()),
                        ("$o".to_owned(), Expr::Num(0.0)),
                        ("$w".to_owned(), Expr::Num(16.0)),
                    ]),
                    Expr::Num(16.0),
                    Expr::Num(1.0),
                ],
            );
            Expr::Cond(Box::new(cond), Box::new(then_e), Box::new(fb))
        };
        let fn_ta_guarded = jsast::function(
            "ta_guarded$h4",
            vec!["i".to_owned()],
            vec![Stmt::Return(Some(Expr::Index(
                Box::new(ta_guard_expr),
                Box::new(jsast::id("i")),
            )))],
        );
        let fn_ta_plain = jsast::function(
            "ta_plain$h5",
            vec!["i".to_owned()],
            vec![Stmt::Return(Some(Expr::Index(
                Box::new(jsast::id("LUT_TA$h3")),
                Box::new(jsast::id("i")),
            )))],
        );

        vec![
            ("tag_and_loc$h1".to_owned(), ItemKind::Fn, fn_tag_and_loc),
            ("tag_factory$h2".to_owned(), ItemKind::Fn, fn_tag_factory),
            ("LUT_TA$h3".to_owned(), ItemKind::Const, lut_const),
            ("ta_guarded$h4".to_owned(), ItemKind::Fn, fn_ta_guarded),
            ("ta_plain$h5".to_owned(), ItemKind::Fn, fn_ta_plain),
        ]
    };

    let run = |use_cached_ast: bool| {
        let decls = build_decls();
        let mut table = BTreeMap::new();
        let mut defined = BTreeSet::new();
        let mut live = BTreeSet::new();
        let mut rows: Vec<PhaseCRow<()>> = Vec::new();
        let mut ta_plain_arc: Option<Arc<Stmt>> = None;
        for (name, kind, stmt) in decls {
            let js_name = JsName::new(name.clone());
            let refs = crate::link::compile::refs_of(&stmt, &js_name);
            table.insert(js_name.clone(), make_link_item(&name, kind, ""));
            defined.insert(js_name.clone());
            live.insert(js_name.clone());
            let decl = if use_cached_ast {
                let arc = Arc::new(stmt);
                if name == "ta_plain$h5" {
                    ta_plain_arc = Some(Arc::clone(&arc));
                }
                let cached = Arc::new(CachedRetainedAst::build(arc, true, true, true));
                Decl::from_cached_arc(cached, true)
            } else {
                Decl::from_stmt(stmt, true)
            };
            rows.push(PhaseCRow::Retained(Box::new(LoweredRow {
                name: js_name,
                result: Ok(LoweredBody {
                    decl,
                    refs,
                    names: Vec::new(),
                    loc: None,
                    dts: None,
                    zombies: Vec::new(),
                    js_alloc_origins: Vec::new(),
                    bigints: BTreeSet::new(),
                    hoisted_consts: BTreeMap::new(),
                }),
                stats: OptStats::default(),
                alloc: None,
            })));
        }
        let opts = Opts::for_profile(mires_object::opts::Profile::ReleaseSpeed);
        let skipped = super::HoistSkippedSummary::default();
        let changed = super::run_sparse(
            &mut table,
            &mut rows,
            &skipped,
            &mut defined,
            &mut live,
            &opts,
            false,
        );
        let rendered: BTreeMap<String, (String, BTreeSet<JsName>)> = rows
            .iter()
            .filter_map(|r| match r {
                PhaseCRow::Retained(row) => {
                    let b = row.result.as_ref().ok()?;
                    Some((
                        row.name.as_str().to_owned(),
                        (jsast::stmt_to_string(b.decl.as_stmt()), b.refs.clone()),
                    ))
                }
                _ => None,
            })
            .collect();
        let plain_cow_preserved = ta_plain_arc.is_some_and(|orig| {
            rows.iter().any(|r| match r {
                PhaseCRow::Retained(row) if row.name.as_str() == "ta_plain$h5" => row
                    .result
                    .as_ref()
                    .ok()
                    .is_some_and(|b| Arc::ptr_eq(b.decl.as_stmt_arc(), &orig)),
                _ => false,
            })
        });
        (changed, table, defined, live, rendered, plain_cow_preserved)
    };

    let (ch_plain, tbl_plain, def_plain, live_plain, js_plain, _) = run(false);
    let (ch_cached, tbl_cached, def_cached, live_cached, js_cached, plain_cow_preserved) =
        run(true);

    assert_eq!(ch_plain, ch_cached);
    assert_eq!(def_plain, def_cached);
    assert_eq!(live_plain, live_cached);
    assert_eq!(js_plain, js_cached);
    assert_eq!(
        tbl_plain.keys().collect::<Vec<_>>(),
        tbl_cached.keys().collect::<Vec<_>>()
    );
    for (k, v) in &tbl_plain {
        assert_eq!(v.js, tbl_cached[k].js, "table mismatch for {k}");
    }
    assert!(
        plain_cow_preserved,
        "ta_plain$h5 with no TA guards must stay zero-clone CoW Arc"
    );
    // Verify the hoisted PureFactory received integer-encoded TAG (not stale string "TokNum")!
    let all_tbl_js: Vec<&str> = tbl_cached.values().map(|it| it.js.as_str()).collect();
    assert!(
        tbl_cached
            .values()
            .any(|it| it.js.contains("TAG: 1") || it.js.contains("TAG:1")),
        "hoisted PureFactory must reflect integer-encoded TAG after pass2 invalidation; table={all_tbl_js:?}"
    );
    assert!(
        !tbl_cached.values().any(|it| it.js.contains("TokNum")),
        "stale string tag TokNum must not remain in hoisted consts; table={all_tbl_js:?}"
    );
    // Verify ArrayBuffer.isView guard was folded in ta_guarded$h4!
    assert!(
        !js_cached["ta_guarded$h4"].0.contains("ArrayBuffer.isView"),
        "known TypedArray guard must fold cleanly: {}",
        js_cached["ta_guarded$h4"].0
    );
}

#[test]
fn collect_boundary_exclusions_cached_hits_and_matches_uncached() {
    use crate::fast_hash::LookupSet;
    use crate::item::{ItemMap, LinkJir};
    use crate::jir::origin::OriginTable;
    use crate::jir::semantic::{
        AbiSignature, BasicBlock, BodySemantic, Local, LocalRole, Signature, Terminator,
    };
    use crate::jir::types::{
        AdtKind, EnumMeta, EnumTagLayout, FieldDescriptor, FieldKey, IntWidth, JsFacts,
        LayoutFacts, NominalAbi, PinnedBoundary, StructMeta, TypeDescriptor, TypeId, TypeKind,
        VariantDescriptor,
    };
    use crate::jir::{Body, DefinitionId, FnBody, Interns, ItemId};
    use crate::link::compile::phase_c_cache::PhaseCAnalysesMemCache;
    use mires_object::index_vec::IndexVec;
    use std::sync::Arc;

    let build_interns = |extra_field: Option<&str>| -> Arc<Interns> {
        let mut interns = Interns::default();
        let u32_ty = TypeId(1);
        let st_ty = TypeId(2);
        let en_ty = TypeId(3);
        interns.intern_type(TypeDescriptor {
            id: u32_ty,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts::plain(u32_ty),
        });
        let f_main = interns.intern_str("pinned_field");
        let mut st_fields = vec![FieldDescriptor {
            key: FieldKey::Name(f_main),
            ty: u32_ty,
            offset: 0,
        }];
        if let Some(extra) = extra_field {
            let f_extra = interns.intern_str(extra);
            st_fields.push(FieldDescriptor {
                key: FieldKey::Name(f_extra),
                ty: u32_ty,
                offset: 4,
            });
        }
        let st_name = interns.intern_str("PinnedStruct");
        interns.intern_type(TypeDescriptor {
            id: st_ty,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 10,
                },
                args: Vec::new(),
                abi: NominalAbi::C,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Struct {
                    name: st_name,
                    fields: IndexVec::from(st_fields),
                    meta: StructMeta::default(),
                },
            },
            layout: LayoutFacts::sized(8, std::num::NonZeroU64::new(4).unwrap()),
            js: JsFacts::plain(st_ty),
        });
        let v_ok = interns.intern_str("ExportedVar");
        interns.intern_type(TypeDescriptor {
            id: en_ty,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 11,
                },
                args: Vec::new(),
                abi: NominalAbi::Rust,
                boundary: PinnedBoundary::None,
                kind: AdtKind::Enum {
                    variants: IndexVec::from(vec![VariantDescriptor {
                        name: v_ok,
                        fields: IndexVec::new(),
                        logical_discr: 0,
                    }]),
                    tag_layout: EnumTagLayout::Direct(IntWidth::W8),
                    result_ok_variant: None,
                    tag_key: None,
                    meta: EnumMeta::default(),
                },
            },
            layout: LayoutFacts::sized(1, std::num::NonZeroU64::new(1).unwrap()),
            js: JsFacts::plain(en_ty),
        });
        let _ = interns.intern_str("demo::exp_fn");
        Arc::new(interns)
    };

    let make_table = |interns: Arc<Interns>| -> (BTreeMap<JsName, LinkItem>, BTreeSet<JsName>) {
        let fn_name = JsName::new("exp_fn".to_owned());
        let item_id = ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 1,
            },
            instantiation: 1,
        };
        let body = Body::Function(FnBody {
            item: item_id,
            locals: IndexVec::from(vec![Local {
                role: LocalRole::Return,
                ty: TypeId(3),
            }]),
            blocks: IndexVec::from(vec![BasicBlock {
                cleanup: false,
                statements: Vec::new(),
                terminator: Terminator::Return,
            }]),
            semantic: BodySemantic::Ordinary,
            signature: Signature {
                arguments: Vec::new(),
                result: TypeId(3),
                abi: AbiSignature::default(),
            },
        });
        let item = LinkItem {
            name: fn_name.clone(),
            kind: ItemKind::Fn,
            js: String::new(),
            refs: BTreeSet::new(),
            zombies: Vec::new(),
            linkage: Linkage::exported(fn_name.clone()),
            debug_path: "demo::exp_fn".to_owned(),
            crate_name: "demo".to_owned(),
            map: ItemMap::default(),
            dts: None,
            optimization: Default::default(),
            allocator_provider: mires_object::item::AllocatorProvider::Unknown,
            synthesized: None,
            jir: LinkJir::from_decoded(
                mires_object::jir::summary::ItemSummary::synthetic_available(
                    fn_name.clone(),
                    Some(item_id),
                ),
                body,
                OriginTable::empty(mires_object::jir::StrId(0)),
                interns,
            ),
        };
        let mut table = BTreeMap::new();
        table.insert(fn_name.clone(), item);
        (table, BTreeSet::from([fn_name]))
    };

    let cache = PhaseCAnalysesMemCache::new();
    let lowered_ok = LookupSet::from_iter(["exp_fn"]);
    let lowered_dts = LookupSet::new();

    let interns_v1 = build_interns(None);
    let (table_v1, live) = make_table(Arc::clone(&interns_v1));
    let uncached_v1 =
        super::tag_encode::collect_boundary_exclusions(&table_v1, &lowered_ok, &lowered_dts, &live);
    let cached_miss_v1 = super::tag_encode::collect_boundary_exclusions_cached(
        &table_v1,
        &lowered_ok,
        &lowered_dts,
        &live,
        Some(&cache),
    );
    assert_eq!(uncached_v1, cached_miss_v1);
    assert_eq!(cache.boundary_exclusions_stats().hits, 0);
    assert!(uncached_v1.0.contains("pinned_field"));
    assert!(uncached_v1.1.contains("ExportedVar"));

    let cached_hit_v1 = super::tag_encode::collect_boundary_exclusions_cached(
        &table_v1,
        &lowered_ok,
        &lowered_dts,
        &live,
        Some(&cache),
    );
    assert_eq!(uncached_v1, cached_hit_v1);
    assert_eq!(cache.boundary_exclusions_stats().hits, 1);

    // Replacing `Interns` with a new `Arc<Interns>` must invalidate (ABA-safe via snapshot).
    let interns_v2 = build_interns(Some("extra_pinned"));
    let (table_v2, _) = make_table(interns_v2);
    let cached_v2 = super::tag_encode::collect_boundary_exclusions_cached(
        &table_v2,
        &lowered_ok,
        &lowered_dts,
        &live,
        Some(&cache),
    );
    assert!(cached_v2.0.contains("extra_pinned"));
    assert_eq!(cache.boundary_exclusions_stats().hits, 1);
}

#[test]
fn hoist_rewrites_cache_hits_bit_exact_and_demotes_verified_decl() {
    use crate::link::compile::phase_c_cache::{CachedRetainedAst, PhaseCAnalysesMemCache};
    use crate::link::compile::{Decl, LoweredBody, LoweredRow, PhaseCRow};
    use crate::opt::OptStats;
    use std::sync::Arc;

    let unreachable_throw = || {
        Stmt::Throw(jsast::call(
            jsast::member(jsast::id("__rt"), "abort_error"),
            vec![jsast::new(
                jsast::id("Error"),
                vec![Expr::Str("mires: entered unreachable code".to_owned())],
            )],
        ))
    };
    let loc_expr = || {
        jsast::object(vec![
            ("filename".to_owned(), Expr::Str("src/demo.rs".to_owned())),
            ("line".to_owned(), Expr::Num(10.0)),
            ("col".to_owned(), Expr::Num(3.0)),
        ])
    };

    let build_decls = |edited_num: f64| -> Vec<(String, ItemKind, Stmt)> {
        // Function 1: rewritten by BOTH `encode_internal_tags` AND `rewrite_pass2_items` (loc +
        // unreachable throw). Unchanged between run 1 and run 2 -> MUST hit `hoist_rewrites`!
        let fn_unchanged = jsast::function(
            "unchanged_hoist$h1",
            vec!["x".to_owned()],
            vec![
                Stmt::If(jsast::id("x"), vec![unreachable_throw()], None),
                Stmt::Return(Some(jsast::object(vec![
                    ("TAG".to_owned(), Expr::Str("TokA".to_owned())),
                    ("loc".to_owned(), loc_expr()),
                ]))),
            ],
        );
        // Function 2: edited between run 1 and run 2 (`edited_num` changes), also triggers
        // `unreachable_throw` and `TokB` so shared hoisted consts remain live.
        let fn_edited = jsast::function(
            "edited_hoist$h2",
            vec!["y".to_owned()],
            vec![
                Stmt::If(jsast::id("y"), vec![unreachable_throw()], None),
                Stmt::Return(Some(jsast::object(vec![
                    ("TAG".to_owned(), Expr::Str("TokB".to_owned())),
                    ("loc".to_owned(), loc_expr()),
                    ("v".to_owned(), Expr::Num(edited_num)),
                ]))),
            ],
        );
        vec![
            ("unchanged_hoist$h1".to_owned(), ItemKind::Fn, fn_unchanged),
            ("edited_hoist$h2".to_owned(), ItemKind::Fn, fn_edited),
        ]
    };

    let run_once = |edited_num: f64, cache: Option<&PhaseCAnalysesMemCache>| {
        let decls = build_decls(edited_num);
        let mut table = BTreeMap::new();
        let mut defined = BTreeSet::new();
        let mut live = BTreeSet::new();
        let mut rows: Vec<PhaseCRow<()>> = Vec::new();
        for (name, kind, stmt) in decls {
            let js_name = JsName::new(name.clone());
            let refs = crate::link::compile::refs_of(&stmt, &js_name);
            table.insert(js_name.clone(), make_link_item(&name, kind, ""));
            defined.insert(js_name.clone());
            live.insert(js_name.clone());
            let cached = Arc::new(CachedRetainedAst::build(Arc::new(stmt), true, true, true));
            let decl = Decl::from_cached_arc(cached, true);
            rows.push(PhaseCRow::Retained(Box::new(LoweredRow {
                name: js_name,
                result: Ok(LoweredBody {
                    decl,
                    refs,
                    names: Vec::new(),
                    loc: None,
                    dts: None,
                    zombies: Vec::new(),
                    js_alloc_origins: Vec::new(),
                    bigints: BTreeSet::new(),
                    hoisted_consts: BTreeMap::new(),
                }),
                stats: OptStats::default(),
                alloc: None,
            })));
        }
        let opts = Opts::for_profile(mires_object::opts::Profile::ReleaseSpeed);
        let skipped = super::HoistSkippedSummary::default();
        let changed = super::run_sparse_cached(
            &mut table,
            &mut rows,
            &skipped,
            &mut defined,
            &mut live,
            &opts,
            false,
            cache,
        );
        let mut out_js = BTreeMap::new();
        let mut out_demoted = BTreeMap::new();
        let mut out_has_cached_hash = BTreeMap::new();
        for row in &rows {
            if let PhaseCRow::Retained(r) = row {
                let b = r.result.as_ref().expect("ok row");
                out_js.insert(
                    r.name.as_str().to_owned(),
                    (jsast::stmt_to_string(b.decl.as_stmt()), b.refs.clone()),
                );
                out_demoted.insert(
                    r.name.as_str().to_owned(),
                    matches!(b.decl, Decl::Unverified(_)),
                );
                out_has_cached_hash.insert(
                    r.name.as_str().to_owned(),
                    b.decl.cached_stmt_hash().is_some(),
                );
            }
        }
        (
            changed,
            table,
            defined,
            live,
            out_js,
            out_demoted,
            out_has_cached_hash,
        )
    };

    let cache = PhaseCAnalysesMemCache::new();
    // Run 1 (v1): cold cache populates `hoist_rewrites` for both `encode_internal_tags` and
    // `rewrite_pass2_items`.
    let (ch1, tbl1, def1, live1, js1, dem1, hash1) = run_once(1.0, Some(&cache));
    let (ch1_u, tbl1_u, def1_u, live1_u, js1_u, _, _) = run_once(1.0, None);
    assert_eq!(ch1, ch1_u);
    assert_eq!(def1, def1_u);
    assert_eq!(live1, live1_u);
    assert_eq!(js1, js1_u);
    assert_eq!(
        tbl1.keys().collect::<Vec<_>>(),
        tbl1_u.keys().collect::<Vec<_>>()
    );
    for (k, v) in &tbl1 {
        assert_eq!(v.js, tbl1_u[k].js, "table mismatch on v1 for {k}");
    }
    assert!(dem1["unchanged_hoist$h1"]);
    assert!(hash1["unchanged_hoist$h1"]);
    let hits_after_cold = cache.hoist_rewrites_stats().hits;
    assert_eq!(hits_after_cold, 0);

    // Run 2 (v2, 1-fn edit to `edited_hoist$h2`): `unchanged_hoist$h1` MUST hit `hoist_rewrites`
    // in both tag-encoding and pass2 rewriting, produce bit-exact output vs uncached v2, keep
    // `cached_stmt_hash()`, and demote `Decl::Verified -> Unverified` cleanly!
    let (ch2, tbl2, def2, live2, js2, dem2, hash2) = run_once(2.0, Some(&cache));
    let (ch2_u, tbl2_u, def2_u, live2_u, js2_u, _, _) = run_once(2.0, None);
    assert_eq!(ch2, ch2_u);
    assert_eq!(def2, def2_u);
    assert_eq!(live2, live2_u);
    assert_eq!(js2, js2_u);
    for (k, v) in &tbl2 {
        assert_eq!(v.js, tbl2_u[k].js, "table mismatch on v2 for {k}");
    }
    assert!(
        cache.hoist_rewrites_stats().hits >= 2,
        "unchanged row must hit hoist_rewrites across tag_encode + pass2 (hits={})",
        cache.hoist_rewrites_stats().hits
    );
    assert!(
        dem2["unchanged_hoist$h1"],
        "cached hoist rewrite hit MUST demote Decl::Verified -> Unverified"
    );
    assert!(
        hash2["unchanged_hoist$h1"],
        "cached hoist rewrite hit MUST preserve CachedRetainedAst stmt_hash for downstream Stage 6"
    );
}
