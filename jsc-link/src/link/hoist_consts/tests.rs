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
        let refs = super::super::lane::refs_of(&decl, &js_name);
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
    let opts = Opts::from_link(crate::opts::LinkOpts {
        optimizer: crate::opts::OptimizerConfig::on(),
        ..crate::opts::LinkOpts::default()
    });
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
        jsast::Style::Compact,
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
    let loc = Expr::Object(vec![
        ("filename".to_owned(), Expr::Str("lib.rs".to_owned())),
        ("line".to_owned(), Expr::Num(42.0)),
        ("col".to_owned(), Expr::Num(7.0)),
    ]);
    let unreachable_throw = || {
        Stmt::Throw(jsast::call(
            jsast::member(jsast::id("__rt"), "abort_error"),
            vec![jsast::new(
                jsast::id("Error"),
                vec![Expr::Str(
                    "rustc_codegen_js: entered unreachable code".to_owned(),
                )],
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
    let opts = Opts::from_link(crate::opts::LinkOpts {
        optimizer: crate::opts::OptimizerConfig::on(),
        ecma_target: EcmaTarget::Es2018,
        ..crate::opts::LinkOpts::default()
    });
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
        jsast::Style::Compact,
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
    let off_opts = Opts::from_link(crate::opts::LinkOpts {
        optimizer: crate::opts::OptimizerConfig::default(),
        ..crate::opts::LinkOpts::default()
    });
    let (off_table, _, _, _, off_added) = test_run(off_opts, vec![("demo", fn_stmt)]);
    assert!(!off_added);
    assert!(off_table.is_empty());
}

#[test]
fn hoists_capture_free_zero_factory_arrows_to_module_const() {
    let zero_factory = Expr::Arrow(
        Vec::new(),
        ArrowBody::Expr(Box::new(Expr::Object(vec![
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
    let opts = Opts::from_link(crate::opts::LinkOpts {
        optimizer: crate::opts::OptimizerConfig::on(),
        ..crate::opts::LinkOpts::default()
    });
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

    let off_opts = Opts::from_link(crate::opts::LinkOpts {
        optimizer: crate::opts::OptimizerConfig::default(),
        ..crate::opts::LinkOpts::default()
    });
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
        vec![Stmt::Return(Some(Expr::Object(vec![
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
        let refs = super::super::lane::refs_of(&decl, &js_name);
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
            order: None,
            map: item_map(Vec::new()),
            dts: None,
            optimization: Default::default(),
            allocator_provider: Default::default(),
            jir: Default::default(),
        },
    );

    let opts = Opts::from_link(crate::opts::LinkOpts {
        optimizer: crate::opts::OptimizerConfig::on(),
        ecma_target: EcmaTarget::Es2018,
        ..crate::opts::LinkOpts::default()
    });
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
                Some(Expr::Object(vec![(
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
    let refs = super::super::lane::refs_of(&fn_a, &js_name);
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
            order: None,
            map: item_map(Vec::new()),
            dts: None,
            optimization: Default::default(),
            allocator_provider: Default::default(),
            jir: Default::default(),
        },
    );

    let opts = Opts::from_link(crate::opts::LinkOpts {
        optimizer: crate::opts::OptimizerConfig::on(),
        ..crate::opts::LinkOpts::default()
    });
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

    let off_opts = Opts::from_link(crate::opts::LinkOpts {
        optimizer: crate::opts::OptimizerConfig::default(),
        ..crate::opts::LinkOpts::default()
    });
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
    use rcgjs_object::index_vec::IndexVec;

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
            int: None,
            is_indirect: size == 0,
            needs_clone: false,
            crosses_transparent_union: false,
            transparent: None,
            peeled: id,
            unsized_tail: None,
            enum_repr: None,
            pointer_form: None,
            byte_element: false,
            fields: Vec::new(),
        },
    };
    interns.intern_type(mk_desc(unit_ty, TypeKind::Tuple(Vec::new()), 0));
    let mut u64_desc = mk_desc(
        u64_ty,
        TypeKind::Integer {
            signed: false,
            width: rcgjs_object::jir::types::IntWidth::W64,
        },
        8,
    );
    u64_desc.js.int = Some(IntFacts {
        signed: false,
        width: rcgjs_object::jir::types::IntWidth::W64,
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
            kind: rcgjs_object::jir::types::AdtKind::Struct {
                name: extern_struct_key,
                fields: vec![FieldDescriptor {
                    key: FieldKey::Name(ts_key),
                    ty: u64_ty,
                    offset: 0,
                }],
            },
            meta: rcgjs_object::jir::types::AdtMeta::default(),
        },
        8,
    ));
    let mut enum_desc = mk_desc(
        enum_ty,
        TypeKind::Adt {
            def: def_of(11),
            args: Vec::new(),
            kind: rcgjs_object::jir::types::AdtKind::Enum {
                variants: vec![
                    VariantDescriptor {
                        name: go_key,
                        fields: Vec::new(),
                        logical_discr: 0,
                    },
                    VariantDescriptor {
                        name: stop_key,
                        fields: Vec::new(),
                        logical_discr: 1,
                    },
                ],
                tag_layout: rcgjs_object::jir::types::EnumTagLayout::Direct(
                    rcgjs_object::jir::types::IntWidth::W8,
                ),
                result_ok_variant: None,
                tag_key: None,
            },
            meta: rcgjs_object::jir::types::AdtMeta::default(),
        },
        1,
    );
    enum_desc.js.enum_repr = Some(rcgjs_object::jir::types::WireEnumRepr::Tag { fieldless: true });
    interns.intern_type(enum_desc);
    interns.intern_type(mk_desc(
        cb_struct_ty,
        TypeKind::Adt {
            def: def_of(12),
            args: Vec::new(),
            kind: rcgjs_object::jir::types::AdtKind::Struct {
                name: cb_struct_key,
                fields: vec![FieldDescriptor {
                    key: FieldKey::Name(cb_ts_key),
                    ty: u64_ty,
                    offset: 0,
                }],
            },
            meta: rcgjs_object::jir::types::AdtMeta::default(),
        },
        8,
    ));
    interns.intern_type(mk_desc(
        cb_enum_ty,
        TypeKind::Adt {
            def: def_of(13),
            args: Vec::new(),
            kind: rcgjs_object::jir::types::AdtKind::Enum {
                variants: vec![VariantDescriptor {
                    name: cb_done_key,
                    fields: Vec::new(),
                    logical_discr: 0,
                }],
                tag_layout: rcgjs_object::jir::types::EnumTagLayout::Direct(
                    rcgjs_object::jir::types::IntWidth::W8,
                ),
                result_ok_variant: None,
                tag_key: None,
            },
            meta: rcgjs_object::jir::types::AdtMeta::default(),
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
    let host_section = interns.intern_str("rcgjs.host.callback0");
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
            rcgjs_object::jir::summary::ItemSummary::synthetic_available(
                name.clone(),
                Some(body.item()),
            ),
            body,
            rcgjs_object::jir::origin::OriginTable::empty(rcgjs_object::jir::interns::StrId(0)),
            std::sync::Arc::new(interns.clone()),
            rcgjs_object::opts::StrRepr::Bytes,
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
                order: None,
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
        vec![Stmt::Return(Some(Expr::Object(vec![
            ("foo".to_owned(), Expr::BigInt("42".to_owned())),
            ("bar".to_owned(), Expr::BigInt("42".to_owned())),
        ])))],
    );
    let (_, lowered, _, _, _) = test_run(
        Opts::from_link(crate::opts::LinkOpts {
            optimizer: crate::opts::OptimizerConfig::on(),
            ecma_target: EcmaTarget::Es2018,
            ..crate::opts::LinkOpts::default()
        }),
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
        vec![Stmt::Return(Some(Expr::Object(vec![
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
        Opts::from_link(crate::opts::LinkOpts {
            optimizer: crate::opts::OptimizerConfig::on(),
            ecma_target: EcmaTarget::Es2018,
            ..crate::opts::LinkOpts::default()
        }),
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
        Expr::Object(vec![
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
        Opts::from_link(crate::opts::LinkOpts {
            optimizer: crate::opts::OptimizerConfig::on(),
            ..crate::opts::LinkOpts::default()
        }),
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

    let speed_opts = Opts::from_link(crate::opts::LinkOpts {
        optimizer: crate::opts::OptimizerConfig::on(),
        profile: Some(crate::opts::Profile::ReleaseSpeed),
        ..crate::opts::LinkOpts::default()
    });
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

    let speed_opts = Opts::from_link(crate::opts::LinkOpts {
        optimizer: crate::opts::OptimizerConfig::on(),
        profile: Some(crate::opts::Profile::ReleaseSpeed),
        ..crate::opts::LinkOpts::default()
    });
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

    let speed_opts = Opts::from_link(crate::opts::LinkOpts {
        optimizer: crate::opts::OptimizerConfig::on(),
        profile: Some(crate::opts::Profile::ReleaseSpeed),
        ..crate::opts::LinkOpts::default()
    });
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
        order: None,
        map: item_map(Vec::new()),
        dts: None,
        optimization: Default::default(),
        allocator_provider: Default::default(),
        jir: Default::default(),
    }
}

fn make_lowered_row(name: &str, decl: Stmt) -> LoweredRow {
    let js_name = JsName::new(name.to_owned());
    let refs = super::super::lane::refs_of(&decl, &js_name);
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
                    Expr::Object(vec![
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
                Some(Expr::Object(vec![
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

    let opts = Opts::from_link(crate::opts::LinkOpts {
        optimizer: crate::opts::OptimizerConfig::on(),
        profile: Some(crate::opts::Profile::ReleaseSpeed),
        ..crate::opts::LinkOpts::default()
    });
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

    let opts = Opts::from_link(crate::opts::LinkOpts {
        optimizer: crate::opts::OptimizerConfig::on(),
        ..crate::opts::LinkOpts::default()
    });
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

    let opts = Opts::from_link(crate::opts::LinkOpts {
        optimizer: crate::opts::OptimizerConfig::on(),
        ..crate::opts::LinkOpts::default()
    });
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
                Expr::Object(vec![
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

    let opts = Opts::from_link(crate::opts::LinkOpts {
        optimizer: crate::opts::OptimizerConfig::on(),
        ..crate::opts::LinkOpts::default()
    });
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
fn collect_ascii_const_names_and_location_bstr_bytes_const() {
    let opts = Opts::from_link(crate::opts::LinkOpts {
        optimizer: crate::opts::OptimizerConfig::on(),
        str_repr: rcgjs_object::opts::StrRepr::Bytes,
        ..crate::opts::LinkOpts::default()
    });
    let mut table = BTreeMap::new();
    let add = |table: &mut BTreeMap<JsName, LinkItem>, name: &str, kind: ItemKind, js: &str| {
        let jname = JsName::new(name.to_owned());
        table.insert(
            jname.clone(),
            LinkItem {
                name: jname,
                kind,
                js: js.to_owned(),
                refs: BTreeSet::new(),
                zombies: Vec::new(),
                linkage: Linkage::internal(),
                crate_name: String::new(),
                debug_path: String::new(),
                order: None,
                map: rcgjs_object::item::ItemMap::default(),
                dts: None,
                optimization: Default::default(),
                allocator_provider: Default::default(),
                jir: Default::default(),
            },
        );
    };
    add(
        &mut table,
        "$ms$ascii",
        ItemKind::Const,
        "const $ms$ascii = [\"OrExpression\"];",
    );
    add(
        &mut table,
        "s$bare",
        ItemKind::Const,
        "const s$bare = \"hello\";",
    );
    add(
        &mut table,
        "$ms$utf8",
        ItemKind::Const,
        "const $ms$utf8 = [\"café\"];",
    );
    add(
        &mut table,
        "mut_static",
        ItemKind::Static,
        "let mut_static = [\"OrExpression\"];",
    );
    add(
        &mut table,
        "$ms$two",
        ItemKind::Const,
        "const $ms$two = [\"a\", \"b\"];",
    );

    let ascii = super::collect_ascii_const_names(&table);
    assert!(ascii.contains("$ms$ascii"));
    assert!(ascii.contains("s$bare"));
    assert!(!ascii.contains("$ms$utf8"));
    assert!(!ascii.contains("mut_static"));
    assert!(!ascii.contains("$ms$two"));

    let loc_rewritten = super::rewrite_bstr_location_const_item(
        "const loc$h1 = { filename: __rt.str_bytes(\"src/lib.rs\"), line: 10, col: 2 };",
    )
    .expect("location rewrite");
    assert!(
        loc_rewritten.contains("__rt.bstr_bytes_const(\"src/lib.rs\")"),
        "expected bstr_bytes_const in {loc_rewritten}"
    );
    assert!(
        !loc_rewritten.contains("__rt.bstr_bytes("),
        "{loc_rewritten}"
    );

    // Hoisted inline Location also uses `bstr_bytes_const` under `js-str=bytes`.
    let loc_expr = Expr::Object(vec![
        (
            "filename".to_owned(),
            jsast::rt_call("str_bytes", vec![jsast::string("src/main.rs")]),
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

    let opts = Opts::from_link(crate::opts::LinkOpts {
        optimizer: crate::opts::OptimizerConfig::on(),
        ..crate::opts::LinkOpts::default()
    });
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

    // Single-write binding rejects a second write even with the same value.
    let mut single = LocalBindingState::<i32>::Declared;
    single.bind_once(42);
    assert_eq!(single.clone().into_bound(), Some(42));
    assert_eq!(single.verified_read(), None);
    single.bind_once(42);
    assert!(single.is_disqualified());
    assert_eq!(single.into_bound(), None);
}
