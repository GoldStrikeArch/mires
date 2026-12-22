use super::*;
use crate::jsast;

#[test]
fn write_number_uses_shortest_exact_scientific_notation() {
    let fmt_num = |n: f64| {
        let mut s = String::new();
        write_number(&mut s, n);
        s
    };

    assert_eq!(fmt_num(0.0), "0");
    assert_eq!(fmt_num(-0.0), "-0");
    assert_eq!(fmt_num(f64::NAN), "NaN");
    assert_eq!(fmt_num(f64::INFINITY), "Infinity");
    assert_eq!(fmt_num(f64::NEG_INFINITY), "-Infinity");

    // Plain forms win or tie when scientific notation is not strictly shorter.
    assert_eq!(fmt_num(1.0), "1");
    assert_eq!(fmt_num(42.0), "42");
    assert_eq!(fmt_num(100.0), "100");
    assert_eq!(fmt_num(0.5), "0.5");
    assert_eq!(fmt_num(0.01), "0.01");
    assert_eq!(fmt_num(0.1 + 0.2), "0.30000000000000004");

    // Strictly shorter scientific notation for trailing/leading zero runs.
    assert_eq!(fmt_num(1_000.0), "1e3");
    assert_eq!(fmt_num(10_000.0), "1e4");
    assert_eq!(fmt_num(1_000_000.0), "1e6");
    assert_eq!(fmt_num(1_230_000.0), "123e4");
    assert_eq!(fmt_num(1e21), "1e21");
    assert_eq!(fmt_num(1e308), "1e308");
    assert_eq!(fmt_num(-1e100), "-1e100");
    assert_eq!(fmt_num(0.001), "1e-3");
    assert_eq!(fmt_num(0.0001), "1e-4");
    assert_eq!(fmt_num(1.5e-5), "15e-6");
    assert_eq!(fmt_num(f64::from_bits(1)), "5e-324");
    assert_eq!(fmt_num(f64::MAX), "17976931348623157e292");
    assert_eq!(fmt_num(f64::MIN_POSITIVE), "22250738585072014e-324");

    // Exact IEEE-754 bit-for-bit round-trip across every decimal power of 10 and edge floats.
    for exp in -324..=308 {
        let v: f64 = format!("1e{exp}").parse().unwrap();
        for x in [v, -v] {
            let s = fmt_num(x);
            assert_eq!(
                s.parse::<f64>().unwrap().to_bits(),
                x.to_bits(),
                "round-trip mismatch for 1e{exp}: `{s}`"
            );
            assert!(
                s.len() <= format!("{x}").len(),
                "expected `{s}` to be no longer than Display for 1e{exp}"
            );
        }
    }
    for bits in [
        0u64,
        1,
        2,
        0x000f_ffff_ffff_ffff,
        0x0010_0000_0000_0000,
        0x3fe0_0000_0000_0000,
        0x3ff0_0000_0000_0001,
        0x433f_ffff_ffff_ffff,
        0x7fef_ffff_ffff_ffff,
    ] {
        for sign in [0u64, 1u64 << 63] {
            let x = f64::from_bits(bits | sign);
            let s = fmt_num(x);
            assert_eq!(
                s.parse::<f64>().unwrap().to_bits(),
                x.to_bits(),
                "round-trip mismatch for bits {:#018x}: `{s}`",
                bits | sign
            );
        }
    }
}

#[test]
fn byte_string_printer_escapes_latin1_bytes() {
    let stmts = [jsast::let_("s", jsast::string("caf\u{e9} \u{1f600}"))];
    assert_eq!(
        program_to_string_styled_for_target(&stmts, Style::Readable, EcmaTarget::Latest),
        "let s = \"caf\\xe9 \u{1f600}\";\n"
    );

    let (mapped_bytes, _) = program_to_string_mapped_for(
        &stmts,
        BTreeMap::new(),
        None,
        Style::compact(),
        EcmaTarget::Es2018,
    );
    assert_eq!(mapped_bytes, "let s=\"caf\\xe9 \u{1f600}\";\n");
}

#[test]
fn counting_sink_matches_string_printer_across_tricky_edge_cases() {
    let assert_exact_all_modes = |stmts: &[Stmt]| {
        for style in [
            Style::Readable,
            Style::compact(),
            Style::compact_no_noinline(),
        ] {
            for target in [EcmaTarget::Es2018, EcmaTarget::Es2020, EcmaTarget::Latest] {
                let opts = PrintOptions { style, target };
                let printed = program_to_string_with_options(stmts, opts);
                let mut counter = Printer::new_counting(opts.style, opts.target);
                print_program(&mut counter, stmts);
                let counted = counter.out.len();
                assert_eq!(
                    counted,
                    printed.len(),
                    "program len mismatch for {opts:?}:\n{printed}"
                );
                for stmt in stmts {
                    let mut s_printer = Printer::new(opts.style, opts.target);
                    s_printer.stmt(stmt);
                    let s_printed = s_printer.out;
                    let mut s_counter = Printer::new_counting(opts.style, opts.target);
                    s_counter.stmt(stmt);
                    let s_counted = s_counter.out.len();
                    assert_eq!(
                        s_counted,
                        s_printed.len(),
                        "stmt len mismatch for {opts:?}:\n{s_printed}"
                    );
                    if style == Style::compact() {
                        let d_printed = program_to_string_styled_for_target(
                            std::slice::from_ref(stmt),
                            Style::compact(),
                            target,
                        );
                        assert_eq!(
                            decl_compact_len(stmt, target),
                            d_printed.len(),
                            "decl_compact_len mismatch for {opts:?}:\n{d_printed}"
                        );
                    }
                }
            }
        }
    };

    // 1. Token fusion & glue edge cases (`+ +`, `- -`, `/ /`, `- >`, `< !`, keywords, `new`,
    //    `typeof`, `void`, `return`, `throw`, `case`, `else`).
    let fusion_fn = jsast::function(
        "fusion",
        vec!["a".into(), "b".into()],
        vec![
            jsast::expr_stmt(jsast::binary(
                BinOp::Add,
                jsast::id("a"),
                Expr::Unary(UnOp::Pos, Box::new(jsast::id("b"))),
            )),
            jsast::expr_stmt(jsast::binary(
                BinOp::Sub,
                jsast::id("a"),
                Expr::Unary(UnOp::Neg, Box::new(jsast::id("b"))),
            )),
            jsast::expr_stmt(jsast::binary(BinOp::Sub, jsast::id("a"), jsast::num(-1.0))),
            jsast::expr_stmt(jsast::binary(
                BinOp::Div,
                jsast::id("a"),
                Expr::Raw("/re/".into()),
            )),
            jsast::expr_stmt(jsast::binary(
                BinOp::Sub,
                jsast::id("a"),
                Expr::Raw(">b".into()),
            )),
            jsast::expr_stmt(jsast::binary(
                BinOp::Lt,
                jsast::id("a"),
                jsast::boolean(true),
            )),
            jsast::expr_stmt(Expr::Unary(
                UnOp::Neg,
                Box::new(Expr::Unary(UnOp::Neg, Box::new(jsast::id("a")))),
            )),
            jsast::expr_stmt(Expr::Unary(UnOp::TypeOf, Box::new(jsast::id("a")))),
            jsast::expr_stmt(Expr::Unary(UnOp::Void, Box::new(jsast::num(0.0)))),
            jsast::expr_stmt(Expr::New(Box::new(jsast::id("Foo")), vec![])),
            jsast::expr_stmt(Expr::New(
                Box::new(jsast::call(jsast::id("getCtor"), vec![])),
                vec![],
            )),
            Stmt::Switch(
                jsast::id("a"),
                vec![
                    SwitchCase::Cases {
                        first: jsast::id("x"),
                        rest: vec![jsast::num(-1.0), jsast::string("k")],
                        body: vec![Stmt::Return(Some(Expr::Unary(
                            UnOp::Neg,
                            Box::new(Expr::Unary(UnOp::Neg, Box::new(jsast::id("b")))),
                        )))],
                    },
                    SwitchCase::Default {
                        body: vec![Stmt::Throw(jsast::id("b"))],
                    },
                ],
            ),
            // `else` followed by expression statements needing vs not needing parens.
            Stmt::If(
                jsast::id("a"),
                vec![jsast::expr_stmt(jsast::id("a"))],
                Some(vec![jsast::expr_stmt(Expr::Raw("function(){}".into()))]),
            ),
            Stmt::If(
                jsast::id("a"),
                vec![jsast::expr_stmt(jsast::id("a"))],
                Some(vec![jsast::expr_stmt(Expr::Raw("function_name".into()))]),
            ),
            Stmt::If(
                jsast::id("a"),
                vec![jsast::expr_stmt(jsast::id("a"))],
                Some(vec![jsast::expr_stmt(Expr::Raw("function\u{00e9}".into()))]),
            ),
            Stmt::If(
                jsast::id("a"),
                vec![jsast::expr_stmt(jsast::id("a"))],
                Some(vec![jsast::expr_stmt(Expr::Raw("class".into()))]),
            ),
            Stmt::If(
                jsast::id("a"),
                vec![jsast::expr_stmt(jsast::id("a"))],
                Some(vec![jsast::expr_stmt(Expr::Raw("classA".into()))]),
            ),
            Stmt::If(
                jsast::id("a"),
                vec![jsast::expr_stmt(jsast::id("a"))],
                Some(vec![jsast::expr_stmt(Expr::Object(vec![(
                    jsast::PropKey::from_raw("k"),
                    jsast::num(1.0),
                )]))]),
            ),
            Stmt::If(
                jsast::id("a"),
                vec![jsast::expr_stmt(jsast::id("a"))],
                Some(vec![jsast::expr_stmt(Expr::Raw(String::new()))]),
            ),
            Stmt::If(
                jsast::id("a"),
                vec![jsast::expr_stmt(jsast::id("a"))],
                Some(vec![Stmt::Return(Some(Expr::Raw(String::new())))]),
            ),
            // Nested arrow block with inner object-literal expression statement inside `else`.
            Stmt::If(
                jsast::id("a"),
                vec![jsast::expr_stmt(jsast::id("a"))],
                Some(vec![jsast::expr_stmt(Expr::Arrow(
                    vec!["f".into()],
                    ArrowBody::Block(vec![jsast::expr_stmt(Expr::Object(vec![]))]),
                ))]),
            ),
            // `function` identifier followed by `- -a` (tests `parens_watch` + inner `glue`).
            jsast::expr_stmt(jsast::binary(
                BinOp::Sub,
                jsast::id("function"),
                Expr::Unary(UnOp::Neg, Box::new(jsast::id("a"))),
            )),
        ],
    );

    // 2. Strings (ASCII, control chars, escapes, Latin-1 `0x80..0x100`, line separators
    //    U+2028/U+2029, astral emoji), BigInts, edge numbers, `__proto__`, logical compound
    //    assignments, TryCatch, Imports, Comments, Raw, Loc.
    let mut all_ctrl = String::new();
    for cp in 0u32..=0x105 {
        if let Some(ch) = char::from_u32(cp) {
            all_ctrl.push(ch);
        }
    }
    all_ctrl.push_str("\u{2028}\u{2029}\u{1f600}\"'\\");

    let rich_fn = jsast::function(
        "rich",
        vec!["obj".into()],
        vec![
            Stmt::Comment("header\nwith\u{2028}breaks".into()),
            jsast::loc("src/test.rs", 10, 2),
            jsast::let_("s", jsast::string(all_ctrl)),
            jsast::let_("bi", Expr::BigInt("18446744073709551615".into())),
            jsast::let_(
                "nums",
                jsast::array(vec![
                    Expr::Num(0.0),
                    Expr::Num(-0.0),
                    Expr::Num(f64::NAN),
                    Expr::Num(f64::INFINITY),
                    Expr::Num(f64::NEG_INFINITY),
                    Expr::Num(1e-300),
                    Expr::Num(f64::from_bits(1)),
                    Expr::Num(f64::MAX),
                    Expr::Num(1_230_000.0),
                ]),
            ),
            jsast::let_(
                "o",
                Expr::Object(vec![
                    (jsast::PropKey::Proto, Expr::Null),
                    (jsast::PropKey::from_raw("caf\u{e9}"), Expr::Undefined),
                    (jsast::PropKey::from_raw("plain"), Expr::Bool(false)),
                ]),
            ),
            jsast::expr_stmt(Expr::CompoundAssign(
                CompoundOp::And,
                AssignTarget::member(jsast::id("obj"), "flag"),
                Box::new(Expr::Unary(UnOp::Neg, Box::new(jsast::id("x")))),
            )),
            jsast::expr_stmt(Expr::CompoundAssign(
                CompoundOp::Or,
                AssignTarget::ident("x"),
                Box::new(jsast::num(42.0)),
            )),
            Stmt::TryCatch {
                body: vec![Stmt::Block(vec![jsast::expr_stmt(jsast::id("s"))])],
                binding: "err".into(),
                handler: vec![jsast::let_("r", jsast::num(1))],
            },
            Stmt::Return(Some(jsast::id("o"))),
        ],
    );

    let import_ns = Stmt::Import {
        specifiers: ImportSpecifiers::Namespace("ns".into()),
        source: "./mod\u{e9}.js".into(),
    };
    let import_named = Stmt::Import {
        specifiers: ImportSpecifiers::Named(vec![
            ("a".into(), "a".into()),
            ("b".into(), "c".into()),
        ]),
        source: "./named.js".into(),
    };

    assert_exact_all_modes(&[]);
    assert_exact_all_modes(&[Stmt::Comment("only comment".into())]);
    assert_exact_all_modes(&[import_ns.clone(), import_named.clone(), fusion_fn.clone()]);
    assert_exact_all_modes(&[
        Stmt::Comment("intro".into()),
        fusion_fn,
        rich_fn,
        import_ns,
        import_named,
    ]);
}

#[test]
fn compact_program_annotates_single_use_noinline_calls_and_preserves_lengths() {
    // 1. Single-use loop-bearing top-level helper -> protected with `/*#__NOINLINE__*/`.
    let loop_helper = jsast::function(
        "loop_helper",
        vec!["n".into()],
        vec![
            jsast::let_("s", jsast::num(0)),
            jsast::while_(
                jsast::binary(BinOp::Gt, jsast::id("n"), jsast::num(0)),
                vec![
                    jsast::assign_stmt(
                        AssignTarget::ident("s"),
                        jsast::binary(BinOp::Add, jsast::id("s"), jsast::id("n")),
                    ),
                    jsast::assign_stmt(
                        AssignTarget::ident("n"),
                        jsast::binary(BinOp::Sub, jsast::id("n"), jsast::num(1)),
                    ),
                ],
            ),
            jsast::ret(jsast::id("s")),
        ],
    );
    // 2. Tiny single-use helper called outside an arrow -> untouched.
    let tiny_plain = jsast::function(
        "tiny_plain",
        vec!["x".into()],
        vec![jsast::ret(jsast::binary(
            BinOp::Add,
            jsast::id("x"),
            jsast::num(1),
        ))],
    );
    // 3. Single-use callback target called inside an arrow thunk -> protected.
    let cmp_target = jsast::function(
        "cmp_target",
        vec!["env".into(), "a".into(), "b".into()],
        vec![jsast::ret(jsast::binary(
            BinOp::Sub,
            jsast::id("a"),
            jsast::id("b"),
        ))],
    );
    // 4. Multi-use loop helper (2 call sites) -> untouched.
    let multi_loop = jsast::function(
        "multi_loop",
        vec!["x".into()],
        vec![
            jsast::while_(
                jsast::binary(BinOp::Gt, jsast::id("x"), jsast::num(0)),
                vec![],
            ),
            jsast::ret(jsast::id("x")),
        ],
    );
    // 5. Bare-value referenced loop helper -> untouched.
    let ref_loop = jsast::function(
        "ref_loop",
        vec!["x".into()],
        vec![
            jsast::while_(
                jsast::binary(BinOp::Gt, jsast::id("x"), jsast::num(0)),
                vec![],
            ),
            jsast::ret(jsast::id("x")),
        ],
    );
    // 6. Single-use non-looping function with >= 15 statements -> protected.
    let big_stmts: Vec<Stmt> = (0..15)
        .map(|i| {
            jsast::assign_stmt(
                AssignTarget::ident("x"),
                jsast::binary(BinOp::Add, jsast::id("x"), jsast::num(i as f64)),
            )
        })
        .chain(std::iter::once(jsast::ret(jsast::id("x"))))
        .collect();
    let big_helper = jsast::function("big_helper", vec!["x".into()], big_stmts);

    let main_fn = jsast::function(
        "main",
        vec!["arr".into(), "env".into(), "k".into()],
        vec![
            jsast::let_(
                "a",
                jsast::call(jsast::id("loop_helper"), vec![jsast::id("k")]),
            ),
            jsast::let_(
                "b",
                jsast::call(jsast::id("tiny_plain"), vec![jsast::id("a")]),
            ),
            jsast::let_(
                "c",
                jsast::call(jsast::id("big_helper"), vec![jsast::id("b")]),
            ),
            jsast::let_(
                "d",
                jsast::call(jsast::id("multi_loop"), vec![jsast::id("c")]),
            ),
            jsast::let_(
                "e",
                jsast::call(jsast::id("multi_loop"), vec![jsast::id("d")]),
            ),
            jsast::let_("f", jsast::id("ref_loop")),
            jsast::expr_stmt(jsast::call(jsast::id("ref_loop"), vec![jsast::id("e")])),
            jsast::expr_stmt(jsast::method_call(
                jsast::id("arr"),
                "sort",
                vec![jsast::arrow(
                    vec!["x".into(), "y".into()],
                    jsast::call(
                        jsast::id("cmp_target"),
                        vec![jsast::id("env"), jsast::id("x"), jsast::id("y")],
                    ),
                )],
            )),
            jsast::ret(jsast::id("f")),
        ],
    );

    let module = [
        loop_helper,
        tiny_plain,
        cmp_target,
        multi_loop,
        ref_loop,
        big_helper,
        main_fn,
    ];
    let compact =
        program_to_string_styled_for_target(&module, Style::compact(), EcmaTarget::Es2018);
    assert!(
        compact.contains("/*#__NOINLINE__*/loop_helper("),
        "{compact}"
    );
    assert!(
        compact.contains("/*#__NOINLINE__*/big_helper("),
        "{compact}"
    );
    assert!(
        compact.contains("/*#__NOINLINE__*/cmp_target("),
        "{compact}"
    );
    assert!(
        !compact.contains("/*#__NOINLINE__*/tiny_plain("),
        "{compact}"
    );
    assert!(
        !compact.contains("/*#__NOINLINE__*/multi_loop("),
        "{compact}"
    );
    assert!(!compact.contains("/*#__NOINLINE__*/ref_loop("), "{compact}");

    // Readable mode remains untouched.
    let readable = program_to_string(&module);
    assert!(!readable.contains("/*#__NOINLINE__*/"), "{readable}");

    // Single-item printing (`driver.rs` path): arrow callback thunk targeting external item
    // gets `/*#__NOINLINE__*/`, while local/builtin calls inside arrows do not.
    let single_decl = jsast::function(
        "caller",
        vec!["arr".into(), "env".into(), "local_cb".into()],
        vec![
            jsast::expr_stmt(jsast::method_call(
                jsast::id("arr"),
                "sort",
                vec![jsast::arrow(
                    vec!["p0".into(), "p1".into()],
                    jsast::call(
                        jsast::id("$ext_cmp"),
                        vec![jsast::id("env"), jsast::id("p0"), jsast::id("p1")],
                    ),
                )],
            )),
            jsast::ret(jsast::arrow(
                vec!["v".into()],
                jsast::call(
                    jsast::id("local_cb"),
                    vec![jsast::call(jsast::id("Number"), vec![jsast::id("v")])],
                ),
            )),
        ],
    );
    let single_compact = program_to_string_styled_for_target(
        std::slice::from_ref(&single_decl),
        Style::compact(),
        EcmaTarget::Es2018,
    );
    assert!(
        single_compact.contains("(p0,p1)=>/*#__NOINLINE__*/$ext_cmp(env,p0,p1)"),
        "{single_compact}"
    );
    assert!(
        !single_compact.contains("/*#__NOINLINE__*/local_cb(")
            && !single_compact.contains("/*#__NOINLINE__*/Number("),
        "{single_compact}"
    );
    assert_eq!(
        decl_compact_len(&single_decl, EcmaTarget::Es2018),
        single_compact.len()
    );
    // Local-shortening delta stays bit-exact with `/*#__NOINLINE__*/` annotations.
    let delta =
        crate::minify::shorten_locals_len_delta(&single_decl, EcmaTarget::Es2018).expect("delta");
    let mut shortened = single_decl;
    crate::minify::shorten_locals_for_measurement(&mut shortened);
    let shortened_str = program_to_string_styled_for_target(
        std::slice::from_ref(&shortened),
        Style::compact(),
        EcmaTarget::Es2018,
    );
    assert_eq!(
        (single_compact.len() as isize + delta) as usize,
        shortened_str.len()
    );
    // Item renaming renames the callee right after `/*#__NOINLINE__*/`.
    let renamed = crate::minify::apply_renames(
        &shortened_str,
        &BTreeMap::from([("$ext_cmp".to_owned(), "$9".to_owned())]),
    );
    assert!(renamed.contains("/*#__NOINLINE__*/$9("), "{renamed}");
    // `emit_noinline: false` (ReleaseSize) omits `/*#__NOINLINE__*/` even in compact output.
    let size_compact = program_to_string_with_options(
        &module,
        PrintOptions {
            style: Style::Compact {
                emit_noinline: false,
            },
            target: EcmaTarget::Es2018,
        },
    );
    assert!(
        !size_compact.contains("/*#__NOINLINE__*/"),
        "{size_compact}"
    );
}

#[test]
fn printer_restores_noinline_tracker_after_print_program() {
    let helper = jsast::function(
        "helper",
        vec!["n".into()],
        vec![
            jsast::while_(
                jsast::binary(BinOp::Gt, jsast::id("n"), jsast::num(0)),
                vec![],
            ),
            jsast::ret(jsast::id("n")),
        ],
    );
    let caller = jsast::function(
        "caller",
        vec!["x".into()],
        vec![jsast::ret(jsast::call(
            jsast::id("helper"),
            vec![jsast::id("x")],
        ))],
    );
    let mut printer = Printer::new(Style::compact(), EcmaTarget::Latest);
    assert!(printer.noinline.is_none());
    print_program(&mut printer, &[helper, caller]);
    assert!(printer.noinline.is_none());
    assert!(printer.out.contains("/*#__NOINLINE__*/helper("));
}
