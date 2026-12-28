use super::obj_fields::remove_dead_write_only_obj_fields;
use super::slice_elision::elide_dead_source_slices;
use super::zero_fill::elide_fresh_typed_array_zero_fill_loops;
use super::*;
use mires_jsast::ptr;

#[test]
fn fold_const_preserves_transitive_literal_chains_and_skips_multi_write_locals() {
    let mut body = vec![
        jsast::lets(vec![
            ("a".into(), None),
            ("b".into(), None),
            ("c".into(), None),
            ("d".into(), None),
            ("s".into(), None),
        ]),
        jsast::assign_stmt(AssignTarget::ident("a"), Expr::Num(7.0)),
        jsast::assign_stmt(AssignTarget::ident("b"), jsast::id("a")),
        jsast::assign_stmt(AssignTarget::ident("c"), jsast::id("b")),
        jsast::assign_stmt(AssignTarget::ident("d"), jsast::id("c")),
        jsast::assign_stmt(AssignTarget::ident("s"), Expr::Num(1.0)),
        jsast::assign_stmt(AssignTarget::ident("s"), Expr::Num(2.0)),
        Stmt::Return(Some(jsast::binary(
            BinOp::Add,
            jsast::id("d"),
            jsast::id("s"),
        ))),
    ];
    let locals: HashSet<String> = ["a", "b", "c", "d", "s"]
        .into_iter()
        .map(str::to_owned)
        .collect();
    fold_constants_and_switches(&mut body, &locals, &locals);
    let js = jsast::stmt_to_string(&jsast::function("f", vec![], body));
    assert!(
        js.contains("return 7 + s;") && !js.contains("a = 7") && !js.contains("d = "),
        "4-step copy-of-literal chain must propagate completely while multi-write `s` stays:\n{js}"
    );
}

#[test]
fn fold_const_gated_slice_stripping_and_dead_source_slice_elision() {
    let mut body = vec![
        jsast::lets(vec![("w".into(), None), ("arr".into(), None)]),
        jsast::assign_stmt(
            AssignTarget::ident("w"),
            jsast::object_of(vec![
                (ptr::BUF, jsast::id("buf")),
                (ptr::OFF, Expr::Num(0.0)),
                (ptr::WINDOW, Expr::Num(4.0)),
            ]),
        ),
        jsast::assign_stmt(
            AssignTarget::ident("arr"),
            jsast::new(jsast::id("Uint32Array"), vec![Expr::Num(4.0)]),
        ),
        jsast::assign_stmt(
            AssignTarget::index(jsast::id("arr"), Expr::Num(0.0)),
            Expr::Num(42.0),
        ),
        Stmt::If(
            jsast::id("cond"),
            vec![Stmt::Return(Some(jsast::method_call(
                jsast::call(
                    jsast::member(jsast::id("__rt"), ShimHelper::ReadArray.name()),
                    vec![jsast::id("w"), Expr::Num(4.0)],
                ),
                "slice",
                vec![],
            )))],
            Some(vec![Stmt::Return(Some(jsast::method_call(
                jsast::id("arr"),
                "slice",
                vec![],
            )))]),
        ),
    ];
    let uninit: HashSet<String> = ["w", "arr"].into_iter().map(str::to_owned).collect();
    let mut locals = uninit.clone();
    locals.insert("buf".into());
    locals.insert("cond".into());
    fold_constants_and_switches(&mut body, &uninit, &locals);
    let js = jsast::stmt_to_string(&jsast::function(
        "f",
        vec!["buf".into(), "cond".into()],
        body,
    ));
    assert!(
        !js.contains(".slice()") && !js.contains("else"),
        "window read_array `.slice()`, dead fresh TypedArray `.slice()`, and dead `else` must all fold:\n{js}"
    );
}

#[test]
fn straight_line_unwindow_cse_dedups_and_fails_closed_on_mutations_and_first_dead_call() {
    let call_uw = |arg: &str, width: Option<f64>| {
        let mut args = vec![jsast::id(arg)];
        if let Some(w) = width {
            args.push(Expr::Num(w));
        }
        jsast::call(
            jsast::member(jsast::id("__rt"), ShimHelper::Unwindow.name()),
            args,
        )
    };

    // 1. Duplicate straight-line unwindow (used + dead duplicate + nested + width mismatch).
    let mut body1 = vec![
        jsast::const_("x", call_uw("c", None)),
        jsast::const_("y", call_uw("c", None)),
        jsast::const_("dead_dup", call_uw("c", None)),
        jsast::const_("w4", call_uw("c", Some(4.0))),
        jsast::const_("w4_dup", call_uw("c", Some(4.0))),
        Stmt::Return(Some(jsast::array(vec![
            jsast::member(jsast::id("x"), ptr::BUF),
            jsast::member(jsast::id("y"), ptr::OFF),
            jsast::member(call_uw("c", None), ptr::BUF),
            jsast::member(jsast::id("w4"), ptr::BUF),
            jsast::member(jsast::id("w4_dup"), ptr::OFF),
        ]))),
    ];
    let locals1: HashSet<String> = ["c"].into_iter().map(str::to_owned).collect();
    fold_constants_and_switches(&mut body1, &HashSet::new(), &locals1);
    let js1 = jsast::stmt_to_string(&jsast::function("f1", vec!["c".into()], body1));
    assert_eq!(
        js1.matches("__rt.unwindow(").count(),
        2,
        "expected only 1-arg and 2-arg(4) first calls to remain:\n{js1}"
    );
    assert!(
        js1.contains("const y = x;")
            && js1.contains("const w4_dup = w4;")
            && !js1.contains("dead_dup"),
        "duplicate unwindow should CSE to `x`/`w4` and drop unread duplicate `dead_dup`:\n{js1}"
    );

    // 2. Dead FIRST unwindow call must NOT be DCE'd because `__rt.unwindow` throws on null.
    let mut body2 = vec![
        jsast::const_("dead_first", call_uw("c", None)),
        Stmt::Return(Some(Expr::Num(1.0))),
    ];
    let locals2: HashSet<String> = ["c"].into_iter().map(str::to_owned).collect();
    fold_constants_and_switches(&mut body2, &HashSet::new(), &locals2);
    let js2 = jsast::stmt_to_string(&jsast::function("f2", vec!["c".into()], body2));
    assert_eq!(
        js2.matches("__rt.unwindow(").count(),
        1,
        "dead first `__rt.unwindow(c)` must be preserved because it may throw:\n{js2}"
    );

    // 3. Intervening arg reassignment, property write, and unknown call must all invalidate CSE.
    let mut body3 = vec![
        jsast::lets(vec![
            ("a".into(), None),
            ("b".into(), None),
            ("d".into(), None),
            ("e".into(), None),
        ]),
        jsast::assign_stmt(AssignTarget::ident("a"), call_uw("c", None)),
        jsast::assign_stmt(
            AssignTarget::member(jsast::id("obj"), "arr"),
            jsast::array(vec![]),
        ),
        jsast::assign_stmt(AssignTarget::ident("b"), call_uw("c", None)),
        jsast::expr_stmt(jsast::call(jsast::id("mutate"), vec![])),
        jsast::assign_stmt(AssignTarget::ident("d"), call_uw("c", None)),
        jsast::assign_stmt(AssignTarget::ident("c"), jsast::id("other")),
        jsast::assign_stmt(AssignTarget::ident("e"), call_uw("c", None)),
        Stmt::Return(Some(jsast::array(vec![
            jsast::id("a"),
            jsast::id("b"),
            jsast::id("d"),
            jsast::id("e"),
        ]))),
    ];
    let locals3: HashSet<String> = ["c", "obj", "other", "a", "b", "d", "e"]
        .into_iter()
        .map(str::to_owned)
        .collect();
    fold_constants_and_switches(&mut body3, &HashSet::new(), &locals3);
    let js3 = jsast::stmt_to_string(&jsast::function(
        "f3",
        vec!["c".into(), "obj".into(), "other".into()],
        body3,
    ));
    assert_eq!(
        js3.matches("__rt.unwindow(").count(),
        4,
        "property write, unknown call, and arg overwrite must each invalidate unwindow CSE:\n{js3}"
    );
}

#[test]
fn linear_prop_local_lits_handles_chains_seq_and_soundness_barriers() {
    // 1. Transitive literal chain + Seq extraction + self-read inside Seq stays intact.
    let mut body = vec![
        jsast::lets(vec![
            ("a".into(), None),
            ("b".into(), None),
            ("c".into(), None),
            ("s1".into(), None),
            ("s2".into(), None),
            ("seq_used".into(), None),
            ("shadowed".into(), None),
            ("captured".into(), None),
        ]),
        jsast::assign_stmt(AssignTarget::ident("a"), Expr::Num(7.0)),
        jsast::assign_stmt(AssignTarget::ident("b"), jsast::id("a")),
        jsast::assign_stmt(
            AssignTarget::ident("c"),
            jsast::unary(UnOp::Neg, jsast::id("b")),
        ),
        // Seq with two independent literals + one self-read in same Seq (must keep `seq_used`).
        Stmt::ExprStmt(jsast::seq(vec![
            jsast::assign(AssignTarget::ident("s1"), Expr::Num(10.0)),
            jsast::assign(AssignTarget::ident("seq_used"), Expr::Num(20.0)),
            jsast::call(jsast::id("sink"), vec![jsast::id("seq_used")]),
            jsast::assign(AssignTarget::ident("s2"), Expr::Num(30.0)),
        ])),
        // Catch-shadowed local and closure-captured local must NOT propagate.
        jsast::assign_stmt(AssignTarget::ident("shadowed"), Expr::Num(42.0)),
        Stmt::TryCatch {
            body: vec![jsast::expr_stmt(jsast::call(
                jsast::id("sink"),
                vec![jsast::id("shadowed")],
            ))],
            binding: "shadowed".to_owned(),
            handler: vec![jsast::expr_stmt(jsast::call(
                jsast::id("sink"),
                vec![jsast::id("shadowed")],
            ))],
        },
        jsast::assign_stmt(AssignTarget::ident("captured"), Expr::Num(99.0)),
        jsast::expr_stmt(jsast::call(
            jsast::id("sink"),
            vec![Expr::Arrow(
                vec![],
                ArrowBody::Expr(Box::new(jsast::id("captured"))),
            )],
        )),
        Stmt::Return(Some(jsast::array(vec![
            jsast::id("c"),
            jsast::id("s1"),
            jsast::id("s2"),
            jsast::id("seq_used"),
        ]))),
    ];
    let uninit: HashSet<String> = [
        "a", "b", "c", "s1", "s2", "seq_used", "shadowed", "captured",
    ]
    .into_iter()
    .map(str::to_owned)
    .collect();
    let changed = fold_constants_and_switches(&mut body, &uninit, &uninit);
    assert!(changed);
    let js = jsast::stmt_to_string(&jsast::function("lit_linear", vec![], body));
    assert!(
        js.contains("return [-7, 10, 30, seq_used];"),
        "transitive literal chain & independent Seq literals must fold:\n{js}"
    );
    assert!(
        !js.contains("a =")
            && !js.contains("b =")
            && !js.contains("c =")
            && !js.contains("s1 =")
            && !js.contains("s2 ="),
        "propagated literal assigns must be removed:\n{js}"
    );
    assert!(
        js.contains("shadowed = 42;") && js.contains("captured = 99;"),
        "catch-shadowed and closure-captured locals must NOT be propagated:\n{js}"
    );
}

#[test]
fn linear_cleanup_dead_local_assigns_preserves_chains_overwrites_closures_and_try_catch() {
    let mut body = vec![
        jsast::lets(vec![
            ("a".into(), None),
            ("b".into(), None),
            ("c".into(), None),
            ("d".into(), None),
            ("e".into(), None),
            ("f".into(), None),
            ("g".into(), None),
            ("h".into(), None),
            ("k".into(), None),
            ("dead".into(), None),
        ]),
        jsast::loop_forever(
            "L0",
            vec![
                // 0. Dead pure assign dropped in Round 1.
                jsast::assign_stmt(AssignTarget::ident("dead"), Expr::Num(123.0)),
                // 1. Clean transitive chain `b = a; c = b; sink(c);` -> `sink(a);`.
                jsast::assign_stmt(AssignTarget::ident("b"), jsast::id("a")),
                jsast::assign_stmt(AssignTarget::ident("c"), jsast::id("b")),
                jsast::expr_stmt(jsast::call(jsast::id("sink"), vec![jsast::id("c")])),
                // 2. Chained copy where original source `a` is overwritten BEFORE final read:
                //    `d = a; e = d; a = 99; sink(e);` -> `d` propagates into `e = a`,
                //    then `e = a` MUST stay because `a = 99` occurs before `sink(e)`!
                jsast::assign_stmt(AssignTarget::ident("d"), jsast::id("a")),
                jsast::assign_stmt(AssignTarget::ident("e"), jsast::id("d")),
                jsast::assign_stmt(AssignTarget::ident("a"), Expr::Num(99.0)),
                jsast::expr_stmt(jsast::call(jsast::id("sink"), vec![jsast::id("e")])),
                // 3. Copy across a nested arrow must NOT propagate (`f = a; mk(() => {}); sink(f);`).
                jsast::assign_stmt(AssignTarget::ident("f"), jsast::id("a")),
                jsast::expr_stmt(jsast::call(
                    jsast::id("mk"),
                    vec![Expr::Arrow(
                        vec![],
                        ArrowBody::Expr(Box::new(Expr::Num(1.0))),
                    )],
                )),
                jsast::expr_stmt(jsast::call(jsast::id("sink"), vec![jsast::id("f")])),
                // 4. Copy whose source is shadowed by `catch (a)` in the window must NOT propagate.
                jsast::assign_stmt(AssignTarget::ident("g"), jsast::id("a")),
                Stmt::TryCatch {
                    body: vec![jsast::expr_stmt(jsast::call(
                        jsast::id("may_throw"),
                        vec![],
                    ))],
                    binding: "a".to_owned(),
                    handler: vec![jsast::expr_stmt(jsast::call(
                        jsast::id("sink"),
                        vec![jsast::id("g")],
                    ))],
                },
                // 5. Copy whose source is overwritten inside a nested loop in the window must NOT propagate.
                jsast::assign_stmt(AssignTarget::ident("h"), jsast::id("a")),
                jsast::while_(
                    jsast::id("cond"),
                    vec![
                        jsast::expr_stmt(jsast::call(jsast::id("sink"), vec![jsast::id("h")])),
                        jsast::assign_stmt(AssignTarget::ident("a"), Expr::Num(0.0)),
                    ],
                ),
                // 6. Copy whose source is overwritten AFTER `last_read_excl` DOES propagate.
                jsast::assign_stmt(AssignTarget::ident("k"), jsast::id("a")),
                jsast::expr_stmt(jsast::call(jsast::id("sink"), vec![jsast::id("k")])),
                jsast::assign_stmt(AssignTarget::ident("a"), Expr::Num(5.0)),
                jsast::break_("L0"),
            ],
        ),
    ];
    let locals: HashSet<String> = ["a", "b", "c", "d", "e", "f", "g", "h", "k", "dead", "cond"]
        .into_iter()
        .map(str::to_owned)
        .collect();
    let changed = cleanup_dead_local_assigns(&mut body, &locals);
    assert!(changed);
    let js = jsast::stmt_to_string(&jsast::function("copy_linear", vec!["cond".into()], body));
    assert!(
        !js.contains("dead ="),
        "dead pure assign must be removed:\n{js}"
    );
    assert!(
        !js.contains("b =") && !js.contains("c =") && !js.contains("d =") && !js.contains("k ="),
        "valid single-write copies (including expired k) must propagate:\n{js}"
    );
    assert!(
        js.contains("e = a;") && js.contains("sink(e);"),
        "chained copy before overwrite of root source `a` must keep `e = a;`:\n{js}"
    );
    assert!(
        js.contains("f = a;") && js.contains("sink(f);"),
        "copy across nested arrow must not propagate:\n{js}"
    );
    assert!(
        js.contains("g = a;") && js.contains("sink(g);"),
        "copy across catch-shadowed source must not propagate:\n{js}"
    );
    assert!(
        js.contains("h = a;") && js.contains("sink(h);"),
        "copy whose source is written in inner loop must not propagate:\n{js}"
    );
}

#[test]
fn literal_inlining_thresholds_exempt_single_digit_and_bound_two_digit_and_neg_zero() {
    for n in 0..=9 {
        assert!(
            is_lit_worth_inlining(&SimpleLit::Num(f64::from(n)), 50),
            "single-digit {n} must inline regardless of read count"
        );
    }
    assert!(
        !is_lit_worth_inlining(&SimpleLit::Num(-0.0), 7),
        "-0.0 must not bypass the default read-count threshold"
    );
    assert!(is_lit_worth_inlining(&SimpleLit::Num(12.0), 10));
    assert!(!is_lit_worth_inlining(&SimpleLit::Num(12.0), 11));
    assert!(is_lit_worth_inlining(&SimpleLit::Num(99.0), 10));
    assert!(!is_lit_worth_inlining(&SimpleLit::Num(100.0), 7));

    let mut body = vec![
        jsast::lets(vec![
            ("d1".into(), None),
            ("d2".into(), None),
            ("d2_many".into(), None),
        ]),
        jsast::assign_stmt(AssignTarget::ident("d1"), Expr::Num(4.0)),
        jsast::assign_stmt(AssignTarget::ident("d2"), Expr::Num(12.0)),
        jsast::assign_stmt(AssignTarget::ident("d2_many"), Expr::Num(16.0)),
    ];
    for _ in 0..11 {
        body.push(jsast::expr_stmt(jsast::call(
            jsast::id("use"),
            vec![jsast::id("d1"), jsast::id("d2_many")],
        )));
    }
    for _ in 0..10 {
        body.push(jsast::expr_stmt(jsast::call(
            jsast::id("use2"),
            vec![jsast::id("d2")],
        )));
    }
    let uninit: HashSet<String> = ["d1", "d2", "d2_many"]
        .into_iter()
        .map(str::to_owned)
        .collect();
    fold_constants_and_switches(&mut body, &uninit, &uninit);
    let js = jsast::stmt_to_string(&jsast::function("lit_thresh", vec![], body));
    assert!(
        !js.contains("d1 = 4") && !js.contains("d2 = 12"),
        "single-digit (11 reads) and 2-digit (10 reads) should propagate:\n{js}"
    );
    assert!(
        js.contains("d2_many = 16"),
        "2-digit literal with 11 reads must stay hoisted:\n{js}"
    );
}

#[test]
fn pass_a_removes_dead_write_only_obj_fields_and_fails_closed_on_escapes_and_reads() {
    // Positive: dead self-updating `position` and pure overwrite `flag` removed; `array` kept.
    let mut body = vec![
        jsast::lets(vec![("g".into(), None), ("h".into(), None)]),
        jsast::assign_stmt(
            AssignTarget::ident("g"),
            jsast::object_of(vec![
                (
                    "array",
                    jsast::new(jsast::id("Uint8Array"), vec![Expr::Num(64.0)]),
                ),
                ("position", Expr::Num(0.0)),
                ("flag", Expr::Bool(false)),
            ]),
        ),
        jsast::assign_stmt(AssignTarget::ident("h"), Expr::Num(0.0)),
        jsast::while_(
            jsast::binary(BinOp::StrictNe, jsast::id("h"), Expr::Num(64.0)),
            vec![
                jsast::assign_stmt(
                    AssignTarget::Index(
                        Box::new(jsast::id("g")),
                        Box::new(jsast::string("position")),
                    ),
                    jsast::binary(
                        BinOp::UShr,
                        jsast::binary(
                            BinOp::Add,
                            Expr::Index(
                                Box::new(jsast::id("g")),
                                Box::new(jsast::string("position")),
                            ),
                            Expr::Num(1.0),
                        ),
                        Expr::Num(0.0),
                    ),
                ),
                jsast::assign_stmt(
                    AssignTarget::member(jsast::id("g"), "flag"),
                    Expr::Bool(true),
                ),
                jsast::assign_stmt(
                    AssignTarget::ident("h"),
                    jsast::binary(
                        BinOp::UShr,
                        jsast::binary(BinOp::Add, jsast::id("h"), Expr::Num(1.0)),
                        Expr::Num(0.0),
                    ),
                ),
            ],
        ),
        Stmt::Return(Some(jsast::member(jsast::id("g"), "array"))),
    ];
    let locals: HashSet<String> = ["g", "h"].into_iter().map(str::to_owned).collect();
    assert!(remove_dead_write_only_obj_fields(&mut body, &locals));
    let js = jsast::stmt_to_string(&jsast::function("pass_a_pos", vec![], body));
    assert!(
        !js.contains("g[\"position\"] =")
            && !js.contains("g.position =")
            && !js.contains("g.flag ="),
        "dead write-only fields must be stripped:\n{js}"
    );
    assert!(
        js.contains("return g.array;"),
        "live `g.array` read must stay intact:\n{js}"
    );

    // Negative: escaping `g`, method call `g.fn()`, live read, and impure RHS fail closed.
    let mut neg = vec![
        jsast::lets(vec![
            ("esc".into(), None),
            ("meth".into(), None),
            ("impure".into(), None),
            ("nonnum".into(), None),
        ]),
        jsast::assign_stmt(
            AssignTarget::ident("esc"),
            jsast::object_of(vec![("p", Expr::Num(0.0))]),
        ),
        jsast::assign_stmt(AssignTarget::member(jsast::id("esc"), "p"), Expr::Num(1.0)),
        jsast::expr_stmt(jsast::call(jsast::id("sink"), vec![jsast::id("esc")])),
        jsast::assign_stmt(
            AssignTarget::ident("meth"),
            jsast::object_of(vec![("p", Expr::Num(0.0)), ("f", jsast::id("cb"))]),
        ),
        jsast::assign_stmt(AssignTarget::member(jsast::id("meth"), "p"), Expr::Num(1.0)),
        jsast::expr_stmt(jsast::method_call(jsast::id("meth"), "f", vec![])),
        jsast::assign_stmt(
            AssignTarget::ident("impure"),
            jsast::object_of(vec![("p", Expr::Num(0.0))]),
        ),
        jsast::assign_stmt(
            AssignTarget::member(jsast::id("impure"), "p"),
            jsast::call(jsast::id("side_effect"), vec![]),
        ),
        jsast::assign_stmt(
            AssignTarget::ident("nonnum"),
            jsast::object_of(vec![("p", jsast::id("unk"))]),
        ),
        jsast::assign_stmt(
            AssignTarget::member(jsast::id("nonnum"), "p"),
            jsast::binary(
                BinOp::Add,
                jsast::member(jsast::id("nonnum"), "p"),
                Expr::Num(1.0),
            ),
        ),
    ];
    let neg_locals: HashSet<String> = ["esc", "meth", "impure", "nonnum", "cb", "unk"]
        .into_iter()
        .map(str::to_owned)
        .collect();
    assert!(
        !remove_dead_write_only_obj_fields(&mut neg, &neg_locals),
        "escaping, method-called, impure-RHS, and non-numeric self-updating fields must fail closed"
    );
}

#[test]
fn pass_b_elides_fresh_typed_array_zero_fill_loops_and_consecutive_loops() {
    let mk_zero_loop = |arr: &str, idx: &str, sec: Option<&str>, len: f64| {
        let mut stmts = vec![
            jsast::assign_stmt(
                AssignTarget::index(jsast::id(arr), jsast::id(idx)),
                Expr::Num(0.0),
            ),
            jsast::assign_stmt(
                AssignTarget::ident(idx),
                jsast::binary(
                    BinOp::UShr,
                    jsast::binary(BinOp::Add, jsast::id(idx), Expr::Num(1.0)),
                    Expr::Num(0.0),
                ),
            ),
        ];
        if let Some(m) = sec {
            stmts.push(jsast::assign_stmt(
                AssignTarget::ident(m),
                jsast::binary(
                    BinOp::BitOr,
                    jsast::binary(BinOp::Add, jsast::id(m), Expr::Num(1.0)),
                    Expr::Num(0.0),
                ),
            ));
        }
        jsast::while_(
            jsast::binary(BinOp::StrictNe, jsast::id(idx), Expr::Num(len)),
            stmts,
        )
    };

    // 1. Two consecutive zero-fill loops sharing `h` and dead secondary `m` (one labeled `for(;;)`).
    let mut body = vec![
        jsast::lets(vec![
            ("g1".into(), None),
            ("g2".into(), None),
            ("t1".into(), None),
            ("t2".into(), None),
            ("h".into(), None),
            ("m".into(), None),
        ]),
        jsast::assign_stmt(
            AssignTarget::ident("g1"),
            jsast::object_of(vec![(
                "array",
                jsast::new(jsast::id("Uint8Array"), vec![Expr::Num(64.0)]),
            )]),
        ),
        jsast::assign_stmt(
            AssignTarget::ident("t1"),
            jsast::member(jsast::id("g1"), "array"),
        ),
        jsast::assign_stmt(AssignTarget::ident("h"), Expr::Num(0.0)),
        jsast::assign_stmt(AssignTarget::ident("m"), Expr::Num(0.0)),
        mk_zero_loop("t1", "h", Some("m"), 64.0),
        jsast::assign_stmt(
            AssignTarget::ident("g2"),
            jsast::object_of(vec![(
                "array",
                jsast::new(jsast::id("Uint8Array"), vec![Expr::Num(64.0)]),
            )]),
        ),
        jsast::assign_stmt(
            AssignTarget::ident("t2"),
            jsast::member(jsast::id("g2"), "array"),
        ),
        jsast::assign_stmt(AssignTarget::ident("h"), Expr::Num(0.0)),
        jsast::assign_stmt(AssignTarget::ident("m"), Expr::Num(0.0)),
        jsast::loop_forever(
            "L0",
            vec![jsast::if_else(
                jsast::binary(BinOp::StrictNe, jsast::id("h"), Expr::Num(64.0)),
                vec![
                    jsast::assign_stmt(
                        AssignTarget::index(jsast::id("t2"), jsast::id("h")),
                        Expr::Num(0.0),
                    ),
                    jsast::assign_stmt(
                        AssignTarget::ident("h"),
                        jsast::binary(
                            BinOp::UShr,
                            jsast::binary(BinOp::Add, jsast::id("h"), Expr::Num(1.0)),
                            Expr::Num(0.0),
                        ),
                    ),
                    jsast::assign_stmt(
                        AssignTarget::ident("m"),
                        jsast::binary(
                            BinOp::BitOr,
                            jsast::binary(BinOp::Add, jsast::id("m"), Expr::Num(1.0)),
                            Expr::Num(0.0),
                        ),
                    ),
                ],
                vec![jsast::break_("L0")],
            )],
        ),
        Stmt::Return(Some(jsast::array(vec![
            jsast::member(jsast::id("g1"), "array"),
            jsast::member(jsast::id("g2"), "array"),
        ]))),
    ];
    let locals: HashSet<String> = ["g1", "g2", "t1", "t2", "h", "m"]
        .into_iter()
        .map(str::to_owned)
        .collect();
    assert!(elide_fresh_typed_array_zero_fill_loops(&mut body, &locals));
    let js = jsast::stmt_to_string(&jsast::function("pass_b_two_loops", vec![], body));
    assert!(
        !js.contains("while") && !js.contains("for (;;)"),
        "both redundant zero-fill loops must be deleted:\n{js}"
    );

    // 2. Live induction variable `h` -> loop replaced with `h = 32;`.
    let mut live_idx = vec![
        jsast::lets(vec![("arr".into(), None), ("h".into(), None)]),
        jsast::assign_stmt(
            AssignTarget::ident("arr"),
            jsast::new(jsast::id("Uint32Array"), vec![Expr::Num(32.0)]),
        ),
        jsast::assign_stmt(AssignTarget::ident("h"), Expr::Num(0.0)),
        mk_zero_loop("arr", "h", None, 32.0),
        Stmt::Return(Some(jsast::array(vec![jsast::id("arr"), jsast::id("h")]))),
    ];
    let live_locals: HashSet<String> = ["arr", "h"].into_iter().map(str::to_owned).collect();
    assert!(elide_fresh_typed_array_zero_fill_loops(
        &mut live_idx,
        &live_locals
    ));
    let js_live = jsast::stmt_to_string(&jsast::function("pass_b_live_idx", vec![], live_idx));
    assert!(
        !js_live.contains("while") && js_live.contains("h = 32;"),
        "loop with live `h` must be replaced with `h = 32;`:\n{js_live}"
    );
}

#[test]
fn pass_b_fails_closed_on_nonzero_fill_float_typed_array_mutation_and_live_secondary() {
    let mk_loop = |arr: &str, fill_val: f64, bound: f64| {
        jsast::while_(
            jsast::binary(BinOp::StrictNe, jsast::id("h"), Expr::Num(bound)),
            vec![
                jsast::assign_stmt(
                    AssignTarget::index(jsast::id(arr), jsast::id("h")),
                    Expr::Num(fill_val),
                ),
                jsast::assign_stmt(
                    AssignTarget::ident("h"),
                    jsast::binary(
                        BinOp::UShr,
                        jsast::binary(BinOp::Add, jsast::id("h"), Expr::Num(1.0)),
                        Expr::Num(0.0),
                    ),
                ),
            ],
        )
    };
    let locals: HashSet<String> = ["arr", "h", "m"].into_iter().map(str::to_owned).collect();

    // Non-zero fill value `1`.
    let mut nonzero = vec![
        jsast::lets(vec![("arr".into(), None), ("h".into(), None)]),
        jsast::assign_stmt(
            AssignTarget::ident("arr"),
            jsast::new(jsast::id("Uint8Array"), vec![Expr::Num(16.0)]),
        ),
        jsast::assign_stmt(AssignTarget::ident("h"), Expr::Num(0.0)),
        mk_loop("arr", 1.0, 16.0),
        Stmt::Return(Some(jsast::id("arr"))),
    ];
    assert!(!elide_fresh_typed_array_zero_fill_loops(
        &mut nonzero,
        &locals
    ));

    // `Float64Array` excluded for `-0.0` safety.
    let mut f64_arr = vec![
        jsast::lets(vec![("arr".into(), None), ("h".into(), None)]),
        jsast::assign_stmt(
            AssignTarget::ident("arr"),
            jsast::new(jsast::id("Float64Array"), vec![Expr::Num(16.0)]),
        ),
        jsast::assign_stmt(AssignTarget::ident("h"), Expr::Num(0.0)),
        mk_loop("arr", 0.0, 16.0),
        Stmt::Return(Some(jsast::id("arr"))),
    ];
    assert!(!elide_fresh_typed_array_zero_fill_loops(
        &mut f64_arr,
        &locals
    ));

    // Array mutated before loop.
    let mut pre_mut = vec![
        jsast::lets(vec![("arr".into(), None), ("h".into(), None)]),
        jsast::assign_stmt(
            AssignTarget::ident("arr"),
            jsast::new(jsast::id("Uint8Array"), vec![Expr::Num(16.0)]),
        ),
        jsast::assign_stmt(
            AssignTarget::index(jsast::id("arr"), Expr::Num(0.0)),
            Expr::Num(7.0),
        ),
        jsast::assign_stmt(AssignTarget::ident("h"), Expr::Num(0.0)),
        mk_loop("arr", 0.0, 16.0),
        Stmt::Return(Some(jsast::id("arr"))),
    ];
    assert!(!elide_fresh_typed_array_zero_fill_loops(
        &mut pre_mut,
        &locals
    ));

    // Live secondary counter `m`.
    let mut live_sec = vec![
        jsast::lets(vec![
            ("arr".into(), None),
            ("h".into(), None),
            ("m".into(), None),
        ]),
        jsast::assign_stmt(
            AssignTarget::ident("arr"),
            jsast::new(jsast::id("Uint8Array"), vec![Expr::Num(16.0)]),
        ),
        jsast::assign_stmt(AssignTarget::ident("h"), Expr::Num(0.0)),
        jsast::assign_stmt(AssignTarget::ident("m"), Expr::Num(0.0)),
        jsast::while_(
            jsast::binary(BinOp::StrictNe, jsast::id("h"), Expr::Num(16.0)),
            vec![
                jsast::assign_stmt(
                    AssignTarget::index(jsast::id("arr"), jsast::id("h")),
                    Expr::Num(0.0),
                ),
                jsast::assign_stmt(
                    AssignTarget::ident("h"),
                    jsast::binary(
                        BinOp::UShr,
                        jsast::binary(BinOp::Add, jsast::id("h"), Expr::Num(1.0)),
                        Expr::Num(0.0),
                    ),
                ),
                jsast::assign_stmt(
                    AssignTarget::ident("m"),
                    jsast::binary(
                        BinOp::BitOr,
                        jsast::binary(BinOp::Add, jsast::id("m"), Expr::Num(1.0)),
                        Expr::Num(0.0),
                    ),
                ),
            ],
        ),
        Stmt::Return(Some(jsast::id("m"))),
    ];
    assert!(!elide_fresh_typed_array_zero_fill_loops(
        &mut live_sec,
        &locals
    ));
}

#[test]
fn pass_c_and_combined_pipeline_elide_obj_field_guarded_pod_flat_and_maybe_uninit_slices() {
    let mk_maybe_uninit_slice = |var: &str| {
        jsast::cond(
            jsast::binary(BinOp::StrictNe, jsast::id(var), jsast::undefined()),
            jsast::method_call(jsast::id(var), "slice", vec![]),
            jsast::undefined(),
        )
    };
    let mk_ta_guard = |buf: Expr| {
        jsast::binary(
            BinOp::And,
            jsast::call(
                jsast::member(jsast::id("ArrayBuffer"), "isView"),
                vec![buf.clone()],
            ),
            jsast::binary(
                BinOp::StrictEq,
                jsast::member(buf, "constructor"),
                jsast::id("Uint8Array"),
            ),
        )
    };

    // 1. Full end-to-end Pass A + B + C: dead `g["position"]` + zero-fill loop + `n !== void 0 ? n.slice() : void 0`.
    let mut combined = vec![
        jsast::lets(vec![
            ("g".into(), None),
            ("t".into(), None),
            ("h".into(), None),
            ("m".into(), None),
            ("n".into(), None),
            ("p".into(), None),
        ]),
        jsast::assign_stmt(
            AssignTarget::ident("g"),
            jsast::object_of(vec![
                (
                    "array",
                    jsast::new(jsast::id("Uint8Array"), vec![Expr::Num(64.0)]),
                ),
                ("position", Expr::Num(0.0)),
            ]),
        ),
        jsast::assign_stmt(
            AssignTarget::ident("t"),
            jsast::member(jsast::id("g"), "array"),
        ),
        jsast::assign_stmt(AssignTarget::ident("h"), Expr::Num(0.0)),
        jsast::assign_stmt(AssignTarget::ident("m"), Expr::Num(0.0)),
        jsast::while_(
            jsast::binary(BinOp::StrictNe, jsast::id("h"), Expr::Num(64.0)),
            vec![
                jsast::assign_stmt(
                    AssignTarget::index(jsast::id("t"), jsast::id("h")),
                    Expr::Num(0.0),
                ),
                jsast::assign_stmt(
                    AssignTarget::Index(
                        Box::new(jsast::id("g")),
                        Box::new(jsast::string("position")),
                    ),
                    jsast::binary(
                        BinOp::UShr,
                        jsast::binary(
                            BinOp::Add,
                            Expr::Index(
                                Box::new(jsast::id("g")),
                                Box::new(jsast::string("position")),
                            ),
                            Expr::Num(1.0),
                        ),
                        Expr::Num(0.0),
                    ),
                ),
                jsast::assign_stmt(
                    AssignTarget::ident("h"),
                    jsast::binary(
                        BinOp::UShr,
                        jsast::binary(BinOp::Add, jsast::id("h"), Expr::Num(1.0)),
                        Expr::Num(0.0),
                    ),
                ),
                jsast::assign_stmt(
                    AssignTarget::ident("m"),
                    jsast::binary(
                        BinOp::BitOr,
                        jsast::binary(BinOp::Add, jsast::id("m"), Expr::Num(1.0)),
                        Expr::Num(0.0),
                    ),
                ),
            ],
        ),
        jsast::assign_stmt(
            AssignTarget::ident("n"),
            jsast::member(jsast::id("g"), "array"),
        ),
        jsast::assign_stmt(AssignTarget::ident("p"), mk_maybe_uninit_slice("n")),
        Stmt::Return(Some(jsast::id("p"))),
    ];
    let comb_locals: HashSet<String> = ["g", "t", "h", "m", "n", "p"]
        .into_iter()
        .map(str::to_owned)
        .collect();
    fold_constants_and_switches(&mut combined, &comb_locals, &comb_locals);
    let js_comb = jsast::stmt_to_string(&jsast::function("combined_abc", vec![], combined));
    assert!(
        !js_comb.contains("while")
            && !js_comb.contains(".slice()")
            && !js_comb.contains("position\" =")
            && !js_comb.contains("g.position =")
            && js_comb.contains("p = n;"),
        "Pass A + B + C must remove position writes, zero-fill loop, and MaybeUninit slice:\n{js_comb}"
    );

    // 2. Guarded PodFlat window read (`new Uint8Array(__rt.read_array(...))` slow branch) + MaybeUninit slice.
    let p_buf = jsast::member(jsast::id("ptr"), ptr::BUF);
    let p_off = jsast::member(jsast::id("ptr"), ptr::OFF);
    let guarded_detached = jsast::cond(
        mk_ta_guard(p_buf.clone()),
        jsast::method_call(
            p_buf,
            "slice",
            vec![
                p_off.clone(),
                jsast::binary(BinOp::Add, p_off, Expr::Num(64.0)),
            ],
        ),
        jsast::new(
            jsast::id("Uint8Array"),
            vec![jsast::call(
                jsast::member(jsast::id("__rt"), ShimHelper::ReadArray.name()),
                vec![jsast::id("ptr"), Expr::Num(64.0)],
            )],
        ),
    );
    let mut pod_body = vec![
        jsast::lets(vec![("n".into(), None), ("q".into(), None)]),
        jsast::assign_stmt(AssignTarget::ident("n"), guarded_detached),
        jsast::assign_stmt(AssignTarget::ident("q"), mk_maybe_uninit_slice("n")),
        Stmt::Return(Some(jsast::id("q"))),
    ];
    let pod_locals: HashSet<String> = ["ptr", "n", "q"].into_iter().map(str::to_owned).collect();
    assert!(elide_dead_source_slices(&mut pod_body, &pod_locals));
    let js_pod = jsast::stmt_to_string(&jsast::function(
        "pod_flat_slice",
        vec!["ptr".into()],
        pod_body,
    ));
    assert!(
        js_pod.contains("q = n;") && !js_pod.contains("n.slice()"),
        "guarded detached PodFlat window read should elide MaybeUninit slice:\n{js_pod}"
    );
}

#[test]
fn pass_c_fails_closed_on_alias_mutation_escape_maybe_undefined_and_uncloned_read_array() {
    let mk_maybe_uninit_slice = |var: &str| {
        jsast::cond(
            jsast::binary(BinOp::StrictNe, jsast::id(var), jsast::undefined()),
            jsast::method_call(jsast::id(var), "slice", vec![]),
            jsast::undefined(),
        )
    };
    let locals: HashSet<String> = ["g", "t", "n", "p", "c", "ptr", "k"]
        .into_iter()
        .map(str::to_owned)
        .collect();

    // 1. Alias `t = g.array` mutated AFTER `p = n.slice()`.
    let mut alias_mut = vec![
        jsast::lets(vec![
            ("g".into(), None),
            ("t".into(), None),
            ("n".into(), None),
            ("p".into(), None),
        ]),
        jsast::assign_stmt(
            AssignTarget::ident("g"),
            jsast::object_of(vec![(
                "array",
                jsast::new(jsast::id("Uint8Array"), vec![Expr::Num(64.0)]),
            )]),
        ),
        jsast::assign_stmt(
            AssignTarget::ident("t"),
            jsast::member(jsast::id("g"), "array"),
        ),
        jsast::assign_stmt(
            AssignTarget::ident("n"),
            jsast::member(jsast::id("g"), "array"),
        ),
        jsast::assign_stmt(
            AssignTarget::ident("p"),
            jsast::method_call(jsast::id("n"), "slice", vec![]),
        ),
        jsast::assign_stmt(
            AssignTarget::index(jsast::id("t"), Expr::Num(0.0)),
            Expr::Num(99.0),
        ),
        Stmt::Return(Some(jsast::id("p"))),
    ];
    assert!(
        !elide_dead_source_slices(&mut alias_mut, &locals),
        "mutation of sibling alias `t` after `.slice()` must preserve `.slice()`"
    );

    // 2. `g` escapes after `.slice()`.
    let mut obj_esc = vec![
        jsast::lets(vec![
            ("g".into(), None),
            ("n".into(), None),
            ("p".into(), None),
        ]),
        jsast::assign_stmt(
            AssignTarget::ident("g"),
            jsast::object_of(vec![(
                "array",
                jsast::new(jsast::id("Uint8Array"), vec![Expr::Num(64.0)]),
            )]),
        ),
        jsast::assign_stmt(
            AssignTarget::ident("n"),
            jsast::member(jsast::id("g"), "array"),
        ),
        jsast::assign_stmt(
            AssignTarget::ident("p"),
            jsast::method_call(jsast::id("n"), "slice", vec![]),
        ),
        Stmt::Return(Some(jsast::array(vec![jsast::id("p"), jsast::id("g")]))),
    ];
    assert!(
        !elide_dead_source_slices(&mut obj_esc, &locals),
        "escaping owning object literal `g` must preserve `.slice()`"
    );

    // 3. `n` conditionally initialized (potentially `undefined` at ternary).
    let mut maybe_undef = vec![
        jsast::lets(vec![("n".into(), None), ("p".into(), None)]),
        jsast::if_(
            jsast::id("c"),
            vec![jsast::assign_stmt(
                AssignTarget::ident("n"),
                jsast::new(jsast::id("Uint8Array"), vec![Expr::Num(64.0)]),
            )],
        ),
        jsast::assign_stmt(AssignTarget::ident("p"), mk_maybe_uninit_slice("n")),
        Stmt::Return(Some(jsast::id("p"))),
    ];
    assert!(
        !elide_dead_source_slices(&mut maybe_undef, &locals),
        "conditionally initialized `n` may be undefined and must not drop the guard"
    );

    // 4. Guarded read whose slow branch returns uncloned `read_array` (aliases plain slots!).
    let p_buf = jsast::member(jsast::id("ptr"), ptr::BUF);
    let p_off = jsast::member(jsast::id("ptr"), ptr::OFF);
    let uncloned_slow = jsast::seq(vec![
        jsast::assign(
            AssignTarget::ident("k"),
            jsast::call(
                jsast::member(jsast::id("__rt"), ShimHelper::ReadArray.name()),
                vec![jsast::id("ptr"), Expr::Num(64.0)],
            ),
        ),
        jsast::cond(
            jsast::call(
                jsast::member(jsast::id("ArrayBuffer"), "isView"),
                vec![jsast::id("k")],
            ),
            jsast::id("k"),
            jsast::new(jsast::id("Uint8Array"), vec![jsast::id("k")]),
        ),
    ]);
    let guarded_aliased = jsast::cond(
        jsast::binary(
            BinOp::And,
            jsast::call(
                jsast::member(jsast::id("ArrayBuffer"), "isView"),
                vec![p_buf.clone()],
            ),
            jsast::binary(
                BinOp::StrictEq,
                jsast::member(p_buf.clone(), "constructor"),
                jsast::id("Uint8Array"),
            ),
        ),
        jsast::method_call(
            p_buf,
            "slice",
            vec![
                p_off.clone(),
                jsast::binary(BinOp::Add, p_off, Expr::Num(64.0)),
            ],
        ),
        uncloned_slow,
    );
    let mut aliased_body = vec![
        jsast::lets(vec![
            ("n".into(), None),
            ("p".into(), None),
            ("k".into(), None),
        ]),
        jsast::assign_stmt(AssignTarget::ident("n"), guarded_aliased),
        jsast::assign_stmt(
            AssignTarget::ident("p"),
            jsast::method_call(jsast::id("n"), "slice", vec![]),
        ),
        Stmt::Return(Some(jsast::id("p"))),
    ];
    assert!(
        !elide_dead_source_slices(&mut aliased_body, &locals),
        "uncloned read_array slow branch may alias plain slots and must preserve `.slice()`"
    );
}

#[test]
fn zero_fill_elision_handles_loc_zero_offset_and_return_exit_plus_single_field_unwrap() {
    let loc = || {
        Stmt::Loc(mires_jsast::jsast::Loc {
            file: std::sync::Arc::from("test.rs"),
            line: 1,
            col: 0,
        })
    };
    let locals: HashSet<String> = ["g", "t", "z", "h", "m", "n", "p"]
        .into_iter()
        .map(str::to_owned)
        .collect();

    // 1. Source-mapped (`Stmt::Loc`) zero-fill loop with `z + h` index (`z = 0`) and
    //    unconditional `Return` exit tail inside `LoopForever`, plus wrapper object unwrap.
    let mut body = vec![
        jsast::lets(vec![
            ("g".into(), None),
            ("t".into(), None),
            ("z".into(), None),
            ("h".into(), None),
            ("m".into(), None),
            ("n".into(), None),
        ]),
        loc(),
        jsast::assign_stmt(
            AssignTarget::ident("g"),
            jsast::object_of(vec![
                (
                    "array",
                    jsast::new(jsast::id("Uint8Array"), vec![Expr::Num(16.0)]),
                ),
                ("position", Expr::Num(0.0)),
            ]),
        ),
        loc(),
        Stmt::ExprStmt(Expr::Seq(vec![
            jsast::assign(
                AssignTarget::ident("t"),
                jsast::member(jsast::id("g"), "array"),
            ),
            jsast::assign(AssignTarget::ident("z"), Expr::Num(0.0)),
        ])),
        jsast::assign_stmt(AssignTarget::ident("h"), Expr::Num(0.0)),
        jsast::assign_stmt(AssignTarget::ident("m"), Expr::Num(0.0)),
        loc(),
        Stmt::LoopForever(vec![
            loc(),
            jsast::if_else(
                jsast::binary(BinOp::StrictNe, jsast::id("h"), Expr::Num(16.0)),
                vec![
                    loc(),
                    jsast::assign_stmt(
                        AssignTarget::index(
                            jsast::id("t"),
                            jsast::binary(BinOp::Add, jsast::id("z"), jsast::id("h")),
                        ),
                        Expr::Num(0.0),
                    ),
                    jsast::assign_stmt(
                        AssignTarget::ident("h"),
                        jsast::binary(
                            BinOp::UShr,
                            jsast::binary(BinOp::Add, jsast::id("h"), Expr::Num(1.0)),
                            Expr::Num(0.0),
                        ),
                    ),
                    jsast::assign_stmt(
                        AssignTarget::ident("m"),
                        jsast::binary(
                            BinOp::BitOr,
                            jsast::binary(BinOp::Add, jsast::id("m"), Expr::Num(1.0)),
                            Expr::Num(0.0),
                        ),
                    ),
                ],
                vec![
                    loc(),
                    jsast::assign_stmt(
                        AssignTarget::ident("n"),
                        jsast::member(jsast::id("g"), "array"),
                    ),
                    Stmt::Return(Some(jsast::id("n"))),
                ],
            ),
        ]),
    ];
    let uninit = locals.clone();
    fold_constants_and_switches(&mut body, &uninit, &locals);
    let js = jsast::stmt_to_string(&jsast::function("ret_exit_zero_fill", vec![], body));
    assert!(
        !js.contains("for (;;)")
            && !js.contains("position")
            && js.contains("g = new Uint8Array(16)"),
        "zero-fill loop with Stmt::Loc, zero offset, return exit, and wrapper object must collapse:\n{js}"
    );

    // 2. Fail closed when the zero-offset local `z` is mutated inside the loop.
    let mut mut_zero = vec![
        jsast::lets(vec![
            ("t".into(), None),
            ("z".into(), None),
            ("h".into(), None),
        ]),
        jsast::assign_stmt(
            AssignTarget::ident("t"),
            jsast::new(jsast::id("Uint8Array"), vec![Expr::Num(16.0)]),
        ),
        jsast::assign_stmt(AssignTarget::ident("z"), Expr::Num(0.0)),
        jsast::assign_stmt(AssignTarget::ident("h"), Expr::Num(0.0)),
        jsast::while_(
            jsast::binary(BinOp::StrictNe, jsast::id("h"), Expr::Num(16.0)),
            vec![
                jsast::assign_stmt(
                    AssignTarget::index(
                        jsast::id("t"),
                        jsast::binary(BinOp::Add, jsast::id("z"), jsast::id("h")),
                    ),
                    Expr::Num(0.0),
                ),
                jsast::assign_stmt(
                    AssignTarget::ident("h"),
                    jsast::binary(BinOp::Add, jsast::id("h"), Expr::Num(1.0)),
                ),
                jsast::assign_stmt(
                    AssignTarget::ident("z"),
                    jsast::binary(
                        BinOp::BitOr,
                        jsast::binary(BinOp::Add, jsast::id("z"), Expr::Num(1.0)),
                        Expr::Num(0.0),
                    ),
                ),
            ],
        ),
        Stmt::Return(Some(jsast::id("t"))),
    ];
    assert!(
        !elide_fresh_typed_array_zero_fill_loops(&mut mut_zero, &locals),
        "mutating zero-offset local `z` in loop must fail closed"
    );

    // 3. Preserve `h = 16;` when the `Return` exit tail reads the induction variable `h`.
    let mut live_idx_exit = vec![
        jsast::lets(vec![("t".into(), None), ("h".into(), None)]),
        jsast::assign_stmt(
            AssignTarget::ident("t"),
            jsast::new(jsast::id("Uint8Array"), vec![Expr::Num(16.0)]),
        ),
        jsast::assign_stmt(AssignTarget::ident("h"), Expr::Num(0.0)),
        Stmt::LoopForever(vec![jsast::if_else(
            jsast::binary(BinOp::StrictNe, jsast::id("h"), Expr::Num(16.0)),
            vec![
                jsast::assign_stmt(
                    AssignTarget::index(jsast::id("t"), jsast::id("h")),
                    Expr::Num(0.0),
                ),
                jsast::assign_stmt(
                    AssignTarget::ident("h"),
                    jsast::binary(BinOp::Add, jsast::id("h"), Expr::Num(1.0)),
                ),
            ],
            vec![Stmt::Return(Some(jsast::id("h")))],
        )]),
    ];
    assert!(elide_fresh_typed_array_zero_fill_loops(
        &mut live_idx_exit,
        &locals
    ));
    let js_live = jsast::stmt_to_string(&jsast::function("live_idx", vec![], live_idx_exit));
    assert!(
        !js_live.contains("for (;;)") && js_live.contains("h = 16;"),
        "live induction variable read in exit tail must emit `h = 16;`:\n{js_live}"
    );
}

#[test]
fn zero_fill_elision_handles_slot_wrappers_and_sfp() {
    let mk_maybe_uninit_slice = |var: &str| {
        jsast::cond(
            jsast::binary(BinOp::StrictNe, jsast::id(var), Expr::Undefined),
            jsast::method_call(jsast::id(var), "slice", vec![]),
            Expr::Undefined,
        )
    };

    // 1. Slot-wrapped fresh TA (`chacha20poly1305` `$bl`/`$Y`/`$P`):
    //    `c = new Uint8Array(64); e = { $b: c, $o: 0 }; ... e.$b[e.$o + b] = 0 ...`
    //    Full cascade deletes loop, removes dead `e = { $b: c, $o: 0 }`, and elides `.slice()`.
    let mut slot_wrap = vec![
        jsast::lets(vec![
            ("c".into(), None),
            ("e".into(), None),
            ("b".into(), None),
            ("d".into(), None),
        ]),
        jsast::assign_stmt(
            AssignTarget::ident("c"),
            jsast::new(jsast::id("Uint8Array"), vec![Expr::Num(64.0)]),
        ),
        jsast::assign_stmt(
            AssignTarget::ident("e"),
            jsast::object_of(vec![
                (mires_jsast::ptr::BUF, jsast::id("c")),
                (mires_jsast::ptr::OFF, Expr::Num(0.0)),
            ]),
        ),
        jsast::assign_stmt(AssignTarget::ident("b"), Expr::Num(0.0)),
        jsast::assign_stmt(AssignTarget::ident("d"), Expr::Num(0.0)),
        Stmt::LoopForever(vec![jsast::if_else(
            jsast::binary(BinOp::StrictNe, jsast::id("b"), Expr::Num(64.0)),
            vec![
                jsast::assign_stmt(
                    AssignTarget::index(
                        jsast::member(jsast::id("e"), mires_jsast::ptr::BUF),
                        jsast::binary(
                            BinOp::Add,
                            jsast::member(jsast::id("e"), mires_jsast::ptr::OFF),
                            jsast::id("b"),
                        ),
                    ),
                    Expr::Num(0.0),
                ),
                jsast::assign_stmt(
                    AssignTarget::ident("b"),
                    jsast::binary(
                        BinOp::UShr,
                        jsast::binary(BinOp::Add, jsast::id("b"), Expr::Num(1.0)),
                        Expr::Num(0.0),
                    ),
                ),
                jsast::assign_stmt(
                    AssignTarget::ident("d"),
                    jsast::binary(
                        BinOp::BitOr,
                        jsast::binary(BinOp::Add, jsast::id("d"), Expr::Num(1.0)),
                        Expr::Num(0.0),
                    ),
                ),
            ],
            vec![Stmt::Return(Some(mk_maybe_uninit_slice("c")))],
        )]),
    ];
    let slot_locals: HashSet<String> = ["c", "e", "b", "d"]
        .into_iter()
        .map(str::to_owned)
        .collect();
    fold_constants_and_switches(&mut slot_wrap, &slot_locals, &slot_locals);
    let js_slot = jsast::stmt_to_string(&jsast::function("slot_wrap", vec![], slot_wrap));
    assert!(
        !js_slot.contains("for (;;)")
            && !js_slot.contains("$b:")
            && !js_slot.contains(".slice()")
            && js_slot.contains("return c;"),
        "slot-wrapped fresh TA loop + dead slot + MaybeUninit slice must collapse:\n{js_slot}"
    );

    // 2. `ArrayBuilder` + `__rt.sfp` inside `Expr::Seq` (`chacha20poly1305` `$al`):
    let mut sfp_builder = vec![
        jsast::lets(vec![
            ("i".into(), None),
            ("o".into(), None),
            ("j".into(), None),
            ("p".into(), None),
            ("q".into(), None),
            ("t".into(), None),
        ]),
        jsast::expr_stmt(jsast::seq(vec![
            jsast::assign(
                AssignTarget::ident("i"),
                jsast::object_of(vec![
                    (
                        "array",
                        jsast::new(jsast::id("Uint8Array"), vec![Expr::Num(64.0)]),
                    ),
                    ("position", Expr::Num(0.0)),
                ]),
            ),
            jsast::assign(AssignTarget::ident("j"), Expr::Num(0.0)),
        ])),
        jsast::assign_stmt(
            AssignTarget::ident("o"),
            jsast::rt_call(
                ShimHelper::Sfp.name(),
                vec![
                    jsast::object_of(vec![
                        (
                            mires_jsast::ptr::BUF,
                            jsast::member(jsast::id("i"), "array"),
                        ),
                        (mires_jsast::ptr::OFF, Expr::Num(0.0)),
                    ]),
                    Expr::Num(64.0),
                ],
            ),
        ),
        jsast::assign_stmt(AssignTarget::ident("p"), Expr::Num(0.0)),
        jsast::while_(
            jsast::binary(BinOp::StrictNe, jsast::id("j"), Expr::Num(64.0)),
            vec![
                jsast::assign_stmt(
                    AssignTarget::index(
                        jsast::member(jsast::id("o"), mires_jsast::ptr::BUF),
                        jsast::binary(
                            BinOp::Add,
                            jsast::member(jsast::id("o"), mires_jsast::ptr::OFF),
                            jsast::id("j"),
                        ),
                    ),
                    Expr::Num(0.0),
                ),
                jsast::assign_stmt(
                    AssignTarget::Index(
                        Box::new(jsast::id("i")),
                        Box::new(jsast::string("position")),
                    ),
                    jsast::binary(
                        BinOp::UShr,
                        jsast::binary(
                            BinOp::Add,
                            Expr::Index(
                                Box::new(jsast::id("i")),
                                Box::new(jsast::string("position")),
                            ),
                            Expr::Num(1.0),
                        ),
                        Expr::Num(0.0),
                    ),
                ),
                jsast::assign_stmt(
                    AssignTarget::ident("j"),
                    jsast::binary(
                        BinOp::UShr,
                        jsast::binary(BinOp::Add, jsast::id("j"), Expr::Num(1.0)),
                        Expr::Num(0.0),
                    ),
                ),
                jsast::assign_stmt(
                    AssignTarget::ident("p"),
                    jsast::binary(
                        BinOp::BitOr,
                        jsast::binary(BinOp::Add, jsast::id("p"), Expr::Num(1.0)),
                        Expr::Num(0.0),
                    ),
                ),
            ],
        ),
        jsast::assign_stmt(
            AssignTarget::ident("q"),
            jsast::member(jsast::id("i"), "array"),
        ),
        jsast::assign_stmt(AssignTarget::ident("t"), mk_maybe_uninit_slice("q")),
        Stmt::Return(Some(jsast::id("t"))),
    ];
    let sfp_locals: HashSet<String> = ["i", "o", "j", "p", "q", "t"]
        .into_iter()
        .map(str::to_owned)
        .collect();
    fold_constants_and_switches(&mut sfp_builder, &sfp_locals, &sfp_locals);
    let js_sfp = jsast::stmt_to_string(&jsast::function("sfp_builder", vec![], sfp_builder));
    assert!(
        !js_sfp.contains("while")
            && !js_sfp.contains("position")
            && !js_sfp.contains("sfp(")
            && !js_sfp.contains(".slice()")
            && js_sfp.contains("i = new Uint8Array(64)"),
        "ArrayBuilder + __rt.sfp + Seq init must collapse completely:\n{js_sfp}"
    );
}

#[test]
fn zero_fill_elision_handles_sha2_saturating_inc_and_fails_closed() {
    // 1. `sha2` shape: const bound local `g = 32`, leading header copy `d = c`,
    //    and saturating `u32` increment `b = c + 1; c = b > 4294967295 ? 4294967295 : b < 0 ? 0 : b`.
    let mk_sha2_body = |max_clamp: f64, return_expr: Expr| {
        vec![
            jsast::lets(vec![
                ("b".into(), None),
                ("c".into(), None),
                ("d".into(), None),
                ("e".into(), None),
                ("g".into(), None),
                ("h".into(), None),
            ]),
            jsast::assign_stmt(
                AssignTarget::ident("e"),
                jsast::new(jsast::id("Uint8Array"), vec![Expr::Num(32.0)]),
            ),
            jsast::expr_stmt(jsast::seq(vec![
                jsast::seq(vec![
                    jsast::assign(AssignTarget::ident("h"), Expr::Num(0.0)),
                    jsast::assign(AssignTarget::ident("g"), Expr::Num(32.0)),
                ]),
                jsast::assign(AssignTarget::ident("c"), Expr::Num(0.0)),
            ])),
            Stmt::LoopForever(vec![
                jsast::assign_stmt(AssignTarget::ident("d"), jsast::id("c")),
                jsast::if_else(
                    jsast::binary(BinOp::Lt, jsast::id("d"), jsast::id("g")),
                    vec![
                        jsast::assign_stmt(
                            AssignTarget::index(
                                jsast::id("e"),
                                jsast::binary(BinOp::Add, jsast::id("h"), jsast::id("d")),
                            ),
                            Expr::Num(0.0),
                        ),
                        jsast::assign_stmt(
                            AssignTarget::ident("b"),
                            jsast::binary(BinOp::Add, jsast::id("c"), Expr::Num(1.0)),
                        ),
                        jsast::assign_stmt(
                            AssignTarget::ident("c"),
                            jsast::cond(
                                jsast::binary(BinOp::Gt, jsast::id("b"), Expr::Num(max_clamp)),
                                Expr::Num(max_clamp),
                                jsast::cond(
                                    jsast::binary(BinOp::Lt, jsast::id("b"), Expr::Num(0.0)),
                                    Expr::Num(0.0),
                                    jsast::id("b"),
                                ),
                            ),
                        ),
                    ],
                    vec![Stmt::Return(Some(return_expr))],
                ),
            ]),
        ]
    };
    let sha2_locals: HashSet<String> = ["b", "c", "d", "e", "g", "h"]
        .into_iter()
        .map(str::to_owned)
        .collect();
    let mut sha2_ok = mk_sha2_body(4_294_967_295.0, jsast::id("e"));
    assert!(elide_fresh_typed_array_zero_fill_loops(
        &mut sha2_ok,
        &sha2_locals
    ));
    let js_sha2 = jsast::stmt_to_string(&jsast::function("sha2_ok", vec![], sha2_ok));
    assert!(
        !js_sha2.contains("for (;;)") && js_sha2.contains("return e;"),
        "sha2 saturating zero-fill loop must elide cleanly:\n{js_sha2}"
    );

    // 4. Fail-closed negatives:
    //    (a) Clamp max < bound (`16 < 32`) -> saturates mid-loop, MUST fail closed.
    let mut sha2_sat = mk_sha2_body(16.0, jsast::id("e"));
    assert!(!elide_fresh_typed_array_zero_fill_loops(
        &mut sha2_sat,
        &sha2_locals
    ));
    //    (b) Live header copy `d` read in exit tail -> MUST fail closed.
    let mut sha2_live_d = mk_sha2_body(4_294_967_295.0, jsast::id("d"));
    assert!(!elide_fresh_typed_array_zero_fill_loops(
        &mut sha2_live_d,
        &sha2_locals
    ));
    //    (c) Live saturating temp `b` read in exit tail -> MUST fail closed.
    let mut sha2_live_b = mk_sha2_body(4_294_967_295.0, jsast::id("b"));
    assert!(!elide_fresh_typed_array_zero_fill_loops(
        &mut sha2_live_b,
        &sha2_locals
    ));
    let slot_locals: HashSet<String> = ["b", "c", "e"].into_iter().map(str::to_owned).collect();
    //    (d) Non-zero slot offset `$o: 1` or pre-mutated backing TA -> MUST fail closed.
    let mut nonzero_off = vec![
        jsast::lets(vec![
            ("c".into(), None),
            ("e".into(), None),
            ("b".into(), None),
        ]),
        jsast::assign_stmt(
            AssignTarget::ident("c"),
            jsast::new(jsast::id("Uint8Array"), vec![Expr::Num(16.0)]),
        ),
        jsast::assign_stmt(
            AssignTarget::ident("e"),
            jsast::object_of(vec![
                (mires_jsast::ptr::BUF, jsast::id("c")),
                (mires_jsast::ptr::OFF, Expr::Num(1.0)),
            ]),
        ),
        jsast::assign_stmt(AssignTarget::ident("b"), Expr::Num(0.0)),
        jsast::while_(
            jsast::binary(BinOp::StrictNe, jsast::id("b"), Expr::Num(16.0)),
            vec![
                jsast::assign_stmt(
                    AssignTarget::index(
                        jsast::member(jsast::id("e"), mires_jsast::ptr::BUF),
                        jsast::binary(
                            BinOp::Add,
                            jsast::member(jsast::id("e"), mires_jsast::ptr::OFF),
                            jsast::id("b"),
                        ),
                    ),
                    Expr::Num(0.0),
                ),
                jsast::assign_stmt(
                    AssignTarget::ident("b"),
                    jsast::binary(BinOp::Add, jsast::id("b"), Expr::Num(1.0)),
                ),
            ],
        ),
        Stmt::Return(Some(jsast::id("c"))),
    ];
    assert!(!elide_fresh_typed_array_zero_fill_loops(
        &mut nonzero_off,
        &slot_locals
    ));
    //    (e) Backing TA mutated via `c[0] = 7` after slot wrapper creation -> MUST fail closed.
    let mut aliased_mut = vec![
        jsast::lets(vec![
            ("c".into(), None),
            ("e".into(), None),
            ("b".into(), None),
        ]),
        jsast::assign_stmt(
            AssignTarget::ident("c"),
            jsast::new(jsast::id("Uint8Array"), vec![Expr::Num(16.0)]),
        ),
        jsast::assign_stmt(
            AssignTarget::ident("e"),
            jsast::object_of(vec![
                (mires_jsast::ptr::BUF, jsast::id("c")),
                (mires_jsast::ptr::OFF, Expr::Num(0.0)),
            ]),
        ),
        jsast::assign_stmt(
            AssignTarget::index(jsast::id("c"), Expr::Num(0.0)),
            Expr::Num(7.0),
        ),
        jsast::assign_stmt(AssignTarget::ident("b"), Expr::Num(0.0)),
        jsast::while_(
            jsast::binary(BinOp::StrictNe, jsast::id("b"), Expr::Num(16.0)),
            vec![
                jsast::assign_stmt(
                    AssignTarget::index(
                        jsast::member(jsast::id("e"), mires_jsast::ptr::BUF),
                        jsast::binary(
                            BinOp::Add,
                            jsast::member(jsast::id("e"), mires_jsast::ptr::OFF),
                            jsast::id("b"),
                        ),
                    ),
                    Expr::Num(0.0),
                ),
                jsast::assign_stmt(
                    AssignTarget::ident("b"),
                    jsast::binary(BinOp::Add, jsast::id("b"), Expr::Num(1.0)),
                ),
            ],
        ),
        Stmt::Return(Some(jsast::id("c"))),
    ];
    assert!(!elide_fresh_typed_array_zero_fill_loops(
        &mut aliased_mut,
        &slot_locals
    ));
    //    (f) 3-arg `__rt.slice_from_parts(..., true)` (byte-view mode) -> MUST fail closed.
    let mut three_arg_sfp = vec![
        jsast::lets(vec![
            ("c".into(), None),
            ("e".into(), None),
            ("b".into(), None),
        ]),
        jsast::assign_stmt(
            AssignTarget::ident("c"),
            jsast::new(jsast::id("Uint8Array"), vec![Expr::Num(16.0)]),
        ),
        jsast::assign_stmt(
            AssignTarget::ident("e"),
            jsast::rt_call(
                ShimHelper::SliceFromParts.name(),
                vec![
                    jsast::object_of(vec![
                        (mires_jsast::ptr::BUF, jsast::id("c")),
                        (mires_jsast::ptr::OFF, Expr::Num(0.0)),
                    ]),
                    Expr::Num(16.0),
                    Expr::Bool(true),
                ],
            ),
        ),
        jsast::assign_stmt(AssignTarget::ident("b"), Expr::Num(0.0)),
        jsast::while_(
            jsast::binary(BinOp::StrictNe, jsast::id("b"), Expr::Num(16.0)),
            vec![
                jsast::assign_stmt(
                    AssignTarget::index(
                        jsast::member(jsast::id("e"), mires_jsast::ptr::BUF),
                        jsast::binary(
                            BinOp::Add,
                            jsast::member(jsast::id("e"), mires_jsast::ptr::OFF),
                            jsast::id("b"),
                        ),
                    ),
                    Expr::Num(0.0),
                ),
                jsast::assign_stmt(
                    AssignTarget::ident("b"),
                    jsast::binary(BinOp::Add, jsast::id("b"), Expr::Num(1.0)),
                ),
            ],
        ),
        Stmt::Return(Some(jsast::id("c"))),
    ];
    assert!(!elide_fresh_typed_array_zero_fill_loops(
        &mut three_arg_sfp,
        &slot_locals
    ));
}

#[test]
fn cse_unwindow_fuses_seq_index_reads_while_preserving_fast_path_and_barriers() {
    let mk_idx = |tmp: &str, arg: &str, off: f64| {
        let key = if off == 0.0 {
            jsast::member(jsast::id(tmp), ptr::OFF)
        } else {
            jsast::binary(
                BinOp::Add,
                jsast::member(jsast::id(tmp), ptr::OFF),
                Expr::Num(off),
            )
        };
        jsast::index(
            jsast::seq(vec![
                jsast::assign(
                    AssignTarget::ident(tmp),
                    jsast::rt_call(
                        ShimHelper::Unwindow.name(),
                        vec![jsast::id(arg), Expr::Num(4.0)],
                    ),
                ),
                jsast::member(jsast::id(tmp), ptr::BUF),
            ]),
            key,
        )
    };

    let mut decl = Stmt::FunctionDecl {
        name: "seed_reads".into(),
        params: vec!["e".into(), "cond".into()],
        body: vec![
            jsast::lets(vec![
                ("t0".into(), None),
                ("t1".into(), None),
                ("t2".into(), None),
                ("t3".into(), None),
                ("a".into(), None),
                ("b".into(), None),
                ("c".into(), None),
                ("d".into(), None),
            ]),
            jsast::assign_stmt(AssignTarget::ident("a"), mk_idx("t0", "e", 0.0)),
            jsast::assign_stmt(AssignTarget::ident("b"), mk_idx("t1", "e", 1.0)),
            // Short-circuit branch must NOT leak a new binding out, and a property write must
            // clear `avail` so `t3` stays un-CSE'd.
            jsast::assign_stmt(
                AssignTarget::ident("c"),
                jsast::binary(BinOp::And, jsast::id("cond"), mk_idx("t2", "e", 2.0)),
            ),
            jsast::assign_stmt(
                AssignTarget::member(jsast::id("e"), "mutated"),
                Expr::Num(1.0),
            ),
            jsast::assign_stmt(AssignTarget::ident("d"), mk_idx("t3", "e", 3.0)),
            Stmt::Return(Some(jsast::array(vec![
                jsast::id("a"),
                jsast::id("b"),
                jsast::id("c"),
                jsast::id("d"),
            ]))),
        ],
    };
    super::super::run_speed_post_opts(&mut decl);
    let js = jsast::stmt_to_string(&decl);
    assert!(
        js.contains("b = t0.$b[t0.$o + 1]"),
        "second seq index read must reuse t0 directly:\n{js}"
    );
    assert!(
        js.contains("t0.$b[t0.$o + 2]"),
        "short-circuit rhs dominated by t0 must reuse t0:\n{js}"
    );
    assert!(
        js.contains("t0 = e !== null && typeof e === \"object\" && e.$w !== undefined ? e : __rt.unwindow(e, 4)"),
        "t0 must retain the zero-alloc $w fast path after seq-index CSE:\n{js}"
    );
    assert_eq!(
        js.matches("__rt.unwindow(").count(),
        2,
        "t0 (before write) and t3 (after write barrier) must remain; t1 and t2 must be elided:\n{js}"
    );
}

#[test]
fn sink_guarded_byte_offset_allocs_sinks_ident_and_member_and_fails_closed() {
    let mk_offset_rhs = |base: Expr, delta: Expr| {
        jsast::cond(
            jsast::binary(BinOp::StrictEq, delta.clone(), Expr::Num(0.0)),
            base.clone(),
            jsast::object_of(vec![
                (ptr::BUF, jsast::member(base.clone(), ptr::BUF)),
                (
                    ptr::OFF,
                    jsast::binary(BinOp::Add, jsast::member(base.clone(), ptr::OFF), delta),
                ),
                (ptr::SCALE, jsast::member(base, ptr::SCALE)),
            ]),
        )
    };
    let mk_guard = |k: &str, buf: &str, off: &str, include_scale: bool| {
        let mut cond = jsast::binary(
            BinOp::And,
            jsast::binary(BinOp::StrictNe, jsast::id(k), Expr::Null),
            jsast::binary(
                BinOp::StrictEq,
                jsast::unary(UnOp::TypeOf, jsast::id(k)),
                jsast::string("object"),
            ),
        );
        if include_scale {
            cond = jsast::binary(
                BinOp::And,
                cond,
                jsast::binary(
                    BinOp::StrictEq,
                    jsast::member(jsast::id(k), ptr::SCALE),
                    Expr::Undefined,
                ),
            );
        }
        cond = jsast::binary(
            BinOp::And,
            cond,
            jsast::seq(vec![
                jsast::assign(
                    AssignTarget::ident(buf),
                    jsast::member(jsast::id(k), ptr::BUF),
                ),
                jsast::method_call(jsast::id("ArrayBuffer"), "isView", vec![jsast::id(buf)]),
            ]),
        );
        jsast::binary(
            BinOp::And,
            cond,
            jsast::seq(vec![
                jsast::assign(
                    AssignTarget::ident(off),
                    jsast::member(jsast::id(k), ptr::OFF),
                ),
                jsast::binary(
                    BinOp::And,
                    jsast::binary(
                        BinOp::StrictEq,
                        jsast::unary(UnOp::TypeOf, jsast::id(off)),
                        jsast::string("number"),
                    ),
                    jsast::binary(
                        BinOp::And,
                        jsast::binary(BinOp::Ge, jsast::id(off), Expr::Num(0.0)),
                        jsast::binary(
                            BinOp::Le,
                            jsast::binary(BinOp::Add, jsast::id(off), Expr::Num(4.0)),
                            jsast::member(jsast::id(buf), "length"),
                        ),
                    ),
                ),
            ]),
        )
    };

    let locals: HashSet<String> = ["k1", "k2", "k3", "k4", "b", "o", "r"]
        .into_iter()
        .map(str::to_owned)
        .collect();

    // 1. Positive: `base` is an `Ident` (`f`) and `Member` (`d.ptr`).
    let mut body = vec![
        jsast::lets(vec![
            ("k1".into(), None),
            ("k2".into(), None),
            ("b".into(), None),
            ("o".into(), None),
        ]),
        jsast::assign_stmt(
            AssignTarget::ident("k1"),
            mk_offset_rhs(jsast::id("f"), jsast::id("p")),
        ),
        jsast::if_else(
            mk_guard("k1", "b", "o", true),
            vec![jsast::assign_stmt(
                AssignTarget::index(jsast::id("b"), jsast::id("o")),
                Expr::Num(1.0),
            )],
            vec![jsast::expr_stmt(jsast::call(
                jsast::id("fb"),
                vec![jsast::id("k1")],
            ))],
        ),
        jsast::assign_stmt(
            AssignTarget::ident("k2"),
            mk_offset_rhs(jsast::member(jsast::id("d"), "ptr"), jsast::id("g")),
        ),
        jsast::if_else(
            mk_guard("k2", "b", "o", true),
            vec![jsast::assign_stmt(
                AssignTarget::index(jsast::id("b"), jsast::id("o")),
                Expr::Num(2.0),
            )],
            vec![jsast::expr_stmt(jsast::call(
                jsast::id("fb"),
                vec![jsast::id("k2")],
            ))],
        ),
    ];
    assert!(sink_guarded_byte_offset_allocs(&mut body, &locals));
    let js = jsast::stmt_to_string(&jsast::function(
        "sink_ok",
        vec!["f".into(), "p".into(), "d".into(), "g".into()],
        body,
    ));
    assert!(
        js.contains("if (f !== null")
            && js.contains("typeof p === \"number\"")
            && js.contains("o = o + p"),
        "ident-based offset must validate f directly and add p after typeof checks:\n{js}"
    );
    assert!(
        js.contains("k2 = d.ptr;") && js.contains("typeof g === \"number\""),
        "member-based offset must read d.ptr once into k2 and sink allocation to else:\n{js}"
    );

    // 2. Negative: missing `k.$s === undefined` or `k` read in `then` branch MUST fail closed.
    let mut neg_no_scale = vec![
        jsast::lets(vec![
            ("k3".into(), None),
            ("b".into(), None),
            ("o".into(), None),
        ]),
        jsast::assign_stmt(
            AssignTarget::ident("k3"),
            mk_offset_rhs(jsast::id("f"), jsast::id("p")),
        ),
        jsast::if_else(
            mk_guard("k3", "b", "o", false),
            vec![],
            vec![jsast::expr_stmt(jsast::call(
                jsast::id("fb"),
                vec![jsast::id("k3")],
            ))],
        ),
    ];
    assert!(!sink_guarded_byte_offset_allocs(&mut neg_no_scale, &locals));

    let mut neg_then_reads = vec![
        jsast::lets(vec![
            ("k4".into(), None),
            ("b".into(), None),
            ("o".into(), None),
            ("r".into(), None),
        ]),
        jsast::assign_stmt(
            AssignTarget::ident("k4"),
            mk_offset_rhs(jsast::id("f"), jsast::id("p")),
        ),
        jsast::if_else(
            mk_guard("k4", "b", "o", true),
            vec![jsast::assign_stmt(
                AssignTarget::ident("r"),
                jsast::id("k4"),
            )],
            vec![jsast::expr_stmt(jsast::call(
                jsast::id("fb"),
                vec![jsast::id("k4")],
            ))],
        ),
    ];
    assert!(!sink_guarded_byte_offset_allocs(
        &mut neg_then_reads,
        &locals
    ));
}

#[test]
fn post_step3_refold_elides_loop_copied_array_builder_zero_fill() {
    let mut decl = Stmt::FunctionDecl {
        name: "array_builder_in_loop".into(),
        params: vec!["n".into()],
        body: vec![
            jsast::lets(vec![
                ("k".into(), None),
                ("l".into(), None),
                ("o".into(), None),
                ("p".into(), None),
                ("q".into(), None),
                ("j".into(), None),
            ]),
            jsast::assign_stmt(AssignTarget::ident("k"), Expr::Num(0.0)),
            jsast::while_(
                jsast::binary(BinOp::Lt, jsast::id("k"), jsast::id("n")),
                vec![
                    jsast::assign_stmt(
                        AssignTarget::ident("l"),
                        jsast::object_of(vec![
                            (
                                "array",
                                jsast::new(jsast::id("Uint8Array"), vec![Expr::Num(64.0)]),
                            ),
                            ("position", Expr::Num(0.0)),
                        ]),
                    ),
                    jsast::assign_stmt(
                        AssignTarget::ident("o"),
                        jsast::rt_call(
                            ShimHelper::SliceFromParts.name(),
                            vec![
                                jsast::object_of(vec![
                                    (ptr::BUF, jsast::member(jsast::id("l"), "array")),
                                    (ptr::OFF, Expr::Num(0.0)),
                                ]),
                                Expr::Num(64.0),
                            ],
                        ),
                    ),
                    jsast::assign_stmt(AssignTarget::ident("p"), jsast::id("l")),
                    jsast::assign_stmt(AssignTarget::ident("q"), jsast::string("position")),
                    jsast::assign_stmt(AssignTarget::ident("j"), Expr::Num(0.0)),
                    jsast::while_(
                        jsast::binary(BinOp::StrictNe, jsast::id("j"), Expr::Num(64.0)),
                        vec![
                            jsast::assign_stmt(
                                AssignTarget::index(
                                    jsast::member(jsast::id("o"), ptr::BUF),
                                    jsast::binary(
                                        BinOp::Add,
                                        jsast::member(jsast::id("o"), ptr::OFF),
                                        jsast::id("j"),
                                    ),
                                ),
                                Expr::Num(0.0),
                            ),
                            jsast::assign_stmt(
                                AssignTarget::index(jsast::id("p"), jsast::id("q")),
                                jsast::binary(
                                    BinOp::UShr,
                                    jsast::binary(
                                        BinOp::Add,
                                        jsast::index(jsast::id("p"), jsast::id("q")),
                                        Expr::Num(1.0),
                                    ),
                                    Expr::Num(0.0),
                                ),
                            ),
                            jsast::assign_stmt(
                                AssignTarget::ident("j"),
                                jsast::binary(BinOp::Add, jsast::id("j"), Expr::Num(1.0)),
                            ),
                        ],
                    ),
                    jsast::expr_stmt(jsast::call(
                        jsast::id("sink"),
                        vec![jsast::member(jsast::id("l"), "array")],
                    )),
                    jsast::assign_stmt(
                        AssignTarget::ident("k"),
                        jsast::binary(BinOp::Add, jsast::id("k"), Expr::Num(1.0)),
                    ),
                ],
            ),
        ],
    };
    super::super::run_speed_post_opts(&mut decl);
    let js = jsast::stmt_to_string(&decl);
    assert!(
        !js.contains("position") && !js.contains("j !== 64") && !js.contains("slice_from_parts"),
        "post-Step-3 refold must eliminate dead position field, zero-fill loop, and object wrapper:\n{js}"
    );
}

fn mk_u8_raw_array_ref_cond(p: &str, off_assign_tmp: Option<&str>, len: f64) -> (Expr, Expr) {
    let p_id = jsast::id(p);
    let p_b = jsast::member(p_id.clone(), ptr::BUF);
    let p_o = jsast::member(p_id.clone(), ptr::OFF);
    let p_w = jsast::member(p_id.clone(), ptr::WINDOW);
    let and = |a: Expr, b: Expr| jsast::binary(BinOp::And, a, b);
    let (off_expr, nonneg_guard, typeof_guards) = if let Some(tmp) = off_assign_tmp {
        let off_calc = jsast::binary(
            BinOp::Add,
            p_o.clone(),
            jsast::binary(BinOp::Mul, jsast::id("q"), p_w.clone()),
        );
        let assign = jsast::assign(AssignTarget::ident(tmp), off_calc);
        (
            jsast::id(tmp),
            jsast::binary(BinOp::Ge, assign, jsast::num(0.0)),
            and(
                jsast::binary(
                    BinOp::StrictEq,
                    jsast::unary(UnOp::TypeOf, p_o),
                    jsast::string("number"),
                ),
                jsast::binary(
                    BinOp::StrictEq,
                    jsast::unary(UnOp::TypeOf, p_w.clone()),
                    jsast::string("number"),
                ),
            ),
        )
    } else {
        (
            p_o.clone(),
            jsast::binary(BinOp::Ge, p_o.clone(), jsast::num(0.0)),
            jsast::binary(
                BinOp::StrictEq,
                jsast::unary(UnOp::TypeOf, p_o),
                jsast::string("number"),
            ),
        )
    };
    let cond = and(
        and(
            and(
                jsast::binary(BinOp::StrictNe, p_id, jsast::null()),
                jsast::binary(
                    BinOp::StrictEq,
                    jsast::unary(UnOp::TypeOf, jsast::id(p)),
                    jsast::string("object"),
                ),
            ),
            jsast::binary(BinOp::StrictNe, p_w, jsast::undefined()),
        ),
        and(
            and(
                and(
                    jsast::method_call(jsast::id("ArrayBuffer"), "isView", vec![p_b.clone()]),
                    jsast::binary(
                        BinOp::StrictEq,
                        jsast::member(p_b.clone(), "constructor"),
                        jsast::id("Uint8Array"),
                    ),
                ),
                typeof_guards,
            ),
            and(
                nonneg_guard,
                jsast::binary(
                    BinOp::Le,
                    jsast::binary(BinOp::Add, off_expr.clone(), jsast::num(len)),
                    jsast::member(p_b, "length"),
                ),
            ),
        ),
    );
    (cond, off_expr)
}

#[test]
fn fuses_non_escaping_window_subarray_reads_in_loop_and_preserves_all_edge_cases_in_node() {
    let (cond, off_id) = mk_u8_raw_array_ref_cond("i", Some("$t0"), 4.0);
    let fallback_slot = jsast::cond(
        jsast::binary(BinOp::StrictEq, jsast::id("q"), jsast::num(0.0)),
        jsast::id("i"),
        jsast::cond(
            jsast::binary(
                BinOp::StrictNe,
                jsast::member(jsast::id("i"), ptr::WINDOW),
                jsast::undefined(),
            ),
            jsast::object_of(vec![
                (ptr::BUF, jsast::member(jsast::id("i"), ptr::BUF)),
                (
                    ptr::OFF,
                    jsast::binary(
                        BinOp::Add,
                        jsast::member(jsast::id("i"), ptr::OFF),
                        jsast::binary(
                            BinOp::Mul,
                            jsast::id("q"),
                            jsast::member(jsast::id("i"), ptr::WINDOW),
                        ),
                    ),
                ),
                (ptr::WINDOW, jsast::member(jsast::id("i"), ptr::WINDOW)),
            ]),
            jsast::object_of(vec![
                (ptr::BUF, jsast::member(jsast::id("i"), ptr::BUF)),
                (
                    ptr::OFF,
                    jsast::binary(
                        BinOp::Add,
                        jsast::member(jsast::id("i"), ptr::OFF),
                        jsast::id("q"),
                    ),
                ),
            ]),
        ),
    );
    let raw_arr_rhs = jsast::seq(vec![
        jsast::assign(AssignTarget::ident("q"), jsast::id("l")),
        jsast::cond(
            cond,
            jsast::method_call(
                jsast::member(jsast::id("i"), ptr::BUF),
                "subarray",
                vec![
                    off_id.clone(),
                    jsast::binary(BinOp::Add, off_id, jsast::num(4.0)),
                ],
            ),
            jsast::rt_call(
                ShimHelper::ArrayRef.name(),
                vec![fallback_slot, jsast::num(4.0), jsast::num(1.0)],
            ),
        ),
    ]);
    let le_word = jsast::binary(
        BinOp::BitOr,
        jsast::binary(
            BinOp::BitOr,
            jsast::index(jsast::id("n"), jsast::num(0.0)),
            jsast::binary(
                BinOp::Shl,
                jsast::index(jsast::id("n"), jsast::num(1.0)),
                jsast::num(8.0),
            ),
        ),
        jsast::binary(
            BinOp::BitOr,
            jsast::binary(
                BinOp::Shl,
                jsast::index(jsast::id("n"), jsast::num(2.0)),
                jsast::num(16.0),
            ),
            jsast::binary(
                BinOp::Shl,
                jsast::index(jsast::id("n"), jsast::num(3.0)),
                jsast::num(24.0),
            ),
        ),
    );
    let orig_decl = Stmt::FunctionDecl {
        name: "read_chunks".to_owned(),
        params: vec!["i".to_owned(), "count".to_owned(), "out".to_owned()],
        body: vec![
            jsast::lets(vec![
                ("l".to_owned(), None),
                ("q".to_owned(), None),
                ("n".to_owned(), None),
                ("$t0".to_owned(), None),
            ]),
            jsast::assign_stmt(AssignTarget::ident("l"), jsast::num(0.0)),
            Stmt::Labeled(
                "outer".to_owned(),
                Box::new(Stmt::While(
                    jsast::binary(BinOp::Lt, jsast::id("l"), jsast::id("count")),
                    vec![
                        jsast::assign_stmt(AssignTarget::ident("n"), raw_arr_rhs),
                        jsast::assign_stmt(
                            AssignTarget::index(jsast::id("out"), jsast::id("l")),
                            jsast::binary(BinOp::UShr, le_word, jsast::num(0.0)),
                        ),
                        jsast::assign_stmt(
                            AssignTarget::ident("l"),
                            jsast::binary(BinOp::Add, jsast::id("l"), jsast::num(1.0)),
                        ),
                    ],
                )),
            ),
            Stmt::Return(Some(jsast::id("out"))),
        ],
    };

    let mut opt_decl = orig_decl.clone();
    super::super::run_speed_post_opts(&mut opt_decl);
    let opt_js = jsast::stmt_to_string(&opt_decl);
    assert!(
        !opt_js.contains(".subarray("),
        "non-escaping fixed-array reads must emit 0 subarray() calls:\n{opt_js}"
    );
    assert!(
        opt_js.contains("n[$t0]") && opt_js.contains("n[$t0 + 3]"),
        "expected direct indexed loads reusing $t0:\n{opt_js}"
    );

    let orig_js =
        jsast::stmt_to_string(&orig_decl).replace("function read_chunks", "function orig_chunks");
    let script = format!(
        r#"
let fbCalls = 0;
const __rt = {{
  array_ref(p, len) {{
fbCalls++;
const out = [];
for (let k = 0; k < len; k++) out.push(p.$b[p.$o + k] | 0);
return out;
  }}
}};
{orig_js}
{opt_js}
function runBoth(slot, count) {{
  const a = new Uint32Array(count), b = new Uint32Array(count);
  orig_chunks(slot, count, a);
  const fbBefore = fbCalls;
  read_chunks(slot, count, b);
  const fbOpt = fbCalls - fbBefore;
  if (a.join(",") !== b.join(",")) throw new Error(`mismatch: ${{a}} vs ${{b}}`);
  return fbOpt;
}}
const bytes = new Uint8Array(32);
for (let k = 0; k < bytes.length; k++) bytes[k] = (k * 37 + 11) & 255;
// Non-zero offset fast path (0 fallback calls).
if (runBoth({{ $b: bytes, $o: 7, $w: 4 }}, 5) !== 0) throw new Error("expected fast path");
// Bounds failure fallback (partial tail past length -> calls __rt.array_ref).
if (runBoth({{ $b: bytes, $o: 26, $w: 4 }}, 2) === 0) throw new Error("expected bounds fallback");
// Plain JS Array (non-Uint8Array) fallback.
if (runBoth({{ $b: Array.from(bytes), $o: 4, $w: 4 }}, 3) === 0) throw new Error("expected plain array fallback");
// Missing $w fallback.
if (runBoth({{ $b: bytes, $o: 2 }}, 2) === 0) throw new Error("expected non-window fallback");
"#
    );
    let out = std::process::Command::new("node")
        .arg("-e")
        .arg(&script)
        .output()
        .expect("node must run");
    assert!(
        out.status.success(),
        "Node differential test failed:\n{}\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
}

#[test]
fn subarray_read_fusion_preserves_aliasing_waw_and_rejects_escaping_or_mutated_views() {
    // 1. WAW/mutation between view creation and read: mutating `f.$o` after `n = ...` must
    //    still read the original offset; mutating `f.$b[orig_off]` must remain observable.
    let (cond, off_expr) = mk_u8_raw_array_ref_cond("f", None, 4.0);
    let mk_sub = |c: Expr, o: Expr| {
        jsast::cond(
            c,
            jsast::method_call(
                jsast::member(jsast::id("f"), ptr::BUF),
                "subarray",
                vec![o.clone(), jsast::binary(BinOp::Add, o, jsast::num(4.0))],
            ),
            jsast::rt_call(
                ShimHelper::ArrayRef.name(),
                vec![jsast::id("f"), jsast::num(4.0), jsast::num(1.0)],
            ),
        )
    };
    let orig_waw = Stmt::FunctionDecl {
        name: "waw_test".to_owned(),
        params: vec!["f".to_owned()],
        body: vec![
            jsast::lets(vec![("n".to_owned(), None), ("a".to_owned(), None)]),
            jsast::assign_stmt(
                AssignTarget::ident("n"),
                mk_sub(cond.clone(), off_expr.clone()),
            ),
            jsast::assign_stmt(
                AssignTarget::member(jsast::id("f"), ptr::OFF),
                jsast::num(20.0),
            ),
            jsast::assign_stmt(
                AssignTarget::index(jsast::member(jsast::id("f"), ptr::BUF), jsast::num(5.0)),
                jsast::num(99.0),
            ),
            jsast::assign_stmt(
                AssignTarget::ident("a"),
                jsast::binary(
                    BinOp::Add,
                    jsast::index(jsast::id("n"), jsast::num(0.0)),
                    jsast::index(jsast::id("n"), jsast::num(1.0)),
                ),
            ),
            Stmt::Return(Some(jsast::id("a"))),
        ],
    };
    let mut opt_waw = orig_waw.clone();
    super::super::run_speed_post_opts(&mut opt_waw);
    let opt_waw_js = jsast::stmt_to_string(&opt_waw);
    assert!(
        !opt_waw_js.contains(".subarray("),
        "general f.$o view must fuse without subarray():\n{opt_waw_js}"
    );
    let orig_waw_js =
        jsast::stmt_to_string(&orig_waw).replace("function waw_test", "function orig_waw");
    let script = format!(
        r#"
const __rt = {{ array_ref(p, len) {{ return Array.from({{ length: len }}, (_, k) => p.$b[p.$o + k]); }} }};
{orig_waw_js}
{opt_waw_js}
const b1 = new Uint8Array(32); for (let i = 0; i < 32; i++) b1[i] = i;
const b2 = new Uint8Array(b1);
const r1 = orig_waw({{ $b: b1, $o: 4, $w: 4 }});
const r2 = waw_test({{ $b: b2, $o: 4, $w: 4 }});
if (r1 !== 103 || r2 !== 103) throw new Error(`expected 4+99=103, got ${{r1}} vs ${{r2}}`);
"#
    );
    let out = std::process::Command::new("node")
        .arg("-e")
        .arg(&script)
        .output()
        .expect("node must run");
    assert!(
        out.status.success(),
        "WAW/aliasing Node test failed:\n{}\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );

    // 2. Negative: escaping view (`return n`), dynamic index (`n[k]`), or element write
    //    (`n[0] = 1`) must NOT drop `.subarray(`.
    for bad_use in [
        Stmt::Return(Some(jsast::id("n"))),
        Stmt::Return(Some(jsast::index(jsast::id("n"), jsast::id("k")))),
        jsast::assign_stmt(
            AssignTarget::index(jsast::id("n"), jsast::num(0.0)),
            jsast::num(1.0),
        ),
        Stmt::Return(Some(jsast::member(jsast::id("n"), "length"))),
    ] {
        let mut decl = Stmt::FunctionDecl {
            name: "neg".to_owned(),
            params: vec!["f".to_owned(), "k".to_owned()],
            body: vec![
                jsast::lets(vec![("n".to_owned(), None)]),
                jsast::assign_stmt(
                    AssignTarget::ident("n"),
                    mk_sub(cond.clone(), off_expr.clone()),
                ),
                bad_use,
            ],
        };
        super::super::run_speed_post_opts(&mut decl);
        let js = jsast::stmt_to_string(&decl);
        assert!(
            js.contains(".subarray("),
            "escaping/dynamic/mutated view must retain subarray():\n{js}"
        );
    }
}

#[test]
fn drops_dead_pure_expr_stmts_and_redundant_entry_undef_assigns() {
    // 1. Dead pure object-literal slice descriptor + proven-non-null member read + redundant
    //    entry `x = void 0;` assignments are eliminated while side-effecting and unproven
    //    expressions / post-write `void 0` assignments are preserved.
    let mut decl = Stmt::FunctionDecl {
        name: "cleanup_test".to_owned(),
        params: vec!["e".to_owned(), "maybe_null".to_owned()],
        body: vec![
            jsast::lets(vec![
                ("q".to_owned(), None),
                ("i".to_owned(), None),
                ("d".to_owned(), None),
                ("z".to_owned(), None),
                ("w".to_owned(), Some(jsast::num(1.0))),
            ]),
            // Redundant entry `void 0` writes on uninit `d` (multiple consecutive) and `z`.
            jsast::assign_stmt(AssignTarget::ident("d"), Expr::Undefined),
            jsast::assign_stmt(AssignTarget::ident("d"), Expr::Undefined),
            jsast::assign_stmt(AssignTarget::ident("z"), Expr::Undefined),
            // Non-redundant `w = void 0` (`w` was initialized to 1) MUST survive!
            jsast::assign_stmt(AssignTarget::ident("w"), Expr::Undefined),
            // Non-redundant `z = 2; z = void 0;` MUST survive!
            jsast::assign_stmt(AssignTarget::ident("z"), jsast::num(2.0)),
            jsast::assign_stmt(AssignTarget::ident("z"), Expr::Undefined),
            // Dead Mires slice descriptor `({ $b: q.buf, $o: 0, $l: q.len });` MUST be dropped!
            jsast::assign_stmt(
                AssignTarget::ident("q"),
                jsast::member(jsast::id("e"), "column_filters"),
            ),
            Stmt::ExprStmt(jsast::object_of(vec![
                ("$b", jsast::member(jsast::id("q"), "buf")),
                ("$o", jsast::num(0.0)),
                ("$l", jsast::member(jsast::id("q"), "len")),
            ])),
            // Proven non-null `i = { s: "ok" }; i.s;` -> dead `i.s;` MUST be dropped!
            jsast::assign_stmt(
                AssignTarget::ident("i"),
                jsast::object_of(vec![("s", jsast::string("ok"))]),
            ),
            Stmt::ExprStmt(jsast::member(jsast::id("i"), "s")),
            // Side-effecting object literal `({ a: effect() });` MUST survive!
            Stmt::ExprStmt(jsast::object_of(vec![(
                "a",
                jsast::call(jsast::id("effect"), vec![]),
            )])),
            // Unproven possibly-null member access `maybe_null.prop;` MUST survive!
            Stmt::ExprStmt(jsast::member(jsast::id("maybe_null"), "prop")),
            Stmt::Return(Some(jsast::array(vec![
                jsast::id("d"),
                jsast::id("z"),
                jsast::id("w"),
                jsast::id("i"),
            ]))),
        ],
    };
    super::super::run_speed_post_opts(&mut decl);
    let js = jsast::stmt_to_string(&decl);
    assert!(
        !js.contains("d = undefined"),
        "redundant entry `d = undefined` must be dropped:\n{js}"
    );
    assert!(
        js.contains("w = undefined"),
        "non-redundant `w = undefined` after init 1 must survive:\n{js}"
    );
    assert!(
        js.contains("z = 2;") && js.contains("z = undefined;"),
        "post-write `z = undefined` must survive:\n{js}"
    );
    assert!(
        !js.contains("$b: q.buf"),
        "dead pure slice descriptor expression statement must be dropped:\n{js}"
    );
    assert!(
        !js.contains("i.s;"),
        "dead proven-non-null `i.s;` must be dropped:\n{js}"
    );
    assert!(
        js.contains("effect()"),
        "side-effecting object literal expression statement must survive:\n{js}"
    );
    assert!(
        js.contains("maybe_null.prop;"),
        "unproven possibly-null bare member access must survive:\n{js}"
    );
}

#[test]
fn fuses_hoisted_slot_aliases_across_sibling_escape_and_folds_slice_offset_ternary() {
    use super::super::PostOptMode;

    // 1. Positive (sibling-branch escape, WITHOUT slice_facts):
    //    `if (c >= n) { R = escape(b); } else { T = b.$b; U = b.$o; for (;;) { ... g = l === 0 ? b : { $b: T, $o: U + l }; y = g.$b[g.$o]; } }`
    //    Must fuse `g` into `T[U + l]` because `b` does not escape in the `else` branch!
    let mk_sibling_escape = |escape_in_loop: bool| {
        let mut loop_body = vec![
            jsast::if_(
                jsast::binary(BinOp::StrictEq, jsast::id("l"), jsast::id("n")),
                vec![Stmt::Break(None)],
            ),
            jsast::assign_stmt(
                AssignTarget::ident("g"),
                jsast::cond(
                    jsast::binary(BinOp::StrictEq, jsast::id("l"), jsast::num(0.0)),
                    jsast::id("b"),
                    jsast::object_of(vec![
                        ("$b", jsast::id("T")),
                        (
                            "$o",
                            jsast::binary(BinOp::Add, jsast::id("U"), jsast::id("l")),
                        ),
                    ]),
                ),
            ),
        ];
        if escape_in_loop {
            loop_body.push(Stmt::ExprStmt(jsast::call(
                jsast::id("mutate_slot"),
                vec![jsast::id("b")],
            )));
        }
        loop_body.push(jsast::assign_stmt(
            AssignTarget::ident("y"),
            jsast::index(
                jsast::member(jsast::id("g"), "$b"),
                jsast::member(jsast::id("g"), "$o"),
            ),
        ));
        loop_body.push(jsast::assign_stmt(
            AssignTarget::ident("l"),
            jsast::binary(
                BinOp::UShr,
                jsast::binary(BinOp::Add, jsast::id("l"), jsast::num(1.0)),
                jsast::num(0.0),
            ),
        ));
        Stmt::FunctionDecl {
            name: "hoisted_slot".to_owned(),
            params: vec!["b".to_owned(), "c".to_owned(), "n".to_owned()],
            body: vec![
                jsast::lets(vec![
                    ("T".to_owned(), None),
                    ("U".to_owned(), None),
                    ("l".to_owned(), None),
                    ("g".to_owned(), None),
                    ("y".to_owned(), None),
                ]),
                jsast::if_else(
                    jsast::binary(BinOp::Ge, jsast::id("c"), jsast::id("n")),
                    vec![Stmt::Return(Some(jsast::call(
                        jsast::id("escape"),
                        vec![jsast::id("b")],
                    )))],
                    vec![
                        jsast::assign_stmt(
                            AssignTarget::ident("T"),
                            jsast::member(jsast::id("b"), "$b"),
                        ),
                        jsast::assign_stmt(
                            AssignTarget::ident("U"),
                            jsast::member(jsast::id("b"), "$o"),
                        ),
                        jsast::assign_stmt(AssignTarget::ident("l"), jsast::num(0.0)),
                        Stmt::LoopForever(loop_body),
                        Stmt::Return(Some(jsast::id("y"))),
                    ],
                ),
            ],
        }
    };

    let mut pos = mk_sibling_escape(false);
    super::super::run_speed_post_opts(&mut pos);
    let pos_js = jsast::stmt_to_string(&pos);
    assert!(
        !pos_js.contains("$b: T") && pos_js.contains("T[U + l]"),
        "sibling-branch escape must still fuse hoisted T/U slot derefs:\n{pos_js}"
    );

    // Negative: when `b` escapes inside the SAME loop and `b` is NOT in `immutable_slices`,
    // `mutate_slot(b)` could mutate `b.$b`/`b.$o` so `g` MUST fail closed!
    let mut neg = mk_sibling_escape(true);
    super::super::run_speed_post_opts(&mut neg);
    let neg_js = jsast::stmt_to_string(&neg);
    assert!(
        neg_js.contains("$b: T"),
        "same-loop escape without immutable_slices must fail closed:\n{neg_js}"
    );

    // 2. Positive & Negative for `t[j === 0 ? v : v + j]` where `v = d.$o` inside an `if` block:
    //    - When `d` IS in `immutable_slices` (typed-SSA slice descriptor), folds to `t[v + j]`.
    //    - When `d` is NOT in `immutable_slices` (unknown param, `$o` could be a string field key),
    //      MUST preserve `j === 0 ? v : v + j`.
    let mk_ternary_fn = || Stmt::FunctionDecl {
        name: "slice_off_ternary".to_owned(),
        params: vec!["d".to_owned(), "cond".to_owned()],
        body: vec![
            jsast::lets(vec![
                ("t".to_owned(), None),
                ("v".to_owned(), None),
                ("j".to_owned(), None),
                ("r".to_owned(), None),
            ]),
            jsast::if_(
                jsast::id("cond"),
                vec![
                    jsast::assign_stmt(
                        AssignTarget::ident("t"),
                        jsast::member(jsast::id("d"), "$b"),
                    ),
                    jsast::assign_stmt(
                        AssignTarget::ident("v"),
                        jsast::member(jsast::id("d"), "$o"),
                    ),
                    jsast::assign_stmt(AssignTarget::ident("j"), jsast::num(0.0)),
                    Stmt::LoopForever(vec![
                        jsast::assign_stmt(
                            AssignTarget::ident("r"),
                            jsast::index(
                                jsast::id("t"),
                                jsast::cond(
                                    jsast::binary(BinOp::StrictEq, jsast::id("j"), jsast::num(0.0)),
                                    jsast::id("v"),
                                    jsast::binary(BinOp::Add, jsast::id("v"), jsast::id("j")),
                                ),
                            ),
                        ),
                        jsast::assign_stmt(
                            AssignTarget::ident("j"),
                            jsast::binary(
                                BinOp::UShr,
                                jsast::binary(BinOp::Add, jsast::id("j"), jsast::num(1.0)),
                                jsast::num(0.0),
                            ),
                        ),
                        jsast::if_(
                            jsast::binary(BinOp::StrictEq, jsast::id("j"), jsast::num(4.0)),
                            vec![Stmt::Break(None)],
                        ),
                    ]),
                ],
            ),
            Stmt::Return(Some(jsast::id("r"))),
        ],
    };

    let mut with_slice = mk_ternary_fn();
    let slices: HashSet<String> = ["d".to_owned()].into_iter().collect();
    super::super::run_speed_post_opts_with_mode(
        &mut with_slice,
        PostOptMode::SpeedFirst,
        &slices,
        None,
    );
    let with_slice_js = jsast::stmt_to_string(&with_slice);
    assert!(
        !with_slice_js.contains("j === 0 ?") && with_slice_js.contains("t[v + j]"),
        "proven immutable slice descriptor `$o` must fold `j === 0 ? v : v + j` to `v + j`:\n{with_slice_js}"
    );

    let mut without_slice = mk_ternary_fn();
    let empty_slices: HashSet<String> = HashSet::new();
    super::super::run_speed_post_opts_with_mode(
        &mut without_slice,
        PostOptMode::SpeedFirst,
        &empty_slices,
        None,
    );
    let without_slice_js = jsast::stmt_to_string(&without_slice);
    assert!(
        without_slice_js.contains("j === 0 ? v : v + j"),
        "unknown param `$o` (could be string field key) must fail closed:\n{without_slice_js}"
    );
}

#[test]
fn dead_const_empty_slice_calls_are_stripped_and_non_empty_or_invalid_align_preserved() {
    let local_names: HashSet<String> = ["f".to_owned(), "p".to_owned(), "x".to_owned()]
        .into_iter()
        .collect();
    let rt_call = |name: &str, args: Vec<Expr>| {
        Expr::Call(
            Box::new(jsast::member(jsast::id("__rt"), name)),
            args.into_iter().map(ArgOrElem::Value).collect(),
        )
    };
    let mut body = vec![
        // Dead constant empty dangling slices (2-arg sfp, 2-arg slice_from_parts, 3-arg byte=1) -> stripped!
        Stmt::ExprStmt(rt_call("sfp", vec![jsast::num(4.0), jsast::num(0.0)])),
        Stmt::ExprStmt(rt_call(
            "slice_from_parts",
            vec![jsast::num(8.0), jsast::num(0.0)],
        )),
        Stmt::ExprStmt(rt_call(
            "slice_from_parts",
            vec![jsast::num(1.0), jsast::num(0.0), jsast::num(1.0)],
        )),
        // Pure dead sfp inside Seq -> stripped, leaving f()!
        Stmt::ExprStmt(Expr::Seq(vec![
            rt_call("sfp", vec![jsast::num(4.0), jsast::num(0.0)]),
            jsast::call(jsast::id("f"), vec![]),
        ])),
        // Negative (fail closed): non-zero length, dynamic pointer, out-of-range alignment (>= 4096), negative alignment!
        Stmt::ExprStmt(rt_call("sfp", vec![jsast::num(4.0), jsast::num(1.0)])),
        Stmt::ExprStmt(rt_call("sfp", vec![jsast::id("p"), jsast::num(0.0)])),
        Stmt::ExprStmt(rt_call(
            "slice_from_parts",
            vec![jsast::num(4096.0), jsast::num(0.0)],
        )),
        Stmt::ExprStmt(rt_call(
            "slice_from_parts",
            vec![jsast::num(-4.0), jsast::num(0.0)],
        )),
    ];
    assert!(super::drop_dead_pure_expr_stmts(&mut body, &local_names));
    let rendered = jsast::stmt_to_string(&Stmt::Block(body));
    assert!(
        !rendered.contains("__rt.sfp(4, 0)")
            && !rendered.contains("__rt.slice_from_parts(8, 0)")
            && !rendered.contains("__rt.slice_from_parts(1, 0, 1)")
            && rendered.contains("f();"),
        "dead constant empty slice calls must be stripped while preserving f():\n{rendered}"
    );
    assert!(
        rendered.contains("__rt.sfp(4, 1)")
            && rendered.contains("__rt.sfp(p, 0)")
            && rendered.contains("__rt.slice_from_parts(4096, 0)")
            && rendered.contains("__rt.slice_from_parts(-4, 0)"),
        "non-empty, dynamic-ptr, or out-of-range-align slice calls MUST fail closed:\n{rendered}"
    );
}

#[test]
fn non_escaping_str_slice_elides_and_folds_linear_char_code_scan_to_index_of() {
    // Positive: `b = b0 >>> 0; if (b > Q.length) return -1; S = (Q.length - b) | 0; ab = Q.slice(b, (b + S) | 0);`
    // followed by linear `n = 0; for (;;) { if (n === S) { r = -1; break; } if (ab.charCodeAt(n) === p) { r = n; break; } n = (n + 1) | 0; }`
    // MUST eliminate `Q.slice(...)` AND fold the scan into `Q.indexOf(String.fromCharCode(p), b)`!
    let mut fn_pos = Stmt::FunctionDecl {
        name: "find_u16".to_owned(),
        params: vec!["Q".to_owned(), "b0".to_owned(), "p".to_owned()],
        body: vec![
            Stmt::Lets(vec![
                (
                    "b".to_owned(),
                    Some(jsast::binary(BinOp::UShr, jsast::id("b0"), jsast::num(0.0))),
                ),
                ("S".to_owned(), None),
                ("ab".to_owned(), None),
                ("n".to_owned(), None),
                ("r".to_owned(), None),
            ]),
            jsast::if_(
                jsast::binary(
                    BinOp::Gt,
                    jsast::id("b"),
                    jsast::member(jsast::id("Q"), "length"),
                ),
                vec![Stmt::Return(Some(jsast::num(-1.0)))],
            ),
            jsast::assign_stmt(
                AssignTarget::ident("S"),
                jsast::binary(
                    BinOp::BitOr,
                    jsast::binary(
                        BinOp::Sub,
                        jsast::member(jsast::id("Q"), "length"),
                        jsast::id("b"),
                    ),
                    jsast::num(0.0),
                ),
            ),
            jsast::assign_stmt(
                AssignTarget::ident("ab"),
                jsast::method_call(
                    jsast::id("Q"),
                    "slice",
                    vec![
                        jsast::id("b"),
                        jsast::binary(
                            BinOp::BitOr,
                            jsast::binary(BinOp::Add, jsast::id("b"), jsast::id("S")),
                            jsast::num(0.0),
                        ),
                    ],
                ),
            ),
            jsast::assign_stmt(AssignTarget::ident("n"), jsast::num(0.0)),
            Stmt::LoopForever(vec![
                jsast::if_(
                    jsast::binary(BinOp::StrictEq, jsast::id("n"), jsast::id("S")),
                    vec![
                        jsast::assign_stmt(AssignTarget::ident("r"), jsast::num(-1.0)),
                        Stmt::Break(None),
                    ],
                ),
                jsast::if_(
                    jsast::binary(
                        BinOp::StrictEq,
                        jsast::method_call(jsast::id("ab"), "charCodeAt", vec![jsast::id("n")]),
                        jsast::id("p"),
                    ),
                    vec![
                        jsast::assign_stmt(AssignTarget::ident("r"), jsast::id("n")),
                        Stmt::Break(None),
                    ],
                ),
                jsast::assign_stmt(
                    AssignTarget::ident("n"),
                    jsast::binary(
                        BinOp::BitOr,
                        jsast::binary(BinOp::Add, jsast::id("n"), jsast::num(1.0)),
                        jsast::num(0.0),
                    ),
                ),
            ]),
            Stmt::Return(Some(jsast::id("r"))),
        ],
    };
    let empty_slices = HashSet::new();
    super::super::run_speed_post_opts_with_mode(
        &mut fn_pos,
        super::super::PostOptMode::SpeedFirst,
        &empty_slices,
        None,
    );
    let pos_js = jsast::stmt_to_string(&fn_pos);
    assert!(
        !pos_js.contains(".slice(")
            && !pos_js.contains("charCodeAt")
            && pos_js.contains(".indexOf(String.fromCharCode(p)"),
        "non-escaping suffix .slice + linear charCodeAt scan must elide .slice and fold to indexOf:\n{pos_js}"
    );

    // Negative (fail closed): escaping `ab` returned from function MUST preserve `Q.slice(...)`.
    let mut fn_neg = Stmt::FunctionDecl {
        name: "escape_slice".to_owned(),
        params: vec!["Q".to_owned()],
        body: vec![
            Stmt::Let("ab".to_owned(), None),
            jsast::assign_stmt(
                AssignTarget::ident("ab"),
                jsast::method_call(jsast::id("Q"), "slice", vec![jsast::num(1.0)]),
            ),
            Stmt::ExprStmt(jsast::method_call(
                jsast::id("ab"),
                "charCodeAt",
                vec![jsast::num(0.0)],
            )),
            Stmt::Return(Some(jsast::id("ab"))),
        ],
    };
    super::super::run_speed_post_opts_with_mode(
        &mut fn_neg,
        super::super::PostOptMode::SpeedFirst,
        &empty_slices,
        None,
    );
    let neg_js = jsast::stmt_to_string(&fn_neg);
    assert!(
        neg_js.contains("Q.slice(1)"),
        "escaping string slice MUST fail closed:\n{neg_js}"
    );
}
