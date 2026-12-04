#![allow(
    clippy::too_many_lines,
    reason = "unit tests build multi-statement loop AST fixtures inline"
)]

use super::super::post_opt::run_speed_post_opts;
use rcgjs_object::jsast::{self, BinOp, Expr, Stmt, UnOp};

#[test]
fn folds_guarded_f2i_clamp_to_bitor_zero() {
    let mut decl = Stmt::FunctionDecl {
        name: "f".to_owned(),
        params: vec!["n".to_owned()],
        body: vec![
            jsast::lets(vec![("S".to_owned(), None)]),
            Stmt::If(
                Expr::Binary(
                    BinOp::Ge,
                    Box::new(jsast::id("n")),
                    Box::new(Expr::Num(-2147483648.0)),
                ),
                vec![Stmt::If(
                    Expr::Binary(
                        BinOp::Le,
                        Box::new(jsast::id("n")),
                        Box::new(Expr::Num(2147483647.0)),
                    ),
                    vec![jsast::assign_stmt(
                        jsast::id("S"),
                        jsast::cond(
                            Expr::Binary(
                                BinOp::Le,
                                Box::new(jsast::id("n")),
                                Box::new(Expr::Num(-2147483648.0)),
                            ),
                            Expr::Num(-2147483648.0),
                            jsast::cond(
                                Expr::Binary(
                                    BinOp::Ge,
                                    Box::new(jsast::id("n")),
                                    Box::new(Expr::Num(2147483647.0)),
                                ),
                                Expr::Num(2147483647.0),
                                Expr::Binary(
                                    BinOp::BitOr,
                                    Box::new(jsast::id("n")),
                                    Box::new(Expr::Num(0.0)),
                                ),
                            ),
                        ),
                    )],
                    None,
                )],
                None,
            ),
            Stmt::Return(Some(jsast::id("S"))),
        ],
    };
    run_speed_post_opts(&mut decl);
    let s = jsast::stmt_to_string(&decl);
    assert!(s.contains("S = n | 0;"), "expected S = n | 0: {s}");
    assert!(!s.contains("?"), "expected clamp ternary gone: {s}");
}

#[test]
fn versions_fflate_match_loop_and_hoists_slice_props() {
    let mut decl = Stmt::FunctionDecl {
        name: "match_loop".to_owned(),
        params: vec![
            "a".to_owned(),
            "g".to_owned(),
            "l".to_owned(),
            "bh".to_owned(),
        ],
        body: vec![
            jsast::lets(vec![
                ("h".to_owned(), None),
                ("j".to_owned(), None),
                ("ak".to_owned(), None),
                ("al".to_owned(), None),
                ("br".to_owned(), None),
            ]),
            jsast::assign_stmt(jsast::id("h"), jsast::member(jsast::id("a"), "len")),
            jsast::assign_stmt(jsast::id("j"), Expr::Num(0.0)),
            Stmt::While(
                Expr::Binary(
                    BinOp::Lt,
                    Box::new(jsast::id("j")),
                    Box::new(jsast::id("bh")),
                ),
                vec![
                    jsast::assign_stmt(
                        jsast::id("ak"),
                        Expr::Binary(
                            BinOp::UShr,
                            Box::new(Expr::Binary(
                                BinOp::Add,
                                Box::new(jsast::id("g")),
                                Box::new(jsast::id("j")),
                            )),
                            Box::new(Expr::Num(0.0)),
                        ),
                    ),
                    Stmt::If(
                        Expr::Unary(
                            UnOp::Not,
                            Box::new(Expr::Binary(
                                BinOp::Lt,
                                Box::new(jsast::id("ak")),
                                Box::new(jsast::id("h")),
                            )),
                        ),
                        vec![Stmt::ExprStmt(jsast::call(
                            jsast::id("core$panicking$panic_bounds_check$h1"),
                            vec![jsast::id("ak"), jsast::id("h")],
                        ))],
                        None,
                    ),
                    jsast::assign_stmt(
                        jsast::id("br"),
                        jsast::index(
                            jsast::member(jsast::id("a"), "buf"),
                            Expr::Binary(
                                BinOp::Add,
                                Box::new(jsast::member(jsast::id("a"), "off")),
                                Box::new(jsast::id("ak")),
                            ),
                        ),
                    ),
                    jsast::assign_stmt(
                        jsast::id("al"),
                        Expr::Binary(
                            BinOp::UShr,
                            Box::new(Expr::Binary(
                                BinOp::Sub,
                                Box::new(Expr::Binary(
                                    BinOp::BitOr,
                                    Box::new(Expr::Binary(
                                        BinOp::Add,
                                        Box::new(jsast::id("g")),
                                        Box::new(jsast::id("j")),
                                    )),
                                    Box::new(Expr::Num(0.0)),
                                )),
                                Box::new(jsast::id("l")),
                            )),
                            Box::new(Expr::Num(0.0)),
                        ),
                    ),
                    Stmt::If(
                        Expr::Unary(
                            UnOp::Not,
                            Box::new(Expr::Binary(
                                BinOp::Lt,
                                Box::new(jsast::id("al")),
                                Box::new(jsast::id("h")),
                            )),
                        ),
                        vec![Stmt::ExprStmt(jsast::call(
                            jsast::id("core$panicking$panic_bounds_check$h1"),
                            vec![jsast::id("al"), jsast::id("h")],
                        ))],
                        None,
                    ),
                    jsast::assign_stmt(
                        jsast::id("j"),
                        Expr::Binary(
                            BinOp::UShr,
                            Box::new(Expr::Binary(
                                BinOp::Add,
                                Box::new(jsast::id("j")),
                                Box::new(Expr::Num(1.0)),
                            )),
                            Box::new(Expr::Num(0.0)),
                        ),
                    ),
                ],
            ),
            Stmt::Return(Some(jsast::id("j"))),
        ],
    };
    run_speed_post_opts(&mut decl);
    let s = jsast::stmt_to_string(&decl);
    assert!(s.contains("$hb_0 = a.buf;"), "expected a.buf hoisted: {s}");
    assert!(s.contains("$ho_0 = a.off;"), "expected a.off hoisted: {s}");
    assert_eq!(
        s.matches("while (j < bh)").count(),
        2,
        "expected fast+slow loop versioning: {s}"
    );
    assert_eq!(
        s.matches("panic_bounds_check").count(),
        2,
        "expected panic checks only in fallback branch: {s}"
    );
}

#[test]
fn unrolls_small_const_loop_and_folds_indices() {
    let mut decl = Stmt::FunctionDecl {
        name: "f".to_owned(),
        params: vec!["a".to_owned()],
        body: vec![
            jsast::lets(vec![
                ("m".to_owned(), None),
                ("next".to_owned(), None),
                ("s".to_owned(), None),
            ]),
            jsast::assign_stmt(jsast::id("m"), Expr::Num(0.0)),
            Stmt::LoopForever(
                None,
                vec![Stmt::If(
                    Expr::Binary(
                        BinOp::Lt,
                        Box::new(jsast::id("m")),
                        Box::new(Expr::Num(5.0)),
                    ),
                    vec![
                        jsast::assign_stmt(
                            jsast::id("next"),
                            Expr::Binary(
                                BinOp::UShr,
                                Box::new(Expr::Binary(
                                    BinOp::Add,
                                    Box::new(jsast::id("m")),
                                    Box::new(Expr::Num(1.0)),
                                )),
                                Box::new(Expr::Num(0.0)),
                            ),
                        ),
                        jsast::assign_stmt(
                            jsast::id("s"),
                            jsast::method_call(
                                jsast::id("Math"),
                                "imul",
                                vec![Expr::Num(2.0), jsast::id("m")],
                            ),
                        ),
                        jsast::assign_stmt(
                            jsast::index(jsast::id("a"), jsast::id("s")),
                            jsast::id("m"),
                        ),
                        jsast::assign_stmt(jsast::id("m"), jsast::id("next")),
                    ],
                    Some(vec![Stmt::Break(None)]),
                )],
            ),
        ],
    };
    run_speed_post_opts(&mut decl);
    let s = jsast::stmt_to_string(&decl);
    assert!(!s.contains("for (;;)"), "expected loop unrolled: {s}");
    assert!(!s.contains("Math.imul"), "expected Math.imul folded: {s}");
    assert!(s.contains("a[8] = 4;"), "expected a[8] = 4: {s}");
}

#[test]
fn elides_shallow_obj_map_clones_and_versions_through_pure_arrow() {
    let mut decl = Stmt::FunctionDecl {
        name: "compress_like".to_owned(),
        params: vec![
            "g".to_owned(),
            "i".to_owned(),
            "p".to_owned(),
            "q".to_owned(),
        ],
        body: vec![
            jsast::lets(vec![
                ("l".to_owned(), None),
                ("b9".to_owned(), None),
                ("bp".to_owned(), None),
            ]),
            jsast::assign_stmt(jsast::id("l"), Expr::Num(16.0)),
            Stmt::While(
                Expr::Binary(
                    BinOp::Lt,
                    Box::new(jsast::id("l")),
                    Box::new(Expr::Num(64.0)),
                ),
                vec![
                    Stmt::If(
                        Expr::Unary(
                            UnOp::Not,
                            Box::new(Expr::Binary(
                                BinOp::Lt,
                                Box::new(Expr::Binary(
                                    BinOp::Sub,
                                    Box::new(jsast::id("l")),
                                    Box::new(Expr::Num(15.0)),
                                )),
                                Box::new(jsast::id("i")),
                            )),
                        ),
                        vec![Stmt::ExprStmt(jsast::call(
                            jsast::id("core$panicking$panic_bounds_check$h1"),
                            vec![jsast::id("l"), jsast::id("i")],
                        ))],
                        None,
                    ),
                    Stmt::If(
                        Expr::Unary(
                            UnOp::Not,
                            Box::new(Expr::Binary(
                                BinOp::Lt,
                                Box::new(jsast::id("l")),
                                Box::new(jsast::id("i")),
                            )),
                        ),
                        vec![Stmt::ExprStmt(jsast::call(
                            jsast::id("core$panicking$panic_bounds_check$h1"),
                            vec![jsast::id("l"), jsast::id("i")],
                        ))],
                        None,
                    ),
                    jsast::assign_stmt(
                        jsast::id("l"),
                        Expr::Binary(
                            BinOp::Add,
                            Box::new(jsast::id("l")),
                            Box::new(Expr::Num(1.0)),
                        ),
                    ),
                ],
            ),
            jsast::assign_stmt(
                jsast::id("b9"),
                Expr::Array(vec![Expr::Object(vec![
                    ("hi".to_owned(), jsast::id("p")),
                    ("lo".to_owned(), jsast::id("q")),
                ])]),
            ),
            jsast::assign_stmt(
                jsast::id("bp"),
                jsast::method_call(
                    jsast::id("b9"),
                    "map",
                    vec![Expr::Arrow(
                        vec!["m".to_owned()],
                        jsast::ArrowBody::Expr(Box::new(Expr::Object(vec![
                            ("hi".to_owned(), jsast::member(jsast::id("m"), "hi")),
                            ("lo".to_owned(), jsast::member(jsast::id("m"), "lo")),
                        ]))),
                    )],
                ),
            ),
            Stmt::Return(Some(jsast::method_call(
                jsast::id("bp"),
                "map",
                vec![Expr::Arrow(
                    vec!["m".to_owned()],
                    jsast::ArrowBody::Expr(Box::new(jsast::cond(
                        Expr::Binary(
                            BinOp::StrictNe,
                            Box::new(jsast::id("m")),
                            Box::new(Expr::Undefined),
                        ),
                        Expr::Object(vec![
                            ("hi".to_owned(), jsast::member(jsast::id("m"), "hi")),
                            ("lo".to_owned(), jsast::member(jsast::id("m"), "lo")),
                        ]),
                        Expr::Undefined,
                    ))),
                )],
            ))),
        ],
    };
    run_speed_post_opts(&mut decl);
    let s = jsast::stmt_to_string(&decl);
    assert!(
        !s.contains(".map("),
        "expected both .map() clones elided: {s}"
    );
    assert!(
        s.contains("if (63 < i)"),
        "expected simplified single guard 63 < i: {s}"
    );
    assert!(
        !s.contains("48 < i"),
        "expected dominated 48 < i dropped: {s}"
    );
}

#[test]
fn hoists_as_mut_slice_and_versions_labeled_masked_probe_loop() {
    let mut decl = Stmt::FunctionDecl {
        name: "refine_like".to_owned(),
        params: vec!["aw".to_owned(), "av".to_owned(), "h0".to_owned()],
        body: vec![
            jsast::lets(vec![
                ("r".to_owned(), None),
                ("q".to_owned(), None),
                ("G".to_owned(), None),
            ]),
            jsast::assign_stmt(
                jsast::id("r"),
                jsast::call(
                    jsast::id("alloc$vec$impl_1_as_mut_slice$h1234"),
                    vec![jsast::id("aw")],
                ),
            ),
            jsast::assign_stmt(
                jsast::id("q"),
                Expr::Binary(
                    BinOp::UShr,
                    Box::new(Expr::Binary(
                        BinOp::BitAnd,
                        Box::new(jsast::id("h0")),
                        Box::new(jsast::id("av")),
                    )),
                    Box::new(Expr::Num(0.0)),
                ),
            ),
            Stmt::Labeled(
                "a".to_owned(),
                Box::new(Stmt::Block(vec![Stmt::LoopForever(
                    None,
                    vec![
                        jsast::assign_stmt(jsast::id("G"), jsast::member(jsast::id("r"), "len")),
                        Stmt::If(
                            Expr::Unary(
                                UnOp::Not,
                                Box::new(Expr::Binary(
                                    BinOp::Lt,
                                    Box::new(jsast::id("q")),
                                    Box::new(jsast::id("G")),
                                )),
                            ),
                            vec![Stmt::ExprStmt(jsast::call(
                                jsast::id("core$panicking$panic_bounds_check$h1"),
                                vec![jsast::id("q"), jsast::id("G")],
                            ))],
                            None,
                        ),
                        Stmt::If(
                            Expr::Binary(
                                BinOp::StrictEq,
                                Box::new(jsast::index(
                                    jsast::member(jsast::id("r"), "buf"),
                                    Expr::Binary(
                                        BinOp::Add,
                                        Box::new(jsast::member(jsast::id("r"), "off")),
                                        Box::new(jsast::id("q")),
                                    ),
                                )),
                                Box::new(Expr::Num(0.0)),
                            ),
                            vec![Stmt::Break(Some("a".to_owned()))],
                            None,
                        ),
                        jsast::assign_stmt(
                            jsast::id("q"),
                            Expr::Binary(
                                BinOp::UShr,
                                Box::new(Expr::Binary(
                                    BinOp::BitAnd,
                                    Box::new(Expr::Binary(
                                        BinOp::Add,
                                        Box::new(jsast::id("q")),
                                        Box::new(Expr::Num(1.0)),
                                    )),
                                    Box::new(jsast::id("av")),
                                )),
                                Box::new(Expr::Num(0.0)),
                            ),
                        ),
                    ],
                )])),
            ),
            Stmt::Return(Some(jsast::id("q"))),
        ],
    };
    run_speed_post_opts(&mut decl);
    let s = jsast::stmt_to_string(&decl);
    assert!(s.contains("$hb_0 = r.buf;"), "expected r.buf hoisted: {s}");
    assert!(s.contains("$hl_0 = r.len;"), "expected r.len hoisted: {s}");
    assert!(
        s.contains("av >>> 0 < $hl_0"),
        "expected pre-loop masked guard: {s}"
    );
    assert_eq!(
        s.matches("panic_bounds_check").count(),
        1,
        "expected bounds check stripped from fast loop: {s}"
    );
}

#[test]
fn straight_line_prop_does_not_leak_past_labeled_block_break() {
    // Reproduces 04_iter_range / 05_slice_index: a small unrolled loop triggers
    // `prop_straight_line_lits`, which must NOT propagate `res = "many"` past `a: { if (q) { res = "bookends"; break a; } res = "many"; }`.
    let mut decl = Stmt::FunctionDecl {
        name: "f".to_owned(),
        params: vec!["q".to_owned(), "a".to_owned()],
        body: vec![
            jsast::lets(vec![("m".to_owned(), None), ("res".to_owned(), None)]),
            jsast::assign_stmt(jsast::id("m"), Expr::Num(0.0)),
            Stmt::While(
                Expr::Binary(
                    BinOp::Lt,
                    Box::new(jsast::id("m")),
                    Box::new(Expr::Num(3.0)),
                ),
                vec![
                    jsast::assign_stmt(
                        jsast::index(jsast::id("a"), jsast::id("m")),
                        jsast::id("m"),
                    ),
                    jsast::assign_stmt(
                        jsast::id("m"),
                        Expr::Binary(
                            BinOp::Add,
                            Box::new(jsast::id("m")),
                            Box::new(Expr::Num(1.0)),
                        ),
                    ),
                ],
            ),
            Stmt::Labeled(
                "lbl".to_owned(),
                Box::new(Stmt::Block(vec![
                    Stmt::If(
                        jsast::id("q"),
                        vec![
                            jsast::assign_stmt(jsast::id("res"), Expr::Str("bookends".to_owned())),
                            Stmt::Break(Some("lbl".to_owned())),
                        ],
                        None,
                    ),
                    jsast::assign_stmt(jsast::id("res"), Expr::Str("many".to_owned())),
                ])),
            ),
            Stmt::Return(Some(jsast::id("res"))),
        ],
    };
    run_speed_post_opts(&mut decl);
    let s = jsast::stmt_to_string(&decl);
    assert!(
        s.contains("return res;"),
        "expected `res` preserved after labeled block break: {s}"
    );
    assert!(
        s.contains("\"bookends\""),
        "expected `bookends` branch preserved: {s}"
    );
}

#[test]
fn two_level_licm_and_add_const_bce_version_labeled_switch_dp_loop() {
    // Models `minisearch::recurse`: `a: switch (tag)` -> `b: for (;;)` -> inner DP `for (;;)`
    // whose `else` exits via `if (cond) { break; } else { continue b; }`, reading `a.matrix`
    // via `G = a.matrix; an = G.buf, ao = G.len;` with `l = ai + d >>> 0` and `y = l + 1 >>> 0`.
    let mut decl = Stmt::FunctionDecl {
        name: "dp".to_owned(),
        params: vec![
            "a".to_owned(),
            "tag".to_owned(),
            "ai".to_owned(),
            "bound".to_owned(),
        ],
        body: vec![
            jsast::lets(vec![
                ("o".to_owned(), None),
                ("F".to_owned(), None),
                ("aj".to_owned(), None),
                ("ak".to_owned(), None),
                ("d".to_owned(), None),
                ("am".to_owned(), None),
                ("L".to_owned(), None),
                ("l".to_owned(), None),
                ("y".to_owned(), None),
                ("G".to_owned(), None),
                ("an".to_owned(), None),
                ("ao".to_owned(), None),
                ("N".to_owned(), None),
                ("H".to_owned(), None),
                ("ap".to_owned(), None),
                ("aq".to_owned(), None),
                ("P".to_owned(), None),
                ("sum".to_owned(), None),
            ]),
            jsast::assign_stmt(jsast::id("o"), jsast::member(jsast::id("a"), "columns")),
            jsast::assign_stmt(jsast::id("sum"), Expr::Num(0.0)),
            Stmt::Labeled(
                "sw".to_owned(),
                Box::new(Stmt::Switch(
                    jsast::id("tag"),
                    vec![jsast::SwitchCase {
                        tests: vec![Expr::Num(1.0)],
                        body: vec![Stmt::Labeled(
                            "outer".to_owned(),
                            Box::new(Stmt::LoopForever(
                                None,
                                vec![
                                    jsast::assign_stmt(
                                        jsast::id("F"),
                                        jsast::member(jsast::id("a"), "matrix"),
                                    ),
                                    Stmt::ExprStmt(Expr::Seq(vec![
                                        jsast::assign(
                                            jsast::id("aj"),
                                            jsast::member(jsast::id("F"), "buf"),
                                        ),
                                        jsast::assign(
                                            jsast::id("ak"),
                                            jsast::member(jsast::id("F"), "len"),
                                        ),
                                    ])),
                                    jsast::assign_stmt(jsast::id("d"), Expr::Num(0.0)),
                                    Stmt::LoopForever(
                                        None,
                                        vec![
                                            jsast::assign_stmt(
                                                jsast::id("am"),
                                                Expr::Binary(
                                                    BinOp::Lt,
                                                    Box::new(jsast::id("d")),
                                                    Box::new(jsast::id("bound")),
                                                ),
                                            ),
                                            Stmt::If(
                                                jsast::id("am"),
                                                vec![
                                                    jsast::assign_stmt(
                                                        jsast::id("L"),
                                                        Expr::Binary(
                                                            BinOp::UShr,
                                                            Box::new(Expr::Binary(
                                                                BinOp::Add,
                                                                Box::new(jsast::id("d")),
                                                                Box::new(Expr::Num(1.0)),
                                                            )),
                                                            Box::new(Expr::Num(0.0)),
                                                        ),
                                                    ),
                                                    jsast::assign_stmt(
                                                        jsast::id("l"),
                                                        Expr::Binary(
                                                            BinOp::UShr,
                                                            Box::new(Expr::Binary(
                                                                BinOp::Add,
                                                                Box::new(jsast::id("ai")),
                                                                Box::new(jsast::id("d")),
                                                            )),
                                                            Box::new(Expr::Num(0.0)),
                                                        ),
                                                    ),
                                                    jsast::assign_stmt(
                                                        jsast::id("G"),
                                                        jsast::member(jsast::id("a"), "matrix"),
                                                    ),
                                                    Stmt::ExprStmt(Expr::Seq(vec![
                                                        jsast::assign(
                                                            jsast::id("an"),
                                                            jsast::member(jsast::id("G"), "buf"),
                                                        ),
                                                        jsast::assign(
                                                            jsast::id("ao"),
                                                            jsast::member(jsast::id("G"), "len"),
                                                        ),
                                                    ])),
                                                    jsast::assign_stmt(
                                                        jsast::id("N"),
                                                        jsast::id("ao"),
                                                    ),
                                                    Stmt::If(
                                                        Expr::Unary(
                                                            UnOp::Not,
                                                            Box::new(Expr::Binary(
                                                                BinOp::Lt,
                                                                Box::new(jsast::id("l")),
                                                                Box::new(jsast::id("N")),
                                                            )),
                                                        ),
                                                        vec![Stmt::Throw(jsast::call(
                                                            jsast::id("core$panicking$panic_bounds_check$h1"),
                                                            vec![jsast::id("l"), jsast::id("N")],
                                                        ))],
                                                        None,
                                                    ),
                                                    jsast::assign_stmt(
                                                        jsast::id("y"),
                                                        Expr::Binary(
                                                            BinOp::UShr,
                                                            Box::new(Expr::Binary(
                                                                BinOp::Add,
                                                                Box::new(jsast::id("l")),
                                                                Box::new(Expr::Num(1.0)),
                                                            )),
                                                            Box::new(Expr::Num(0.0)),
                                                        ),
                                                    ),
                                                    jsast::assign_stmt(
                                                        jsast::id("H"),
                                                        jsast::member(jsast::id("a"), "matrix"),
                                                    ),
                                                    Stmt::ExprStmt(Expr::Seq(vec![
                                                        jsast::assign(
                                                            jsast::id("ap"),
                                                            jsast::member(jsast::id("H"), "buf"),
                                                        ),
                                                        jsast::assign(
                                                            jsast::id("aq"),
                                                            jsast::member(jsast::id("H"), "len"),
                                                        ),
                                                    ])),
                                                    jsast::assign_stmt(
                                                        jsast::id("P"),
                                                        jsast::id("aq"),
                                                    ),
                                                    Stmt::If(
                                                        Expr::Unary(
                                                            UnOp::Not,
                                                            Box::new(Expr::Binary(
                                                                BinOp::Lt,
                                                                Box::new(jsast::id("y")),
                                                                Box::new(jsast::id("P")),
                                                            )),
                                                        ),
                                                        vec![Stmt::Throw(jsast::call(
                                                            jsast::id("core$panicking$panic_bounds_check$h1"),
                                                            vec![jsast::id("y"), jsast::id("P")],
                                                        ))],
                                                        None,
                                                    ),
                                                    jsast::assign_stmt(
                                                        jsast::id("sum"),
                                                        Expr::Binary(
                                                            BinOp::Add,
                                                            Box::new(jsast::index(
                                                                jsast::id("an"),
                                                                jsast::id("l"),
                                                            )),
                                                            Box::new(jsast::index(
                                                                jsast::id("ap"),
                                                                jsast::id("y"),
                                                            )),
                                                        ),
                                                    ),
                                                    jsast::assign_stmt(
                                                        jsast::id("d"),
                                                        jsast::id("L"),
                                                    ),
                                                ],
                                                Some(vec![Stmt::If(
                                                    Expr::Binary(
                                                        BinOp::Gt,
                                                        Box::new(jsast::id("sum")),
                                                        Box::new(jsast::id("o")),
                                                    ),
                                                    vec![Stmt::Break(None)],
                                                    Some(vec![Stmt::Continue(Some(
                                                        "outer".to_owned(),
                                                    ))]),
                                                )]),
                                            ),
                                        ],
                                    ),
                                    Stmt::Break(None),
                                ],
                            )),
                        )],
                    }],
                )),
            ),
            Stmt::Return(Some(jsast::id("sum"))),
        ],
    };
    run_speed_post_opts(&mut decl);
    let s = jsast::stmt_to_string(&decl);
    assert!(
        s.contains("ai + bound < $hl_") && !s.contains("ai + bound <= 4294967296"),
        "expected AddConst pre-loop guard with strictest RHS bound: {s}"
    );
    assert!(
        s.contains("ai + bound <= 4294967295"),
        "expected exact u32 upper bound for AddConst: {s}"
    );
    assert_eq!(
        s.matches("panic_bounds_check").count(),
        2,
        "expected both bounds checks stripped from fast loop (only 2 in cold fallback): {s}"
    );
}

#[test]
fn immutable_slice_hoists_across_call_and_replaces_lhs_member_base() {
    let mut decl = Stmt::FunctionDecl {
        name: "update".to_owned(),
        params: vec!["s".to_owned(), "n".to_owned()],
        body: vec![
            jsast::lets(vec![("i".to_owned(), None)]),
            jsast::assign_stmt(jsast::id("i"), Expr::Num(0.0)),
            Stmt::While(
                Expr::Binary(
                    BinOp::Lt,
                    Box::new(jsast::id("i")),
                    Box::new(jsast::id("n")),
                ),
                vec![
                    Stmt::ExprStmt(jsast::call(jsast::id("helper"), vec![jsast::id("s")])),
                    jsast::assign_stmt(
                        jsast::member(
                            jsast::index(
                                jsast::member(jsast::id("s"), "buf"),
                                Expr::Binary(
                                    BinOp::Add,
                                    Box::new(jsast::member(jsast::id("s"), "off")),
                                    Box::new(jsast::id("i")),
                                ),
                            ),
                            "x",
                        ),
                        jsast::member(
                            jsast::index(
                                jsast::member(jsast::id("s"), "buf"),
                                Expr::Binary(
                                    BinOp::Add,
                                    Box::new(jsast::member(jsast::id("s"), "off")),
                                    Box::new(jsast::id("i")),
                                ),
                            ),
                            "y",
                        ),
                    ),
                    jsast::assign_stmt(
                        jsast::id("i"),
                        Expr::Binary(
                            BinOp::Add,
                            Box::new(jsast::id("i")),
                            Box::new(Expr::Num(1.0)),
                        ),
                    ),
                ],
            ),
        ],
    };
    let imm: std::collections::HashSet<String> = ["s".to_owned()].into_iter().collect();
    super::super::post_opt::run_speed_post_opts_with_mode(
        &mut decl,
        super::super::post_opt::PostOptMode::SpeedFirst,
        &imm,
    );
    let s = jsast::stmt_to_string(&decl);
    assert!(
        s.contains("$hb_0 = s.buf;") && s.contains("$ho_0 = s.off;"),
        "expected immutable slice buf/off hoisted across call: {s}"
    );
    assert!(
        s.contains("$hb_0[$ho_0 + i].x ="),
        "expected LHS member base replaced with hoisted buf/off: {s}"
    );
}

#[test]
fn hoists_single_use_gzip_sync_slice_props_and_smi_izes_step() {
    let mut decl = Stmt::FunctionDecl {
        name: "gzip_sync".to_owned(),
        params: vec!["a".to_owned()],
        body: vec![
            jsast::lets(vec![
                ("k".to_owned(), None),
                ("g".to_owned(), None),
                ("f".to_owned(), None),
            ]),
            jsast::assign_stmt(jsast::id("k"), jsast::member(jsast::id("a"), "len")),
            jsast::assign_stmt(jsast::id("g"), Expr::Num(0.0)),
            jsast::assign_stmt(jsast::id("f"), Expr::Num(4294967295.0)),
            Stmt::While(
                Expr::Binary(
                    BinOp::Lt,
                    Box::new(jsast::id("g")),
                    Box::new(jsast::id("k")),
                ),
                vec![
                    jsast::assign_stmt(
                        jsast::id("f"),
                        Expr::Binary(
                            BinOp::BitXor,
                            Box::new(jsast::index(
                                jsast::id("matrix_fflate$tables$CRCT"),
                                Expr::Binary(
                                    BinOp::UShr,
                                    Box::new(Expr::Binary(
                                        BinOp::BitXor,
                                        Box::new(Expr::Binary(
                                            BinOp::BitAnd,
                                            Box::new(jsast::id("f")),
                                            Box::new(Expr::Num(255.0)),
                                        )),
                                        Box::new(jsast::index(
                                            jsast::member(jsast::id("a"), "buf"),
                                            Expr::Binary(
                                                BinOp::Add,
                                                Box::new(jsast::member(jsast::id("a"), "off")),
                                                Box::new(jsast::id("g")),
                                            ),
                                        )),
                                    )),
                                    Box::new(Expr::Num(0.0)),
                                ),
                            )),
                            Box::new(Expr::Binary(
                                BinOp::UShr,
                                Box::new(jsast::id("f")),
                                Box::new(Expr::Num(8.0)),
                            )),
                        ),
                    ),
                    jsast::assign_stmt(
                        jsast::id("g"),
                        Expr::Binary(
                            BinOp::UShr,
                            Box::new(Expr::Binary(
                                BinOp::Add,
                                Box::new(jsast::id("g")),
                                Box::new(Expr::Num(1.0)),
                            )),
                            Box::new(Expr::Num(0.0)),
                        ),
                    ),
                ],
            ),
            Stmt::Return(Some(jsast::id("f"))),
        ],
    };
    run_speed_post_opts(&mut decl);
    let s = jsast::stmt_to_string(&decl);
    assert!(
        s.contains("$hb_0 = a.buf;") && s.contains("$ho_0 = a.off;"),
        "expected single-use a.buf and a.off hoisted out of gzip_sync loop: {s}"
    );
    assert!(
        s.contains("$hb_0[$ho_0 + g]"),
        "expected hoisted buf/off inside nested CRCT index: {s}"
    );
    assert!(
        s.contains("g = g + 1 | 0;") && !s.contains("g = g + 1 >>> 0;"),
        "expected counted loop step Smi-ized via k = a.len: {s}"
    );
}

#[test]
fn hoists_while_header_len_and_skips_mutated_or_aliased_slice() {
    // Positive: `while (g < a.len)` with no prior deref hoists `.len`, `.buf`, `.off`.
    let mut decl = Stmt::FunctionDecl {
        name: "sum_bytes".to_owned(),
        params: vec!["a".to_owned()],
        body: vec![
            jsast::lets(vec![("g".to_owned(), None), ("acc".to_owned(), None)]),
            jsast::assign_stmt(jsast::id("g"), Expr::Num(0.0)),
            jsast::assign_stmt(jsast::id("acc"), Expr::Num(0.0)),
            Stmt::While(
                Expr::Binary(
                    BinOp::Lt,
                    Box::new(jsast::id("g")),
                    Box::new(jsast::member(jsast::id("a"), "len")),
                ),
                vec![
                    jsast::assign_stmt(
                        jsast::id("acc"),
                        Expr::Binary(
                            BinOp::BitOr,
                            Box::new(Expr::Binary(
                                BinOp::Add,
                                Box::new(jsast::id("acc")),
                                Box::new(jsast::index(
                                    jsast::member(jsast::id("a"), "buf"),
                                    Expr::Binary(
                                        BinOp::Add,
                                        Box::new(jsast::member(jsast::id("a"), "off")),
                                        Box::new(jsast::id("g")),
                                    ),
                                )),
                            )),
                            Box::new(Expr::Num(0.0)),
                        ),
                    ),
                    jsast::assign_stmt(
                        jsast::id("g"),
                        Expr::Binary(
                            BinOp::UShr,
                            Box::new(Expr::Binary(
                                BinOp::Add,
                                Box::new(jsast::id("g")),
                                Box::new(Expr::Num(1.0)),
                            )),
                            Box::new(Expr::Num(0.0)),
                        ),
                    ),
                ],
            ),
            Stmt::Return(Some(jsast::id("acc"))),
        ],
    };
    run_speed_post_opts(&mut decl);
    let s = jsast::stmt_to_string(&decl);
    assert!(
        s.contains("$hb_0 = a.buf;")
            && s.contains("$ho_0 = a.off;")
            && s.contains("$hl_0 = a.len;"),
        "expected all three slice props hoisted unconditionally from while header: {s}"
    );
    assert!(
        s.contains("while (g < $hl_0)"),
        "expected while header condition to use hoisted $hl_0: {s}"
    );

    // Negative: aliased slice `b = a` mutating `b.off` inside loop must NOT hoist `a.off`.
    let mut aliased = Stmt::FunctionDecl {
        name: "mut_alias".to_owned(),
        params: vec!["a".to_owned()],
        body: vec![
            jsast::lets(vec![
                ("b".to_owned(), None),
                ("g".to_owned(), None),
                ("acc".to_owned(), None),
            ]),
            jsast::assign_stmt(jsast::id("b"), jsast::id("a")),
            jsast::assign_stmt(jsast::id("g"), Expr::Num(0.0)),
            jsast::assign_stmt(jsast::id("acc"), Expr::Num(0.0)),
            Stmt::While(
                Expr::Binary(
                    BinOp::Lt,
                    Box::new(jsast::id("g")),
                    Box::new(Expr::Num(4.0)),
                ),
                vec![
                    jsast::assign_stmt(
                        jsast::id("acc"),
                        Expr::Binary(
                            BinOp::Add,
                            Box::new(jsast::id("acc")),
                            Box::new(jsast::index(
                                jsast::member(jsast::id("a"), "buf"),
                                jsast::member(jsast::id("a"), "off"),
                            )),
                        ),
                    ),
                    jsast::assign_stmt(
                        jsast::member(jsast::id("b"), "off"),
                        Expr::Binary(
                            BinOp::Add,
                            Box::new(jsast::member(jsast::id("b"), "off")),
                            Box::new(Expr::Num(1.0)),
                        ),
                    ),
                    jsast::assign_stmt(
                        jsast::id("g"),
                        Expr::Binary(
                            BinOp::Add,
                            Box::new(jsast::id("g")),
                            Box::new(Expr::Num(1.0)),
                        ),
                    ),
                ],
            ),
            Stmt::Return(Some(jsast::id("acc"))),
        ],
    };
    run_speed_post_opts(&mut aliased);
    let sa = jsast::stmt_to_string(&aliased);
    assert!(
        !sa.contains("$ho_0 = a.off;"),
        "mutated alias b.off must prevent hoisting a.off: {sa}"
    );
}

#[test]
fn smi_izes_counted_loop_steps_and_preserves_unbounded_or_double_step_loops() {
    // Positive: `for (;;)` Range::next pattern with const bound 64.
    let mut bounded = Stmt::FunctionDecl {
        name: "bounded".to_owned(),
        params: vec!["arr".to_owned()],
        body: vec![
            jsast::lets(vec![
                ("i".to_owned(), None),
                ("next".to_owned(), None),
                ("acc".to_owned(), None),
            ]),
            jsast::assign_stmt(jsast::id("i"), Expr::Num(0.0)),
            jsast::assign_stmt(jsast::id("acc"), Expr::Num(0.0)),
            Stmt::LoopForever(
                None,
                vec![Stmt::If(
                    Expr::Binary(
                        BinOp::Lt,
                        Box::new(jsast::id("i")),
                        Box::new(Expr::Num(64.0)),
                    ),
                    vec![
                        jsast::assign_stmt(
                            jsast::id("next"),
                            Expr::Binary(
                                BinOp::UShr,
                                Box::new(Expr::Binary(
                                    BinOp::Add,
                                    Box::new(jsast::id("i")),
                                    Box::new(Expr::Num(1.0)),
                                )),
                                Box::new(Expr::Num(0.0)),
                            ),
                        ),
                        jsast::assign_stmt(
                            jsast::id("acc"),
                            Expr::Binary(
                                BinOp::Add,
                                Box::new(jsast::id("acc")),
                                Box::new(jsast::index(jsast::id("arr"), jsast::id("i"))),
                            ),
                        ),
                        jsast::assign_stmt(jsast::id("i"), jsast::id("next")),
                    ],
                    Some(vec![Stmt::Break(None)]),
                )],
            ),
            Stmt::Return(Some(jsast::id("acc"))),
        ],
    };
    run_speed_post_opts(&mut bounded);
    let sb = jsast::stmt_to_string(&bounded);
    assert!(
        sb.contains("next = i + 1 | 0;") && !sb.contains(">>> 0"),
        "expected Range::next step Smi-ized to | 0: {sb}"
    );

    // Negative 1: arbitrary u32 parameter `n` could be >= 2^31.
    let mut unbounded = Stmt::FunctionDecl {
        name: "unbounded".to_owned(),
        params: vec!["n".to_owned()],
        body: vec![
            jsast::lets(vec![("i".to_owned(), None)]),
            jsast::assign_stmt(jsast::id("i"), Expr::Num(0.0)),
            Stmt::While(
                Expr::Binary(
                    BinOp::Lt,
                    Box::new(jsast::id("i")),
                    Box::new(jsast::id("n")),
                ),
                vec![jsast::assign_stmt(
                    jsast::id("i"),
                    Expr::Binary(
                        BinOp::UShr,
                        Box::new(Expr::Binary(
                            BinOp::Add,
                            Box::new(jsast::id("i")),
                            Box::new(Expr::Num(1.0)),
                        )),
                        Box::new(Expr::Num(0.0)),
                    ),
                )],
            ),
            Stmt::Return(Some(jsast::id("i"))),
        ],
    };
    run_speed_post_opts(&mut unbounded);
    let su = jsast::stmt_to_string(&unbounded);
    assert!(
        su.contains("i = i + 1 >>> 0;"),
        "unbounded u32 parameter loop must keep >>> 0: {su}"
    );

    // Negative 1b: member bound (`s.$l` / `hdr.len`) without an unconditional element index by `i`
    // can exceed `0x7fff_ffff` (e.g. ZST `&[(); usize::MAX]` or user struct `len: u32`).
    let mut zst_slice_loop = Stmt::FunctionDecl {
        name: "zst_slice_eq".to_owned(),
        params: vec!["s".to_owned()],
        body: vec![
            jsast::lets(vec![("d".to_owned(), None), ("c".to_owned(), None)]),
            jsast::assign_stmt(
                jsast::id("d"),
                jsast::member(jsast::id("s"), rcgjs_object::ptr::LEN),
            ),
            jsast::assign_stmt(jsast::id("c"), Expr::Num(0.0)),
            Stmt::While(
                Expr::Binary(
                    BinOp::Lt,
                    Box::new(jsast::id("c")),
                    Box::new(jsast::id("d")),
                ),
                vec![jsast::assign_stmt(
                    jsast::id("c"),
                    Expr::Binary(
                        BinOp::UShr,
                        Box::new(Expr::Binary(
                            BinOp::Add,
                            Box::new(jsast::id("c")),
                            Box::new(Expr::Num(1.0)),
                        )),
                        Box::new(Expr::Num(0.0)),
                    ),
                )],
            ),
            Stmt::Return(Some(jsast::id("c"))),
        ],
    };
    run_speed_post_opts(&mut zst_slice_loop);
    let sz = jsast::stmt_to_string(&zst_slice_loop);
    assert!(
        sz.contains("c = c + 1 >>> 0;") && !sz.contains("| 0"),
        "non-indexing .$l loop (e.g. ZST slice) must keep >>> 0: {sz}"
    );

    // Negative 2: two increments per iteration could overflow 0x7fffffff.
    let mut double_step = Stmt::FunctionDecl {
        name: "double_step".to_owned(),
        params: vec![],
        body: vec![
            jsast::lets(vec![("i".to_owned(), None)]),
            jsast::assign_stmt(jsast::id("i"), Expr::Num(0.0)),
            Stmt::While(
                Expr::Binary(
                    BinOp::Lt,
                    Box::new(jsast::id("i")),
                    Box::new(Expr::Num(2147483647.0)),
                ),
                vec![
                    jsast::assign_stmt(
                        jsast::id("i"),
                        Expr::Binary(
                            BinOp::UShr,
                            Box::new(Expr::Binary(
                                BinOp::Add,
                                Box::new(jsast::id("i")),
                                Box::new(Expr::Num(1.0)),
                            )),
                            Box::new(Expr::Num(0.0)),
                        ),
                    ),
                    jsast::assign_stmt(
                        jsast::id("i"),
                        Expr::Binary(
                            BinOp::UShr,
                            Box::new(Expr::Binary(
                                BinOp::Add,
                                Box::new(jsast::id("i")),
                                Box::new(Expr::Num(1.0)),
                            )),
                            Box::new(Expr::Num(0.0)),
                        ),
                    ),
                ],
            ),
            Stmt::Return(Some(jsast::id("i"))),
        ],
    };
    run_speed_post_opts(&mut double_step);
    let sd = jsast::stmt_to_string(&double_step);
    assert_eq!(
        sd.matches("i = i + 1 >>> 0;").count(),
        2,
        "double-increment loop must keep >>> 0: {sd}"
    );
}

#[test]
fn demotes_compress256_registers_through_local_array_and_guards_escapes() {
    // Models `noble-hashes::compress256`: 64-round loop writing `ad = x + z >>> 0; ac = z + am >>> 0;`
    // and shifting `j,p,q,x,k,r,s,y`, then storing into `aK = [j,p,q,x,k,r,s,y]` and accumulating
    // `a[b + A] = aL + az >>> 0`.
    let mut decl = Stmt::FunctionDecl {
        name: "compress256".to_owned(),
        params: vec!["a".to_owned(), "b".to_owned(), "w".to_owned()],
        body: vec![
            jsast::lets(vec![
                ("j".to_owned(), None),
                ("p".to_owned(), None),
                ("q".to_owned(), None),
                ("x".to_owned(), None),
                ("k".to_owned(), None),
                ("r".to_owned(), None),
                ("s".to_owned(), None),
                ("y".to_owned(), None),
                ("i".to_owned(), None),
                ("z".to_owned(), None),
                ("am".to_owned(), None),
                ("ad".to_owned(), None),
                ("ac".to_owned(), None),
                ("aK".to_owned(), None),
                ("A".to_owned(), None),
                ("aL".to_owned(), None),
                ("az".to_owned(), None),
            ]),
            jsast::assign_stmt(jsast::id("j"), jsast::index(jsast::id("a"), Expr::Num(0.0))),
            jsast::assign_stmt(jsast::id("p"), jsast::index(jsast::id("a"), Expr::Num(1.0))),
            jsast::assign_stmt(jsast::id("q"), jsast::index(jsast::id("a"), Expr::Num(2.0))),
            jsast::assign_stmt(jsast::id("x"), jsast::index(jsast::id("a"), Expr::Num(3.0))),
            jsast::assign_stmt(jsast::id("k"), jsast::index(jsast::id("a"), Expr::Num(4.0))),
            jsast::assign_stmt(jsast::id("r"), jsast::index(jsast::id("a"), Expr::Num(5.0))),
            jsast::assign_stmt(jsast::id("s"), jsast::index(jsast::id("a"), Expr::Num(6.0))),
            jsast::assign_stmt(jsast::id("y"), jsast::index(jsast::id("a"), Expr::Num(7.0))),
            jsast::assign_stmt(jsast::id("i"), Expr::Num(0.0)),
            Stmt::While(
                Expr::Binary(
                    BinOp::Lt,
                    Box::new(jsast::id("i")),
                    Box::new(Expr::Num(64.0)),
                ),
                vec![
                    jsast::assign_stmt(
                        jsast::id("z"),
                        Expr::Binary(
                            BinOp::UShr,
                            Box::new(Expr::Binary(
                                BinOp::Add,
                                Box::new(jsast::id("y")),
                                Box::new(Expr::Binary(
                                    BinOp::BitXor,
                                    Box::new(jsast::id("k")),
                                    Box::new(jsast::index(jsast::id("w"), jsast::id("i"))),
                                )),
                            )),
                            Box::new(Expr::Num(0.0)),
                        ),
                    ),
                    jsast::assign_stmt(
                        jsast::id("am"),
                        Expr::Binary(
                            BinOp::BitXor,
                            Box::new(Expr::Binary(
                                BinOp::BitAnd,
                                Box::new(jsast::id("j")),
                                Box::new(jsast::id("p")),
                            )),
                            Box::new(jsast::id("q")),
                        ),
                    ),
                    jsast::assign_stmt(
                        jsast::id("ad"),
                        Expr::Binary(
                            BinOp::UShr,
                            Box::new(Expr::Binary(
                                BinOp::Add,
                                Box::new(jsast::id("x")),
                                Box::new(jsast::id("z")),
                            )),
                            Box::new(Expr::Num(0.0)),
                        ),
                    ),
                    jsast::assign_stmt(
                        jsast::id("ac"),
                        Expr::Binary(
                            BinOp::UShr,
                            Box::new(Expr::Binary(
                                BinOp::Add,
                                Box::new(jsast::id("z")),
                                Box::new(jsast::id("am")),
                            )),
                            Box::new(Expr::Num(0.0)),
                        ),
                    ),
                    jsast::assign_stmt(jsast::id("y"), jsast::id("s")),
                    jsast::assign_stmt(jsast::id("s"), jsast::id("r")),
                    jsast::assign_stmt(jsast::id("r"), jsast::id("k")),
                    jsast::assign_stmt(jsast::id("k"), jsast::id("ad")),
                    jsast::assign_stmt(jsast::id("x"), jsast::id("q")),
                    jsast::assign_stmt(jsast::id("q"), jsast::id("p")),
                    jsast::assign_stmt(jsast::id("p"), jsast::id("j")),
                    jsast::assign_stmt(jsast::id("j"), jsast::id("ac")),
                    jsast::assign_stmt(
                        jsast::id("i"),
                        Expr::Binary(
                            BinOp::UShr,
                            Box::new(Expr::Binary(
                                BinOp::Add,
                                Box::new(jsast::id("i")),
                                Box::new(Expr::Num(1.0)),
                            )),
                            Box::new(Expr::Num(0.0)),
                        ),
                    ),
                ],
            ),
            jsast::assign_stmt(
                jsast::id("aK"),
                Expr::Array(vec![
                    jsast::id("j"),
                    jsast::id("p"),
                    jsast::id("q"),
                    jsast::id("x"),
                    jsast::id("k"),
                    jsast::id("r"),
                    jsast::id("s"),
                    jsast::id("y"),
                ]),
            ),
            jsast::assign_stmt(jsast::id("A"), Expr::Num(0.0)),
            Stmt::While(
                Expr::Binary(
                    BinOp::Lt,
                    Box::new(jsast::id("A")),
                    Box::new(Expr::Num(8.0)),
                ),
                vec![
                    jsast::assign_stmt(
                        jsast::id("aL"),
                        jsast::index(jsast::id("aK"), jsast::id("A")),
                    ),
                    jsast::assign_stmt(
                        jsast::id("az"),
                        jsast::index(
                            jsast::id("a"),
                            Expr::Binary(
                                BinOp::Add,
                                Box::new(jsast::id("b")),
                                Box::new(jsast::id("A")),
                            ),
                        ),
                    ),
                    jsast::assign_stmt(
                        jsast::index(
                            jsast::id("a"),
                            Expr::Binary(
                                BinOp::Add,
                                Box::new(jsast::id("b")),
                                Box::new(jsast::id("A")),
                            ),
                        ),
                        Expr::Binary(
                            BinOp::UShr,
                            Box::new(Expr::Binary(
                                BinOp::Add,
                                Box::new(jsast::id("aL")),
                                Box::new(jsast::id("az")),
                            )),
                            Box::new(Expr::Num(0.0)),
                        ),
                    ),
                    jsast::assign_stmt(
                        jsast::id("A"),
                        Expr::Binary(
                            BinOp::UShr,
                            Box::new(Expr::Binary(
                                BinOp::Add,
                                Box::new(jsast::id("A")),
                                Box::new(Expr::Num(1.0)),
                            )),
                            Box::new(Expr::Num(0.0)),
                        ),
                    ),
                ],
            ),
        ],
    };
    run_speed_post_opts(&mut decl);
    let s = jsast::stmt_to_string(&decl);
    assert!(
        s.contains("ad = x + z | 0;") && s.contains("ac = z + am | 0;"),
        "expected SHA-256 loop-carried registers demoted to signed Int32 | 0: {s}"
    );
    assert!(
        s.contains("a[b] = aL + az >>> 0;") && s.contains("a[b + 7] = aL + az >>> 0;"),
        "expected final state store to preserve >>> 0 canonical unsigned write (with b + 0 folded to b): {s}"
    );

    // Negative: local read by `<`, array index, `===`, or returned must NOT be demoted.
    let mut neg = Stmt::FunctionDecl {
        name: "neg".to_owned(),
        params: vec!["a".to_owned(), "b".to_owned(), "arr".to_owned()],
        body: vec![
            jsast::lets(vec![
                ("v_cmp".to_owned(), None),
                ("v_idx".to_owned(), None),
                ("v_eq".to_owned(), None),
                ("v_ret".to_owned(), None),
            ]),
            jsast::assign_stmt(
                jsast::id("v_cmp"),
                Expr::Binary(
                    BinOp::UShr,
                    Box::new(Expr::Binary(
                        BinOp::Add,
                        Box::new(jsast::id("a")),
                        Box::new(jsast::id("b")),
                    )),
                    Box::new(Expr::Num(0.0)),
                ),
            ),
            jsast::assign_stmt(
                jsast::id("v_idx"),
                Expr::Binary(
                    BinOp::UShr,
                    Box::new(Expr::Binary(
                        BinOp::Add,
                        Box::new(jsast::id("a")),
                        Box::new(jsast::id("b")),
                    )),
                    Box::new(Expr::Num(0.0)),
                ),
            ),
            jsast::assign_stmt(
                jsast::id("v_eq"),
                Expr::Binary(
                    BinOp::UShr,
                    Box::new(Expr::Binary(
                        BinOp::Add,
                        Box::new(jsast::id("a")),
                        Box::new(jsast::id("b")),
                    )),
                    Box::new(Expr::Num(0.0)),
                ),
            ),
            jsast::assign_stmt(
                jsast::id("v_ret"),
                Expr::Binary(
                    BinOp::UShr,
                    Box::new(Expr::Binary(
                        BinOp::Add,
                        Box::new(jsast::id("a")),
                        Box::new(jsast::id("b")),
                    )),
                    Box::new(Expr::Num(0.0)),
                ),
            ),
            Stmt::If(
                Expr::Binary(
                    BinOp::Lt,
                    Box::new(jsast::id("v_cmp")),
                    Box::new(Expr::Num(10.0)),
                ),
                vec![Stmt::Return(Some(jsast::index(
                    jsast::id("arr"),
                    jsast::id("v_idx"),
                )))],
                None,
            ),
            Stmt::If(
                Expr::Binary(
                    BinOp::StrictEq,
                    Box::new(jsast::id("v_eq")),
                    Box::new(Expr::Num(4294967295.0)),
                ),
                vec![Stmt::Return(Some(Expr::Num(1.0)))],
                None,
            ),
            Stmt::Return(Some(jsast::id("v_ret"))),
        ],
    };
    run_speed_post_opts(&mut neg);
    let sn = jsast::stmt_to_string(&neg);
    assert_eq!(
        sn.matches("a + b >>> 0").count(),
        4,
        "all four non-bit32-consumed locals must preserve >>> 0: {sn}"
    );
}

#[test]
fn dominated_guard_eliminates_cast_wrapped_and_seq_checks_and_respects_reassignment() {
    let panic_throw = |idx: &str, len: &str| {
        Stmt::Throw(Expr::Call(
            Box::new(jsast::id("core$panicking$panic_bounds_check$h1")),
            vec![jsast::id(idx), jsast::id(len), jsast::id("$hc_1")],
        ))
    };
    let bounds_if = |idx: &str, len: &str| {
        Stmt::If(
            Expr::Unary(
                UnOp::Not,
                Box::new(Expr::Binary(
                    BinOp::Lt,
                    Box::new(jsast::id(idx)),
                    Box::new(jsast::id(len)),
                )),
            ),
            vec![panic_throw(idx, len)],
            None,
        )
    };
    let ushr0 = |name: &str| {
        Expr::Binary(
            BinOp::UShr,
            Box::new(jsast::id(name)),
            Box::new(Expr::Num(0.0)),
        )
    };

    // Positive 1: `t = g >>> 0; if (!(t < c)) throw ...; a[t].prev = 1; j = g >>> 0; if (!(j < c)) throw ...;`
    let mut stmts = vec![
        jsast::assign_stmt(jsast::id("t"), ushr0("g")),
        bounds_if("t", "c"),
        jsast::assign_stmt(
            Expr::Member(
                Box::new(jsast::index(jsast::id("a"), jsast::id("t"))),
                "prev".to_owned(),
            ),
            Expr::Num(1.0),
        ),
        jsast::assign_stmt(jsast::id("j"), ushr0("g")),
        bounds_if("j", "c"),
    ];
    super::eliminate_dominated_guards(&mut stmts);
    let out: String = stmts.iter().map(jsast::stmt_to_string).collect();
    assert_eq!(
        out.matches("panic_bounds_check").count(),
        1,
        "cast-wrapped duplicate check across field store must be eliminated: {out}"
    );

    // Positive 2: `Expr::Seq` slice unpacking `dL = c9, dM = cu` propagates length alias!
    let mut seq_stmts = vec![
        Stmt::ExprStmt(Expr::Seq(vec![
            Expr::Assign(Box::new(jsast::id("dL")), Box::new(jsast::id("c9"))),
            Expr::Assign(Box::new(jsast::id("dM")), Box::new(jsast::id("cu"))),
        ])),
        bounds_if("x", "dM"),
        bounds_if("x", "cu"),
    ];
    super::eliminate_dominated_guards(&mut seq_stmts);
    let seq_out: String = seq_stmts.iter().map(jsast::stmt_to_string).collect();
    assert_eq!(
        seq_out.matches("panic_bounds_check").count(),
        1,
        "Expr::Seq alias `dM = cu` must allow eliminating dominated `x < cu` check: {seq_out}"
    );

    // Negative 1: reassigning `g` between checks MUST preserve the second check!
    let mut neg_g = vec![
        jsast::assign_stmt(jsast::id("t"), ushr0("g")),
        bounds_if("t", "c"),
        jsast::assign_stmt(
            jsast::id("g"),
            Expr::Binary(
                BinOp::Add,
                Box::new(jsast::id("g")),
                Box::new(Expr::Num(1.0)),
            ),
        ),
        jsast::assign_stmt(jsast::id("j"), ushr0("g")),
        bounds_if("j", "c"),
    ];
    super::eliminate_dominated_guards(&mut neg_g);
    let ng_out: String = neg_g.iter().map(jsast::stmt_to_string).collect();
    assert_eq!(
        ng_out.matches("panic_bounds_check").count(),
        2,
        "reassigning `g` must invalidate dominated check: {ng_out}"
    );

    // Negative 2: reassigning `c` between checks MUST preserve the second check!
    let mut neg_c = vec![
        jsast::assign_stmt(jsast::id("t"), ushr0("g")),
        bounds_if("t", "c"),
        jsast::assign_stmt(jsast::id("c"), jsast::id("other")),
        jsast::assign_stmt(jsast::id("j"), ushr0("g")),
        bounds_if("j", "c"),
    ];
    super::eliminate_dominated_guards(&mut neg_c);
    let nc_out: String = neg_c.iter().map(jsast::stmt_to_string).collect();
    assert_eq!(
        nc_out.matches("panic_bounds_check").count(),
        2,
        "reassigning `c` must invalidate dominated check: {nc_out}"
    );
}

#[test]
fn u32_demote_follows_copy_aliases_and_typed_array_stores_without_demoting_indices() {
    let ushr0 = |e: Expr| Expr::Binary(BinOp::UShr, Box::new(e), Box::new(Expr::Num(0.0)));
    let add = |l: Expr, r: Expr| Expr::Binary(BinOp::Add, Box::new(l), Box::new(r));
    let xor = |l: Expr, r: Expr| Expr::Binary(BinOp::BitXor, Box::new(l), Box::new(r));

    // Positive 1: `noble-hashes/sha256` copy-alias chain `aH = [h, p]; aF = aH; aE = aF;`.
    let mut alias_chain = Stmt::FunctionDecl {
        name: "sha256_copy_alias".to_owned(),
        params: vec!["x".to_owned(), "y".to_owned()],
        body: vec![
            jsast::lets(vec![
                ("h".to_owned(), None),
                ("p".to_owned(), None),
                ("aH".to_owned(), None),
                ("aF".to_owned(), None),
                ("aE".to_owned(), None),
            ]),
            jsast::assign_stmt(jsast::id("h"), ushr0(add(jsast::id("x"), jsast::id("y")))),
            jsast::assign_stmt(jsast::id("p"), ushr0(add(jsast::id("h"), Expr::Num(7.0)))),
            jsast::assign_stmt(
                jsast::id("aH"),
                jsast::array(vec![jsast::id("h"), jsast::id("p")]),
            ),
            jsast::assign_stmt(jsast::id("aF"), jsast::id("aH")),
            jsast::assign_stmt(jsast::id("aE"), jsast::id("aF")),
            Stmt::Return(Some(ushr0(xor(
                jsast::index(jsast::id("aE"), Expr::Num(0.0)),
                jsast::index(jsast::id("aE"), Expr::Num(1.0)),
            )))),
        ],
    };
    run_speed_post_opts(&mut alias_chain);
    let sa = jsast::stmt_to_string(&alias_chain);
    assert!(
        sa.contains("h = x + y | 0;") && sa.contains("p = h + 7 | 0;"),
        "copy-alias chain `aH -> aF -> aE` must demote bit32 locals: {sa}"
    );

    // Positive 2: `noble-hashes/sha3_256` `Uint32Array` & `Int32Array` store sinks.
    let mut ta_store = Stmt::FunctionDecl {
        name: "sha3_ta_store".to_owned(),
        params: vec!["x".to_owned(), "y".to_owned(), "i".to_owned()],
        body: vec![
            jsast::lets(vec![
                ("u".to_owned(), None),
                ("s".to_owned(), None),
                ("v".to_owned(), None),
                ("m".to_owned(), None),
            ]),
            jsast::assign_stmt(
                jsast::id("u"),
                jsast::new(jsast::id("Uint32Array"), vec![Expr::Num(25.0)]),
            ),
            jsast::assign_stmt(
                jsast::id("s"),
                jsast::new(jsast::id("Int32Array"), vec![Expr::Num(25.0)]),
            ),
            jsast::assign_stmt(jsast::id("v"), ushr0(add(jsast::id("x"), jsast::id("y")))),
            // `m` is used as an `Int32Array` index -> MUST KEEP `>>> 0` (V8 negative ablation!).
            jsast::assign_stmt(jsast::id("m"), ushr0(add(jsast::id("i"), Expr::Num(1.0)))),
            jsast::assign_stmt(
                jsast::index(jsast::id("u"), jsast::id("m")),
                ushr0(add(jsast::id("v"), Expr::Num(3.0))),
            ),
            jsast::assign_stmt(
                jsast::index(jsast::id("s"), jsast::id("m")),
                ushr0(xor(jsast::id("v"), Expr::Num(9.0))),
            ),
            Stmt::Return(Some(jsast::id("u"))),
        ],
    };
    run_speed_post_opts(&mut ta_store);
    let st = jsast::stmt_to_string(&ta_store);
    assert!(
        st.contains("v = x + y | 0;")
            && st.contains("u[m] = v + 3 | 0;")
            && st.contains("s[m] = v ^ 9;")
            && st.contains("m = i + 1 >>> 0;"),
        "TypedArray stores must demote RHS while NEVER demoting array index `m`: {st}"
    );

    // Negative: `Float64Array`, `Uint8ClampedArray`, and unknown parameter array stores must keep `>>> 0`.
    let mut neg_stores = Stmt::FunctionDecl {
        name: "neg_stores".to_owned(),
        params: vec!["x".to_owned(), "y".to_owned(), "ext".to_owned()],
        body: vec![
            jsast::lets(vec![("f".to_owned(), None), ("cl".to_owned(), None)]),
            jsast::assign_stmt(
                jsast::id("f"),
                jsast::new(jsast::id("Float64Array"), vec![Expr::Num(4.0)]),
            ),
            jsast::assign_stmt(
                jsast::id("cl"),
                jsast::new(jsast::id("Uint8ClampedArray"), vec![Expr::Num(4.0)]),
            ),
            jsast::assign_stmt(
                jsast::index(jsast::id("f"), Expr::Num(0.0)),
                ushr0(add(jsast::id("x"), jsast::id("y"))),
            ),
            jsast::assign_stmt(
                jsast::index(jsast::id("cl"), Expr::Num(0.0)),
                ushr0(add(jsast::id("x"), jsast::id("y"))),
            ),
            jsast::assign_stmt(
                jsast::index(jsast::id("ext"), Expr::Num(0.0)),
                ushr0(add(jsast::id("x"), jsast::id("y"))),
            ),
            Stmt::Return(Some(jsast::id("f"))),
        ],
    };
    run_speed_post_opts(&mut neg_stores);
    let sn = jsast::stmt_to_string(&neg_stores);
    assert_eq!(
        sn.matches("x + y >>> 0").count(),
        3,
        "Float64Array, Uint8ClampedArray, and unknown param stores must preserve >>> 0: {sn}"
    );
}

#[test]
fn unrolls_24_iter_const_table_loop_and_skips_non_table_or_large_24_iter_loops() {
    let table_24: Vec<Expr> = (0..24)
        .map(|k| Expr::Num(f64::from((k * 7 + 1) % 25)))
        .collect();
    let rot_24: Vec<Expr> = (0..24)
        .map(|k| Expr::Num(f64::from((k + 1) % 31)))
        .collect();

    // Positive: 24-iteration rho/pi constant-table loop with 3 body statements -> unrolls!
    let mut sha3_loop = Stmt::FunctionDecl {
        name: "sha3_rho_pi".to_owned(),
        params: vec!["st".to_owned()],
        body: vec![
            jsast::lets(vec![
                ("i".to_owned(), None),
                ("t".to_owned(), None),
                ("idx".to_owned(), None),
                ("tbl".to_owned(), None),
                ("rot".to_owned(), None),
            ]),
            jsast::assign_stmt(jsast::id("tbl"), jsast::array(table_24.clone())),
            jsast::assign_stmt(jsast::id("rot"), jsast::array(rot_24)),
            jsast::assign_stmt(
                jsast::id("t"),
                jsast::index(jsast::id("st"), Expr::Num(1.0)),
            ),
            jsast::assign_stmt(jsast::id("i"), Expr::Num(0.0)),
            Stmt::While(
                jsast::binary(BinOp::Lt, jsast::id("i"), Expr::Num(24.0)),
                vec![
                    jsast::assign_stmt(
                        jsast::id("idx"),
                        jsast::index(jsast::id("tbl"), jsast::id("i")),
                    ),
                    jsast::assign_stmt(
                        jsast::id("t"),
                        jsast::binary(
                            BinOp::BitXor,
                            jsast::id("t"),
                            jsast::index(jsast::id("rot"), jsast::id("i")),
                        ),
                    ),
                    jsast::assign_stmt(
                        jsast::index(jsast::id("st"), jsast::id("idx")),
                        jsast::id("t"),
                    ),
                    jsast::assign_stmt(
                        jsast::id("i"),
                        jsast::binary(BinOp::Add, jsast::id("i"), Expr::Num(1.0)),
                    ),
                ],
            ),
            Stmt::Return(Some(jsast::id("t"))),
        ],
    };
    run_speed_post_opts(&mut sha3_loop);
    let s_pos = jsast::stmt_to_string(&sha3_loop);
    assert!(
        !s_pos.contains("while (") && s_pos.contains("i = 24;"),
        "24-iter tiny constant-table loop must unroll completely: {s_pos}"
    );

    // Negative 1: 24-iter loop WITHOUT a constant table index must NOT unroll.
    let mut no_table = Stmt::FunctionDecl {
        name: "no_table_24".to_owned(),
        params: vec!["st".to_owned()],
        body: vec![
            jsast::lets(vec![("i".to_owned(), None), ("acc".to_owned(), None)]),
            jsast::assign_stmt(jsast::id("acc"), Expr::Num(0.0)),
            jsast::assign_stmt(jsast::id("i"), Expr::Num(0.0)),
            Stmt::While(
                jsast::binary(BinOp::Lt, jsast::id("i"), Expr::Num(24.0)),
                vec![
                    jsast::assign_stmt(
                        jsast::id("acc"),
                        jsast::binary(
                            BinOp::Add,
                            jsast::id("acc"),
                            jsast::index(jsast::id("st"), jsast::id("i")),
                        ),
                    ),
                    jsast::assign_stmt(
                        jsast::id("i"),
                        jsast::binary(BinOp::Add, jsast::id("i"), Expr::Num(1.0)),
                    ),
                ],
            ),
            Stmt::Return(Some(jsast::id("acc"))),
        ],
    };
    run_speed_post_opts(&mut no_table);
    let s_nt = jsast::stmt_to_string(&no_table);
    assert!(
        s_nt.contains("while ("),
        "24-iter loop without constant table must NOT unroll: {s_nt}"
    );

    // Negative 2: 24-iter constant-table loop with > 6 non-guard statements must NOT unroll.
    let mut too_big = Stmt::FunctionDecl {
        name: "too_big_24".to_owned(),
        params: vec!["st".to_owned()],
        body: vec![
            jsast::lets(vec![
                ("i".to_owned(), None),
                ("a".to_owned(), None),
                ("tbl".to_owned(), None),
            ]),
            jsast::assign_stmt(jsast::id("tbl"), jsast::array(table_24)),
            jsast::assign_stmt(jsast::id("a"), Expr::Num(0.0)),
            jsast::assign_stmt(jsast::id("i"), Expr::Num(0.0)),
            Stmt::While(
                jsast::binary(BinOp::Lt, jsast::id("i"), Expr::Num(24.0)),
                vec![
                    jsast::assign_stmt(
                        jsast::id("a"),
                        jsast::binary(
                            BinOp::Add,
                            jsast::id("a"),
                            jsast::index(jsast::id("tbl"), jsast::id("i")),
                        ),
                    ),
                    jsast::assign_stmt(
                        jsast::id("a"),
                        jsast::binary(BinOp::BitXor, jsast::id("a"), Expr::Num(1.0)),
                    ),
                    jsast::assign_stmt(
                        jsast::id("a"),
                        jsast::binary(BinOp::BitXor, jsast::id("a"), Expr::Num(2.0)),
                    ),
                    jsast::assign_stmt(
                        jsast::id("a"),
                        jsast::binary(BinOp::BitXor, jsast::id("a"), Expr::Num(3.0)),
                    ),
                    jsast::assign_stmt(
                        jsast::id("a"),
                        jsast::binary(BinOp::BitXor, jsast::id("a"), Expr::Num(4.0)),
                    ),
                    jsast::assign_stmt(
                        jsast::id("a"),
                        jsast::binary(BinOp::BitXor, jsast::id("a"), Expr::Num(5.0)),
                    ),
                    jsast::assign_stmt(
                        jsast::id("a"),
                        jsast::binary(BinOp::BitXor, jsast::id("a"), Expr::Num(6.0)),
                    ),
                    jsast::assign_stmt(
                        jsast::id("i"),
                        jsast::binary(BinOp::Add, jsast::id("i"), Expr::Num(1.0)),
                    ),
                ],
            ),
            Stmt::Return(Some(jsast::id("a"))),
        ],
    };
    run_speed_post_opts(&mut too_big);
    let s_tb = jsast::stmt_to_string(&too_big);
    assert!(
        s_tb.contains("while ("),
        "24-iter loop with > 6 statements must NOT unroll: {s_tb}"
    );
}

#[test]
fn rewrites_memchr_byte_string_and_uint8array_loops_to_index_of_and_rejects_unsafe() {
    let step_i = |op: BinOp| {
        jsast::assign_stmt(
            jsast::id("i"),
            jsast::binary(
                op,
                jsast::binary(BinOp::Add, jsast::id("i"), Expr::Num(1.0)),
                Expr::Num(0.0),
            ),
        )
    };

    // Positive 1: byte-string `while (i < n) { if (s.charCodeAt(i) === 10) break; i = i + 1 | 0; }`
    let mut bstr_nl = Stmt::FunctionDecl {
        name: "scan_nl".to_owned(),
        params: vec!["s".to_owned(), "n".to_owned()],
        body: vec![
            jsast::lets(vec![("i".to_owned(), None)]),
            jsast::assign_stmt(jsast::id("i"), Expr::Num(0.0)),
            Stmt::While(
                jsast::binary(BinOp::Lt, jsast::id("i"), jsast::id("n")),
                vec![
                    Stmt::If(
                        jsast::binary(
                            BinOp::StrictEq,
                            jsast::method_call(jsast::id("s"), "charCodeAt", vec![jsast::id("i")]),
                            Expr::Num(10.0),
                        ),
                        vec![Stmt::Break(None)],
                        None,
                    ),
                    step_i(BinOp::BitOr),
                ],
            ),
            Stmt::Return(Some(jsast::id("i"))),
        ],
    };
    run_speed_post_opts(&mut bstr_nl);
    let s1 = jsast::stmt_to_string(&bstr_nl);
    assert!(
        s1.contains("s.indexOf(\"\\n\", i)")
            && s1.contains("if (i < n)")
            && !s1.contains("while ("),
        "expected byte-string newline scan to rewrite to indexOf: {s1}"
    );

    // Positive 2: non-ASCII Latin-1 byte (0x80 = 128) in `for (;;)` with hit/miss arms + outer loop.
    let mut nested_latin1 = Stmt::FunctionDecl {
        name: "scan_latin1_lines".to_owned(),
        params: vec!["s".to_owned()],
        body: vec![
            jsast::lets(vec![
                ("i".to_owned(), None),
                ("n".to_owned(), None),
                ("cnt".to_owned(), None),
            ]),
            jsast::assign_stmt(jsast::id("n"), jsast::member(jsast::id("s"), "length")),
            jsast::assign_stmt(jsast::id("i"), Expr::Num(0.0)),
            jsast::assign_stmt(jsast::id("cnt"), Expr::Num(0.0)),
            Stmt::While(
                jsast::binary(BinOp::Lt, jsast::id("i"), jsast::id("n")),
                vec![
                    Stmt::LoopForever(
                        None,
                        vec![Stmt::If(
                            jsast::binary(BinOp::Lt, jsast::id("i"), jsast::id("n")),
                            vec![
                                Stmt::If(
                                    jsast::binary(
                                        BinOp::StrictEq,
                                        jsast::method_call(
                                            jsast::id("s"),
                                            "charCodeAt",
                                            vec![jsast::id("i")],
                                        ),
                                        Expr::Num(128.0),
                                    ),
                                    vec![
                                        jsast::assign_stmt(
                                            jsast::id("cnt"),
                                            jsast::binary(
                                                BinOp::Add,
                                                jsast::id("cnt"),
                                                Expr::Num(1.0),
                                            ),
                                        ),
                                        Stmt::Break(None),
                                    ],
                                    None,
                                ),
                                step_i(BinOp::UShr),
                            ],
                            Some(vec![Stmt::Break(None)]),
                        )],
                    ),
                    step_i(BinOp::UShr),
                ],
            ),
            Stmt::Return(Some(jsast::id("cnt"))),
        ],
    };
    run_speed_post_opts(&mut nested_latin1);
    let s2 = jsast::stmt_to_string(&nested_latin1);
    assert!(
        s2.contains("s.indexOf(") && !s2.contains("for (;;)"),
        "expected nested Latin-1 0x80 memchr loop to rewrite to indexOf: {s2}"
    );

    // Positive 3: proven `Uint8Array` scan (`buf[i] === 10`) -> `buf.indexOf(10, i)`.
    let mut u8_arr_scan = Stmt::FunctionDecl {
        name: "scan_u8_arr".to_owned(),
        params: vec!["n".to_owned()],
        body: vec![
            jsast::lets(vec![("buf".to_owned(), None), ("i".to_owned(), None)]),
            jsast::assign_stmt(
                jsast::id("buf"),
                jsast::new(jsast::id("Uint8Array"), vec![jsast::id("n")]),
            ),
            jsast::assign_stmt(jsast::id("i"), Expr::Num(0.0)),
            Stmt::While(
                jsast::binary(BinOp::Lt, jsast::id("i"), jsast::id("n")),
                vec![
                    Stmt::If(
                        jsast::binary(
                            BinOp::StrictEq,
                            jsast::index(jsast::id("buf"), jsast::id("i")),
                            Expr::Num(10.0),
                        ),
                        vec![Stmt::Break(None)],
                        None,
                    ),
                    step_i(BinOp::UShr),
                ],
            ),
            Stmt::Return(Some(jsast::id("i"))),
        ],
    };
    run_speed_post_opts(&mut u8_arr_scan);
    let s3 = jsast::stmt_to_string(&u8_arr_scan);
    assert!(
        s3.contains("buf.indexOf(10, i)") && !s3.contains("while ("),
        "expected proven Uint8Array scan to rewrite to buf.indexOf(10, i): {s3}"
    );

    // Negative 1: unknown parameter `buf` (could be plain Array / Proxy) must NOT use `indexOf`.
    let mut unknown_buf = Stmt::FunctionDecl {
        name: "scan_unknown_buf".to_owned(),
        params: vec!["buf".to_owned(), "n".to_owned()],
        body: vec![
            jsast::lets(vec![("i".to_owned(), None)]),
            jsast::assign_stmt(jsast::id("i"), Expr::Num(0.0)),
            Stmt::While(
                jsast::binary(BinOp::Lt, jsast::id("i"), jsast::id("n")),
                vec![
                    Stmt::If(
                        jsast::binary(
                            BinOp::StrictEq,
                            jsast::index(jsast::id("buf"), jsast::id("i")),
                            Expr::Num(10.0),
                        ),
                        vec![Stmt::Break(None)],
                        None,
                    ),
                    step_i(BinOp::UShr),
                ],
            ),
            Stmt::Return(Some(jsast::id("i"))),
        ],
    };
    run_speed_post_opts(&mut unknown_buf);
    let sn1 = jsast::stmt_to_string(&unknown_buf);
    assert!(
        !sn1.contains(".indexOf(") && sn1.contains("while ("),
        "unknown parameter buf must NOT rewrite to indexOf: {sn1}"
    );

    // Negative 2: unproven parameter `i` (could be negative or fractional) must NOT rewrite.
    let mut neg_iv = Stmt::FunctionDecl {
        name: "scan_unproven_i".to_owned(),
        params: vec!["s".to_owned(), "i".to_owned(), "n".to_owned()],
        body: vec![
            Stmt::While(
                jsast::binary(BinOp::Lt, jsast::id("i"), jsast::id("n")),
                vec![
                    Stmt::If(
                        jsast::binary(
                            BinOp::StrictEq,
                            jsast::method_call(jsast::id("s"), "charCodeAt", vec![jsast::id("i")]),
                            Expr::Num(10.0),
                        ),
                        vec![Stmt::Break(None)],
                        None,
                    ),
                    step_i(BinOp::BitOr),
                ],
            ),
            Stmt::Return(Some(jsast::id("i"))),
        ],
    };
    run_speed_post_opts(&mut neg_iv);
    let sn2 = jsast::stmt_to_string(&neg_iv);
    assert!(
        !sn2.contains(".indexOf(") && sn2.contains("while ("),
        "unproven/possibly-negative iv must NOT rewrite to indexOf: {sn2}"
    );
}

#[test]
fn rewrites_dead_vec_self_slice_clone_to_copy_within_and_guards_aliases_and_bounds() {
    let make_body = |with_guard: bool, ta_helper: &str, read_old_alias: bool| {
        let mut body = vec![
            jsast::lets(vec![
                ("h".to_owned(), None),
                ("n".to_owned(), None),
                ("D".to_owned(), None),
                ("old_b".to_owned(), None),
            ]),
            jsast::assign_stmt(
                jsast::id("h"),
                jsast::binary(BinOp::UShr, jsast::id("raw_h"), Expr::Num(0.0)),
            ),
        ];
        if read_old_alias {
            body.push(jsast::assign_stmt(
                jsast::id("old_b"),
                jsast::member(jsast::id("e"), "buf"),
            ));
        }
        if with_guard {
            body.push(Stmt::If(
                jsast::binary(
                    BinOp::Gt,
                    jsast::id("h"),
                    jsast::member(jsast::id("e"), "len"),
                ),
                vec![Stmt::Throw(Expr::Call(
                    Box::new(jsast::id("core$panicking$panic_bounds_check$h1")),
                    vec![jsast::id("h"), jsast::member(jsast::id("e"), "len")],
                ))],
                None,
            ));
        }
        body.extend([
            jsast::assign_stmt(
                jsast::id("n"),
                jsast::binary(
                    BinOp::UShr,
                    jsast::binary(
                        BinOp::Sub,
                        jsast::member(jsast::id("e"), "len"),
                        jsast::id("h"),
                    ),
                    Expr::Num(0.0),
                ),
            ),
            jsast::assign_stmt(
                jsast::id("D"),
                jsast::rt_call(ta_helper, vec![jsast::id("n"), Expr::Num(2147483647.0)]),
            ),
            Stmt::If(
                jsast::binary(BinOp::Gt, jsast::id("n"), Expr::Num(0.0)),
                vec![
                    Stmt::Const("db".to_owned(), jsast::member(jsast::id("D"), "buf")),
                    Stmt::Const("sb".to_owned(), jsast::member(jsast::id("e"), "buf")),
                    Stmt::If(
                        jsast::binary(
                            BinOp::And,
                            jsast::binary(
                                BinOp::And,
                                jsast::method_call(
                                    jsast::id("ArrayBuffer"),
                                    "isView",
                                    vec![jsast::id("db")],
                                ),
                                jsast::method_call(
                                    jsast::id("ArrayBuffer"),
                                    "isView",
                                    vec![jsast::id("sb")],
                                ),
                            ),
                            jsast::binary(
                                BinOp::StrictEq,
                                jsast::member(jsast::id("db"), "constructor"),
                                jsast::member(jsast::id("sb"), "constructor"),
                            ),
                        ),
                        vec![Stmt::ExprStmt(jsast::method_call(
                            jsast::id("db"),
                            "set",
                            vec![
                                jsast::method_call(
                                    jsast::id("sb"),
                                    "subarray",
                                    vec![
                                        jsast::id("h"),
                                        jsast::binary(BinOp::Add, jsast::id("h"), jsast::id("n")),
                                    ],
                                ),
                                Expr::Num(0.0),
                            ],
                        ))],
                        Some(vec![Stmt::ExprStmt(jsast::rt_call(
                            "copy_nonoverlapping",
                            vec![
                                jsast::object_of(vec![
                                    (rcgjs_object::ptr::BUF, jsast::id("db")),
                                    (rcgjs_object::ptr::OFF, Expr::Num(0.0)),
                                ]),
                                jsast::object_of(vec![
                                    (rcgjs_object::ptr::BUF, jsast::id("sb")),
                                    (rcgjs_object::ptr::OFF, jsast::id("h")),
                                ]),
                                jsast::id("n"),
                            ],
                        ))]),
                    ),
                ],
                None,
            ),
            jsast::assign_stmt(jsast::member(jsast::id("D"), "len"), jsast::id("n")),
            jsast::assign_stmt(
                jsast::member(jsast::id("e"), "buf"),
                jsast::member(jsast::id("D"), "buf"),
            ),
            jsast::assign_stmt(
                jsast::member(jsast::id("e"), "len"),
                jsast::member(jsast::id("D"), "len"),
            ),
        ]);
        if read_old_alias {
            body.push(Stmt::Return(Some(jsast::index(
                jsast::id("old_b"),
                Expr::Num(0.0),
            ))));
        } else {
            body.push(Stmt::Return(Some(jsast::member(jsast::id("e"), "len"))));
        }
        Stmt::FunctionDecl {
            name: "big_normalize".to_owned(),
            params: vec!["e".to_owned(), "raw_h".to_owned()],
            body,
        }
    };

    // Positive: guarded `nv_with_cap_u8` self-slice clone -> `e.buf.copyWithin(0, h, e.len); e.len = n;`.
    let mut pos = make_body(true, "nv_with_cap_u8", false);
    run_speed_post_opts(&mut pos);
    let sp = jsast::stmt_to_string(&pos);
    assert!(
        sp.contains("e.buf.copyWithin(0, h, e.len);")
            && sp.contains("e.len = n;")
            && !sp.contains("nv_with_cap_u8"),
        "expected dead self-slice clone rewritten to copyWithin: {sp}"
    );

    // Negative 1: missing `h <= e.len` guard must NOT rewrite.
    let mut no_guard = make_body(false, "nv_with_cap_u8", false);
    run_speed_post_opts(&mut no_guard);
    let sng = jsast::stmt_to_string(&no_guard);
    assert!(
        !sng.contains("copyWithin") && sng.contains("nv_with_cap_u8"),
        "unguarded self-slice clone must NOT rewrite to copyWithin: {sng}"
    );

    // Negative 2: live alias `old_b = e.buf` read afterward must NOT mutate in place.
    let mut live_alias = make_body(true, "nv_with_cap_u8", true);
    run_speed_post_opts(&mut live_alias);
    let sla = jsast::stmt_to_string(&live_alias);
    assert!(
        !sla.contains("copyWithin") && sla.contains("nv_with_cap_u8"),
        "live e.buf alias must block copyWithin: {sla}"
    );

    // Negative 3: `nv_with_cap_arr` (non-TypedArray Vec) must NOT rewrite.
    let mut arr_vec = make_body(true, "nv_with_cap_arr", false);
    run_speed_post_opts(&mut arr_vec);
    let sav = jsast::stmt_to_string(&arr_vec);
    assert!(
        !sav.contains("copyWithin") && sav.contains("nv_with_cap_arr"),
        "nv_with_cap_arr must NOT rewrite to copyWithin: {sav}"
    );
}

#[test]
fn affine_dynamic_bce_supports_positive_offsets_strides_and_multi_slice_dominated_lengths() {
    let bounds_if = |idx: Expr, len: Expr| {
        Stmt::If(
            Expr::Unary(
                UnOp::Not,
                Box::new(jsast::binary(BinOp::Lt, idx.clone(), len.clone())),
            ),
            vec![Stmt::Throw(Expr::Call(
                Box::new(jsast::id("core$panicking$panic_bounds_check$h1")),
                vec![idx, len],
            ))],
            None,
        )
    };

    // 1. Positive constant offsets `i + 1` and `i + 3` against dynamic `end` -> subsumed single
    //    `end + 3 <= len` guard.
    let mut pos_off = Stmt::FunctionDecl {
        name: "pos_offset_bce".to_owned(),
        params: vec!["buf".to_owned(), "len".to_owned(), "end".to_owned()],
        body: vec![
            jsast::lets(vec![
                ("i".to_owned(), None),
                ("a".to_owned(), None),
                ("b".to_owned(), None),
                ("acc".to_owned(), None),
            ]),
            jsast::assign_stmt(jsast::id("i"), Expr::Num(0.0)),
            jsast::assign_stmt(jsast::id("acc"), Expr::Num(0.0)),
            Stmt::While(
                jsast::binary(BinOp::Lt, jsast::id("i"), jsast::id("end")),
                vec![
                    jsast::assign_stmt(
                        jsast::id("a"),
                        jsast::binary(
                            BinOp::UShr,
                            jsast::binary(BinOp::Add, jsast::id("i"), Expr::Num(1.0)),
                            Expr::Num(0.0),
                        ),
                    ),
                    bounds_if(jsast::id("a"), jsast::id("len")),
                    jsast::assign_stmt(
                        jsast::id("b"),
                        jsast::binary(
                            BinOp::UShr,
                            jsast::binary(BinOp::Add, jsast::id("i"), Expr::Num(3.0)),
                            Expr::Num(0.0),
                        ),
                    ),
                    bounds_if(jsast::id("b"), jsast::id("len")),
                    jsast::assign_stmt(
                        jsast::id("acc"),
                        jsast::binary(
                            BinOp::Add,
                            jsast::id("acc"),
                            jsast::binary(
                                BinOp::Add,
                                jsast::index(jsast::id("buf"), jsast::id("a")),
                                jsast::index(jsast::id("buf"), jsast::id("b")),
                            ),
                        ),
                    ),
                    jsast::assign_stmt(
                        jsast::id("i"),
                        jsast::binary(
                            BinOp::UShr,
                            jsast::binary(BinOp::Add, jsast::id("i"), Expr::Num(1.0)),
                            Expr::Num(0.0),
                        ),
                    ),
                ],
            ),
            Stmt::Return(Some(jsast::id("acc"))),
        ],
    };
    run_speed_post_opts(&mut pos_off);
    let sp1 = jsast::stmt_to_string(&pos_off);
    assert!(
        sp1.contains("end + 3 <= len")
            && !sp1.contains("end + 1 <= len")
            && sp1.contains("0 <= end"),
        "expected subsumed dynamic positive-offset BCE guard `end + 3 <= len`: {sp1}"
    );

    // 2. Small constant stride `(i << 2)` and `(i << 2) + 3` against dynamic `end` -> subsumed
    //    `end === 0 || (end - 1) * 4 + 3 < len`.
    let mut strided = Stmt::FunctionDecl {
        name: "strided_bce".to_owned(),
        params: vec!["buf".to_owned(), "len".to_owned(), "end".to_owned()],
        body: vec![
            jsast::lets(vec![
                ("i".to_owned(), None),
                ("p0".to_owned(), None),
                ("p3".to_owned(), None),
                ("acc".to_owned(), None),
            ]),
            jsast::assign_stmt(jsast::id("i"), Expr::Num(0.0)),
            jsast::assign_stmt(jsast::id("acc"), Expr::Num(0.0)),
            Stmt::While(
                jsast::binary(BinOp::Lt, jsast::id("i"), jsast::id("end")),
                vec![
                    jsast::assign_stmt(
                        jsast::id("p0"),
                        jsast::binary(
                            BinOp::UShr,
                            jsast::binary(BinOp::Shl, jsast::id("i"), Expr::Num(2.0)),
                            Expr::Num(0.0),
                        ),
                    ),
                    bounds_if(jsast::id("p0"), jsast::id("len")),
                    jsast::assign_stmt(
                        jsast::id("p3"),
                        jsast::binary(
                            BinOp::UShr,
                            jsast::binary(BinOp::Add, jsast::id("p0"), Expr::Num(3.0)),
                            Expr::Num(0.0),
                        ),
                    ),
                    bounds_if(jsast::id("p3"), jsast::id("len")),
                    jsast::assign_stmt(
                        jsast::id("acc"),
                        jsast::binary(
                            BinOp::Add,
                            jsast::id("acc"),
                            jsast::binary(
                                BinOp::Add,
                                jsast::index(jsast::id("buf"), jsast::id("p0")),
                                jsast::index(jsast::id("buf"), jsast::id("p3")),
                            ),
                        ),
                    ),
                    jsast::assign_stmt(
                        jsast::id("i"),
                        jsast::binary(
                            BinOp::UShr,
                            jsast::binary(BinOp::Add, jsast::id("i"), Expr::Num(1.0)),
                            Expr::Num(0.0),
                        ),
                    ),
                ],
            ),
            Stmt::Return(Some(jsast::id("acc"))),
        ],
    };
    run_speed_post_opts(&mut strided);
    let sp2 = jsast::stmt_to_string(&strided);
    assert!(
        sp2.contains("end <= 536870912")
            && sp2.contains("(end - 1) * 4 + 3 < len")
            && !sp2.contains("(end - 1) * 4 < len"),
        "expected subsumed strided BCE guard: {sp2}"
    );

    // 3. Multi-slice dominated length guard (`k.len <= m.len && k.len <= n.len`): eliminates BOTH
    //    bounds checks inside the loop with ZERO loop versioning!
    let mut multi_dom = Stmt::FunctionDecl {
        name: "multi_slice_dom".to_owned(),
        params: vec!["k".to_owned(), "m".to_owned(), "n".to_owned()],
        body: vec![
            jsast::lets(vec![("i".to_owned(), None)]),
            Stmt::If(
                jsast::binary(
                    BinOp::And,
                    jsast::binary(
                        BinOp::Le,
                        jsast::member(jsast::id("k"), "len"),
                        jsast::member(jsast::id("m"), "len"),
                    ),
                    jsast::binary(
                        BinOp::Le,
                        jsast::member(jsast::id("k"), "len"),
                        jsast::member(jsast::id("n"), "len"),
                    ),
                ),
                vec![
                    jsast::assign_stmt(jsast::id("i"), Expr::Num(0.0)),
                    Stmt::While(
                        jsast::binary(
                            BinOp::Lt,
                            jsast::id("i"),
                            jsast::member(jsast::id("k"), "len"),
                        ),
                        vec![
                            bounds_if(jsast::id("i"), jsast::member(jsast::id("m"), "len")),
                            jsast::assign_stmt(
                                jsast::index(jsast::member(jsast::id("m"), "buf"), jsast::id("i")),
                                jsast::index(jsast::member(jsast::id("k"), "buf"), jsast::id("i")),
                            ),
                            bounds_if(jsast::id("i"), jsast::member(jsast::id("n"), "len")),
                            jsast::assign_stmt(
                                jsast::index(jsast::member(jsast::id("n"), "buf"), jsast::id("i")),
                                jsast::index(jsast::member(jsast::id("m"), "buf"), jsast::id("i")),
                            ),
                            jsast::assign_stmt(
                                jsast::id("i"),
                                jsast::binary(
                                    BinOp::UShr,
                                    jsast::binary(BinOp::Add, jsast::id("i"), Expr::Num(1.0)),
                                    Expr::Num(0.0),
                                ),
                            ),
                        ],
                    ),
                ],
                None,
            ),
        ],
    };
    run_speed_post_opts(&mut multi_dom);
    let sp3 = jsast::stmt_to_string(&multi_dom);
    assert!(
        !sp3.contains("panic_bounds_check") && sp3.matches("while (").count() == 1,
        "dominated k.len <= m.len && k.len <= n.len must eliminate checks with zero versioning: {sp3}"
    );
}

#[test]
fn hoists_slice_buf_and_off_through_seq_copy_alias_and_if_else_join() {
    // Models `fflate` CRC32 where slice `D` is created via `if/else` `__rt.subslice` / `__rt.slice`
    // (or `Expr::Seq` + copy alias) and accessed via `D.$b[D.$o + i]` inside a hot loop.
    let mut crc_fn = Stmt::FunctionDecl {
        name: "fflate_crc32".to_owned(),
        params: vec![
            "flag".to_owned(),
            "a".to_owned(),
            "b".to_owned(),
            "tbl".to_owned(),
        ],
        body: vec![
            jsast::lets(vec![
                ("D".to_owned(), None),
                ("S".to_owned(), None),
                ("i".to_owned(), None),
                ("n".to_owned(), None),
                ("c".to_owned(), None),
            ]),
            Stmt::If(
                jsast::id("flag"),
                vec![jsast::assign_stmt(
                    jsast::id("S"),
                    jsast::rt_call(
                        "subslice",
                        vec![jsast::id("a"), Expr::Num(0.0), Expr::Num(16.0)],
                    ),
                )],
                Some(vec![jsast::assign_stmt(
                    jsast::id("S"),
                    jsast::rt_call(
                        "slice",
                        vec![jsast::id("b"), Expr::Num(0.0), Expr::Num(16.0)],
                    ),
                )]),
            ),
            Stmt::ExprStmt(Expr::Seq(vec![
                Expr::Assign(Box::new(jsast::id("D")), Box::new(jsast::id("S"))),
                Expr::Assign(Box::new(jsast::id("i")), Box::new(Expr::Num(0.0))),
            ])),
            jsast::assign_stmt(
                jsast::id("n"),
                jsast::member(jsast::id("D"), rcgjs_object::ptr::LEN),
            ),
            jsast::assign_stmt(jsast::id("c"), Expr::Num(0.0)),
            Stmt::While(
                jsast::binary(BinOp::Lt, jsast::id("i"), jsast::id("n")),
                vec![
                    jsast::assign_stmt(
                        jsast::id("c"),
                        jsast::binary(
                            BinOp::BitXor,
                            jsast::index(
                                jsast::id("tbl"),
                                jsast::binary(
                                    BinOp::BitAnd,
                                    jsast::binary(
                                        BinOp::BitXor,
                                        jsast::id("c"),
                                        jsast::index(
                                            jsast::member(jsast::id("D"), rcgjs_object::ptr::BUF),
                                            jsast::binary(
                                                BinOp::Add,
                                                jsast::member(
                                                    jsast::id("D"),
                                                    rcgjs_object::ptr::OFF,
                                                ),
                                                jsast::id("i"),
                                            ),
                                        ),
                                    ),
                                    Expr::Num(255.0),
                                ),
                            ),
                            jsast::binary(BinOp::UShr, jsast::id("c"), Expr::Num(8.0)),
                        ),
                    ),
                    jsast::assign_stmt(
                        jsast::id("i"),
                        jsast::binary(
                            BinOp::UShr,
                            jsast::binary(BinOp::Add, jsast::id("i"), Expr::Num(1.0)),
                            Expr::Num(0.0),
                        ),
                    ),
                ],
            ),
            Stmt::Return(Some(jsast::id("c"))),
        ],
    };
    run_speed_post_opts(&mut crc_fn);
    let sc = jsast::stmt_to_string(&crc_fn);
    let while_pos = sc.find("while (").expect("while loop present");
    let loop_part = &sc[while_pos..];
    assert!(
        sc.contains("$hb_0 = D.$b;")
            && sc.contains("$ho_0 = D.$o;")
            && !loop_part.contains("D.$b")
            && !loop_part.contains("D.$o"),
        "expected D.$b and D.$o hoisted out of CRC32 loop: {sc}"
    );
}

#[test]
fn fold_fresh_array_const_reads_disqualifies_complex_lhs_base_compound_assign_and_closure() {
    // Regression for `examples/round2-open/array_rest_write.rs`:
    // `__rt.array_ref(($t0 = __rt.unwindow(dummy), { $b: $t0.$b, $o: $t0.$o + 1, $w: 2 }), 2, 4)[1] = 99;`
    // mutates `dummy` through a non-ident `Expr::Index` base on the LHS of a discarded assignment.
    let mut subslice_write = vec![
        jsast::lets(vec![("dummy".to_owned(), None), ("$t0".to_owned(), None)]),
        jsast::assign_stmt(
            jsast::id("dummy"),
            Expr::Array(vec![Expr::Num(1.0), Expr::Num(2.0), Expr::Num(3.0)]),
        ),
        jsast::assign_stmt(
            jsast::index(
                jsast::rt_call(
                    "array_ref",
                    vec![
                        Expr::Seq(vec![
                            Expr::Assign(
                                Box::new(jsast::id("$t0")),
                                Box::new(jsast::rt_call("unwindow", vec![jsast::id("dummy")])),
                            ),
                            jsast::object_of(vec![
                                ("$b", jsast::member(jsast::id("$t0"), "$b")),
                                (
                                    "$o",
                                    jsast::binary(
                                        BinOp::Add,
                                        jsast::member(jsast::id("$t0"), "$o"),
                                        Expr::Num(1.0),
                                    ),
                                ),
                                ("$w", Expr::Num(2.0)),
                            ]),
                        ]),
                        Expr::Num(2.0),
                        Expr::Num(4.0),
                    ],
                ),
                Expr::Num(1.0),
            ),
            Expr::Num(99.0),
        ),
        Stmt::Return(Some(jsast::index(jsast::id("dummy"), Expr::Num(2.0)))),
    ];
    super::eliminate_dominated_guards(&mut subslice_write);
    let out: String = subslice_write.iter().map(jsast::stmt_to_string).collect();
    assert!(
        out.contains("dummy = [1, 2, 3];") && out.contains("return dummy[2];"),
        "complex LHS index base referencing `dummy` must disqualify folding and deletion:\n{out}"
    );

    // Compound assignment `arr[0] += 1` mutates `arr` in place and must disqualify folding.
    let mut compound_mut = vec![
        jsast::lets(vec![("arr".to_owned(), None)]),
        jsast::assign_stmt(
            jsast::id("arr"),
            Expr::Array(vec![Expr::Num(10.0), Expr::Num(20.0)]),
        ),
        Stmt::ExprStmt(Expr::CompoundAssign(
            rcgjs_object::jsast::CompoundOp::Add,
            Box::new(jsast::index(jsast::id("arr"), Expr::Num(0.0))),
            Box::new(Expr::Num(1.0)),
        )),
        Stmt::Return(Some(jsast::index(jsast::id("arr"), Expr::Num(0.0)))),
    ];
    super::eliminate_dominated_guards(&mut compound_mut);
    let compound_out: String = compound_mut.iter().map(jsast::stmt_to_string).collect();
    assert!(
        compound_out.contains("arr = [10, 20];") && compound_out.contains("return arr[0];"),
        "compound assignment `arr[0] += 1` must disqualify array folding:\n{compound_out}"
    );

    // Arrow closure capturing `arr` must prevent deleting `arr = [1, 2]`.
    let mut closure_capture = vec![
        jsast::lets(vec![("arr".to_owned(), None), ("f".to_owned(), None)]),
        jsast::assign_stmt(
            jsast::id("arr"),
            Expr::Array(vec![Expr::Num(1.0), Expr::Num(2.0)]),
        ),
        jsast::assign_stmt(
            jsast::id("f"),
            jsast::arrow(Vec::new(), jsast::index(jsast::id("arr"), Expr::Num(0.0))),
        ),
        Stmt::Return(Some(jsast::binary(
            BinOp::Add,
            jsast::index(jsast::id("arr"), Expr::Num(1.0)),
            jsast::call(jsast::id("f"), Vec::new()),
        ))),
    ];
    super::eliminate_dominated_guards(&mut closure_capture);
    let closure_out: String = closure_capture.iter().map(jsast::stmt_to_string).collect();
    assert!(
        closure_out.contains("arr = [1, 2];"),
        "arrow closure reading `arr[0]` must prevent deleting `arr` definition:\n{closure_out}"
    );
}

#[test]
fn track_7e_ascii_string_push_batching_reverse_and_forward_in_node() {
    use rcgjs_object::jsast::CompoundOp;

    // 1. Reverse countdown ASCII byte-to-String push loop (`long/format` pattern) on a proven Uint8Array.
    let mut rev_fn = Stmt::FunctionDecl {
        name: "rev_ascii".to_owned(),
        params: vec!["src".to_owned(), "end".to_owned()],
        body: vec![
            jsast::lets(vec![
                ("buf".to_owned(), None),
                ("out".to_owned(), None),
                ("tmp".to_owned(), None),
                ("ch".to_owned(), None),
            ]),
            jsast::assign_stmt(
                jsast::id("buf"),
                Expr::New(Box::new(jsast::id("Uint8Array")), vec![jsast::id("src")]),
            ),
            jsast::assign_stmt(
                jsast::id("out"),
                jsast::object_of(vec![("s", Expr::Str(String::new()))]),
            ),
            Stmt::LoopForever(
                None,
                vec![Stmt::If(
                    jsast::binary(BinOp::Lt, Expr::Num(0.0), jsast::id("end")),
                    vec![
                        jsast::assign_stmt(
                            jsast::id("tmp"),
                            jsast::binary(
                                BinOp::UShr,
                                jsast::binary(BinOp::Sub, jsast::id("end"), Expr::Num(1.0)),
                                Expr::Num(0.0),
                            ),
                        ),
                        jsast::assign_stmt(jsast::id("end"), jsast::id("tmp")),
                        Stmt::If(
                            Expr::Unary(
                                rcgjs_object::jsast::UnOp::Not,
                                Box::new(jsast::binary(
                                    BinOp::Lt,
                                    jsast::id("end"),
                                    Expr::Num(64.0),
                                )),
                            ),
                            vec![Stmt::Throw(jsast::call(
                                jsast::id("core$panicking$panic_bounds_check$test"),
                                vec![jsast::id("end"), Expr::Num(64.0)],
                            ))],
                            None,
                        ),
                        jsast::assign_stmt(
                            jsast::id("ch"),
                            jsast::index(jsast::id("buf"), jsast::id("end")),
                        ),
                        Stmt::ExprStmt(Expr::CompoundAssign(
                            CompoundOp::Add,
                            Box::new(jsast::member(jsast::id("out"), "s")),
                            Box::new(jsast::cond(
                                jsast::binary(BinOp::Lt, jsast::id("ch"), Expr::Num(128.0)),
                                jsast::call(
                                    jsast::member(jsast::id("String"), "fromCharCode"),
                                    vec![jsast::id("ch")],
                                ),
                                jsast::rt_call("bstr_char", vec![jsast::id("ch")]),
                            )),
                        )),
                    ],
                    Some(vec![Stmt::Break(None)]),
                )],
            ),
            Stmt::Return(Some(jsast::member(jsast::id("out"), "s"))),
        ],
    };
    run_speed_post_opts(&mut rev_fn);
    let rev_js = jsast::stmt_to_string(&rev_fn);
    assert!(
        rev_js.contains("String.fromCharCode(") && rev_js.contains("-128"),
        "expected reverse ASCII batching with 128-bit mask guard:\n{rev_js}"
    );

    // 2. Forward ascending digit-to-String push loop with `+ 48 & 255` (`big-js/format` pattern).
    let mut fwd_fn = Stmt::FunctionDecl {
        name: "fwd_digits".to_owned(),
        params: vec!["src".to_owned(), "len".to_owned()],
        body: vec![
            jsast::lets(vec![
                ("buf".to_owned(), None),
                ("out".to_owned(), None),
                ("i".to_owned(), Some(Expr::Num(0.0))),
                ("ch".to_owned(), None),
            ]),
            jsast::assign_stmt(
                jsast::id("buf"),
                Expr::New(Box::new(jsast::id("Uint8Array")), vec![jsast::id("src")]),
            ),
            jsast::assign_stmt(
                jsast::id("out"),
                jsast::object_of(vec![("s", Expr::Str(String::new()))]),
            ),
            Stmt::While(
                jsast::binary(BinOp::Lt, jsast::id("i"), jsast::id("len")),
                vec![
                    Stmt::If(
                        Expr::Unary(
                            rcgjs_object::jsast::UnOp::Not,
                            Box::new(jsast::binary(BinOp::Lt, jsast::id("i"), jsast::id("len"))),
                        ),
                        vec![Stmt::Throw(jsast::call(
                            jsast::id("core$panicking$panic_bounds_check$test"),
                            vec![jsast::id("i"), jsast::id("len")],
                        ))],
                        None,
                    ),
                    jsast::assign_stmt(
                        jsast::id("ch"),
                        jsast::binary(
                            BinOp::BitAnd,
                            jsast::binary(
                                BinOp::Add,
                                jsast::index(jsast::id("buf"), jsast::id("i")),
                                Expr::Num(48.0),
                            ),
                            Expr::Num(255.0),
                        ),
                    ),
                    Stmt::ExprStmt(Expr::CompoundAssign(
                        CompoundOp::Add,
                        Box::new(jsast::member(jsast::id("out"), "s")),
                        Box::new(jsast::cond(
                            jsast::binary(BinOp::Lt, jsast::id("ch"), Expr::Num(128.0)),
                            jsast::call(
                                jsast::member(jsast::id("String"), "fromCharCode"),
                                vec![jsast::id("ch")],
                            ),
                            jsast::rt_call("bstr_char", vec![jsast::id("ch")]),
                        )),
                    )),
                    jsast::assign_stmt(
                        jsast::id("i"),
                        jsast::binary(
                            BinOp::UShr,
                            jsast::binary(BinOp::Add, jsast::id("i"), Expr::Num(1.0)),
                            Expr::Num(0.0),
                        ),
                    ),
                ],
            ),
            Stmt::Return(Some(jsast::member(jsast::id("out"), "s"))),
        ],
    };
    run_speed_post_opts(&mut fwd_fn);
    let fwd_js = jsast::stmt_to_string(&fwd_fn);
    assert!(
        fwd_js.contains("String.fromCharCode(") && fwd_js.contains("-128"),
        "expected forward ASCII batching with +48 offset:\n{fwd_js}"
    );

    // Execute both in Node across lengths 0..35, non-ASCII fallback, and OOB panic!
    let script = format!(
        "const __rt = {{ bstr_char: c => `[${{c}}]` }};\n\
         function core$panicking$panic_bounds_check$test(i, l) {{ return new Error(`oob ${{i}}/${{l}}`); }}\n\
         {rev_js}\n{fwd_js}\n\
         for (const n of [0, 1, 3, 4, 5, 15, 16, 17, 20, 35]) {{\n\
           const b = new Uint8Array(64);\n\
           for (let k = 0; k < n; k++) b[k] = 65 + (k % 26);\n\
           let expRev = '';\n\
           for (let k = n - 1; k >= 0; k--) expRev += String.fromCharCode(b[k]);\n\
           const gotRev = rev_ascii(b, n);\n\
           if (gotRev !== expRev) throw new Error(`rev n=${{n}} got=${{gotRev}} exp=${{expRev}}`);\n\
           const d = new Uint8Array(n);\n\
           for (let k = 0; k < n; k++) d[k] = k % 10;\n\
           let expFwd = '';\n\
           for (let k = 0; k < n; k++) expFwd += String.fromCharCode((d[k] + 48) & 255);\n\
           const gotFwd = fwd_digits(d, n);\n\
           if (gotFwd !== expFwd) throw new Error(`fwd n=${{n}} got=${{gotFwd}} exp=${{expFwd}}`);\n\
         }}\n\
         // Non-ASCII byte mid-batch must fall back cleanly to __rt.bstr_char\n\
         const mixed = new Uint8Array(64);\n\
         for (let k = 0; k < 20; k++) mixed[k] = k === 11 ? 200 : 97 + (k % 26);\n\
         let expMix = '';\n\
         for (let k = 19; k >= 0; k--) expMix += mixed[k] < 128 ? String.fromCharCode(mixed[k]) : `[${{mixed[k]}}]`;\n\
         if (rev_ascii(mixed, 20) !== expMix) throw new Error('rev non-ascii mismatch');\n\
         const dMix = new Uint8Array(20);\n\
         for (let k = 0; k < 20; k++) dMix[k] = k === 9 ? 100 : (k % 10);\n\
         let expDMix = '';\n\
         for (let k = 0; k < 20; k++) {{ const ch = (dMix[k] + 48) & 255; expDMix += ch < 128 ? String.fromCharCode(ch) : `[${{ch}}]`; }}\n\
         if (fwd_digits(dMix, 20) !== expDMix) throw new Error('fwd non-ascii mismatch');\n\
         // OOB end=65 must throw bounds error\n\
         let threw = false;\n\
         try {{ rev_ascii(mixed, 65); }} catch (e) {{ threw = e.message.includes('oob'); }}\n\
         if (!threw) throw new Error('expected OOB panic');\n"
    );
    let out = std::process::Command::new("node")
        .arg("-e")
        .arg(&script)
        .output()
        .expect("node must run");
    assert!(
        out.status.success(),
        "ASCII batching Node test failed:\n{}\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
}

#[test]
fn track_7e_stack_typed_array_sroa_object_fold_and_dead_sfp_len() {
    // 1. Positive: `b = new Uint32Array(4)` with exclusively constant indices scalarizes cleanly.
    let mut sroa_ok = Stmt::FunctionDecl {
        name: "sroa_ok".to_owned(),
        params: vec!["x".to_owned(), "y".to_owned()],
        body: vec![
            jsast::lets(vec![("b".to_owned(), None)]),
            jsast::assign_stmt(
                jsast::id("b"),
                Expr::New(Box::new(jsast::id("Uint32Array")), vec![Expr::Num(4.0)]),
            ),
            jsast::assign_stmt(jsast::index(jsast::id("b"), Expr::Num(0.0)), jsast::id("x")),
            jsast::assign_stmt(jsast::index(jsast::id("b"), Expr::Num(1.0)), jsast::id("y")),
            Stmt::Return(Some(jsast::binary(
                BinOp::BitXor,
                jsast::index(jsast::id("b"), Expr::Num(0.0)),
                jsast::index(jsast::id("b"), Expr::Num(1.0)),
            ))),
        ],
    };
    run_speed_post_opts(&mut sroa_ok);
    let ok_js = jsast::stmt_to_string(&sroa_ok);
    assert!(
        !ok_js.contains("new Uint32Array"),
        "constant-indexed local Uint32Array should scalarize away:\n{ok_js}"
    );

    // 2. Negative: dynamic index disqualifies scalarization.
    let mut sroa_dyn = Stmt::FunctionDecl {
        name: "sroa_dyn".to_owned(),
        params: vec!["x".to_owned(), "k".to_owned()],
        body: vec![
            jsast::lets(vec![("b".to_owned(), None)]),
            jsast::assign_stmt(
                jsast::id("b"),
                Expr::New(Box::new(jsast::id("Uint32Array")), vec![Expr::Num(4.0)]),
            ),
            jsast::assign_stmt(jsast::index(jsast::id("b"), Expr::Num(0.0)), jsast::id("x")),
            Stmt::Return(Some(jsast::index(jsast::id("b"), jsast::id("k")))),
        ],
    };
    run_speed_post_opts(&mut sroa_dyn);
    let dyn_js = jsast::stmt_to_string(&sroa_dyn);
    assert!(
        dyn_js.contains("new Uint32Array(4)"),
        "dynamically-indexed Uint32Array must NOT scalarize:\n{dyn_js}"
    );

    // 3. Dead `__rt.sfp` / fresh slice-object `.len` / `.$l` read folding (`big-js` pattern).
    let mut sfp_fn = Stmt::FunctionDecl {
        name: "sfp_fold".to_owned(),
        params: vec!["v".to_owned(), "n".to_owned()],
        body: vec![
            jsast::lets(vec![
                ("sl".to_owned(), None),
                ("sub".to_owned(), None),
                ("l".to_owned(), None),
            ]),
            jsast::assign_stmt(
                jsast::id("sl"),
                jsast::object_of(vec![
                    ("$b", jsast::member(jsast::id("v"), "buf")),
                    ("$o", Expr::Num(0.0)),
                    ("$l", jsast::member(jsast::id("v"), "len")),
                ]),
            ),
            jsast::assign_stmt(
                jsast::id("sub"),
                jsast::rt_call("sfp", vec![jsast::id("sl"), jsast::id("n")]),
            ),
            jsast::assign_stmt(jsast::id("l"), jsast::member(jsast::id("sub"), "$l")),
            Stmt::Return(Some(jsast::id("l"))),
        ],
    };
    run_speed_post_opts(&mut sfp_fn);
    let sfp_js = jsast::stmt_to_string(&sfp_fn);
    assert!(
        !sfp_js.contains("__rt.sfp") && sfp_js.contains("l = n;"),
        "dead __rt.sfp only read for .$l must fold directly to length:\n{sfp_js}"
    );
}

#[test]
fn track_7e_countdown_bce_fresh_ta_load_hoist_and_loop_copy_within() {
    // 1. Countdown loop BCE + fresh non-escaping NativeVec invariant load hoist (`big-js/times`).
    let mut times_fn = Stmt::FunctionDecl {
        name: "mul_row".to_owned(),
        params: vec![
            "a".to_owned(),
            "b".to_owned(),
            "i".to_owned(),
            "blen".to_owned(),
        ],
        body: vec![
            jsast::lets(vec![
                ("prod".to_owned(), None),
                ("j".to_owned(), None),
                ("k".to_owned(), None),
                ("ab".to_owned(), None),
                ("al".to_owned(), None),
                ("bb".to_owned(), None),
                ("bl".to_owned(), None),
                ("pb".to_owned(), None),
                ("pl".to_owned(), None),
            ]),
            jsast::assign_stmt(
                jsast::id("prod"),
                jsast::rt_call(
                    "nv_zeroed_u8",
                    vec![Expr::Num(64.0), Expr::Num(2147483647.0)],
                ),
            ),
            jsast::assign_stmt(jsast::id("ab"), jsast::member(jsast::id("a"), "buf")),
            jsast::assign_stmt(jsast::id("al"), jsast::member(jsast::id("a"), "len")),
            jsast::assign_stmt(jsast::id("bb"), jsast::member(jsast::id("b"), "buf")),
            jsast::assign_stmt(jsast::id("bl"), jsast::member(jsast::id("b"), "len")),
            jsast::assign_stmt(jsast::id("pb"), jsast::member(jsast::id("prod"), "buf")),
            jsast::assign_stmt(jsast::id("pl"), jsast::member(jsast::id("prod"), "len")),
            jsast::assign_stmt(jsast::id("j"), jsast::id("blen")),
            Stmt::While(
                jsast::binary(BinOp::Lt, Expr::Num(0.0), jsast::id("j")),
                vec![
                    jsast::assign_stmt(
                        jsast::id("j"),
                        jsast::binary(
                            BinOp::UShr,
                            jsast::binary(BinOp::Sub, jsast::id("j"), Expr::Num(1.0)),
                            Expr::Num(0.0),
                        ),
                    ),
                    Stmt::If(
                        Expr::Unary(
                            rcgjs_object::jsast::UnOp::Not,
                            Box::new(jsast::binary(BinOp::Lt, jsast::id("i"), jsast::id("al"))),
                        ),
                        vec![Stmt::Throw(jsast::call(
                            jsast::id("core$panicking$panic_bounds_check$test"),
                            vec![jsast::id("i"), jsast::id("al")],
                        ))],
                        None,
                    ),
                    Stmt::If(
                        Expr::Unary(
                            rcgjs_object::jsast::UnOp::Not,
                            Box::new(jsast::binary(BinOp::Lt, jsast::id("j"), jsast::id("bl"))),
                        ),
                        vec![Stmt::Throw(jsast::call(
                            jsast::id("core$panicking$panic_bounds_check$test"),
                            vec![jsast::id("j"), jsast::id("bl")],
                        ))],
                        None,
                    ),
                    jsast::assign_stmt(
                        jsast::id("k"),
                        jsast::binary(
                            BinOp::UShr,
                            jsast::binary(BinOp::Add, jsast::id("i"), jsast::id("j")),
                            Expr::Num(0.0),
                        ),
                    ),
                    Stmt::If(
                        Expr::Unary(
                            rcgjs_object::jsast::UnOp::Not,
                            Box::new(jsast::binary(BinOp::Lt, jsast::id("k"), jsast::id("pl"))),
                        ),
                        vec![Stmt::Throw(jsast::call(
                            jsast::id("core$panicking$panic_bounds_check$test"),
                            vec![jsast::id("k"), jsast::id("pl")],
                        ))],
                        None,
                    ),
                    jsast::assign_stmt(
                        jsast::index(jsast::id("pb"), jsast::id("k")),
                        jsast::binary(
                            BinOp::Add,
                            jsast::index(jsast::id("ab"), jsast::id("i")),
                            jsast::index(jsast::id("bb"), jsast::id("j")),
                        ),
                    ),
                ],
            ),
            Stmt::Return(Some(jsast::id("prod"))),
        ],
    };
    run_speed_post_opts(&mut times_fn);
    let times_js = jsast::stmt_to_string(&times_fn);
    assert!(
        times_js.contains("const $he_0 = ab[i];") && times_js.contains("j = j - 1 | 0;"),
        "expected invariant non-aliasing ab[i] load hoist and Smi countdown step:\n{times_js}"
    );
}

#[test]
fn track_7e_fflate_offset_bce_zero_offset_rebase_match_chain_and_bitmask_non_poisoning() {
    // 1. Offset-bound `while ((i + 2 >>> 0) < s)` + zero-offset slice rebase `$hz_0` + inner
    //    match-chain `for (;;)` upper-bound BCE (`l = 2`, `if (nl > cap) break;`, inner loop
    //    writing `l1 = nl; break;`).
    let mut dflt_like = Stmt::FunctionDecl {
        name: "dflt_like".to_owned(),
        params: vec![
            "dat".to_owned(),
            "s".to_owned(),
            "cap".to_owned(),
            "start_i".to_owned(),
        ],
        body: vec![
            jsast::lets(vec![
                ("i".to_owned(), Some(jsast::id("start_i"))),
                ("acc".to_owned(), Some(Expr::Num(0.0))),
                ("len".to_owned(), None),
                ("p1".to_owned(), None),
                ("p2".to_owned(), None),
                ("rem".to_owned(), None),
                ("maxd".to_owned(), None),
                ("dif".to_owned(), None),
                ("l".to_owned(), None),
                ("ml".to_owned(), None),
                ("idx1".to_owned(), None),
                ("idx2".to_owned(), None),
                ("nl".to_owned(), None),
                ("u1".to_owned(), None),
                ("u2".to_owned(), None),
                ("l1".to_owned(), None),
                ("j".to_owned(), None),
            ]),
            jsast::assign_stmt(
                jsast::id("len"),
                jsast::member(jsast::id("dat"), rcgjs_object::ptr::LEN),
            ),
            Stmt::While(
                jsast::binary(
                    BinOp::Lt,
                    jsast::binary(
                        BinOp::UShr,
                        jsast::binary(BinOp::Add, jsast::id("i"), Expr::Num(2.0)),
                        Expr::Num(0.0),
                    ),
                    jsast::id("s"),
                ),
                vec![
                    jsast::assign_stmt(
                        jsast::id("len"),
                        jsast::member(jsast::id("dat"), rcgjs_object::ptr::LEN),
                    ),
                    Stmt::If(
                        Expr::Unary(
                            rcgjs_object::jsast::UnOp::Not,
                            Box::new(jsast::binary(BinOp::Lt, jsast::id("i"), jsast::id("len"))),
                        ),
                        vec![Stmt::Throw(jsast::call(
                            jsast::id("core$panicking$panic_bounds_check$test"),
                            vec![jsast::id("i"), jsast::id("len")],
                        ))],
                        None,
                    ),
                    jsast::assign_stmt(
                        jsast::id("p1"),
                        jsast::binary(
                            BinOp::UShr,
                            jsast::binary(BinOp::Add, jsast::id("i"), Expr::Num(1.0)),
                            Expr::Num(0.0),
                        ),
                    ),
                    Stmt::If(
                        Expr::Unary(
                            rcgjs_object::jsast::UnOp::Not,
                            Box::new(jsast::binary(BinOp::Lt, jsast::id("p1"), jsast::id("len"))),
                        ),
                        vec![Stmt::Throw(jsast::call(
                            jsast::id("core$panicking$panic_bounds_check$test"),
                            vec![jsast::id("p1"), jsast::id("len")],
                        ))],
                        None,
                    ),
                    jsast::assign_stmt(
                        jsast::id("p2"),
                        jsast::binary(
                            BinOp::UShr,
                            jsast::binary(BinOp::Add, jsast::id("i"), Expr::Num(2.0)),
                            Expr::Num(0.0),
                        ),
                    ),
                    Stmt::If(
                        Expr::Unary(
                            rcgjs_object::jsast::UnOp::Not,
                            Box::new(jsast::binary(BinOp::Lt, jsast::id("p2"), jsast::id("len"))),
                        ),
                        vec![Stmt::Throw(jsast::call(
                            jsast::id("core$panicking$panic_bounds_check$test"),
                            vec![jsast::id("p2"), jsast::id("len")],
                        ))],
                        None,
                    ),
                    jsast::assign_stmt(
                        jsast::id("acc"),
                        jsast::binary(
                            BinOp::BitOr,
                            jsast::binary(
                                BinOp::Add,
                                jsast::id("acc"),
                                jsast::binary(
                                    BinOp::Add,
                                    jsast::index(
                                        jsast::member(jsast::id("dat"), rcgjs_object::ptr::BUF),
                                        jsast::binary(
                                            BinOp::Add,
                                            jsast::member(jsast::id("dat"), rcgjs_object::ptr::OFF),
                                            jsast::id("i"),
                                        ),
                                    ),
                                    jsast::binary(
                                        BinOp::Add,
                                        jsast::index(
                                            jsast::member(jsast::id("dat"), rcgjs_object::ptr::BUF),
                                            jsast::binary(
                                                BinOp::Add,
                                                jsast::member(
                                                    jsast::id("dat"),
                                                    rcgjs_object::ptr::OFF,
                                                ),
                                                jsast::id("p1"),
                                            ),
                                        ),
                                        jsast::index(
                                            jsast::member(jsast::id("dat"), rcgjs_object::ptr::BUF),
                                            jsast::binary(
                                                BinOp::Add,
                                                jsast::member(
                                                    jsast::id("dat"),
                                                    rcgjs_object::ptr::OFF,
                                                ),
                                                jsast::id("p2"),
                                            ),
                                        ),
                                    ),
                                ),
                            ),
                            Expr::Num(0.0),
                        ),
                    ),
                    jsast::assign_stmt(
                        jsast::id("rem"),
                        jsast::binary(
                            BinOp::UShr,
                            jsast::binary(BinOp::Sub, jsast::id("s"), jsast::id("i")),
                            Expr::Num(0.0),
                        ),
                    ),
                    Stmt::If(
                        jsast::binary(BinOp::Lt, Expr::Num(32767.0), jsast::id("i")),
                        vec![jsast::assign_stmt(jsast::id("maxd"), Expr::Num(32767.0))],
                        Some(vec![jsast::assign_stmt(jsast::id("maxd"), jsast::id("i"))]),
                    ),
                    Stmt::If(
                        jsast::binary(BinOp::Lt, Expr::Num(258.0), jsast::id("rem")),
                        vec![
                            jsast::assign_stmt(jsast::id("dif"), Expr::Num(1.0)),
                            jsast::assign_stmt(jsast::id("l"), Expr::Num(2.0)),
                            jsast::assign_stmt(jsast::id("ml"), Expr::Num(258.0)),
                        ],
                        Some(vec![
                            jsast::assign_stmt(jsast::id("dif"), Expr::Num(1.0)),
                            jsast::assign_stmt(jsast::id("l"), Expr::Num(2.0)),
                            jsast::assign_stmt(jsast::id("ml"), jsast::id("rem")),
                        ]),
                    ),
                    Stmt::LoopForever(
                        None,
                        vec![Stmt::If(
                            jsast::binary(BinOp::Le, jsast::id("dif"), jsast::id("maxd")),
                            vec![
                                jsast::assign_stmt(
                                    jsast::id("idx1"),
                                    jsast::binary(
                                        BinOp::UShr,
                                        jsast::binary(BinOp::Add, jsast::id("i"), jsast::id("l")),
                                        Expr::Num(0.0),
                                    ),
                                ),
                                Stmt::If(
                                    Expr::Unary(
                                        rcgjs_object::jsast::UnOp::Not,
                                        Box::new(jsast::binary(
                                            BinOp::Lt,
                                            jsast::id("idx1"),
                                            jsast::id("len"),
                                        )),
                                    ),
                                    vec![Stmt::Throw(jsast::call(
                                        jsast::id("core$panicking$panic_bounds_check$test"),
                                        vec![jsast::id("idx1"), jsast::id("len")],
                                    ))],
                                    None,
                                ),
                                jsast::assign_stmt(
                                    jsast::id("idx2"),
                                    jsast::binary(
                                        BinOp::UShr,
                                        jsast::binary(
                                            BinOp::Sub,
                                            jsast::binary(
                                                BinOp::BitOr,
                                                jsast::binary(
                                                    BinOp::Add,
                                                    jsast::id("i"),
                                                    jsast::id("l"),
                                                ),
                                                Expr::Num(0.0),
                                            ),
                                            jsast::id("dif"),
                                        ),
                                        Expr::Num(0.0),
                                    ),
                                ),
                                Stmt::If(
                                    Expr::Unary(
                                        rcgjs_object::jsast::UnOp::Not,
                                        Box::new(jsast::binary(
                                            BinOp::Lt,
                                            jsast::id("idx2"),
                                            jsast::id("len"),
                                        )),
                                    ),
                                    vec![Stmt::Throw(jsast::call(
                                        jsast::id("core$panicking$panic_bounds_check$test"),
                                        vec![jsast::id("idx2"), jsast::id("len")],
                                    ))],
                                    None,
                                ),
                                jsast::assign_stmt(jsast::id("nl"), Expr::Num(0.0)),
                                Stmt::While(
                                    jsast::binary(BinOp::Lt, jsast::id("nl"), jsast::id("ml")),
                                    vec![
                                        jsast::assign_stmt(
                                            jsast::id("u1"),
                                            jsast::binary(
                                                BinOp::UShr,
                                                jsast::binary(
                                                    BinOp::Add,
                                                    jsast::id("i"),
                                                    jsast::id("nl"),
                                                ),
                                                Expr::Num(0.0),
                                            ),
                                        ),
                                        Stmt::If(
                                            Expr::Unary(
                                                rcgjs_object::jsast::UnOp::Not,
                                                Box::new(jsast::binary(
                                                    BinOp::Lt,
                                                    jsast::id("u1"),
                                                    jsast::id("len"),
                                                )),
                                            ),
                                            vec![Stmt::Throw(jsast::call(
                                                jsast::id("core$panicking$panic_bounds_check$test"),
                                                vec![jsast::id("u1"), jsast::id("len")],
                                            ))],
                                            None,
                                        ),
                                        jsast::assign_stmt(
                                            jsast::id("u2"),
                                            jsast::binary(
                                                BinOp::UShr,
                                                jsast::binary(
                                                    BinOp::Sub,
                                                    jsast::binary(
                                                        BinOp::BitOr,
                                                        jsast::binary(
                                                            BinOp::Add,
                                                            jsast::id("i"),
                                                            jsast::id("nl"),
                                                        ),
                                                        Expr::Num(0.0),
                                                    ),
                                                    jsast::id("dif"),
                                                ),
                                                Expr::Num(0.0),
                                            ),
                                        ),
                                        Stmt::If(
                                            Expr::Unary(
                                                rcgjs_object::jsast::UnOp::Not,
                                                Box::new(jsast::binary(
                                                    BinOp::Lt,
                                                    jsast::id("u2"),
                                                    jsast::id("len"),
                                                )),
                                            ),
                                            vec![Stmt::Throw(jsast::call(
                                                jsast::id("core$panicking$panic_bounds_check$test"),
                                                vec![jsast::id("u2"), jsast::id("len")],
                                            ))],
                                            None,
                                        ),
                                        Stmt::If(
                                            jsast::binary(
                                                BinOp::StrictEq,
                                                jsast::index(
                                                    jsast::member(
                                                        jsast::id("dat"),
                                                        rcgjs_object::ptr::BUF,
                                                    ),
                                                    jsast::binary(
                                                        BinOp::Add,
                                                        jsast::member(
                                                            jsast::id("dat"),
                                                            rcgjs_object::ptr::OFF,
                                                        ),
                                                        jsast::id("u1"),
                                                    ),
                                                ),
                                                jsast::index(
                                                    jsast::member(
                                                        jsast::id("dat"),
                                                        rcgjs_object::ptr::BUF,
                                                    ),
                                                    jsast::binary(
                                                        BinOp::Add,
                                                        jsast::member(
                                                            jsast::id("dat"),
                                                            rcgjs_object::ptr::OFF,
                                                        ),
                                                        jsast::id("u2"),
                                                    ),
                                                ),
                                            ),
                                            vec![jsast::assign_stmt(
                                                jsast::id("nl"),
                                                jsast::binary(
                                                    BinOp::UShr,
                                                    jsast::binary(
                                                        BinOp::Add,
                                                        jsast::id("nl"),
                                                        Expr::Num(1.0),
                                                    ),
                                                    Expr::Num(0.0),
                                                ),
                                            )],
                                            Some(vec![Stmt::Break(None)]),
                                        ),
                                    ],
                                ),
                                Stmt::If(
                                    jsast::binary(BinOp::Gt, jsast::id("nl"), jsast::id("cap")),
                                    vec![Stmt::Break(None)],
                                    Some(vec![
                                        jsast::assign_stmt(jsast::id("j"), Expr::Num(0.0)),
                                        Stmt::LoopForever(
                                            None,
                                            vec![Stmt::If(
                                                jsast::binary(
                                                    BinOp::Lt,
                                                    jsast::id("j"),
                                                    Expr::Num(1.0),
                                                ),
                                                vec![jsast::assign_stmt(
                                                    jsast::id("j"),
                                                    jsast::binary(
                                                        BinOp::BitOr,
                                                        jsast::binary(
                                                            BinOp::Add,
                                                            jsast::id("j"),
                                                            Expr::Num(1.0),
                                                        ),
                                                        Expr::Num(0.0),
                                                    ),
                                                )],
                                                Some(vec![
                                                    jsast::assign_stmt(
                                                        jsast::id("l1"),
                                                        jsast::id("nl"),
                                                    ),
                                                    Stmt::Break(None),
                                                ]),
                                            )],
                                        ),
                                    ]),
                                ),
                                jsast::assign_stmt(
                                    jsast::id("dif"),
                                    jsast::binary(
                                        BinOp::UShr,
                                        jsast::binary(
                                            BinOp::Add,
                                            jsast::id("dif"),
                                            jsast::binary(
                                                BinOp::BitAnd,
                                                jsast::binary(
                                                    BinOp::BitOr,
                                                    jsast::id("l1"),
                                                    Expr::Num(1.0),
                                                ),
                                                Expr::Num(32767.0),
                                            ),
                                        ),
                                        Expr::Num(0.0),
                                    ),
                                ),
                                jsast::assign_stmt(jsast::id("l"), jsast::id("l1")),
                            ],
                            Some(vec![Stmt::Break(None)]),
                        )],
                    ),
                    jsast::assign_stmt(
                        jsast::id("i"),
                        jsast::binary(
                            BinOp::UShr,
                            jsast::binary(BinOp::Add, jsast::id("i"), Expr::Num(1.0)),
                            Expr::Num(0.0),
                        ),
                    ),
                ],
            ),
            Stmt::Return(Some(jsast::id("acc"))),
        ],
    };
    run_speed_post_opts(&mut dflt_like);
    let dflt_js = jsast::stmt_to_string(&dflt_like);
    assert!(
        dflt_js.contains("const $hz_0 = ") && dflt_js.contains("while ((i + 2 | 0) < s)"),
        "expected zero-offset slice rebase $hz_0 and Smi offset-bound while condition:\n{dflt_js}"
    );
    assert!(
        dflt_js.contains("idx1 = i + l | 0;")
            && dflt_js.contains("u1 = i + nl | 0;")
            && dflt_js.contains("const $bs_0 = i - dif | 0;")
            && dflt_js.contains("u2 = $bs_0 + nl | 0;"),
        "expected inner match-chain BCE, hoisted base $bs_0, and Smi narrowing on idx1/u1/u2:\n{dflt_js}"
    );

    // Execute dflt_like in Node across TypedArray $o=0, TypedArray subslice $o=4, AND plain Array $o=2!
    let script = format!(
        "function core$panicking$panic_bounds_check$test(i, l) {{ return new Error(`oob ${{i}}/${{l}}`); }}\n\
         {dflt_js}\n\
         function ref(dat, s) {{\n\
           let acc = 0;\n\
           for (let i = 0; i + 2 < s; i++) acc = (acc + dat.$b[dat.$o+i] + dat.$b[dat.$o+i+1] + dat.$b[dat.$o+i+2]) | 0;\n\
           return acc;\n\
         }}\n\
         const raw = Uint8Array.from([1,2,3,4,5,6,7,8,9,10,11,12]);\n\
         const cases = [\n\
           {{ $b: raw, $o: 0, $l: 12 }},\n\
           {{ $b: raw, $o: 4, $l: 8 }},\n\
           {{ $b: Array.from(raw), $o: 0, $l: 12 }},\n\
           {{ $b: Array.from(raw), $o: 2, $l: 10 }},\n\
         ];\n\
         for (const dat of cases) {{\n\
           const got = dflt_like(dat, dat.$l, 5, 0);\n\
           const exp = ref(dat, dat.$l);\n\
           if (got !== exp) throw new Error(`mismatch $o=${{dat.$o}} got=${{got}} exp=${{exp}}`);\n\
         }}\n"
    );
    let out = std::process::Command::new("node")
        .arg("-e")
        .arg(&script)
        .output()
        .expect("node must run");
    assert!(
        out.status.success(),
        "dflt_like Node parity failed:\n{}\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );

    // 2. Conditional small-bitmask non-poisoning (`emit_symbols` pattern): `dst = sym & 31`
    //    inside `if (sym > 255)` must NOT put `31 < dm_len` into the outer loop guard!
    let mut emit_like = Stmt::FunctionDecl {
        name: "emit_like".to_owned(),
        params: vec![
            "syms".to_owned(),
            "syms_len".to_owned(),
            "li".to_owned(),
            "dm".to_owned(),
            "dm_len".to_owned(),
        ],
        body: vec![
            jsast::lets(vec![
                ("i".to_owned(), Some(Expr::Num(0.0))),
                ("sym".to_owned(), None),
                ("dst".to_owned(), None),
                ("acc".to_owned(), Some(Expr::Num(0.0))),
            ]),
            Stmt::While(
                jsast::binary(BinOp::Lt, jsast::id("i"), jsast::id("li")),
                vec![
                    Stmt::If(
                        Expr::Unary(
                            rcgjs_object::jsast::UnOp::Not,
                            Box::new(jsast::binary(
                                BinOp::Lt,
                                jsast::id("i"),
                                jsast::id("syms_len"),
                            )),
                        ),
                        vec![Stmt::Throw(jsast::call(
                            jsast::id("core$panicking$panic_bounds_check$test"),
                            vec![jsast::id("i"), jsast::id("syms_len")],
                        ))],
                        None,
                    ),
                    jsast::assign_stmt(
                        jsast::id("sym"),
                        jsast::index(jsast::id("syms"), jsast::id("i")),
                    ),
                    Stmt::If(
                        jsast::binary(BinOp::Gt, jsast::id("sym"), Expr::Num(255.0)),
                        vec![
                            jsast::assign_stmt(
                                jsast::id("dst"),
                                jsast::binary(BinOp::BitAnd, jsast::id("sym"), Expr::Num(31.0)),
                            ),
                            Stmt::If(
                                Expr::Unary(
                                    rcgjs_object::jsast::UnOp::Not,
                                    Box::new(jsast::binary(
                                        BinOp::Lt,
                                        jsast::id("dst"),
                                        jsast::id("dm_len"),
                                    )),
                                ),
                                vec![Stmt::Throw(jsast::call(
                                    jsast::id("core$panicking$panic_bounds_check$test"),
                                    vec![jsast::id("dst"), jsast::id("dm_len")],
                                ))],
                                None,
                            ),
                            jsast::assign_stmt(
                                jsast::id("acc"),
                                jsast::binary(
                                    BinOp::Add,
                                    jsast::id("acc"),
                                    jsast::index(jsast::id("dm"), jsast::id("dst")),
                                ),
                            ),
                        ],
                        None,
                    ),
                    jsast::assign_stmt(
                        jsast::id("i"),
                        jsast::binary(
                            BinOp::UShr,
                            jsast::binary(BinOp::Add, jsast::id("i"), Expr::Num(1.0)),
                            Expr::Num(0.0),
                        ),
                    ),
                ],
            ),
            Stmt::Return(Some(jsast::id("acc"))),
        ],
    };
    run_speed_post_opts(&mut emit_like);
    let emit_js = jsast::stmt_to_string(&emit_like);
    assert!(
        emit_js.contains("if (li <= syms_len)") && !emit_js.contains("31 < dm_len"),
        "conditional small bitmask `dst = sym & 31` must NOT poison `li <= syms_len` guard:\n{emit_js}"
    );
}

#[test]
fn fold_fresh_array_const_reads_disqualifies_all_multi_branch_alias_sources() {
    // Mirrors `regex-syntax` HIR class intersection (`MIRES-ECO-003`): `M` is assigned `S` in the
    // `then` branch and `s` in the `else` branch, then mutated via `M[0] = u`. Disqualification of
    // `M` must propagate to BOTH `S` and `s`, so `S = [c]` is NOT deleted as dead.
    let mut decl = Stmt::FunctionDecl {
        name: "class_intersect_like".to_owned(),
        params: vec![
            "cond".to_owned(),
            "c".to_owned(),
            "d".to_owned(),
            "u".to_owned(),
        ],
        body: vec![
            jsast::lets(vec![
                ("S".to_owned(), None),
                ("s".to_owned(), None),
                ("M".to_owned(), None),
                ("out".to_owned(), None),
            ]),
            jsast::assign_stmt(jsast::id("S"), Expr::Array(vec![jsast::id("c")])),
            jsast::assign_stmt(jsast::id("s"), Expr::Array(vec![jsast::id("d")])),
            Stmt::If(
                jsast::id("cond"),
                vec![jsast::assign_stmt(jsast::id("M"), jsast::id("S"))],
                Some(vec![jsast::assign_stmt(jsast::id("M"), jsast::id("s"))]),
            ),
            jsast::assign_stmt(jsast::index(jsast::id("M"), Expr::Num(0.0)), jsast::id("u")),
            jsast::assign_stmt(
                jsast::id("out"),
                jsast::index(jsast::id("S"), Expr::Num(0.0)),
            ),
            Stmt::Return(Some(jsast::id("out"))),
        ],
    };
    run_speed_post_opts(&mut decl);
    let js = jsast::stmt_to_string(&decl);
    assert!(
        js.contains("S = [c]") && js.contains("s = [d]"),
        "multi-branch alias mutation `M[0] = u` must disqualify both `S` and `s`:\n{js}"
    );
    assert!(
        js.contains("S[0]"),
        "`S[0]` read after `M[0] = u` must not be folded back to stale `c`:\n{js}"
    );
}

#[test]
fn fold_fresh_array_const_reads_invalidates_captured_ident_after_labeled_break() {
    let mut decl = Stmt::FunctionDecl {
        name: "labeled_break_like".to_owned(),
        params: vec!["cond".to_owned(), "x".to_owned()],
        body: vec![
            jsast::lets(vec![("arr".to_owned(), None), ("out".to_owned(), None)]),
            jsast::assign_stmt(jsast::id("arr"), Expr::Array(vec![jsast::id("x")])),
            Stmt::Labeled(
                "L0".to_owned(),
                Box::new(Stmt::Block(vec![Stmt::If(
                    jsast::id("cond"),
                    vec![
                        jsast::assign_stmt(jsast::id("x"), Expr::Num(99.0)),
                        Stmt::Break(Some("L0".to_owned())),
                    ],
                    None,
                )])),
            ),
            jsast::assign_stmt(
                jsast::id("out"),
                jsast::index(jsast::id("arr"), Expr::Num(0.0)),
            ),
            Stmt::Return(Some(jsast::id("out"))),
        ],
    };
    run_speed_post_opts(&mut decl);
    let js = jsast::stmt_to_string(&decl);
    assert!(
        js.contains("arr = [x]") && js.contains("arr[0]"),
        "labeled block mutating `x` before `break L0` must prevent folding `arr[0]` to post-break `x`:\n{js}"
    );
}

#[test]
fn track_8_copy_within_matches_scale_guarded_small_loop_inline_copy_nonoverlapping() {
    let mut decl = Stmt::FunctionDecl {
        name: "trim_leading_zeros".to_owned(),
        params: vec!["e".to_owned()],
        body: vec![
            jsast::lets(vec![
                ("i".to_owned(), None),
                ("B".to_owned(), None),
                ("C".to_owned(), None),
                ("g".to_owned(), None),
                ("H".to_owned(), None),
                ("t".to_owned(), None),
                ("D".to_owned(), None),
                ("p".to_owned(), None),
                ("J".to_owned(), None),
                ("A".to_owned(), None),
            ]),
            jsast::assign_stmt(jsast::id("i"), Expr::Num(1.0)),
            jsast::assign_stmt(
                jsast::id("B"),
                Expr::Object(vec![
                    ("$b".to_owned(), jsast::member(jsast::id("e"), "buf")),
                    ("$o".to_owned(), Expr::Num(0.0)),
                    ("$l".to_owned(), jsast::member(jsast::id("e"), "len")),
                ]),
            ),
            jsast::assign_stmt(jsast::id("C"), jsast::member(jsast::id("B"), "$l")),
            Stmt::If(
                jsast::binary(BinOp::Gt, jsast::id("i"), jsast::id("C")),
                vec![Stmt::Throw(jsast::call(
                    jsast::id("core$panicking$panic_bounds_check$test"),
                    vec![jsast::id("i"), jsast::id("C")],
                ))],
                Some(vec![
                    jsast::assign_stmt(
                        jsast::id("g"),
                        jsast::binary(
                            BinOp::UShr,
                            jsast::binary(BinOp::Sub, jsast::id("C"), jsast::id("i")),
                            Expr::Num(0.0),
                        ),
                    ),
                    jsast::assign_stmt(
                        jsast::id("H"),
                        jsast::rt_call(
                            "nv_with_cap_u8",
                            vec![jsast::id("g"), Expr::Num(2147483647.0)],
                        ),
                    ),
                    Stmt::If(
                        jsast::binary(BinOp::Gt, jsast::id("g"), Expr::Num(0.0)),
                        vec![
                            jsast::assign_stmt(
                                jsast::id("t"),
                                jsast::member(jsast::id("H"), "buf"),
                            ),
                            jsast::assign_stmt(
                                jsast::id("D"),
                                jsast::rt_call(
                                    "sfp",
                                    vec![
                                        Expr::Cond(
                                            Box::new(jsast::binary(
                                                BinOp::StrictEq,
                                                jsast::id("i"),
                                                Expr::Num(0.0),
                                            )),
                                            Box::new(jsast::id("B")),
                                            Box::new(Expr::Object(vec![
                                                (
                                                    "$b".to_owned(),
                                                    jsast::member(jsast::id("B"), "$b"),
                                                ),
                                                (
                                                    "$o".to_owned(),
                                                    jsast::binary(
                                                        BinOp::Add,
                                                        jsast::member(jsast::id("B"), "$o"),
                                                        jsast::id("i"),
                                                    ),
                                                ),
                                            ])),
                                        ),
                                        jsast::id("g"),
                                    ],
                                ),
                            ),
                            Stmt::If(
                                jsast::binary(BinOp::Gt, jsast::id("g"), Expr::Num(0.0)),
                                vec![
                                    jsast::assign_stmt(
                                        jsast::id("p"),
                                        jsast::member(jsast::id("D"), "$b"),
                                    ),
                                    jsast::assign_stmt(
                                        jsast::id("J"),
                                        jsast::member(jsast::id("D"), "$o"),
                                    ),
                                    Stmt::If(
                                        jsast::binary(
                                            BinOp::And,
                                            jsast::binary(
                                                BinOp::StrictEq,
                                                jsast::member(jsast::id("D"), "$s"),
                                                jsast::undefined(),
                                            ),
                                            jsast::binary(
                                                BinOp::And,
                                                jsast::method_call(
                                                    jsast::id("ArrayBuffer"),
                                                    "isView",
                                                    vec![jsast::id("t")],
                                                ),
                                                jsast::binary(
                                                    BinOp::Or,
                                                    jsast::binary(
                                                        BinOp::And,
                                                        jsast::method_call(
                                                            jsast::id("ArrayBuffer"),
                                                            "isView",
                                                            vec![jsast::id("p")],
                                                        ),
                                                        jsast::binary(
                                                            BinOp::StrictEq,
                                                            jsast::member(
                                                                jsast::id("t"),
                                                                "constructor",
                                                            ),
                                                            jsast::member(
                                                                jsast::id("p"),
                                                                "constructor",
                                                            ),
                                                        ),
                                                    ),
                                                    jsast::binary(
                                                        BinOp::And,
                                                        jsast::binary(
                                                            BinOp::Le,
                                                            jsast::id("g"),
                                                            Expr::Num(32.0),
                                                        ),
                                                        jsast::method_call(
                                                            jsast::id("Array"),
                                                            "isArray",
                                                            vec![jsast::id("p")],
                                                        ),
                                                    ),
                                                ),
                                            ),
                                        ),
                                        vec![Stmt::If(
                                            jsast::binary(
                                                BinOp::Le,
                                                jsast::id("g"),
                                                Expr::Num(32.0),
                                            ),
                                            vec![
                                                jsast::assign_stmt(jsast::id("A"), Expr::Num(0.0)),
                                                Stmt::While(
                                                    jsast::binary(
                                                        BinOp::Lt,
                                                        jsast::id("A"),
                                                        jsast::id("g"),
                                                    ),
                                                    vec![
                                                        jsast::assign_stmt(
                                                            jsast::index(
                                                                jsast::id("t"),
                                                                jsast::id("A"),
                                                            ),
                                                            jsast::index(
                                                                jsast::id("p"),
                                                                jsast::binary(
                                                                    BinOp::Add,
                                                                    jsast::id("J"),
                                                                    jsast::id("A"),
                                                                ),
                                                            ),
                                                        ),
                                                        jsast::expr_stmt(jsast::compound_assign(
                                                            rcgjs_object::jsast::CompoundOp::Add,
                                                            jsast::id("A"),
                                                            Expr::Num(1.0),
                                                        )),
                                                    ],
                                                ),
                                            ],
                                            Some(vec![jsast::expr_stmt(jsast::method_call(
                                                jsast::id("t"),
                                                "set",
                                                vec![
                                                    jsast::method_call(
                                                        jsast::id("p"),
                                                        "subarray",
                                                        vec![
                                                            jsast::id("J"),
                                                            jsast::binary(
                                                                BinOp::Add,
                                                                jsast::id("J"),
                                                                jsast::id("g"),
                                                            ),
                                                        ],
                                                    ),
                                                    Expr::Num(0.0),
                                                ],
                                            ))]),
                                        )],
                                        Some(vec![jsast::expr_stmt(jsast::rt_call(
                                            "copy_nonoverlapping",
                                            vec![
                                                Expr::Object(vec![
                                                    ("$b".to_owned(), jsast::id("t")),
                                                    ("$o".to_owned(), Expr::Num(0.0)),
                                                ]),
                                                jsast::id("D"),
                                                jsast::id("g"),
                                            ],
                                        ))]),
                                    ),
                                ],
                                None,
                            ),
                            jsast::assign_stmt(
                                jsast::member(jsast::id("H"), "len"),
                                jsast::id("g"),
                            ),
                        ],
                        None,
                    ),
                    jsast::assign_stmt(
                        jsast::member(jsast::id("e"), "buf"),
                        jsast::member(jsast::id("H"), "buf"),
                    ),
                    jsast::assign_stmt(
                        jsast::member(jsast::id("e"), "len"),
                        jsast::member(jsast::id("H"), "len"),
                    ),
                ]),
            ),
            Stmt::Return(Some(jsast::id("e"))),
        ],
    };
    run_speed_post_opts(&mut decl);
    let js = jsast::stmt_to_string(&decl);
    assert!(
        js.contains("e.buf.copyWithin(0, 1, e.len)") && !js.contains("nv_with_cap_u8"),
        "Track 8B scale-guarded inline copy_nonoverlapping must still rewrite dead self-slice clones to copyWithin:\n{js}"
    );
}
