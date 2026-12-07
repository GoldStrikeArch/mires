#![allow(
    clippy::too_many_lines,
    reason = "unit tests construct multi-case AST fixtures inline"
)]

use std::collections::HashSet;

use mires_jsast::jsast::{self, BinOp, Expr, Stmt, UnOp};

use super::coalesce::{
    body_calls_self, coalesce_disjoint_locals_decl, coalesce_disjoint_locals_with_threshold,
    recursive_function_names, CoalescePolicy,
};
use super::*;

#[test]
fn folds_const_array_index_and_const_switch() {
    let mut decl = Stmt::FunctionDecl {
        name: "f".to_owned(),
        params: vec!["x".to_owned()],
        body: vec![
            jsast::lets(vec![("k".to_owned(), None), ("r".to_owned(), None)]),
            jsast::assign_stmt(
                jsast::AssignTarget::ident("k"),
                Expr::Str("Some".to_owned()),
            ),
            Stmt::Switch(
                jsast::id("k"),
                vec![
                    jsast::SwitchCase::single(
                        Expr::Str("None".to_owned()),
                        vec![
                            jsast::assign_stmt(jsast::AssignTarget::ident("r"), Expr::Num(0.0)),
                            Stmt::Break(None),
                        ],
                    ),
                    jsast::SwitchCase::single(
                        Expr::Str("Some".to_owned()),
                        vec![
                            jsast::assign_stmt(
                                jsast::AssignTarget::ident("r"),
                                Expr::Index(
                                    Box::new(jsast::array(vec![Expr::Num(1.0)])),
                                    Box::new(Expr::Num(0.0)),
                                ),
                            ),
                            Stmt::Break(None),
                        ],
                    ),
                ],
            ),
            Stmt::Return(Some(jsast::id("r"))),
        ],
    };
    run_speed_post_opts(&mut decl);
    let printed = jsast::stmt_to_string(&decl);
    assert!(
        !printed.contains("switch"),
        "expected switch folded: {printed}"
    );
    assert!(
        !printed.contains("[1][0]"),
        "expected [1][0] folded: {printed}"
    );
    assert!(
        printed.contains("return 1;"),
        "expected return 1;: {printed}"
    );
}

#[test]
fn folds_bool_and_bit_identities() {
    let mut decl = Stmt::FunctionDecl {
        name: "identities".to_owned(),
        params: vec!["c".to_owned(), "x".to_owned()],
        body: vec![
            jsast::lets(vec![("a".to_owned(), None), ("b".to_owned(), None)]),
            jsast::assign_stmt(
                jsast::AssignTarget::ident("a"),
                Expr::Cond(
                    Box::new(Expr::Binary(
                        BinOp::StrictEq,
                        Box::new(jsast::id("c")),
                        Box::new(Expr::Num(32.0)),
                    )),
                    Box::new(Expr::Num(1.0)),
                    Box::new(Expr::Num(0.0)),
                ),
            ),
            Stmt::If(
                Expr::Binary(
                    BinOp::StrictNe,
                    Box::new(Expr::Binary(
                        BinOp::StrictEq,
                        Box::new(jsast::id("c")),
                        Box::new(Expr::Num(9.0)),
                    )),
                    Box::new(Expr::Bool(false)),
                ),
                vec![jsast::assign_stmt(
                    jsast::AssignTarget::ident("b"),
                    jsast::imul(
                        Expr::Binary(
                            BinOp::BitAnd,
                            Box::new(Expr::Binary(
                                BinOp::BitAnd,
                                Box::new(jsast::id("x")),
                                Box::new(Expr::Num(255.0)),
                            )),
                            Box::new(Expr::Num(15.0)),
                        ),
                        Expr::Num(1.0),
                    ),
                )],
                None,
            ),
            Stmt::Return(Some(Expr::Binary(
                BinOp::Add,
                Box::new(jsast::id("a")),
                Box::new(jsast::id("b")),
            ))),
        ],
    };
    run_speed_post_opts(&mut decl);
    let printed = jsast::stmt_to_string(&decl);
    assert!(
        !printed.contains("Math.imul")
            && printed.contains("? 1 : 0")
            && !printed.contains("| 0")
            && !printed.contains("!== false"),
        "expected imul(x,1) and !==false folded while keeping Smi bool?1:0: {printed}"
    );
    assert!(
        printed.contains("x & 15"),
        "expected nested bitmask folded to `x & 15`: {printed}"
    );
}

#[test]
fn folds_proven_nonneg_ushr_zero_and_safe_zero_add() {
    let ushr0 = |e: Expr| Expr::Binary(BinOp::UShr, Box::new(e), Box::new(Expr::Num(0.0)));
    let mut decl = Stmt::FunctionDecl {
        name: "alg".to_owned(),
        params: vec![
            "a".to_owned(),
            "b".to_owned(),
            "arr".to_owned(),
            "i".to_owned(),
            "s".to_owned(),
        ],
        body: vec![
            jsast::lets(vec![
                ("m1".to_owned(), None),
                ("m_neg".to_owned(), None),
                ("sh".to_owned(), None),
                ("xr".to_owned(), None),
                ("xr_neg".to_owned(), None),
                ("idx".to_owned(), None),
                ("z_int".to_owned(), None),
                ("z_str".to_owned(), None),
            ]),
            // `(a & 255) >>> 0` -> `a & 255`
            jsast::assign_stmt(
                jsast::AssignTarget::ident("m1"),
                ushr0(Expr::Binary(
                    BinOp::BitAnd,
                    Box::new(jsast::id("a")),
                    Box::new(Expr::Num(255.0)),
                )),
            ),
            // `(a & 0x80000000) >>> 0` MUST keep `>>> 0` (bit 31 set!)
            jsast::assign_stmt(
                jsast::AssignTarget::ident("m_neg"),
                ushr0(Expr::Binary(
                    BinOp::BitAnd,
                    Box::new(jsast::id("a")),
                    Box::new(Expr::Num(2147483648.0)),
                )),
            ),
            // `(a >>> 5) >>> 0` -> `a >>> 5`
            jsast::assign_stmt(
                jsast::AssignTarget::ident("sh"),
                ushr0(Expr::Binary(
                    BinOp::UShr,
                    Box::new(jsast::id("a")),
                    Box::new(Expr::Num(5.0)),
                )),
            ),
            // `((a & 255) ^ (b >>> 24)) >>> 0` -> `(a & 255) ^ (b >>> 24)`
            jsast::assign_stmt(
                jsast::AssignTarget::ident("xr"),
                ushr0(Expr::Binary(
                    BinOp::BitXor,
                    Box::new(Expr::Binary(
                        BinOp::BitAnd,
                        Box::new(jsast::id("a")),
                        Box::new(Expr::Num(255.0)),
                    )),
                    Box::new(Expr::Binary(
                        BinOp::UShr,
                        Box::new(jsast::id("b")),
                        Box::new(Expr::Num(24.0)),
                    )),
                )),
            ),
            // `((a & 255) ^ (b >>> 0)) >>> 0` MUST keep `>>> 0` (b >>> 0 can have bit 31 set!)
            jsast::assign_stmt(
                jsast::AssignTarget::ident("xr_neg"),
                ushr0(Expr::Binary(
                    BinOp::BitXor,
                    Box::new(Expr::Binary(
                        BinOp::BitAnd,
                        Box::new(jsast::id("a")),
                        Box::new(Expr::Num(255.0)),
                    )),
                    Box::new(ushr0(jsast::id("b"))),
                )),
            ),
            // `arr[0 + i]` -> `arr[i]`
            jsast::assign_stmt(
                jsast::AssignTarget::ident("idx"),
                jsast::index(
                    jsast::id("arr"),
                    Expr::Binary(
                        BinOp::Add,
                        Box::new(Expr::Num(0.0)),
                        Box::new(jsast::id("i")),
                    ),
                ),
            ),
            // `0 + (a & 31)` -> `a & 31`
            jsast::assign_stmt(
                jsast::AssignTarget::ident("z_int"),
                Expr::Binary(
                    BinOp::Add,
                    Box::new(Expr::Num(0.0)),
                    Box::new(Expr::Binary(
                        BinOp::BitAnd,
                        Box::new(jsast::id("a")),
                        Box::new(Expr::Num(31.0)),
                    )),
                ),
            ),
            // `0 + s` MUST NOT fold (could be string concatenation!)
            jsast::assign_stmt(
                jsast::AssignTarget::ident("z_str"),
                Expr::Binary(
                    BinOp::Add,
                    Box::new(Expr::Num(0.0)),
                    Box::new(jsast::id("s")),
                ),
            ),
            Stmt::Return(Some(jsast::array(vec![
                jsast::id("m1"),
                jsast::id("m_neg"),
                jsast::id("sh"),
                jsast::id("xr"),
                jsast::id("xr_neg"),
                jsast::id("idx"),
                jsast::id("z_int"),
                jsast::id("z_str"),
            ]))),
        ],
    };
    run_speed_post_opts(&mut decl);
    let printed = jsast::stmt_to_string(&decl);
    assert!(
        printed.contains("m1 = a & 255;"),
        "expected (a & 255) >>> 0 folded: {printed}"
    );
    assert!(
        printed.contains("m_neg = (a & 2147483648) >>> 0;"),
        "expected (a & 0x80000000) >>> 0 preserved: {printed}"
    );
    assert!(
        printed.contains("sh = a >>> 5;"),
        "expected (a >>> 5) >>> 0 folded: {printed}"
    );
    assert!(
        printed.contains("xr = a & 255 ^ b >>> 24;"),
        "expected proven-nonneg xor >>> 0 folded: {printed}"
    );
    assert!(
        printed.contains("xr_neg = (a & 255 ^ b >>> 0) >>> 0;"),
        "expected possibly-negative xor >>> 0 preserved: {printed}"
    );
    assert!(
        printed.contains("idx = arr[i];"),
        "expected arr[0 + i] folded to arr[i]: {printed}"
    );
    assert!(
        printed.contains("z_int = a & 31;"),
        "expected 0 + (a & 31) folded: {printed}"
    );
    assert!(
        printed.contains("z_str = 0 + s;"),
        "0 + arbitrary ident must NOT fold: {printed}"
    );
}

#[test]
fn lowers_dense_ascii_luts_and_rejects_non_numeric_and_sparse() {
    let eq_chain = |var: &str, bytes: &[u8], op: BinOp, cmp: BinOp| -> Expr {
        let mut iter = bytes
            .iter()
            .map(|&b| jsast::binary(cmp, jsast::id(var), Expr::Num(f64::from(b))));
        let first = iter.next().unwrap();
        iter.fold(first, |acc, next| jsast::binary(op, acc, next))
    };

    // 1. Positive: `||` chain, `&&` chain, boolean switch, control-flow switch, and 256-byte switch.
    let mut pos = Stmt::FunctionDecl {
        name: "scan_delim".to_owned(),
        params: vec!["s".to_owned(), "i".to_owned()],
        body: vec![
            jsast::lets(vec![
                ("c".to_owned(), None),
                ("d1".to_owned(), None),
                ("d2".to_owned(), None),
                ("d3".to_owned(), None),
                ("hit".to_owned(), None),
            ]),
            jsast::assign_stmt(
                jsast::AssignTarget::ident("c"),
                jsast::method_call(jsast::id("s"), "charCodeAt", vec![jsast::id("i")]),
            ),
            jsast::assign_stmt(
                jsast::AssignTarget::ident("d1"),
                eq_chain(
                    "c",
                    &[33, 42, 60, 91, 92, 95, 96, 126],
                    BinOp::Or,
                    BinOp::StrictEq,
                ),
            ),
            jsast::assign_stmt(
                jsast::AssignTarget::ident("d2"),
                eq_chain("c", &[33, 42, 60, 91, 92, 95], BinOp::And, BinOp::StrictNe),
            ),
            Stmt::Switch(
                jsast::id("c"),
                vec![
                    jsast::SwitchCase::cases(
                        Expr::Num(33.0),
                        [35, 36, 37, 38, 39, 126]
                            .into_iter()
                            .map(|b| Expr::Num(f64::from(b)))
                            .collect(),
                        vec![
                            jsast::assign_stmt(jsast::AssignTarget::ident("d3"), Expr::Bool(true)),
                            Stmt::Break(None),
                        ],
                    ),
                    jsast::SwitchCase::default(vec![jsast::assign_stmt(
                        jsast::AssignTarget::ident("d3"),
                        Expr::Bool(false),
                    )]),
                ],
            ),
            Stmt::Labeled(
                "a".to_owned(),
                Box::new(Stmt::Block(vec![Stmt::Switch(
                    jsast::method_call(jsast::id("s"), "charCodeAt", vec![jsast::id("i")]),
                    vec![
                        jsast::SwitchCase::cases(
                            Expr::Num(33.0),
                            [42, 60, 91, 92, 200]
                                .into_iter()
                                .map(|b| Expr::Num(f64::from(b)))
                                .collect(),
                            vec![
                                jsast::assign_stmt(
                                    jsast::AssignTarget::ident("hit"),
                                    Expr::Num(1.0),
                                ),
                                Stmt::Break(Some("a".to_owned())),
                            ],
                        ),
                        jsast::SwitchCase::default(vec![jsast::assign_stmt(
                            jsast::AssignTarget::ident("hit"),
                            Expr::Num(0.0),
                        )]),
                    ],
                )])),
            ),
            Stmt::Return(Some(jsast::array(vec![
                jsast::id("d1"),
                jsast::id("d2"),
                jsast::id("d3"),
                jsast::id("hit"),
            ]))),
        ],
    };
    // Pricing trial (`PostOptMode::Probe`) must NOT emit 128-byte LUTs.
    let mut trial = pos.clone();
    run_speed_post_opts_with_mode(&mut trial, PostOptMode::Probe, &HashSet::new());
    assert!(
        !jsast::stmt_to_string(&trial).contains("Uint8Array"),
        "pricing trial must not bloat AST with inline Uint8Array LUTs"
    );

    run_speed_post_opts(&mut pos);
    let printed = jsast::stmt_to_string(&pos);
    assert_eq!(
        printed.matches("new Uint8Array(").count(),
        4,
        "expected all 4 dense ASCII tests lowered to Uint8Array LUTs: {printed}"
    );
    assert!(
        !printed.contains("switch"),
        "both dense ASCII switches should be replaced by LUT checks: {printed}"
    );
    assert!(
        printed.contains("!== 1"),
        "negated && byte chain should emit !== 1: {printed}"
    );

    // 2. Negative soundness cases: non-numeric param `p` (could be "33"!), sparse >255 Unicode
    //    switch, < 6 distinct bytes, and switch falling through to default.
    let mut neg = Stmt::FunctionDecl {
        name: "reject_luts".to_owned(),
        params: vec!["p".to_owned(), "s".to_owned(), "i".to_owned()],
        body: vec![
            jsast::lets(vec![
                ("c".to_owned(), None),
                ("bad_str".to_owned(), None),
                ("too_few".to_owned(), None),
                ("uni".to_owned(), None),
                ("ft".to_owned(), None),
            ]),
            jsast::assign_stmt(
                jsast::AssignTarget::ident("c"),
                jsast::method_call(jsast::id("s"), "charCodeAt", vec![jsast::id("i")]),
            ),
            jsast::assign_stmt(
                jsast::AssignTarget::ident("bad_str"),
                eq_chain("p", &[33, 42, 60, 91, 92, 95], BinOp::Or, BinOp::StrictEq),
            ),
            jsast::assign_stmt(
                jsast::AssignTarget::ident("too_few"),
                eq_chain("c", &[33, 42, 60, 91, 92], BinOp::Or, BinOp::StrictEq),
            ),
            Stmt::Switch(
                jsast::id("c"),
                vec![
                    jsast::SwitchCase::cases(
                        Expr::Num(160.0),
                        [5760, 8232, 8233, 8239, 8287, 12288, 65279]
                            .into_iter()
                            .map(|b| Expr::Num(f64::from(b)))
                            .collect(),
                        vec![
                            jsast::assign_stmt(jsast::AssignTarget::ident("uni"), Expr::Bool(true)),
                            Stmt::Break(None),
                        ],
                    ),
                    jsast::SwitchCase::default(vec![jsast::assign_stmt(
                        jsast::AssignTarget::ident("uni"),
                        Expr::Bool(false),
                    )]),
                ],
            ),
            Stmt::Switch(
                jsast::id("c"),
                vec![
                    jsast::SwitchCase::cases(
                        Expr::Num(33.0),
                        [35, 36, 37, 38, 39]
                            .into_iter()
                            .map(|b| Expr::Num(f64::from(b)))
                            .collect(),
                        vec![jsast::assign_stmt(
                            jsast::AssignTarget::ident("ft"),
                            Expr::Num(1.0),
                        )],
                    ),
                    jsast::SwitchCase::default(vec![jsast::assign_stmt(
                        jsast::AssignTarget::ident("ft"),
                        Expr::Num(2.0),
                    )]),
                ],
            ),
            Stmt::Return(Some(jsast::array(vec![
                jsast::id("bad_str"),
                jsast::id("too_few"),
                jsast::id("uni"),
                jsast::id("ft"),
            ]))),
        ],
    };
    run_speed_post_opts(&mut neg);
    let np = jsast::stmt_to_string(&neg);
    assert!(
        !np.contains("Uint8Array"),
        "non-numeric, <6, >255, and fallthrough cases must NOT lower to Uint8Array LUT: {np}"
    );
}

#[test]
fn lowers_chained_string_eq_to_switch_and_preserves_breaks_and_duplicates() {
    let str_eq = |var: &str, s: &str| {
        jsast::binary(BinOp::StrictEq, jsast::id(var), Expr::Str(s.to_owned()))
    };
    let rev_eq = |s: &str, var: &str| {
        jsast::binary(BinOp::StrictEq, Expr::Str(s.to_owned()), jsast::id(var))
    };
    let not_eq = |var: &str, s: &str| Expr::Unary(UnOp::Not, Box::new(str_eq(var, s)));

    // 1. Positive A: Labeled `r: if ("EQ" === k) ... else if ("NE" === k) ... else { if ("LT" === k) { ... break r; } ... }`
    let mut comparator = Stmt::FunctionDecl {
        name: "cmp".to_owned(),
        params: vec!["k".to_owned()],
        body: vec![
            jsast::lets(vec![("e".to_owned(), None)]),
            Stmt::Labeled(
                "r".to_owned(),
                Box::new(Stmt::If(
                    rev_eq("EQ", "k"),
                    vec![jsast::assign_stmt(
                        jsast::AssignTarget::ident("e"),
                        Expr::Num(1.0),
                    )],
                    Some(vec![Stmt::If(
                        rev_eq("NE", "k"),
                        vec![jsast::assign_stmt(
                            jsast::AssignTarget::ident("e"),
                            Expr::Num(2.0),
                        )],
                        Some(vec![
                            Stmt::If(
                                rev_eq("LT", "k"),
                                vec![
                                    jsast::assign_stmt(
                                        jsast::AssignTarget::ident("e"),
                                        Expr::Num(3.0),
                                    ),
                                    Stmt::Break(Some("r".to_owned())),
                                ],
                                None,
                            ),
                            Stmt::If(
                                rev_eq("GT", "k"),
                                vec![
                                    jsast::assign_stmt(
                                        jsast::AssignTarget::ident("e"),
                                        Expr::Num(4.0),
                                    ),
                                    Stmt::Break(Some("r".to_owned())),
                                ],
                                None,
                            ),
                            jsast::assign_stmt(jsast::AssignTarget::ident("e"), Expr::Num(5.0)),
                        ]),
                    )]),
                )),
            ),
            Stmt::Return(Some(jsast::id("e"))),
        ],
    };
    run_speed_post_opts(&mut comparator);
    let cp = jsast::stmt_to_string(&comparator);
    assert!(
        cp.contains("r: switch (k)")
            && cp.contains("case \"EQ\":")
            && cp.contains("case \"NE\":")
            && cp.contains("case \"LT\":")
            && cp.contains("case \"GT\":")
            && cp.contains("default:")
            && !cp.contains("else if"),
        "expected labeled comparator chain lowered to r: switch (k): {cp}"
    );

    // 2. Positive B: Negated multi-key guard tree -> ONE flat `switch (a)`.
    let mut multi_neg = Stmt::FunctionDecl {
        name: "dispatch_fn".to_owned(),
        params: vec!["a".to_owned()],
        body: vec![
            jsast::lets(vec![("f".to_owned(), None)]),
            Stmt::Labeled(
                "b".to_owned(),
                Box::new(Stmt::Block(vec![
                    Stmt::If(
                        jsast::binary(BinOp::And, not_eq("a", "abs"), not_eq("a", "floor")),
                        vec![Stmt::If(
                            str_eq("a", "contains"),
                            vec![
                                jsast::assign_stmt(jsast::AssignTarget::ident("f"), Expr::Num(2.0)),
                                Stmt::Break(Some("b".to_owned())),
                            ],
                            Some(vec![
                                Stmt::If(
                                    jsast::binary(
                                        BinOp::And,
                                        not_eq("a", "starts_with"),
                                        not_eq("a", "ends_with"),
                                    ),
                                    vec![Stmt::If(
                                        str_eq("a", "length"),
                                        vec![
                                            jsast::assign_stmt(
                                                jsast::AssignTarget::ident("f"),
                                                Expr::Num(4.0),
                                            ),
                                            Stmt::Break(Some("b".to_owned())),
                                        ],
                                        Some(vec![
                                            jsast::assign_stmt(
                                                jsast::AssignTarget::ident("f"),
                                                Expr::Num(0.0),
                                            ),
                                            Stmt::Break(Some("b".to_owned())),
                                        ]),
                                    )],
                                    None,
                                ),
                                jsast::assign_stmt(jsast::AssignTarget::ident("f"), Expr::Num(3.0)),
                                Stmt::Break(Some("b".to_owned())),
                            ]),
                        )],
                        None,
                    ),
                    jsast::assign_stmt(jsast::AssignTarget::ident("f"), Expr::Num(1.0)),
                ])),
            ),
            Stmt::Return(Some(jsast::id("f"))),
        ],
    };
    run_speed_post_opts(&mut multi_neg);
    let mp = jsast::stmt_to_string(&multi_neg);
    assert!(
        mp.contains("switch (a)")
            && mp.contains("case \"abs\":")
            && mp.contains("case \"floor\":")
            && mp.contains("case \"contains\":")
            && mp.contains("case \"starts_with\":")
            && mp.contains("case \"ends_with\":")
            && mp.contains("case \"length\":")
            && mp.contains("default:")
            && !mp.contains("if ("),
        "expected negated multi-key dispatch tree collapsed into flat switch: {mp}"
    );

    // 2b. Positive C: Negated multi-key chain whose `then` exits via an exhaustive labeled-break
    //     inner `switch (tag)`.
    let mut switch_exit = Stmt::FunctionDecl {
        name: "eval_like".to_owned(),
        params: vec!["e".to_owned(), "tag".to_owned()],
        body: vec![
            jsast::lets(vec![("c".to_owned(), None)]),
            Stmt::Labeled(
                "b".to_owned(),
                Box::new(Stmt::Block(vec![Stmt::If(
                    str_eq("e", "Field"),
                    vec![jsast::assign_stmt(
                        jsast::AssignTarget::ident("c"),
                        Expr::Num(1.0),
                    )],
                    Some(vec![
                        Stmt::If(
                            jsast::binary(
                                BinOp::And,
                                not_eq("e", "Identity"),
                                not_eq("e", "Current"),
                            ),
                            vec![Stmt::If(
                                str_eq("e", "Literal"),
                                vec![
                                    jsast::assign_stmt(
                                        jsast::AssignTarget::ident("c"),
                                        Expr::Num(3.0),
                                    ),
                                    Stmt::Break(Some("b".to_owned())),
                                ],
                                Some(vec![
                                    Stmt::If(
                                        not_eq("e", "Pipe"),
                                        vec![
                                            jsast::assign_stmt(
                                                jsast::AssignTarget::ident("c"),
                                                Expr::Num(5.0),
                                            ),
                                            Stmt::Break(Some("b".to_owned())),
                                        ],
                                        None,
                                    ),
                                    Stmt::Switch(
                                        jsast::id("tag"),
                                        vec![
                                            jsast::SwitchCase::single(
                                                Expr::Num(0.0),
                                                vec![
                                                    jsast::assign_stmt(
                                                        jsast::AssignTarget::ident("c"),
                                                        Expr::Num(4.0),
                                                    ),
                                                    Stmt::Break(Some("b".to_owned())),
                                                ],
                                            ),
                                            jsast::SwitchCase::default(vec![Stmt::Throw(
                                                Expr::Str("err".to_owned()),
                                            )]),
                                        ],
                                    ),
                                ]),
                            )],
                            None,
                        ),
                        jsast::assign_stmt(jsast::AssignTarget::ident("c"), Expr::Num(2.0)),
                    ]),
                )])),
            ),
            Stmt::Return(Some(jsast::id("c"))),
        ],
    };
    run_speed_post_opts(&mut switch_exit);
    let sep = jsast::stmt_to_string(&switch_exit);
    assert!(
        sep.contains("switch (e)")
            && sep.contains("case \"Field\":")
            && sep.contains("case \"Identity\":")
            && sep.contains("case \"Current\":")
            && sep.contains("case \"Literal\":")
            && sep.contains("case \"Pipe\":")
            && !sep.contains("if ("),
        "exhaustive non-breaking inner switch should allow full outer string switch collapse: {sep}"
    );

    // 3. Negative A: Unlabeled `break;` inside a loop MUST NOT convert to `switch`!
    let mut loop_brk = Stmt::FunctionDecl {
        name: "in_loop".to_owned(),
        params: vec!["k".to_owned()],
        body: vec![
            jsast::lets(vec![("r".to_owned(), Some(Expr::Num(0.0)))]),
            Stmt::LoopForever(vec![Stmt::If(
                str_eq("k", "A"),
                vec![
                    jsast::assign_stmt(jsast::AssignTarget::ident("r"), Expr::Num(1.0)),
                    Stmt::Break(None),
                ],
                Some(vec![Stmt::If(
                    str_eq("k", "B"),
                    vec![jsast::assign_stmt(
                        jsast::AssignTarget::ident("r"),
                        Expr::Num(2.0),
                    )],
                    Some(vec![Stmt::If(
                        str_eq("k", "C"),
                        vec![jsast::assign_stmt(
                            jsast::AssignTarget::ident("r"),
                            Expr::Num(3.0),
                        )],
                        Some(vec![Stmt::If(
                            str_eq("k", "D"),
                            vec![jsast::assign_stmt(
                                jsast::AssignTarget::ident("r"),
                                Expr::Num(4.0),
                            )],
                            None,
                        )]),
                    )]),
                )]),
            )]),
            Stmt::Return(Some(jsast::id("r"))),
        ],
    };
    run_speed_post_opts(&mut loop_brk);
    assert!(
        !jsast::stmt_to_string(&loop_brk).contains("switch"),
        "unlabeled break inside loop must NEVER be captured by synthesized switch"
    );

    // 4. Negative B: Duplicate string key MUST NOT convert to `switch`!
    let mut dup_key = Stmt::FunctionDecl {
        name: "dup".to_owned(),
        params: vec!["k".to_owned()],
        body: vec![
            jsast::lets(vec![("r".to_owned(), None)]),
            Stmt::If(
                str_eq("k", "A"),
                vec![jsast::assign_stmt(
                    jsast::AssignTarget::ident("r"),
                    Expr::Num(1.0),
                )],
                Some(vec![Stmt::If(
                    str_eq("k", "A"),
                    vec![jsast::assign_stmt(
                        jsast::AssignTarget::ident("r"),
                        Expr::Num(2.0),
                    )],
                    Some(vec![Stmt::If(
                        str_eq("k", "B"),
                        vec![jsast::assign_stmt(
                            jsast::AssignTarget::ident("r"),
                            Expr::Num(3.0),
                        )],
                        Some(vec![Stmt::If(
                            str_eq("k", "C"),
                            vec![jsast::assign_stmt(
                                jsast::AssignTarget::ident("r"),
                                Expr::Num(4.0),
                            )],
                            None,
                        )]),
                    )]),
                )]),
            ),
            Stmt::Return(Some(jsast::id("r"))),
        ],
    };
    run_speed_post_opts(&mut dup_key);
    assert!(
        !jsast::stmt_to_string(&dup_key).contains("switch"),
        "duplicate string key must bail out cleanly"
    );

    // 5. Negative C: Non-exiting `if` inside an `else` followed by a shared statement MUST NOT
    //    drop the shared statement for that key!
    let mut fallthrough_else = Stmt::FunctionDecl {
        name: "fallthrough".to_owned(),
        params: vec!["k".to_owned()],
        body: vec![
            jsast::lets(vec![("r".to_owned(), Some(Expr::Num(0.0)))]),
            Stmt::If(
                str_eq("k", "A"),
                vec![jsast::assign_stmt(
                    jsast::AssignTarget::ident("r"),
                    Expr::Num(1.0),
                )],
                Some(vec![Stmt::If(
                    str_eq("k", "B"),
                    vec![jsast::assign_stmt(
                        jsast::AssignTarget::ident("r"),
                        Expr::Num(2.0),
                    )],
                    Some(vec![Stmt::If(
                        str_eq("k", "C"),
                        vec![jsast::assign_stmt(
                            jsast::AssignTarget::ident("r"),
                            Expr::Num(3.0),
                        )],
                        Some(vec![
                            Stmt::If(
                                str_eq("k", "D"),
                                vec![jsast::assign_stmt(
                                    jsast::AssignTarget::ident("r"),
                                    Expr::Num(4.0),
                                )],
                                None,
                            ),
                            jsast::assign_stmt(
                                jsast::AssignTarget::ident("r"),
                                jsast::binary(BinOp::Add, jsast::id("r"), Expr::Num(10.0)),
                            ),
                        ]),
                    )]),
                )]),
            ),
            Stmt::Return(Some(jsast::id("r"))),
        ],
    };
    run_speed_post_opts(&mut fallthrough_else);
    assert!(
        !jsast::stmt_to_string(&fallthrough_else).contains("switch"),
        "non-exiting if inside else followed by shared tail must not miscompile (only 3 safe arms)"
    );
}

#[test]
fn coalesces_disjoint_switch_locals_while_preserving_overlapping_try_and_entry_live() {
    let params = vec!["k".to_owned(), "x".to_owned()];
    let mut body = vec![
        jsast::lets(vec![
            ("t1".to_owned(), None),
            ("t2".to_owned(), None),
            ("t3".to_owned(), None),
            ("t4".to_owned(), None),
            ("live_overlap".to_owned(), None),
            ("t5".to_owned(), None),
            ("handler_live".to_owned(), None),
            ("try_write".to_owned(), None),
            ("entry_undef".to_owned(), None),
            ("res".to_owned(), None),
        ]),
        jsast::assign_stmt(jsast::AssignTarget::ident("handler_live"), jsast::id("x")),
        Stmt::TryCatch {
            body: vec![
                jsast::assign_stmt(
                    jsast::AssignTarget::ident("try_write"),
                    jsast::call(jsast::id("may_throw"), vec![jsast::id("x")]),
                ),
                jsast::assign_stmt(jsast::AssignTarget::ident("res"), jsast::id("try_write")),
            ],
            binding: "e".to_owned(),
            handler: vec![jsast::assign_stmt(
                jsast::AssignTarget::ident("res"),
                jsast::id("handler_live"),
            )],
        },
        Stmt::Switch(
            jsast::id("k"),
            vec![
                jsast::SwitchCase::single(
                    Expr::Num(1.0),
                    vec![
                        jsast::assign_stmt(
                            jsast::AssignTarget::ident("t1"),
                            jsast::binary(BinOp::Add, jsast::id("res"), Expr::Num(1.0)),
                        ),
                        jsast::assign_stmt(jsast::AssignTarget::ident("res"), jsast::id("t1")),
                        Stmt::Break(None),
                    ],
                ),
                jsast::SwitchCase::single(
                    Expr::Num(2.0),
                    vec![
                        jsast::assign_stmt(
                            jsast::AssignTarget::ident("t2"),
                            jsast::binary(BinOp::Add, jsast::id("res"), Expr::Num(2.0)),
                        ),
                        jsast::assign_stmt(jsast::AssignTarget::ident("res"), jsast::id("t2")),
                        Stmt::Break(None),
                    ],
                ),
                jsast::SwitchCase::single(
                    Expr::Num(3.0),
                    vec![
                        jsast::assign_stmt(
                            jsast::AssignTarget::ident("t3"),
                            jsast::binary(BinOp::Add, jsast::id("res"), Expr::Num(3.0)),
                        ),
                        jsast::assign_stmt(jsast::AssignTarget::ident("res"), jsast::id("t3")),
                        Stmt::Break(None),
                    ],
                ),
                jsast::SwitchCase::default(vec![
                    jsast::assign_stmt(
                        jsast::AssignTarget::ident("t4"),
                        jsast::binary(BinOp::Add, jsast::id("res"), Expr::Num(4.0)),
                    ),
                    jsast::assign_stmt(jsast::AssignTarget::ident("live_overlap"), jsast::id("t4")),
                    jsast::assign_stmt(
                        jsast::AssignTarget::ident("t5"),
                        jsast::binary(BinOp::Add, jsast::id("x"), Expr::Num(5.0)),
                    ),
                    jsast::assign_stmt(
                        jsast::AssignTarget::ident("res"),
                        jsast::binary(BinOp::Add, jsast::id("live_overlap"), jsast::id("t5")),
                    ),
                ]),
            ],
        ),
        Stmt::Return(Some(jsast::binary(
            BinOp::Add,
            jsast::id("res"),
            jsast::id("entry_undef"),
        ))),
    ];

    coalesce_disjoint_locals_with_threshold(&params, &mut body, 4);
    let decl_count = match &body[0] {
        Stmt::Lets(decls) => decls.len(),
        _ => panic!("expected leading Lets"),
    };
    let printed = jsast::stmt_to_string(&Stmt::FunctionDecl {
        name: "f".to_owned(),
        params,
        body,
    });
    assert!(
        decl_count <= 4,
        "expected 10 locals to coalesce into <= 4 slots (got {decl_count}): {printed}"
    );
    assert!(
        printed.contains("entry_undef"),
        "entry-live local must not be coalesced: {printed}"
    );
    let try_pos = printed.find("may_throw").unwrap();
    let catch_pos = printed.find("catch").unwrap();
    let try_slice = &printed[try_pos - 20..try_pos];
    let catch_slice = &printed[catch_pos..catch_pos + 50];
    assert_ne!(
        try_slice.split('=').next().unwrap().trim(),
        catch_slice
            .split('=')
            .nth(1)
            .unwrap()
            .split(';')
            .next()
            .unwrap()
            .trim(),
        "try_write must not alias handler_live: {printed}"
    );

    assert!(!body_calls_self(
        "non_rec",
        &[Stmt::Return(Some(jsast::call(jsast::id("other"), vec![])))]
    ));
    assert!(body_calls_self(
        "self_rec",
        &[Stmt::Return(Some(jsast::call(
            jsast::id("self_rec"),
            vec![]
        )))]
    ));

    let fn_decl = |name: &str, callees: &[&str]| Stmt::FunctionDecl {
        name: name.to_owned(),
        params: vec![],
        body: callees
            .iter()
            .map(|c| jsast::expr_stmt(jsast::call(jsast::id(*c), vec![])))
            .collect(),
    };
    let decls = [
        fn_decl("entry", &["tok_list", "self_rec", "leaf"]),
        fn_decl("tok_list", &["block_tokens", "leaf"]),
        fn_decl("block_tokens", &["tok_list", "tok_blockquote"]),
        fn_decl("tok_blockquote", &["block_tokens"]),
        fn_decl("self_rec", &["self_rec"]),
        fn_decl("leaf", &[]),
    ];
    let recursive = recursive_function_names(decls.iter());
    assert!(recursive.contains("tok_list"));
    assert!(recursive.contains("block_tokens"));
    assert!(recursive.contains("tok_blockquote"));
    assert!(recursive.contains("self_rec"));
    assert!(!recursive.contains("entry"));
    assert!(!recursive.contains("leaf"));

    let make_giant_mutual = || {
        let mut decls = Vec::new();
        let mut body = Vec::new();
        for i in 0..230 {
            let name = format!("t{i}");
            decls.push((name.clone(), None));
            body.push(jsast::assign_stmt(
                jsast::AssignTarget::ident(name.as_str()),
                jsast::binary(BinOp::Add, jsast::id("p"), jsast::num(i as f64)),
            ));
            body.push(jsast::expr_stmt(jsast::call(
                jsast::id("peer"),
                vec![jsast::id(name.as_str())],
            )));
        }
        let mut full_body = vec![Stmt::Lets(decls)];
        full_body.extend(body);
        Stmt::FunctionDecl {
            name: "tok_list".to_owned(),
            params: vec!["p".to_owned()],
            body: full_body,
        }
    };
    let mut non_rec = make_giant_mutual();
    coalesce_disjoint_locals_decl(
        &mut non_rec,
        CoalescePolicy::Speed {
            is_recursive: false,
        },
    );
    let non_rec_count = match &non_rec {
        Stmt::FunctionDecl { body, .. } => match &body[0] {
            Stmt::Lets(decls) => decls.len(),
            _ => panic!("expected Lets"),
        },
        _ => panic!("expected FunctionDecl"),
    };
    assert_eq!(non_rec_count, 230);

    let mut mutual = make_giant_mutual();
    coalesce_disjoint_locals_decl(&mut mutual, CoalescePolicy::Speed { is_recursive: true });
    let mutual_count = match &mutual {
        Stmt::FunctionDecl { body, .. } => match &body[0] {
            Stmt::Lets(decls) => decls.len(),
            _ => panic!("expected Lets"),
        },
        _ => panic!("expected FunctionDecl"),
    };
    assert!(
        mutual_count <= 2,
        "expected 230 disjoint locals in mutually-recursive fn to coalesce to <= 2 slots (got {mutual_count})"
    );
}

#[test]
fn algebraic_post_opts_i32_cond_array_index_neg_bool_and_self_assign() {
    let mut decl = Stmt::FunctionDecl {
        name: "cleanups".to_owned(),
        params: vec![
            "x".to_owned(),
            "y".to_owned(),
            "n".to_owned(),
            "f".to_owned(),
        ],
        body: vec![
            jsast::lets(vec![
                ("c1".to_owned(), None),
                ("c2".to_owned(), None),
                ("c3".to_owned(), None),
                ("c4".to_owned(), None),
                ("c5".to_owned(), None),
                ("c6".to_owned(), None),
                ("c7".to_owned(), None),
                ("c8".to_owned(), None),
                ("F".to_owned(), None),
            ]),
            // 1. `(x <= -2147483648 ? -2147483648 : x >= 2147483647 ? 2147483647 : x | 0) | 0`
            jsast::assign_stmt(
                jsast::AssignTarget::ident("c1"),
                Expr::Binary(
                    BinOp::BitOr,
                    Box::new(Expr::Cond(
                        Box::new(Expr::Binary(
                            BinOp::Le,
                            Box::new(jsast::id("x")),
                            Box::new(Expr::Unary(UnOp::Neg, Box::new(Expr::Num(2147483648.0)))),
                        )),
                        Box::new(Expr::Unary(UnOp::Neg, Box::new(Expr::Num(2147483648.0)))),
                        Box::new(Expr::Cond(
                            Box::new(Expr::Binary(
                                BinOp::Ge,
                                Box::new(jsast::id("x")),
                                Box::new(Expr::Num(2147483647.0)),
                            )),
                            Box::new(Expr::Num(2147483647.0)),
                            Box::new(Expr::Binary(
                                BinOp::BitOr,
                                Box::new(jsast::id("x")),
                                Box::new(Expr::Num(0.0)),
                            )),
                        )),
                    )),
                    Box::new(Expr::Num(0.0)),
                ),
            ),
            // 2. `(x >>> 12) | 0` -> `x >>> 12`
            jsast::assign_stmt(
                jsast::AssignTarget::ident("c2"),
                Expr::Binary(
                    BinOp::BitOr,
                    Box::new(Expr::Binary(
                        BinOp::UShr,
                        Box::new(jsast::id("x")),
                        Box::new(Expr::Num(12.0)),
                    )),
                    Box::new(Expr::Num(0.0)),
                ),
            ),
            // 3. `(0 - y) | 0` -> `-y | 0`
            jsast::assign_stmt(
                jsast::AssignTarget::ident("c3"),
                Expr::Binary(
                    BinOp::BitOr,
                    Box::new(Expr::Binary(
                        BinOp::Sub,
                        Box::new(Expr::Num(0.0)),
                        Box::new(jsast::id("y")),
                    )),
                    Box::new(Expr::Num(0.0)),
                ),
            ),
            // 4. `[void 0, y][1]` -> `y`; impure sibling & LHS index must NOT fold.
            jsast::assign_stmt(
                jsast::AssignTarget::ident("c4"),
                jsast::index(
                    jsast::array(vec![Expr::Undefined, jsast::id("y")]),
                    Expr::Num(1.0),
                ),
            ),
            jsast::assign_stmt(
                jsast::AssignTarget::ident("c5"),
                jsast::index(
                    jsast::array(vec![jsast::call(jsast::id("f"), vec![]), jsast::id("y")]),
                    Expr::Num(1.0),
                ),
            ),
            jsast::assign_stmt(
                jsast::AssignTarget::index(
                    jsast::array(vec![jsast::id("c4"), jsast::id("y")]),
                    Expr::Num(0.0),
                ),
                Expr::Num(7.0),
            ),
            // 5. `(x === 1) && true` -> `x === 1`; non-bool `n && true` MUST NOT fold.
            jsast::assign_stmt(
                jsast::AssignTarget::ident("c6"),
                Expr::Binary(
                    BinOp::And,
                    Box::new(Expr::Binary(
                        BinOp::StrictEq,
                        Box::new(jsast::id("x")),
                        Box::new(Expr::Num(1.0)),
                    )),
                    Box::new(Expr::Bool(true)),
                ),
            ),
            jsast::assign_stmt(
                jsast::AssignTarget::ident("c7"),
                Expr::Binary(
                    BinOp::And,
                    Box::new(jsast::id("n")),
                    Box::new(Expr::Bool(true)),
                ),
            ),
            // 6. `if (!!x) { c8 = 1; }` -> `if (x) { c8 = 1; }`
            Stmt::If(
                Expr::Unary(
                    UnOp::Not,
                    Box::new(Expr::Unary(UnOp::Not, Box::new(jsast::id("x")))),
                ),
                vec![jsast::assign_stmt(
                    jsast::AssignTarget::ident("c8"),
                    Expr::Num(1.0),
                )],
                None,
            ),
            // 7. `if (F < y) { F = F; } else { F = y; }` -> `if (!(F < y)) { F = y; }`
            Stmt::If(
                Expr::Binary(
                    BinOp::Lt,
                    Box::new(jsast::id("F")),
                    Box::new(jsast::id("y")),
                ),
                vec![jsast::assign_stmt(
                    jsast::AssignTarget::ident("F"),
                    jsast::id("F"),
                )],
                Some(vec![jsast::assign_stmt(
                    jsast::AssignTarget::ident("F"),
                    jsast::id("y"),
                )]),
            ),
            Stmt::Return(Some(jsast::array(vec![
                jsast::id("c1"),
                jsast::id("c2"),
                jsast::id("c3"),
                jsast::id("c4"),
                jsast::id("c5"),
                jsast::id("c6"),
                jsast::id("c7"),
                jsast::id("c8"),
                jsast::id("F"),
            ]))),
        ],
    };
    run_speed_post_opts(&mut decl);
    let printed = jsast::stmt_to_string(&decl);
    assert!(
        printed.contains(
            "c1 = x <= -2147483648 ? -2147483648 : x >= 2147483647 ? 2147483647 : x | 0;"
        ),
        "expected outer `| 0` dropped on i32 ternary: {printed}"
    );
    assert!(
        printed.contains("c2 = x >>> 12;"),
        "expected `(x >>> 12) | 0` folded to `x >>> 12`: {printed}"
    );
    assert!(
        printed.contains("c3 = -y | 0;"),
        "expected `(0 - y) | 0` folded to `-y | 0`: {printed}"
    );
    assert!(
        printed.contains("c4 = y;"),
        "expected `[void 0, y][1]` folded to `y`: {printed}"
    );
    assert!(
        printed.contains("c5 = [f(), y][1];"),
        "impure discarded element must prevent array index folding: {printed}"
    );
    assert!(
        printed.contains("[c4, y][0] = 7;"),
        "assignment LHS array index must NOT fold: {printed}"
    );
    assert!(
        printed.contains("c6 = x === 1;"),
        "expected `bool && true` folded: {printed}"
    );
    assert!(
        printed.contains("c7 = n && true;"),
        "non-bool `n && true` must NOT fold: {printed}"
    );
    assert!(
        printed.contains("if (x)") && !printed.contains("!!x"),
        "expected `if (!!x)` unwrapped to `if (x)`: {printed}"
    );
    assert!(
        printed.contains("if (!(F < y))") && !printed.contains("F = F"),
        "expected self-assign removed and empty-then `if` inverted: {printed}"
    );
}

#[test]
fn post_opt_strips_redundant_slice_on_window_read_array_and_folds_seq_iife() {
    use super::super::ast_util::call_rt;
    use jsc_runtime::rt_helper::ShimHelper;
    use mires_jsast::ptr::{self, PtrProp};

    let win_slot = ptr::window_slot(
        ptr::slot_buf(jsast::id("c")),
        ptr::slot_off(jsast::id("c")),
        2,
    );
    let plain_slot = ptr::slot(ptr::slot_buf(jsast::id("c")), ptr::slot_off(jsast::id("c")));
    let dyn_win_slot = jsast::object_of(vec![
        (PtrProp::Buf.as_str(), ptr::slot_buf(jsast::id("c"))),
        (PtrProp::Off.as_str(), ptr::slot_off(jsast::id("c"))),
        (PtrProp::Window.as_str(), ptr::slot_window(jsast::id("p"))),
    ]);
    let seq_win_slot = jsast::seq(vec![
        jsast::assign(
            jsast::AssignTarget::ident("$t0"),
            call_rt(ShimHelper::Unwindow, vec![jsast::id("a")]),
        ),
        ptr::window_slot(
            ptr::slot_buf(jsast::id("$t0")),
            jsast::binary(BinOp::Add, ptr::slot_off(jsast::id("$t0")), jsast::num(1.0)),
            2,
        ),
    ]);
    let u16_iife = |arg: Expr| {
        let b = jsast::id("b");
        let lo = jsast::index(b.clone(), jsast::num(0.0));
        let hi = jsast::binary(
            BinOp::Shl,
            jsast::index(b, jsast::num(1.0)),
            jsast::num(8.0),
        );
        let body = jsast::binary(
            BinOp::BitAnd,
            jsast::binary(BinOp::BitOr, lo, hi),
            jsast::num(65535.0),
        );
        jsast::call(jsast::arrow(vec!["b".to_owned()], body), vec![arg])
    };
    let seq_fresh_arr = jsast::seq(vec![
        jsast::assign(
            jsast::AssignTarget::ident("$t1"),
            jsast::call(jsast::id("get"), Vec::new()),
        ),
        jsast::array(vec![
            jsast::index(
                ptr::slot_buf(jsast::id("$t1")),
                ptr::slot_off(jsast::id("$t1")),
            ),
            jsast::index(
                ptr::slot_buf(jsast::id("$t1")),
                jsast::binary(BinOp::Add, ptr::slot_off(jsast::id("$t1")), jsast::num(1.0)),
            ),
        ]),
    ]);

    let mut decl = Stmt::FunctionDecl {
        name: "read_array_slices".to_owned(),
        params: vec!["a".to_owned(), "c".to_owned(), "p".to_owned()],
        body: vec![
            jsast::lets(vec![("$t0".to_owned(), None), ("$t1".to_owned(), None)]),
            jsast::let_(
                "r1",
                u16_iife(jsast::method_call(
                    call_rt(
                        ShimHelper::ReadArray,
                        vec![win_slot.clone(), jsast::num(2.0)],
                    ),
                    "slice",
                    Vec::new(),
                )),
            ),
            jsast::let_(
                "r2",
                jsast::method_call(
                    call_rt(ShimHelper::ReadArray, vec![seq_win_slot, jsast::num(2.0)]),
                    "slice",
                    Vec::new(),
                ),
            ),
            jsast::let_(
                "r3",
                jsast::method_call(
                    call_rt(ShimHelper::ReadArray, vec![plain_slot, jsast::num(2.0)]),
                    "slice",
                    Vec::new(),
                ),
            ),
            jsast::let_(
                "r4",
                jsast::method_call(
                    call_rt(ShimHelper::ReadArray, vec![dyn_win_slot, jsast::num(2.0)]),
                    "slice",
                    Vec::new(),
                ),
            ),
            jsast::let_(
                "r5",
                jsast::method_call(
                    call_rt(ShimHelper::ReadArray, vec![win_slot, jsast::num(2.0)]),
                    "slice",
                    vec![jsast::num(1.0)],
                ),
            ),
            jsast::let_(
                "r6",
                u16_iife(jsast::method_call(seq_fresh_arr, "slice", Vec::new())),
            ),
            Stmt::Return(Some(jsast::array(vec![
                jsast::id("r1"),
                jsast::id("r2"),
                jsast::id("r3"),
                jsast::id("r4"),
                jsast::id("r5"),
                jsast::id("r6"),
            ]))),
        ],
    };

    run_speed_post_opts(&mut decl);
    let printed = jsast::stmt_to_string(&decl);

    assert!(
        printed.contains(
            "r1 = ((b) => (b[0] | b[1] << 8) & 65535)(__rt.read_array({ $b: c.$b, $o: c.$o, $w: 2 }, 2));"
        ),
        "window read_array.slice() must strip redundant .slice():\n{printed}"
    );
    assert!(
        printed.contains(
            "r2 = __rt.read_array(($t0 = __rt.unwindow(a), { $b: $t0.$b, $o: $t0.$o + 1, $w: 2 }), 2);"
        ),
        "seq-wrapped window read_array.slice() must strip redundant .slice():\n{printed}"
    );
    assert!(
        printed.contains("r3 = __rt.read_array({ $b: c.$b, $o: c.$o }, 2).slice();"),
        "plain slot read_array.slice() must keep .slice():\n{printed}"
    );
    assert!(
        printed.contains("r4 = __rt.read_array({ $b: c.$b, $o: c.$o, $w: p.$w }, 2).slice();"),
        "dynamic $w read_array.slice() must keep .slice():\n{printed}"
    );
    assert!(
        printed.contains("r5 = __rt.read_array({ $b: c.$b, $o: c.$o, $w: 2 }, 2).slice(1);"),
        "non-0-arg .slice(1) must be preserved:\n{printed}"
    );
    assert!(
        printed.contains("r6 = ($t1 = get(), ($t1.$b[$t1.$o] | $t1.$b[$t1.$o + 1] << 8) & 65535);"),
        "seq-wrapped fresh array IIFE must strip .slice() and fold element reads:\n{printed}"
    );
}

#[test]
fn outline_large_switch_arms_respects_min_cases_and_unwind() {
    use rcgjs_object::item::JsName;
    use std::collections::BTreeMap;

    let build_dispatcher = |num_cases: usize| -> Stmt {
        let mut decls: Vec<(String, Option<Expr>)> =
            (0..90).map(|i| (format!("v{i}"), None)).collect();
        decls.push(("ret".to_owned(), None));
        decls.push(("k".to_owned(), None));

        let mut heavy_body: Vec<Stmt> = (0..16)
            .map(|i| {
                jsast::assign_stmt(
                    jsast::AssignTarget::ident(format!("v{i}")),
                    jsast::binary(BinOp::Add, jsast::id("x"), jsast::num(i as f64)),
                )
            })
            .collect();
        let sum = (0..16).fold(jsast::num(0.0), |acc, i| {
            jsast::binary(BinOp::Add, acc, jsast::id(format!("v{i}")))
        });
        heavy_body.push(Stmt::If(
            jsast::binary(BinOp::Lt, sum.clone(), jsast::num(0.0)),
            vec![
                jsast::assign_stmt(jsast::AssignTarget::ident("k"), Expr::Str("err".to_owned())),
                Stmt::Break(None),
            ],
            None,
        ));
        heavy_body.push(jsast::assign_stmt(jsast::AssignTarget::ident("ret"), sum));
        heavy_body.push(Stmt::Break(Some("exit".to_owned())));

        let mut cases = vec![jsast::SwitchCase::single(jsast::num(0.0), heavy_body)];
        for c in 1..num_cases {
            cases.push(jsast::SwitchCase::single(
                jsast::num(c as f64),
                vec![
                    jsast::assign_stmt(jsast::AssignTarget::ident("ret"), jsast::num(c as f64)),
                    Stmt::Break(Some("exit".to_owned())),
                ],
            ));
        }

        Stmt::FunctionDecl {
            name: "big_dispatch".to_owned(),
            params: vec!["tag".to_owned(), "x".to_owned()],
            body: vec![
                jsast::lets(decls),
                Stmt::Labeled(
                    "exit".to_owned(),
                    Box::new(Stmt::Block(vec![
                        Stmt::Switch(jsast::id("tag"), cases),
                        Stmt::Throw(jsast::id("k")),
                    ])),
                ),
                Stmt::Return(Some(jsast::id("ret"))),
            ],
        }
    };

    let mut big = build_dispatcher(6);
    let mut hoisted: BTreeMap<JsName, Expr> = BTreeMap::new();
    outline_large_switch_arms(&mut big, "big_dispatch", &mut hoisted);
    assert_eq!(hoisted.len(), 1, "expected exactly 1 outlined helper");
    let helper_js = jsast::expr_to_string(hoisted.values().next().unwrap());
    let parent_js = jsast::stmt_to_string(&big);
    assert!(
        helper_js.contains("throw k;") && helper_js.contains("return ret;"),
        "expected Mode A unwind throw + return in outlined helper:\n{helper_js}"
    );
    assert!(
        !parent_js.contains("v15") && parent_js.contains("$ol_big_dispatch_0("),
        "expected exclusive locals stripped and call emitted in parent:\n{parent_js}"
    );

    let mut small_switch = build_dispatcher(2);
    let mut hoisted_small: BTreeMap<JsName, Expr> = BTreeMap::new();
    outline_large_switch_arms(&mut small_switch, "big_dispatch", &mut hoisted_small);
    assert!(
        hoisted_small.is_empty(),
        "2-case enum switch must NOT be outlined"
    );
}

#[test]
fn size_first_post_opt_skips_code_expanding_passes_while_keeping_shrinking_folds() {
    let eq_chain = |var: &str, bytes: &[u8]| -> Expr {
        let mut iter = bytes
            .iter()
            .map(|&b| jsast::binary(BinOp::StrictEq, jsast::id(var), Expr::Num(f64::from(b))));
        let first = iter.next().unwrap();
        iter.fold(first, |acc, next| jsast::binary(BinOp::Or, acc, next))
    };

    let mk_decl = || Stmt::FunctionDecl {
        name: "mixed_opts".to_owned(),
        params: vec!["s".to_owned(), "i".to_owned()],
        body: vec![
            jsast::lets(vec![
                ("c".to_owned(), None),
                ("is_delim".to_owned(), None),
                ("fold_me".to_owned(), None),
            ]),
            // Constant fold (should happen in BOTH SizeFirst and SpeedFirst).
            jsast::assign_stmt(
                jsast::AssignTarget::ident("fold_me"),
                jsast::binary(BinOp::Add, Expr::Num(20.0), Expr::Num(22.0)),
            ),
            // Dense ASCII LUT (emitted in SpeedFirst, skipped in SizeFirst).
            jsast::assign_stmt(
                jsast::AssignTarget::ident("c"),
                jsast::method_call(jsast::id("s"), "charCodeAt", vec![jsast::id("i")]),
            ),
            jsast::assign_stmt(
                jsast::AssignTarget::ident("is_delim"),
                eq_chain("c", &[33, 42, 60, 91, 92, 95, 96, 126]),
            ),
            Stmt::Return(Some(jsast::cond(
                jsast::id("is_delim"),
                jsast::id("fold_me"),
                Expr::Num(0.0),
            ))),
        ],
    };

    let empty = HashSet::new();
    let mut size_decl = mk_decl();
    run_speed_post_opts_with_mode(&mut size_decl, PostOptMode::SizeFirst, &empty);
    let size_js = jsast::stmt_to_string(&size_decl);

    let mut speed_decl = mk_decl();
    run_speed_post_opts_with_mode(&mut speed_decl, PostOptMode::SpeedFirst, &empty);
    let speed_js = jsast::stmt_to_string(&speed_decl);

    assert!(
        size_js.contains("42") && !size_js.contains("20 + 22"),
        "SizeFirst must still run constant folding:\n{size_js}"
    );
    assert!(
        !size_js.contains("new Uint8Array("),
        "SizeFirst must NOT emit 128-byte Uint8Array LUTs:\n{size_js}"
    );
    assert!(
        speed_js.contains("new Uint8Array(") && speed_js.contains("42"),
        "SpeedFirst must run both constant folding and dense ASCII LUT lowering:\n{speed_js}"
    );
    assert!(
        size_js.len() < speed_js.len(),
        "SizeFirst output ({} B) must be smaller than SpeedFirst ({} B)",
        size_js.len(),
        speed_js.len()
    );
}

#[test]
fn cleanup_dead_local_assigns_drops_dead_and_propagates_loop_copy() {
    let mut decl = Stmt::FunctionDecl {
        name: "loop_clean".to_owned(),
        params: vec!["arr".to_owned(), "n".to_owned()],
        body: vec![
            jsast::lets(vec![
                ("i".to_owned(), Some(Expr::Num(0.0))),
                ("acc".to_owned(), Some(Expr::Num(0.0))),
                ("dead_tmp".to_owned(), None),
                ("copy_tmp".to_owned(), None),
            ]),
            Stmt::While(
                jsast::binary(BinOp::Lt, jsast::id("i"), jsast::id("n")),
                vec![
                    jsast::assign_stmt(jsast::AssignTarget::ident("dead_tmp"), jsast::id("n")),
                    jsast::assign_stmt(jsast::AssignTarget::ident("copy_tmp"), jsast::id("arr")),
                    jsast::assign_stmt(
                        jsast::AssignTarget::ident("acc"),
                        jsast::binary(
                            BinOp::Add,
                            jsast::id("acc"),
                            jsast::index(jsast::id("copy_tmp"), jsast::id("i")),
                        ),
                    ),
                    jsast::assign_stmt(
                        jsast::AssignTarget::ident("i"),
                        jsast::binary(BinOp::Add, jsast::id("i"), Expr::Num(1.0)),
                    ),
                ],
            ),
            Stmt::Return(Some(jsast::id("acc"))),
        ],
    };
    run_speed_post_opts(&mut decl);
    let printed = jsast::stmt_to_string(&decl);
    assert!(
        !printed.contains("dead_tmp =") && !printed.contains("copy_tmp ="),
        "expected dead write and single-write loop copy eliminated:\n{printed}"
    );
    assert!(
        printed.contains("arr[i]"),
        "expected copied ident substituted into loop read:\n{printed}"
    );
}

#[test]
fn elides_full_length_raw_array_subarray_in_size_and_speed_but_not_probe() {
    let p_id = || jsast::id("c");
    let p_b = || jsast::member(p_id(), mires_jsast::ptr::BUF);
    let p_o = || jsast::member(p_id(), mires_jsast::ptr::OFF);
    let p_w = || jsast::member(p_id(), mires_jsast::ptr::WINDOW);
    let and = |a: Expr, b: Expr| jsast::binary(BinOp::And, a, b);
    let cond = and(
        and(
            and(
                jsast::binary(BinOp::StrictNe, p_id(), jsast::null()),
                jsast::binary(
                    BinOp::StrictEq,
                    jsast::unary(UnOp::TypeOf, p_id()),
                    jsast::string("object"),
                ),
            ),
            jsast::binary(BinOp::StrictNe, p_w(), jsast::undefined()),
        ),
        and(
            and(
                and(
                    jsast::method_call(jsast::id("ArrayBuffer"), "isView", vec![p_b()]),
                    jsast::binary(
                        BinOp::StrictEq,
                        jsast::member(p_b(), "constructor"),
                        jsast::id("Uint8Array"),
                    ),
                ),
                jsast::binary(
                    BinOp::StrictEq,
                    jsast::unary(UnOp::TypeOf, p_o()),
                    jsast::string("number"),
                ),
            ),
            and(
                jsast::binary(BinOp::Ge, p_o(), jsast::num(0.0)),
                jsast::binary(
                    BinOp::Le,
                    jsast::binary(BinOp::Add, p_o(), jsast::num(33026.0)),
                    jsast::member(p_b(), "length"),
                ),
            ),
        ),
    );
    let raw_arr = jsast::cond(
        cond,
        jsast::method_call(
            p_b(),
            "subarray",
            vec![p_o(), jsast::binary(BinOp::Add, p_o(), jsast::num(33026.0))],
        ),
        super::super::ast_util::call_rt(
            jsc_runtime::rt_helper::ShimHelper::ArrayRef,
            vec![p_id(), jsast::num(33026.0), jsast::num(1.0)],
        ),
    );
    let base_decl = Stmt::FunctionDecl {
        name: "dict_ref".to_owned(),
        params: vec!["c".to_owned()],
        body: vec![Stmt::Return(Some(raw_arr))],
    };

    let mut probe = base_decl.clone();
    run_speed_post_opts_with_mode(&mut probe, PostOptMode::Probe, &HashSet::new());
    let probe_js = jsast::stmt_to_string(&probe);
    assert!(
        !probe_js.contains("c.$b.length === 33026 ? c.$b :"),
        "Probe mode must leave raw_array_to_ref size untouched:\n{probe_js}"
    );

    let mut size = base_decl.clone();
    run_speed_post_opts_with_mode(&mut size, PostOptMode::SizeFirst, &HashSet::new());
    let size_js = jsast::stmt_to_string(&size);
    assert!(
        size_js.contains("c.$o === 0 && c.$b.length === 33026 ? c.$b : c.$b.subarray("),
        "SizeFirst must add zero-alloc full-buffer guard:\n{size_js}"
    );

    let mut speed = base_decl;
    run_speed_post_opts_with_mode(&mut speed, PostOptMode::SpeedFirst, &HashSet::new());
    let speed_js = jsast::stmt_to_string(&speed);
    assert!(
        speed_js.contains("c.$o === 0 && c.$b.length === 33026 ? c.$b : c.$b.subarray("),
        "SpeedFirst must add zero-alloc full-buffer guard:\n{speed_js}"
    );

    // Pure nested member chain (`e.b.dict.$b` / `e.b.dict.$o`) must also get the zero-alloc guard.
    let nested_slot = || jsast::member(jsast::member(jsast::id("e"), "b"), "dict");
    let nested_b = || jsast::member(nested_slot(), mires_jsast::ptr::BUF);
    let nested_o = || jsast::member(nested_slot(), mires_jsast::ptr::OFF);
    let nested_cond = jsast::binary(
        BinOp::StrictNe,
        jsast::member(nested_slot(), mires_jsast::ptr::WINDOW),
        jsast::undefined(),
    );
    let nested_arr = jsast::cond(
        nested_cond,
        jsast::method_call(
            nested_b(),
            "subarray",
            vec![
                nested_o(),
                jsast::binary(BinOp::Add, nested_o(), jsast::num(33026.0)),
            ],
        ),
        super::super::ast_util::call_rt(
            jsc_runtime::rt_helper::ShimHelper::ArrayRef,
            vec![nested_slot(), jsast::num(33026.0), jsast::num(1.0)],
        ),
    );
    let mut nested_decl = Stmt::FunctionDecl {
        name: "nested_dict_ref".to_owned(),
        params: vec!["e".to_owned()],
        body: vec![Stmt::Return(Some(nested_arr))],
    };
    run_speed_post_opts_with_mode(&mut nested_decl, PostOptMode::SpeedFirst, &HashSet::new());
    let nested_js = jsast::stmt_to_string(&nested_decl);
    assert!(
        nested_js.contains(
            "e.b.dict.$o === 0 && e.b.dict.$b.length === 33026 ? e.b.dict.$b : e.b.dict.$b.subarray("
        ),
        "SpeedFirst must add zero-alloc full-buffer guard on pure member chains:\n{nested_js}"
    );
}

#[test]
fn inline_unwindow_fast_path_rewrites_non_hoisted_ident_expr_and_split_pairs() {
    use super::super::ast_util::call_rt;
    use jsc_runtime::rt_helper::ShimHelper;

    let mk_unw_idx = |t: &str, arg: Expr, idx: Expr| {
        jsast::index(
            jsast::seq(vec![
                jsast::assign(
                    jsast::AssignTarget::ident(t),
                    call_rt(ShimHelper::Unwindow, vec![arg]),
                ),
                jsast::member(jsast::id(t), mires_jsast::ptr::BUF),
            ]),
            jsast::binary(
                BinOp::Add,
                jsast::member(jsast::id(t), mires_jsast::ptr::OFF),
                idx,
            ),
        )
    };

    let mut decl = Stmt::FunctionDecl {
        name: "unw_fast".to_owned(),
        params: vec!["p".to_owned(), "h".to_owned(), "i".to_owned()],
        body: vec![
            jsast::lets(vec![
                ("t0".to_owned(), None),
                ("t1".to_owned(), None),
                ("t2".to_owned(), None),
                ("t3".to_owned(), None),
                ("a".to_owned(), None),
                ("b".to_owned(), None),
                ("db".to_owned(), None),
                ("doff".to_owned(), None),
                ("esc".to_owned(), None),
            ]),
            // 1. Pure ident arg
            jsast::assign_stmt(
                jsast::AssignTarget::ident("a"),
                mk_unw_idx("t0", jsast::id("p"), jsast::id("i")),
            ),
            // 2. Non-ident field arg (`h.next`)
            jsast::assign_stmt(
                jsast::AssignTarget::ident("b"),
                mk_unw_idx("t1", jsast::member(jsast::id("h"), "next"), jsast::id("i")),
            ),
            // 3. Split pair assignments (`db = (t2 = __rt.unwindow(p), t2.$b); doff = t2.$o + i;`)
            jsast::assign_stmt(
                jsast::AssignTarget::ident("db"),
                jsast::seq(vec![
                    jsast::assign(
                        jsast::AssignTarget::ident("t2"),
                        call_rt(ShimHelper::Unwindow, vec![jsast::id("p")]),
                    ),
                    jsast::member(jsast::id("t2"), mires_jsast::ptr::BUF),
                ]),
            ),
            jsast::assign_stmt(
                jsast::AssignTarget::ident("doff"),
                jsast::binary(
                    BinOp::Add,
                    jsast::member(jsast::id("t2"), mires_jsast::ptr::OFF),
                    jsast::id("i"),
                ),
            ),
            // 4. Negative: `t3` escapes (3 reads), must NOT be rewritten
            jsast::assign_stmt(
                jsast::AssignTarget::ident("esc"),
                mk_unw_idx("t3", jsast::id("p"), jsast::id("i")),
            ),
            Stmt::Return(Some(jsast::array(vec![
                jsast::id("a"),
                jsast::id("b"),
                jsast::id("db"),
                jsast::id("doff"),
                jsast::id("esc"),
                jsast::id("t3"),
            ]))),
        ],
    };
    run_speed_post_opts(&mut decl);
    let printed = jsast::stmt_to_string(&decl);
    assert!(
        printed.contains(
            "t0 = p !== null && typeof p === \"object\" && p.$w !== undefined ? p : __rt.unwindow(p)"
        ),
        "expected pure-ident unwindow fast path:\n{printed}"
    );
    assert!(
        printed.contains(
            "t1 = h.next, t1 = t1 !== null && typeof t1 === \"object\" && t1.$w !== undefined ? t1 : __rt.unwindow(t1)"
        ),
        "expected field-expr unwindow fast path:\n{printed}"
    );
    assert!(
        printed.contains(
            "t2 = p !== null && typeof p === \"object\" && p.$w !== undefined ? p : __rt.unwindow(p)"
        ),
        "expected split-pair unwindow fast path:\n{printed}"
    );
    assert!(
        printed.contains("t3 = __rt.unwindow(p), t3.$b"),
        "escaping temp t3 (>2 reads) must NOT be rewritten:\n{printed}"
    );
}

#[test]
fn coalesce_policy_size_merges_cross_bucket_small_fns_and_prunes_single_dead_let() {
    use super::super::verify_ast::{verify_decl, VerifyConfig};

    // 1. Small function (< 221 locals) with disjoint Bool, Number, String, and Object locals
    //    plus an unused uninitialized `let` and a live `$__mires_i64_hi` scratch read.
    let mk_small = || Stmt::FunctionDecl {
        name: "small_mixed".to_owned(),
        params: vec!["a".to_owned(), "b".to_owned()],
        body: vec![
            jsast::lets(vec![
                ("flag".to_owned(), None),
                ("num".to_owned(), None),
                ("tag".to_owned(), None),
                ("obj".to_owned(), None),
                ("dead_tmp".to_owned(), None),
                ("lo".to_owned(), None),
                ("hi".to_owned(), None),
            ]),
            // Phase 1: Bool local
            jsast::assign_stmt(
                jsast::AssignTarget::ident("flag"),
                jsast::binary(BinOp::StrictEq, jsast::id("a"), Expr::Num(0.0)),
            ),
            Stmt::If(
                jsast::id("flag"),
                vec![Stmt::Return(Some(Expr::Num(1.0)))],
                None,
            ),
            // Phase 2: Number local (disjoint from `flag`)
            jsast::assign_stmt(
                jsast::AssignTarget::ident("num"),
                jsast::binary(BinOp::Sub, jsast::id("a"), jsast::id("b")),
            ),
            Stmt::ExprStmt(jsast::call(jsast::id("sink"), vec![jsast::id("num")])),
            // Phase 3: String local (disjoint from `flag`, `num`)
            jsast::assign_stmt(
                jsast::AssignTarget::ident("tag"),
                Expr::Str("done".to_owned()),
            ),
            Stmt::ExprStmt(jsast::call(jsast::id("sink"), vec![jsast::id("tag")])),
            // Phase 4: Object local (disjoint from all prior)
            jsast::assign_stmt(
                jsast::AssignTarget::ident("obj"),
                jsast::object(vec![("v".to_owned(), jsast::id("b"))]),
            ),
            Stmt::ExprStmt(jsast::call(jsast::id("sink"), vec![jsast::id("obj")])),
            // Phase 5: Overlapping pair capturing i64 helper + scratch global
            jsast::assign_stmt(
                jsast::AssignTarget::ident("lo"),
                jsast::call(
                    jsast::id(super::super::i64_pair::HELPER_UDIV),
                    vec![
                        jsast::id("a"),
                        Expr::Num(0.0),
                        jsast::id("b"),
                        Expr::Num(0.0),
                    ],
                ),
            ),
            jsast::assign_stmt(
                jsast::AssignTarget::ident("hi"),
                jsast::id(super::super::i64_pair::HELPER_HI),
            ),
            Stmt::Return(Some(jsast::binary(
                BinOp::BitXor,
                jsast::id("lo"),
                jsast::id("hi"),
            ))),
        ],
    };

    let count_leading_lets = |decl: &Stmt| -> usize {
        let Stmt::FunctionDecl { body, .. } = decl else {
            panic!("expected FunctionDecl");
        };
        match body.first() {
            Some(Stmt::Lets(decls)) => decls.len(),
            Some(Stmt::Let(_, None)) => 1,
            _ => 0,
        }
    };

    // Speed mode must NOT touch small non-recursive functions.
    let mut speed_decl = mk_small();
    assert!(
        !coalesce_disjoint_locals_decl(
            &mut speed_decl,
            CoalescePolicy::Speed {
                is_recursive: false
            }
        ),
        "Speed policy must skip small functions (< 400 locals)"
    );
    assert_eq!(count_leading_lets(&speed_decl), 7);

    // Size mode coalesces across Bool/Number/String/Object buckets into 2 slots (`lo` & `hi`
    // overlap; the 4 disjoint phases share those 2 slots) and strips `dead_tmp`.
    let mut size_decl = mk_small();
    assert!(
        coalesce_disjoint_locals_decl(&mut size_decl, CoalescePolicy::Size),
        "Size policy must coalesce small functions"
    );
    let size_lets = count_leading_lets(&size_decl);
    let size_js = jsast::stmt_to_string(&size_decl);
    assert_eq!(
        size_lets, 2,
        "expected 7 locals (4 disjoint cross-bucket + 2 overlapping + 1 dead) to coalesce to 2 slots (got {size_lets}):\n{size_js}"
    );
    assert!(
        !size_js.contains("dead_tmp"),
        "Size policy must prune dead uninitialized `let`: {size_js}"
    );
    verify_decl(&size_decl, &VerifyConfig::default())
        .expect("Size-coalesced function must satisfy verify_ast invariants");

    // 2. Speed mode on a large (>= 221) recursive function still preserves ValueBucket separation,
    //    while Size mode merges across ValueBuckets into a single slot.
    let mk_two_bucket_rec = || {
        let mut decls = Vec::new();
        let mut stmts = Vec::new();
        for i in 0..115 {
            let b_name = format!("b{i}");
            let n_name = format!("n{i}");
            decls.push((b_name.clone(), None));
            decls.push((n_name.clone(), None));
            stmts.push(jsast::assign_stmt(
                jsast::AssignTarget::ident(b_name.as_str()),
                jsast::binary(BinOp::StrictEq, jsast::id("p"), jsast::num(i as f64)),
            ));
            stmts.push(jsast::expr_stmt(jsast::call(
                jsast::id("use_b"),
                vec![jsast::id(b_name.as_str())],
            )));
            stmts.push(jsast::assign_stmt(
                jsast::AssignTarget::ident(n_name.as_str()),
                jsast::binary(BinOp::Sub, jsast::id("p"), jsast::num(i as f64)),
            ));
            stmts.push(jsast::expr_stmt(jsast::call(
                jsast::id("use_n"),
                vec![jsast::id(n_name.as_str())],
            )));
        }
        let mut body = vec![Stmt::Lets(decls)];
        body.extend(stmts);
        Stmt::FunctionDecl {
            name: "two_buckets".to_owned(),
            params: vec!["p".to_owned()],
            body,
        }
    };
    let mut speed_buckets = mk_two_bucket_rec();
    assert!(coalesce_disjoint_locals_decl(
        &mut speed_buckets,
        CoalescePolicy::Speed { is_recursive: true }
    ));
    assert_eq!(
        count_leading_lets(&speed_buckets),
        2,
        "Speed policy must keep Bool and Number ValueBuckets separate (2 slots)"
    );
    let mut size_buckets = mk_two_bucket_rec();
    assert!(coalesce_disjoint_locals_decl(
        &mut size_buckets,
        CoalescePolicy::Size
    ));
    assert_eq!(
        count_leading_lets(&size_buckets),
        1,
        "Size policy must coalesce disjoint Bool and Number locals into 1 slot"
    );

    // 3. Single dead uninitialized `let` (1 local total) is pruned under Size, untouched under Speed.
    let mk_single_dead = || Stmt::FunctionDecl {
        name: "single_dead".to_owned(),
        params: vec!["x".to_owned()],
        body: vec![
            Stmt::Let("unused_slot".to_owned(), None),
            Stmt::Return(Some(jsast::id("x"))),
        ],
    };
    let mut speed_single = mk_single_dead();
    assert!(!coalesce_disjoint_locals_decl(
        &mut speed_single,
        CoalescePolicy::Speed {
            is_recursive: false
        }
    ));
    assert_eq!(count_leading_lets(&speed_single), 1);

    let mut size_single = mk_single_dead();
    assert!(coalesce_disjoint_locals_decl(
        &mut size_single,
        CoalescePolicy::Size
    ));
    assert_eq!(
        count_leading_lets(&size_single),
        0,
        "Size policy must prune even a single dead uninitialized `let`"
    );
    verify_decl(&size_single, &VerifyConfig::default())
        .expect("pruned single-dead function must satisfy verify_ast invariants");
}

#[test]
fn strips_redundant_else_after_terminating_then_and_guards_scope_and_labels() {
    use super::super::verify_ast::{verify_decl, VerifyConfig};

    // 1. Positive: `if (c) { return 1; } else { x = 2; }`, nested `else if` chains,
    //    `throw`/`break`/`continue`, and exhaustive terminating `switch` inside `then`.
    let mut pos = Stmt::FunctionDecl {
        name: "flatten_dead_branches".to_owned(),
        params: vec!["a".to_owned(), "b".to_owned(), "k".to_owned()],
        body: vec![
            jsast::lets(vec![("x".to_owned(), Some(Expr::Num(0.0)))]),
            // Nested else-if chain where each arm returns or throws.
            Stmt::If(
                jsast::id("a"),
                vec![Stmt::Return(Some(Expr::Num(1.0)))],
                Some(vec![Stmt::If(
                    jsast::id("b"),
                    vec![Stmt::Throw(Expr::Str("bad".to_owned()))],
                    Some(vec![jsast::assign_stmt(
                        jsast::AssignTarget::ident("x"),
                        Expr::Num(2.0),
                    )]),
                )]),
            ),
            // Loop with terminating `break` and `continue` followed by `else`.
            Stmt::While(
                jsast::binary(BinOp::Lt, jsast::id("x"), Expr::Num(10.0)),
                vec![Stmt::If(
                    jsast::binary(BinOp::StrictEq, jsast::id("x"), Expr::Num(5.0)),
                    vec![Stmt::Break(None)],
                    Some(vec![Stmt::If(
                        jsast::binary(BinOp::StrictEq, jsast::id("x"), Expr::Num(3.0)),
                        vec![
                            jsast::assign_stmt(
                                jsast::AssignTarget::ident("x"),
                                jsast::binary(BinOp::Add, jsast::id("x"), Expr::Num(2.0)),
                            ),
                            Stmt::Continue(None),
                        ],
                        Some(vec![jsast::assign_stmt(
                            jsast::AssignTarget::ident("x"),
                            jsast::binary(BinOp::Add, jsast::id("x"), Expr::Num(1.0)),
                        )]),
                    )]),
                )],
            ),
            // Exhaustive terminating `switch` inside `then` (no unlabeled `break;`, has `default:`).
            Stmt::If(
                jsast::binary(BinOp::Gt, jsast::id("k"), Expr::Num(0.0)),
                vec![Stmt::Switch(
                    jsast::id("k"),
                    vec![
                        jsast::SwitchCase::single(
                            Expr::Num(1.0),
                            vec![Stmt::Return(Some(Expr::Num(10.0)))],
                        ),
                        jsast::SwitchCase::default(vec![Stmt::Return(Some(Expr::Num(20.0)))]),
                    ],
                )],
                Some(vec![jsast::assign_stmt(
                    jsast::AssignTarget::ident("x"),
                    jsast::binary(BinOp::Add, jsast::id("x"), Expr::Num(100.0)),
                )]),
            ),
            Stmt::Return(Some(jsast::id("x"))),
        ],
    };
    run_speed_post_opts(&mut pos);
    let pos_js = jsast::stmt_to_string(&pos);
    assert!(
        !pos_js.contains("else"),
        "expected every redundant else after terminating then to be stripped:\n{pos_js}"
    );
    assert!(
        pos_js.contains("x = 2;")
            && pos_js.contains("x = x + 1;")
            && pos_js.contains("x = x + 100;"),
        "expected unwrapped else bodies preserved in order:\n{pos_js}"
    );
    verify_decl(&pos, &VerifyConfig::default())
        .expect("unwrapped else AST must satisfy verify_ast invariants");

    // 2. Negative A: `else` containing top-level `let`/`const`/`function` MUST NOT unwrap
    //    (would collide with enclosing scope / widen TDZ!).
    let mut lex_guard = Stmt::FunctionDecl {
        name: "lex_scope".to_owned(),
        params: vec!["c".to_owned(), "d".to_owned()],
        body: vec![
            Stmt::Let("v".to_owned(), Some(Expr::Num(0.0))),
            Stmt::If(
                jsast::id("c"),
                vec![Stmt::Return(Some(Expr::Num(1.0)))],
                Some(vec![
                    Stmt::Let("v".to_owned(), Some(Expr::Num(2.0))),
                    Stmt::Return(Some(jsast::id("v"))),
                ]),
            ),
            Stmt::If(
                jsast::id("d"),
                vec![Stmt::Return(Some(Expr::Num(3.0)))],
                Some(vec![
                    Stmt::Const("k".to_owned(), Expr::Num(4.0)),
                    Stmt::Return(Some(jsast::id("k"))),
                ]),
            ),
            Stmt::Return(Some(jsast::id("v"))),
        ],
    };
    run_speed_post_opts(&mut lex_guard);
    let lex_js = jsast::stmt_to_string(&lex_guard);
    assert_eq!(
        lex_js.matches("else").count(),
        2,
        "else blocks declaring let/const must NOT be unwrapped into parent scope:\n{lex_js}"
    );
    verify_decl(&lex_guard, &VerifyConfig::default())
        .expect("guarded lexical scope AST must satisfy verify_ast invariants");

    // 3. Negative B: `L: if (c) { break L; } else { x = 2; }` MUST NOT unwrap the labeled `If`
    //    itself, AND `then` with `L: { if (a) break L; return 1; }` or non-exhaustive `switch`
    //    MUST NOT be treated as unconditionally terminating!
    let mut label_and_switch_guard = Stmt::FunctionDecl {
        name: "guards".to_owned(),
        params: vec!["c".to_owned(), "a".to_owned(), "k".to_owned()],
        body: vec![
            jsast::lets(vec![("x".to_owned(), Some(Expr::Num(0.0)))]),
            // Labeled `If` directly under `Stmt::Labeled`: must keep `else`.
            Stmt::Labeled(
                "L0".to_owned(),
                Box::new(Stmt::If(
                    jsast::id("c"),
                    vec![Stmt::Break(Some("L0".to_owned()))],
                    Some(vec![jsast::assign_stmt(
                        jsast::AssignTarget::ident("x"),
                        Expr::Num(1.0),
                    )]),
                )),
            ),
            // `then` has `L1: { if (a) break L1; return 2; }` -> CAN fall through via `break L1;`!
            Stmt::If(
                jsast::id("c"),
                vec![Stmt::Labeled(
                    "L1".to_owned(),
                    Box::new(Stmt::Block(vec![
                        Stmt::If(
                            jsast::id("a"),
                            vec![Stmt::Break(Some("L1".to_owned()))],
                            None,
                        ),
                        Stmt::Return(Some(Expr::Num(2.0))),
                    ])),
                )],
                Some(vec![jsast::assign_stmt(
                    jsast::AssignTarget::ident("x"),
                    Expr::Num(3.0),
                )]),
            ),
            // `then` has `switch` with an unlabeled `break;` -> CAN fall through!
            Stmt::If(
                jsast::id("a"),
                vec![Stmt::Switch(
                    jsast::id("k"),
                    vec![
                        jsast::SwitchCase::single(Expr::Num(1.0), vec![Stmt::Break(None)]),
                        jsast::SwitchCase::default(vec![Stmt::Return(Some(Expr::Num(4.0)))]),
                    ],
                )],
                Some(vec![jsast::assign_stmt(
                    jsast::AssignTarget::ident("x"),
                    Expr::Num(5.0),
                )]),
            ),
            // `then` has `switch` without `default:` -> CAN fall through!
            Stmt::If(
                jsast::id("a"),
                vec![Stmt::Switch(
                    jsast::id("k"),
                    vec![jsast::SwitchCase::single(
                        Expr::Num(1.0),
                        vec![Stmt::Return(Some(Expr::Num(6.0)))],
                    )],
                )],
                Some(vec![jsast::assign_stmt(
                    jsast::AssignTarget::ident("x"),
                    Expr::Num(7.0),
                )]),
            ),
            Stmt::Return(Some(jsast::id("x"))),
        ],
    };
    run_speed_post_opts(&mut label_and_switch_guard);
    let guard_js = jsast::stmt_to_string(&label_and_switch_guard);
    assert_eq!(
        guard_js.matches("else").count(),
        4,
        "labeled-if, break-out labeled block, breaking switch, and non-exhaustive switch must keep else:\n{guard_js}"
    );
    verify_decl(&label_and_switch_guard, &VerifyConfig::default())
        .expect("guarded label/switch AST must satisfy verify_ast invariants");
}
