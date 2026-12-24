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
                ("idx_unk".to_owned(), None),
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
            // `arr[0 + (i >>> 0)]` -> `arr[i >>> 0]`; `arr[0 + i]` stays un-folded (unproven ident).
            jsast::assign_stmt(
                jsast::AssignTarget::ident("idx"),
                jsast::index(
                    jsast::id("arr"),
                    Expr::Binary(
                        BinOp::Add,
                        Box::new(Expr::Num(0.0)),
                        Box::new(ushr0(jsast::id("i"))),
                    ),
                ),
            ),
            jsast::assign_stmt(
                jsast::AssignTarget::ident("idx_unk"),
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
                jsast::id("idx_unk"),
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
        printed.contains("idx = arr[i >>> 0];"),
        "expected arr[0 + (i >>> 0)] folded to arr[i >>> 0]: {printed}"
    );
    assert!(
        printed.contains("idx_unk = arr[0 + i];"),
        "arr[0 + arbitrary ident] must NOT fold: {printed}"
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
    assert!(
        non_rec_count <= 2,
        "expected 230 disjoint locals (>= 64) in non-recursive Speed fn to coalesce to <= 2 slots (got {non_rec_count})"
    );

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
    use mires_jsast::ptr::{self, PtrProp};
    use mires_runtime::rt_helper::ShimHelper;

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
    use mires_object::item::JsName;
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
    run_speed_post_opts_with_mode(&mut size_decl, PostOptMode::SizeFirst, &empty, None);
    let size_js = jsast::stmt_to_string(&size_decl);

    let mut speed_decl = mk_decl();
    run_speed_post_opts_with_mode(&mut speed_decl, PostOptMode::SpeedFirst, &empty, None);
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
            mires_runtime::rt_helper::ShimHelper::ArrayRef,
            vec![p_id(), jsast::num(33026.0), jsast::num(1.0)],
        ),
    );
    let base_decl = Stmt::FunctionDecl {
        name: "dict_ref".to_owned(),
        params: vec!["c".to_owned()],
        body: vec![Stmt::Return(Some(raw_arr))],
    };

    let mut size = base_decl.clone();
    run_speed_post_opts_with_mode(&mut size, PostOptMode::SizeFirst, &HashSet::new(), None);
    let size_js = jsast::stmt_to_string(&size);
    assert!(
        size_js.contains("c.$o === 0 && c.$b.length === 33026 ? c.$b : c.$b.subarray("),
        "SizeFirst must add zero-alloc full-buffer guard:\n{size_js}"
    );

    let mut speed = base_decl;
    run_speed_post_opts_with_mode(&mut speed, PostOptMode::SpeedFirst, &HashSet::new(), None);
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
            mires_runtime::rt_helper::ShimHelper::ArrayRef,
            vec![nested_slot(), jsast::num(33026.0), jsast::num(1.0)],
        ),
    );
    let mut nested_decl = Stmt::FunctionDecl {
        name: "nested_dict_ref".to_owned(),
        params: vec!["e".to_owned()],
        body: vec![Stmt::Return(Some(nested_arr))],
    };
    run_speed_post_opts_with_mode(
        &mut nested_decl,
        PostOptMode::SpeedFirst,
        &HashSet::new(),
        None,
    );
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
    use mires_runtime::rt_helper::ShimHelper;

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

    // Speed mode prunes dead uninitialized `let`s (`dead_tmp`: 7 -> 6) even in small functions,
    // without coalescing the 6 live locals (< 64 threshold).
    let mut speed_decl = mk_small();
    assert!(
        coalesce_disjoint_locals_decl(
            &mut speed_decl,
            CoalescePolicy::Speed {
                is_recursive: false
            }
        ),
        "Speed policy must prune dead uninitialized `let`s even in small functions"
    );
    assert_eq!(
        count_leading_lets(&speed_decl),
        6,
        "Speed policy must prune only dead_tmp and leave all 6 live locals (< 64) untouched"
    );
    assert!(
        !jsast::stmt_to_string(&speed_decl).contains("dead_tmp"),
        "Speed policy must prune dead_tmp"
    );
    assert!(
        !coalesce_disjoint_locals_decl(
            &mut speed_decl,
            CoalescePolicy::Speed {
                is_recursive: false
            }
        ),
        "second Speed pass on 6 live locals (< 64) with zero dead lets must be a no-op"
    );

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

    // 3. Single dead uninitialized `let` (1 local total) is pruned under BOTH Speed and Size.
    let mk_single_dead = || Stmt::FunctionDecl {
        name: "single_dead".to_owned(),
        params: vec!["x".to_owned()],
        body: vec![
            Stmt::Let("unused_slot".to_owned(), None),
            Stmt::Return(Some(jsast::id("x"))),
        ],
    };
    let mut speed_single = mk_single_dead();
    assert!(
        coalesce_disjoint_locals_decl(
            &mut speed_single,
            CoalescePolicy::Speed {
                is_recursive: false
            }
        ),
        "Speed policy must prune a single dead uninitialized `let`"
    );
    assert_eq!(count_leading_lets(&speed_single), 0);
    verify_decl(&speed_single, &VerifyConfig::default())
        .expect("Speed-pruned single-dead function must satisfy verify_ast invariants");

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

    // 4. Speed policy boundary at 64 locals: 63 live locals stay uncoalesced, while 64 live
    //    locals across 2 ValueBuckets (32 Bool + 32 Number) coalesce to 2 slots without merging
    //    distinct ValueBuckets.
    let mk_k_two_buckets = |pairs: usize, extra_num: bool| {
        let mut decls = Vec::new();
        let mut stmts = Vec::new();
        for i in 0..pairs {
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
        if extra_num {
            decls.push(("extra".to_owned(), None));
            stmts.push(jsast::assign_stmt(
                jsast::AssignTarget::ident("extra"),
                jsast::binary(BinOp::Sub, jsast::id("p"), jsast::num(99.0)),
            ));
            stmts.push(jsast::expr_stmt(jsast::call(
                jsast::id("use_n"),
                vec![jsast::id("extra")],
            )));
        }
        let mut body = vec![Stmt::Lets(decls)];
        body.extend(stmts);
        Stmt::FunctionDecl {
            name: "threshold_64".to_owned(),
            params: vec!["p".to_owned()],
            body,
        }
    };
    let mut below_64 = mk_k_two_buckets(31, true); // 63 live locals
    assert!(
        !coalesce_disjoint_locals_decl(
            &mut below_64,
            CoalescePolicy::Speed {
                is_recursive: false
            }
        ),
        "Speed policy must not coalesce 63 live locals (< 64)"
    );
    assert_eq!(count_leading_lets(&below_64), 63);

    let mut at_64 = mk_k_two_buckets(32, false); // 64 live locals: 32 Bool + 32 Number
    assert!(
        coalesce_disjoint_locals_decl(
            &mut at_64,
            CoalescePolicy::Speed {
                is_recursive: false
            }
        ),
        "Speed policy must coalesce >= 64 live locals"
    );
    assert_eq!(
        count_leading_lets(&at_64),
        2,
        "Speed policy must coalesce 32 Bool + 32 Number into 2 slots, never merging across ValueBuckets"
    );
    verify_decl(&at_64, &VerifyConfig::default())
        .expect("Speed-coalesced 64-local function must satisfy verify_ast invariants");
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

#[test]
fn post_opt_elides_dead_source_slices_simplifies_u32_store_ushr_and_folds_zero_offsets() {
    use super::super::verify_ast::{verify_decl, VerifyConfig};

    let ushr0 = |e: Expr| jsast::binary(BinOp::UShr, e, Expr::Num(0.0));

    // 1. Dead-source `.slice()` elision + `Uint32Array` store `>>> 0` fold + constant-0 offset
    //    folding (`q = 0` used 10 times in `r[q + 1]..r[q + 10]` + `let q2 = 0` top-level).
    let mut body = vec![
        jsast::lets(vec![
            ("x".to_owned(), None),
            ("y".to_owned(), None),
            ("q".to_owned(), None),
            ("q2".to_owned(), Some(Expr::Num(0.0))),
            ("acc".to_owned(), Some(Expr::Num(0.0))),
        ]),
        jsast::assign_stmt(
            jsast::AssignTarget::ident("x"),
            jsast::new(jsast::id("Uint32Array"), vec![Expr::Num(16.0)]),
        ),
        jsast::assign_stmt(jsast::AssignTarget::ident("q"), Expr::Num(0.0)),
        // `x[q + 0] = (a ^ b) >>> 0;` -> `x[0] = a ^ b;`
        jsast::assign_stmt(
            jsast::AssignTarget::index(
                jsast::id("x"),
                jsast::binary(BinOp::Add, jsast::id("q"), Expr::Num(0.0)),
            ),
            ushr0(jsast::binary(BinOp::BitXor, jsast::id("a"), jsast::id("b"))),
        ),
        // `x[q2 + 1] = (a + b) >>> 0;` -> `x[1] = (a + b) | 0;`
        jsast::assign_stmt(
            jsast::AssignTarget::index(
                jsast::id("x"),
                jsast::binary(BinOp::Add, jsast::id("q2"), Expr::Num(1.0)),
            ),
            ushr0(jsast::binary(BinOp::Add, jsast::id("a"), jsast::id("b"))),
        ),
        // `x[2] = a >>> 0;` -> `x[2] = a;`
        jsast::assign_stmt(
            jsast::AssignTarget::index(jsast::id("x"), Expr::Num(2.0)),
            ushr0(jsast::id("a")),
        ),
    ];
    // 10 reads of `q` (> old threshold 6) in `r[q + k]`.
    for k in 1..=10 {
        body.push(jsast::assign_stmt(
            jsast::AssignTarget::ident("acc"),
            jsast::binary(
                BinOp::Add,
                jsast::id("acc"),
                jsast::index(
                    jsast::id("r"),
                    jsast::binary(BinOp::Add, jsast::id("q"), Expr::Num(k as f64)),
                ),
            ),
        ));
    }
    body.push(jsast::assign_stmt(
        jsast::AssignTarget::ident("y"),
        jsast::method_call(jsast::id("x"), "slice", Vec::new()),
    ));
    body.push(Stmt::Return(Some(jsast::array(vec![
        jsast::id("y"),
        jsast::id("acc"),
    ]))));

    let mut pos = Stmt::FunctionDecl {
        name: "peepholes".to_owned(),
        params: vec!["a".to_owned(), "b".to_owned(), "r".to_owned()],
        body,
    };
    run_speed_post_opts(&mut pos);
    let printed = jsast::stmt_to_string(&pos);
    assert!(
        !printed.contains(".slice()"),
        "expected dead-source x.slice() elided to x:\n{printed}"
    );
    assert!(
        printed.contains("y = x;"),
        "expected y = x after dead-source .slice() elision:\n{printed}"
    );
    assert!(
        printed.contains("x[0] = a ^ b;"),
        "expected i32 expr >>> 0 stripped on Uint32Array store:\n{printed}"
    );
    assert!(
        printed.contains("x[1] = a + b | 0;"),
        "expected (a + b) >>> 0 simplified to a + b | 0 on Uint32Array store:\n{printed}"
    );
    assert!(
        printed.contains("x[2] = a;"),
        "expected ident >>> 0 stripped on Uint32Array store:\n{printed}"
    );
    assert!(
        !printed.contains("q + ") && !printed.contains("q2 + ") && printed.contains("r[10]"),
        "expected q = 0 and let q2 = 0 offset additions folded:\n{printed}"
    );
    verify_decl(&pos, &VerifyConfig::default())
        .expect("peepholed function must satisfy verify_ast invariants");

    // 2. Negative soundness cases:
    //    - `live_x` read after `live_x.slice()` -> MUST keep `.slice()`.
    //    - `esc_x` passed to `observe(esc_x)` -> MUST keep `.slice()`.
    //    - `buf_view = new Uint32Array(ab)` (ArrayBuffer param, not numeric length) -> MUST keep `.slice()`.
    //    - `obs_res = (u[0] = (a + b) >>> 0)` (observed assignment value) -> MUST keep `>>> 0`.
    //    - `clamped = new Uint8ClampedArray(4); clamped[0] = (a - b) >>> 0` -> MUST keep `>>> 0`.
    //    - `flt = new Float64Array(4); flt[0] = (a + b) >>> 0` -> MUST keep `>>> 0`.
    //    - `p[0] = (a + b) >>> 0` (unknown parameter `p`) -> MUST keep `>>> 0`.
    let mut neg = Stmt::FunctionDecl {
        name: "peephole_guards".to_owned(),
        params: vec![
            "a".to_owned(),
            "b".to_owned(),
            "ab".to_owned(),
            "p".to_owned(),
        ],
        body: vec![
            jsast::lets(vec![
                ("live_x".to_owned(), None),
                ("live_y".to_owned(), None),
                ("esc_x".to_owned(), None),
                ("esc_y".to_owned(), None),
                ("buf_view".to_owned(), None),
                ("buf_copy".to_owned(), None),
                ("u".to_owned(), None),
                ("obs_res".to_owned(), None),
                ("clamped".to_owned(), None),
                ("flt".to_owned(), None),
            ]),
            jsast::assign_stmt(
                jsast::AssignTarget::ident("live_x"),
                jsast::new(jsast::id("Uint32Array"), vec![Expr::Num(4.0)]),
            ),
            jsast::assign_stmt(
                jsast::AssignTarget::ident("live_y"),
                jsast::method_call(jsast::id("live_x"), "slice", Vec::new()),
            ),
            jsast::assign_stmt(
                jsast::AssignTarget::index(jsast::id("live_x"), Expr::Num(0.0)),
                Expr::Num(7.0),
            ),
            jsast::assign_stmt(
                jsast::AssignTarget::ident("esc_x"),
                jsast::new(jsast::id("Uint32Array"), vec![Expr::Num(4.0)]),
            ),
            Stmt::ExprStmt(jsast::call(jsast::id("observe"), vec![jsast::id("esc_x")])),
            jsast::assign_stmt(
                jsast::AssignTarget::ident("esc_y"),
                jsast::method_call(jsast::id("esc_x"), "slice", Vec::new()),
            ),
            jsast::assign_stmt(
                jsast::AssignTarget::ident("buf_view"),
                jsast::new(jsast::id("Uint32Array"), vec![jsast::id("ab")]),
            ),
            jsast::assign_stmt(
                jsast::AssignTarget::ident("buf_copy"),
                jsast::method_call(jsast::id("buf_view"), "slice", Vec::new()),
            ),
            jsast::assign_stmt(
                jsast::AssignTarget::ident("u"),
                jsast::new(jsast::id("Uint32Array"), vec![Expr::Num(4.0)]),
            ),
            jsast::assign_stmt(
                jsast::AssignTarget::ident("obs_res"),
                jsast::assign(
                    jsast::AssignTarget::index(jsast::id("u"), Expr::Num(0.0)),
                    ushr0(jsast::binary(BinOp::Add, jsast::id("a"), jsast::id("b"))),
                ),
            ),
            jsast::assign_stmt(
                jsast::AssignTarget::ident("clamped"),
                jsast::new(jsast::id("Uint8ClampedArray"), vec![Expr::Num(4.0)]),
            ),
            jsast::assign_stmt(
                jsast::AssignTarget::index(jsast::id("clamped"), Expr::Num(0.0)),
                ushr0(jsast::binary(BinOp::Sub, jsast::id("a"), jsast::id("b"))),
            ),
            jsast::assign_stmt(
                jsast::AssignTarget::ident("flt"),
                jsast::new(jsast::id("Float64Array"), vec![Expr::Num(4.0)]),
            ),
            jsast::assign_stmt(
                jsast::AssignTarget::index(jsast::id("flt"), Expr::Num(0.0)),
                ushr0(jsast::binary(BinOp::Add, jsast::id("a"), jsast::id("b"))),
            ),
            jsast::assign_stmt(
                jsast::AssignTarget::index(jsast::id("p"), Expr::Num(0.0)),
                ushr0(jsast::binary(BinOp::Add, jsast::id("a"), jsast::id("b"))),
            ),
            Stmt::Return(Some(jsast::array(vec![
                jsast::id("live_y"),
                jsast::id("esc_y"),
                jsast::id("buf_copy"),
                jsast::id("obs_res"),
                jsast::id("clamped"),
                jsast::id("flt"),
            ]))),
        ],
    };
    run_speed_post_opts(&mut neg);
    let neg_js = jsast::stmt_to_string(&neg);
    assert_eq!(
        neg_js.matches(".slice()").count(),
        3,
        "live, escaped, and ArrayBuffer-backed .slice() must all be preserved:\n{neg_js}"
    );
    assert_eq!(
        neg_js.matches(">>> 0").count(),
        4,
        "observed assign, Uint8ClampedArray, Float64Array, and unknown param must all preserve >>> 0:\n{neg_js}"
    );
    verify_decl(&neg, &VerifyConfig::default())
        .expect("guarded negative peepholes must satisfy verify_ast invariants");
}

#[test]
fn straight_line_outliner_uses_shortened_sizes_and_pre_coalesces_disjoint_locals() {
    use super::super::verify_ast::{verify_decl, VerifyConfig};
    use mires_object::item::JsName;
    use std::collections::{BTreeMap, BTreeSet};

    let verify_all = |decl: &Stmt, hoisted: &BTreeMap<JsName, Expr>| {
        let known_globals: BTreeSet<&str> = hoisted.keys().map(JsName::as_str).collect();
        let cfg = VerifyConfig {
            known_globals,
            ..Default::default()
        };
        verify_decl(decl, &cfg).expect("outlined parent must satisfy verify_ast");
        for (name, expr) in hoisted {
            verify_decl(&jsast::const_(name.as_str(), expr.clone()), &cfg)
                .expect("outlined helper must satisfy verify_ast");
        }
    };

    // 1. Medium function (~18 KB shortened, but > 35 KB with 12-char SSA local names):
    //    must stay completely unsplit and unmutated!
    let mk_long_name_kernel = |rounds: usize| -> Stmt {
        let mut body: Vec<Stmt> = vec![
            jsast::lets(vec![
                ("_v1000_state0".to_owned(), None),
                ("_v1001_state1".to_owned(), None),
                ("_v1002_state2".to_owned(), None),
                ("_v1003_state3".to_owned(), None),
            ]),
            jsast::assign_stmt(
                jsast::AssignTarget::ident("_v1000_state0"),
                jsast::binary(BinOp::BitOr, jsast::id("_p0_seed_val"), Expr::Num(0.0)),
            ),
            jsast::assign_stmt(
                jsast::AssignTarget::ident("_v1001_state1"),
                jsast::binary(
                    BinOp::BitXor,
                    jsast::id("_v1000_state0"),
                    Expr::Num(0x1357_9bdf as f64),
                ),
            ),
            jsast::assign_stmt(
                jsast::AssignTarget::ident("_v1002_state2"),
                jsast::binary(BinOp::Shl, jsast::id("_v1001_state1"), Expr::Num(3.0)),
            ),
            jsast::assign_stmt(
                jsast::AssignTarget::ident("_v1003_state3"),
                jsast::imul(jsast::id("_v1002_state2"), Expr::Num(7.0)),
            ),
        ];
        for r in 0..rounds {
            let idx = (r & 15) as f64;
            body.push(jsast::assign_stmt(
                jsast::AssignTarget::ident("_v1000_state0"),
                jsast::binary(
                    BinOp::BitOr,
                    jsast::binary(
                        BinOp::Add,
                        jsast::binary(
                            BinOp::BitXor,
                            jsast::id("_v1000_state0"),
                            jsast::id("_v1001_state1"),
                        ),
                        jsast::index(jsast::id("_p1_data_buf"), Expr::Num(idx)),
                    ),
                    Expr::Num(0.0),
                ),
            ));
            body.push(jsast::assign_stmt(
                jsast::AssignTarget::ident("_v1001_state1"),
                jsast::binary(
                    BinOp::BitXor,
                    jsast::binary(BinOp::Shl, jsast::id("_v1000_state0"), Expr::Num(5.0)),
                    jsast::binary(BinOp::UShr, jsast::id("_v1003_state3"), Expr::Num(7.0)),
                ),
            ));
            body.push(jsast::assign_stmt(
                jsast::AssignTarget::ident("_v1002_state2"),
                jsast::binary(
                    BinOp::BitOr,
                    jsast::binary(
                        BinOp::Add,
                        jsast::id("_v1001_state1"),
                        jsast::id("_v1003_state3"),
                    ),
                    Expr::Num(0.0),
                ),
            ));
            body.push(jsast::assign_stmt(
                jsast::AssignTarget::ident("_v1003_state3"),
                jsast::binary(
                    BinOp::BitXor,
                    jsast::id("_v1002_state2"),
                    jsast::id("_v1000_state0"),
                ),
            ));
        }
        body.push(Stmt::Return(Some(jsast::binary(
            BinOp::BitXor,
            jsast::id("_v1000_state0"),
            jsast::id("_v1003_state3"),
        ))));
        Stmt::FunctionDecl {
            name: "long_ssa_kernel".to_owned(),
            params: vec!["_p0_seed_val".to_owned(), "_p1_data_buf".to_owned()],
            body,
        }
    };

    let mut medium = mk_long_name_kernel(360);
    let raw_medium = jsast::stmt_to_string_styled(&medium, jsast::Style::compact()).len();
    assert!(
        raw_medium > 35_000,
        "fixture must exceed 35 KB raw before shortening (got {raw_medium} B)"
    );
    let mut hoisted_medium = BTreeMap::new();
    outline_large_switch_arms(&mut medium, "long_ssa_kernel", &mut hoisted_medium);
    assert!(
        hoisted_medium.is_empty(),
        "~18 KB shortened function with long SSA names must NOT be split (got {} helpers)",
        hoisted_medium.len()
    );

    // 2. Large function (~34 KB shortened, > 75 KB raw) must split into 3 chunks (not 6!).
    let mut large = mk_long_name_kernel(750);
    let raw_large = jsast::stmt_to_string_styled(&large, jsast::Style::compact()).len();
    assert!(
        raw_large > 75_000,
        "large fixture must exceed 75 KB raw (got {raw_large} B)"
    );
    let mut hoisted_large = BTreeMap::new();
    outline_large_switch_arms(&mut large, "long_ssa_large", &mut hoisted_large);
    let chunk_count = hoisted_large
        .keys()
        .filter(|k| k.as_str().starts_with("$ol_long_ssa_large_"))
        .count();
    assert!(
        (2..=4).contains(&chunk_count),
        "expected ~34 KB shortened function to split into 2..=4 chunks (got {chunk_count}, raw={raw_large} B)"
    );
    verify_all(&large, &hoisted_large);

    // 3. Pre-coalescing: 120 disjoint uninitialized SSA `i32` locals across 600 rounds (> 28 KB
    //    shortened) must coalesce BEFORE cutting so the module-level `Int32Array` scratch has
    //    <= 12 slots instead of >= 60, and a dead pre-run `>>> 0` loop counter coalesced into an
    //    `i32` temp inside the run stays in `Int32Array` without allocating `$ol_v_0`.
    let n_temps = 120usize;
    let mut decls: Vec<(String, Option<Expr>)> = vec![
        ("_loop_cnt".to_owned(), None),
        ("_acc0".to_owned(), None),
        ("_acc1".to_owned(), None),
        ("_acc2".to_owned(), None),
        ("_acc3".to_owned(), None),
    ];
    for t in 0..n_temps {
        decls.push((format!("_ssa_tmp_{t:03}_lo"), None));
    }
    let mut pre_body: Vec<Stmt> = vec![
        jsast::lets(decls),
        // Pre-run loop with an unsigned `>>> 0` counter dead after the loop.
        jsast::assign_stmt(jsast::AssignTarget::ident("_loop_cnt"), Expr::Num(0.0)),
        Stmt::While(
            jsast::binary(BinOp::Lt, jsast::id("_loop_cnt"), Expr::Num(16.0)),
            vec![jsast::assign_stmt(
                jsast::AssignTarget::ident("_loop_cnt"),
                jsast::binary(
                    BinOp::UShr,
                    jsast::binary(BinOp::Add, jsast::id("_loop_cnt"), Expr::Num(1.0)),
                    Expr::Num(0.0),
                ),
            )],
        ),
        jsast::assign_stmt(
            jsast::AssignTarget::ident("_acc0"),
            jsast::binary(BinOp::BitOr, jsast::id("seed"), Expr::Num(0.0)),
        ),
        jsast::assign_stmt(
            jsast::AssignTarget::ident("_acc1"),
            jsast::binary(BinOp::BitXor, jsast::id("_acc0"), Expr::Num(12345.0)),
        ),
        jsast::assign_stmt(
            jsast::AssignTarget::ident("_acc2"),
            jsast::binary(BinOp::Shl, jsast::id("_acc1"), Expr::Num(3.0)),
        ),
        jsast::assign_stmt(
            jsast::AssignTarget::ident("_acc3"),
            jsast::imul(jsast::id("_acc2"), Expr::Num(9.0)),
        ),
    ];
    for r in 0..600usize {
        let tname = format!("_ssa_tmp_{:03}_lo", r % n_temps);
        pre_body.push(jsast::assign_stmt(
            jsast::AssignTarget::ident(&tname),
            jsast::binary(
                BinOp::BitOr,
                jsast::binary(
                    BinOp::Add,
                    jsast::binary(BinOp::BitXor, jsast::id("_acc0"), jsast::id("_acc1")),
                    jsast::index(jsast::id("buf"), Expr::Num((r & 15) as f64)),
                ),
                Expr::Num(0.0),
            ),
        ));
        pre_body.push(jsast::assign_stmt(
            jsast::AssignTarget::ident("_acc0"),
            jsast::binary(
                BinOp::BitOr,
                jsast::binary(BinOp::Add, jsast::id(&tname), jsast::id("_acc2")),
                Expr::Num(0.0),
            ),
        ));
        pre_body.push(jsast::assign_stmt(
            jsast::AssignTarget::ident("_acc1"),
            jsast::binary(
                BinOp::BitXor,
                jsast::binary(BinOp::Shl, jsast::id("_acc0"), Expr::Num(5.0)),
                jsast::binary(BinOp::UShr, jsast::id("_acc3"), Expr::Num(7.0)),
            ),
        ));
        pre_body.push(jsast::assign_stmt(
            jsast::AssignTarget::ident("_acc2"),
            jsast::binary(
                BinOp::BitOr,
                jsast::binary(BinOp::Add, jsast::id("_acc1"), jsast::id("_acc3")),
                Expr::Num(0.0),
            ),
        ));
        pre_body.push(jsast::assign_stmt(
            jsast::AssignTarget::ident("_acc3"),
            jsast::binary(BinOp::BitXor, jsast::id("_acc2"), jsast::id("_acc0")),
        ));
    }
    pre_body.push(Stmt::Return(Some(jsast::binary(
        BinOp::BitXor,
        jsast::id("_acc0"),
        jsast::id("_acc3"),
    ))));
    let mut coalesced_fn = Stmt::FunctionDecl {
        name: "many_disjoint_ssa".to_owned(),
        params: vec!["seed".to_owned(), "buf".to_owned()],
        body: pre_body,
    };
    let mut hoisted_coal = BTreeMap::new();
    outline_large_switch_arms(&mut coalesced_fn, "many_disjoint_ssa", &mut hoisted_coal);

    let i32_scratch = hoisted_coal
        .iter()
        .find(|(k, _)| k.as_str().starts_with("$ol_i32_"))
        .expect("expected module-level Int32Array scratch after pre-coalescing");
    let scratch_len = match i32_scratch.1 {
        Expr::New(_, args) => match args.as_slice() {
            [jsast::ArgOrElem::Value(Expr::Num(n))] => *n as usize,
            other => panic!("unexpected Int32Array args: {other:?}"),
        },
        other => panic!("expected `new Int32Array(N)`, got {other:?}"),
    };
    assert!(
        scratch_len <= 12,
        "pre-coalescing must collapse 120 disjoint SSA locals into <= 12 Int32Array slots (got {scratch_len})"
    );
    let parent_js = jsast::stmt_to_string(&coalesced_fn);
    assert!(
        !parent_js.contains("new Int32Array") && !parent_js.contains("$ol_v_"),
        "expected zero per-call allocations in parent:\n{parent_js}"
    );
    verify_all(&coalesced_fn, &hoisted_coal);
}

#[test]
fn straight_line_outliner_hoists_pure_bigint_math_builtins_and_guards_impure_or_shadowed() {
    use super::super::verify_ast::{verify_decl, VerifyConfig};
    use mires_object::item::JsName;
    use std::collections::{BTreeMap, BTreeSet};

    let verify_all = |decl: &Stmt, hoisted: &BTreeMap<JsName, Expr>| {
        let known_globals: BTreeSet<&str> = hoisted.keys().map(JsName::as_str).collect();
        let cfg = VerifyConfig {
            known_globals,
            ..Default::default()
        };
        verify_decl(decl, &cfg).expect("outlined parent must satisfy verify_ast");
        for (name, expr) in hoisted {
            verify_decl(&jsast::const_(name.as_str(), expr.clone()), &cfg)
                .expect("outlined helper must satisfy verify_ast");
        }
    };

    let bigint_as_n = |method: &str, bits: f64, val: Expr| {
        jsast::call(
            jsast::member(jsast::id("BigInt"), method),
            vec![Expr::Num(bits), val],
        )
    };
    let num_as_n = |method: &str, bits: f64, val: Expr| {
        jsast::call(jsast::id("Number"), vec![bigint_as_n(method, bits, val)])
    };

    #[derive(Clone, Copy)]
    enum Variant {
        PureBuiltins,
        ImpureNumberObj,
        ImpureBigIntObj,
        ShadowedBigInt,
    }

    let build = |variant: Variant| -> Stmt {
        let mut decls = vec![
            ("d".to_owned(), None),
            ("lo".to_owned(), None),
            ("hi".to_owned(), None),
            ("s2".to_owned(), None),
            ("s3".to_owned(), None),
            ("u32_v".to_owned(), None),
            ("big_tmp".to_owned(), None),
        ];
        if matches!(variant, Variant::ShadowedBigInt) {
            decls.push(("BigInt".to_owned(), None));
        }
        let mut body: Vec<Stmt> = vec![
            jsast::lets(decls),
            jsast::assign_stmt(
                jsast::AssignTarget::ident("d"),
                jsast::index(jsast::id("state"), Expr::Num(0.0)),
            ),
            // `Number(BigInt.asIntN(32, d))` -> strictly signed `i32` (unless `BigInt` shadowed).
            jsast::assign_stmt(
                jsast::AssignTarget::ident("lo"),
                num_as_n("asIntN", 32.0, jsast::id("d")),
            ),
            jsast::assign_stmt(
                jsast::AssignTarget::ident("hi"),
                num_as_n(
                    "asIntN",
                    32.0,
                    jsast::binary(BinOp::Shr, jsast::id("d"), Expr::BigInt("32".to_owned())),
                ),
            ),
            // `Number(BigInt.asUintN(32, d))` -> unsigned u32, MUST NOT enter `Int32Array`!
            jsast::assign_stmt(
                jsast::AssignTarget::ident("u32_v"),
                num_as_n("asUintN", 32.0, jsast::id("d")),
            ),
            // `d >> 32n` -> BigInt, MUST NOT enter `Int32Array`!
            jsast::assign_stmt(
                jsast::AssignTarget::ident("big_tmp"),
                jsast::binary(BinOp::Shr, jsast::id("d"), Expr::BigInt("32".to_owned())),
            ),
            jsast::assign_stmt(
                jsast::AssignTarget::ident("s2"),
                jsast::call(
                    jsast::member(jsast::id("Math"), "clz32"),
                    vec![jsast::id("lo")],
                ),
            ),
            jsast::assign_stmt(
                jsast::AssignTarget::ident("s3"),
                jsast::binary(
                    BinOp::BitOr,
                    jsast::call(
                        jsast::member(jsast::id("Math"), "trunc"),
                        vec![jsast::call(
                            jsast::member(jsast::id("Math"), "sqrt"),
                            vec![jsast::call(
                                jsast::member(jsast::id("Math"), "abs"),
                                vec![jsast::id("hi")],
                            )],
                        )],
                    ),
                    Expr::Num(0.0),
                ),
            ),
        ];

        for r in 0..460usize {
            let idx = (r & 7) as f64;
            body.push(jsast::assign_stmt(
                jsast::AssignTarget::ident("lo"),
                jsast::binary(
                    BinOp::BitOr,
                    jsast::binary(
                        BinOp::Add,
                        jsast::binary(BinOp::BitXor, jsast::id("lo"), jsast::id("hi")),
                        jsast::imul(jsast::id("s2"), Expr::Num((r as f64) + 3.0)),
                    ),
                    Expr::Num(0.0),
                ),
            ));
            body.push(jsast::assign_stmt(
                jsast::AssignTarget::ident("hi"),
                jsast::binary(
                    BinOp::BitXor,
                    jsast::binary(BinOp::Shl, jsast::id("lo"), Expr::Num(5.0)),
                    jsast::binary(BinOp::UShr, jsast::id("s3"), Expr::Num(7.0)),
                ),
            ));
            body.push(jsast::assign_stmt(
                jsast::AssignTarget::ident("s2"),
                jsast::binary(
                    BinOp::BitOr,
                    jsast::binary(
                        BinOp::Add,
                        jsast::id("hi"),
                        jsast::index(jsast::id("buf"), Expr::Num(idx)),
                    ),
                    Expr::Num(0.0),
                ),
            ));
            body.push(jsast::assign_stmt(
                jsast::AssignTarget::ident("s3"),
                jsast::binary(BinOp::BitXor, jsast::id("s2"), jsast::id("lo")),
            ));
            if r == 230 {
                match variant {
                    Variant::PureBuiltins | Variant::ShadowedBigInt => {
                        body.push(jsast::assign_stmt(
                            jsast::AssignTarget::ident("s3"),
                            jsast::binary(
                                BinOp::BitOr,
                                jsast::call(
                                    jsast::member(jsast::id("Math"), "min"),
                                    vec![
                                        jsast::call(
                                            jsast::member(jsast::id("Math"), "floor"),
                                            vec![jsast::id("lo")],
                                        ),
                                        jsast::call(
                                            jsast::member(jsast::id("Math"), "ceil"),
                                            vec![jsast::id("hi")],
                                        ),
                                    ],
                                ),
                                Expr::Num(0.0),
                            ),
                        ));
                    }
                    Variant::ImpureNumberObj => {
                        body.push(jsast::assign_stmt(
                            jsast::AssignTarget::ident("s3"),
                            jsast::binary(
                                BinOp::BitOr,
                                jsast::call(jsast::id("Number"), vec![jsast::id("obj")]),
                                Expr::Num(0.0),
                            ),
                        ));
                    }
                    Variant::ImpureBigIntObj => {
                        body.push(jsast::assign_stmt(
                            jsast::AssignTarget::ident("big_tmp"),
                            jsast::call(jsast::id("BigInt"), vec![jsast::id("obj")]),
                        ));
                    }
                }
            }
        }

        // Pack final `(hi, lo)` back into `state[0]` using `BigInt(expr >>> 0) << 32n | BigInt(lo >>> 0)`
        // (matching SHA-512's compress_block epilogue).
        let packed = jsast::binary(
            BinOp::BitOr,
            jsast::binary(
                BinOp::Shl,
                jsast::call(
                    jsast::id("BigInt"),
                    vec![jsast::binary(
                        BinOp::UShr,
                        jsast::binary(BinOp::Add, jsast::id("hi"), jsast::id("s2")),
                        Expr::Num(0.0),
                    )],
                ),
                Expr::BigInt("32".to_owned()),
            ),
            jsast::call(
                jsast::id("BigInt"),
                vec![jsast::binary(BinOp::UShr, jsast::id("lo"), Expr::Num(0.0))],
            ),
        );
        body.push(jsast::assign_stmt(
            jsast::AssignTarget::index(jsast::id("state"), Expr::Num(0.0)),
            packed,
        ));
        body.push(Stmt::Return(Some(jsast::array(vec![
            jsast::id("lo"),
            jsast::id("hi"),
            jsast::id("u32_v"),
            jsast::id("big_tmp"),
        ]))));

        Stmt::FunctionDecl {
            name: "sha512_like".to_owned(),
            params: vec!["state".to_owned(), "buf".to_owned(), "obj".to_owned()],
            body,
        }
    };

    // 1. Positive: pure `BigInt.asIntN` / `Number(BigInt.asIntN(32, ...))` / `BigInt(expr >>> 0)`
    //    / `Math.*` hoists module-level `$ol_i32_*` with zero per-call allocation, classifies `lo`
    //    and `hi` as strict signed `i32`, and keeps `u32_v` (`asUintN(32, ...)`) and `big_tmp`
    //    (`d >> 32n`) OUT of `Int32Array`!
    let mut pure = build(Variant::PureBuiltins);
    let mut hoisted_pure = BTreeMap::new();
    outline_large_switch_arms(&mut pure, "sha512_pure", &mut hoisted_pure);
    let i32_global = hoisted_pure
        .keys()
        .find(|k| k.as_str().starts_with("$ol_i32_"))
        .expect(
            "pure BigInt.asIntN / Number / BigInt / Math run must hoist module-level Int32Array",
        )
        .as_str()
        .to_owned();
    let pure_parent = jsast::stmt_to_string(&pure);
    assert!(
        !pure_parent.contains("new Int32Array"),
        "pure builtin run must have zero per-call Int32Array allocation:\n{pure_parent}"
    );
    let helpers_js: String = hoisted_pure
        .iter()
        .filter(|(k, _)| k.as_str().starts_with("$ol_sha512_pure_"))
        .map(|(_, e)| jsast::expr_to_string(e))
        .collect::<Vec<_>>()
        .join("\n");
    assert!(
        helpers_js.contains(&format!("{i32_global}["))
            && (helpers_js.contains("= lo;") || helpers_js.contains("lo ="))
            && (helpers_js.contains("= hi;") || helpers_js.contains("hi =")),
        "Number(BigInt.asIntN(32, ...)) vars `lo`/`hi` must transport via {i32_global}:\n{helpers_js}"
    );
    for bad_var in ["u32_v", "big_tmp"] {
        assert!(
            !helpers_js
                .lines()
                .any(|line| line.contains(&i32_global) && line.contains(bad_var)),
            "`{bad_var}` must NEVER round-trip through Int32Array `{i32_global}`:\n{helpers_js}"
        );
    }
    verify_all(&pure, &hoisted_pure);

    // 2. Negative A: `Number(obj)` (could invoke `obj.valueOf`) MUST stay function-local!
    let mut imp_num = build(Variant::ImpureNumberObj);
    let mut hoisted_num = BTreeMap::new();
    outline_large_switch_arms(&mut imp_num, "sha512_imp_num", &mut hoisted_num);
    assert!(
        !hoisted_num
            .keys()
            .any(|k| k.as_str().starts_with("$ol_i32_")),
        "Number(obj) may call valueOf and must NOT hoist module-level Int32Array"
    );
    assert!(
        jsast::stmt_to_string(&imp_num).contains("const $ol_s_0 = new Int32Array("),
        "Number(obj) run must use function-local Int32Array"
    );
    verify_all(&imp_num, &hoisted_num);

    // 3. Negative B: `BigInt(obj)` (could invoke `obj.valueOf`) MUST stay function-local!
    let mut imp_bi = build(Variant::ImpureBigIntObj);
    let mut hoisted_bi = BTreeMap::new();
    outline_large_switch_arms(&mut imp_bi, "sha512_imp_bi", &mut hoisted_bi);
    assert!(
        !hoisted_bi
            .keys()
            .any(|k| k.as_str().starts_with("$ol_i32_")),
        "BigInt(obj) may call valueOf and must NOT hoist module-level Int32Array"
    );
    assert!(
        jsast::stmt_to_string(&imp_bi).contains("const $ol_s_0 = new Int32Array("),
        "BigInt(obj) run must use function-local Int32Array"
    );
    verify_all(&imp_bi, &hoisted_bi);

    // 4. Negative C: shadowed `let BigInt;` MUST stay function-local!
    let mut shad_bi = build(Variant::ShadowedBigInt);
    let mut hoisted_shad = BTreeMap::new();
    outline_large_switch_arms(&mut shad_bi, "sha512_shad_bi", &mut hoisted_shad);
    assert!(
        !hoisted_shad
            .keys()
            .any(|k| k.as_str().starts_with("$ol_i32_")),
        "shadowed BigInt local must NOT hoist module-level Int32Array"
    );
    verify_all(&shad_bi, &hoisted_shad);
}

#[test]
fn coalesce_copy_fixpoint_keeps_int32_separate_from_bigint_and_array() {
    let params = vec!["p".to_owned(), "k".to_owned()];
    let mut body = vec![
        jsast::lets(vec![
            ("arr".to_owned(), None),
            ("i0".to_owned(), None),
            ("i1".to_owned(), None),
            ("i2".to_owned(), None),
            ("bi0".to_owned(), None),
            ("bi1".to_owned(), None),
            ("obj0".to_owned(), None),
            ("obj1".to_owned(), None),
            ("num0".to_owned(), None),
        ]),
        // `arr = new Int32Array(4);` -> ValueBucket::Int32Array
        jsast::assign_stmt(
            jsast::AssignTarget::ident("arr"),
            jsast::new(jsast::id("Int32Array"), vec![jsast::num(4.0)]),
        ),
        // `i0 = p | 0; i1 = i0; sink_i(i1);` -> Int32 copy chain; `i0` and `i1` are disjoint!
        jsast::assign_stmt(
            jsast::AssignTarget::ident("i0"),
            jsast::binary(BinOp::BitOr, jsast::id("p"), jsast::num(0.0)),
        ),
        jsast::assign_stmt(jsast::AssignTarget::ident("i1"), jsast::id("i0")),
        jsast::expr_stmt(jsast::call(jsast::id("sink_i"), vec![jsast::id("i1")])),
        // `i2 = arr[k]; sink_i(i2);` -> Int32 via local Int32Array index, disjoint from i0/i1
        jsast::assign_stmt(
            jsast::AssignTarget::ident("i2"),
            jsast::index(jsast::id("arr"), jsast::id("k")),
        ),
        jsast::expr_stmt(jsast::call(jsast::id("sink_i"), vec![jsast::id("i2")])),
        // `bi0 = 1n; bi1 = bi0; sink_b(bi1);` -> BigInt copy chain, disjoint from all Int32 locals
        jsast::assign_stmt(
            jsast::AssignTarget::ident("bi0"),
            Expr::BigInt("1".to_owned()),
        ),
        jsast::assign_stmt(jsast::AssignTarget::ident("bi1"), jsast::id("bi0")),
        jsast::expr_stmt(jsast::call(jsast::id("sink_b"), vec![jsast::id("bi1")])),
        // `obj0 = [1]; obj1 = obj0; sink_o(obj1);` -> Other array literal, disjoint from Int32/BigInt
        jsast::assign_stmt(
            jsast::AssignTarget::ident("obj0"),
            jsast::array(vec![jsast::num(1.0)]),
        ),
        jsast::assign_stmt(jsast::AssignTarget::ident("obj1"), jsast::id("obj0")),
        jsast::expr_stmt(jsast::call(jsast::id("sink_o"), vec![jsast::id("obj1")])),
        // `num0 = p >>> 0; return num0;` -> Number bucket, distinct from Int32/BigInt/Other
        jsast::assign_stmt(
            jsast::AssignTarget::ident("num0"),
            jsast::binary(BinOp::UShr, jsast::id("p"), jsast::num(0.0)),
        ),
        Stmt::Return(Some(jsast::id("num0"))),
    ];

    coalesce_disjoint_locals_with_threshold(&params, &mut body, 2);
    let printed = jsast::stmt_to_string(&Stmt::FunctionDecl {
        name: "buckets_fixpoint".to_owned(),
        params,
        body: body.clone(),
    });
    let decls = match &body[0] {
        Stmt::Lets(decls) => decls.iter().map(|(n, _)| n.clone()).collect::<Vec<_>>(),
        _ => panic!("expected leading Lets:\n{printed}"),
    };
    // Exactly 5 disjoint buckets survive: Int32Array(arr), Int32(i0/i1/i2), BigInt(bi0/bi1),
    // Other(obj0/obj1), Number(num0). No cross-bucket merging allowed!
    assert_eq!(
        decls.len(),
        5,
        "expected 5 distinct bucket slots (Int32Array, Int32, BigInt, Other, Number), got {decls:?}:\n{printed}"
    );
    // Coalescing `i1 -> i0`, `bi1 -> bi0`, `obj1 -> obj0` must strip all newly-created `x = x;`.
    for d in &decls {
        assert!(
            !printed.contains(&format!("{d} = {d};")),
            "no-op self-assignment `{d} = {d};` must be stripped:\n{printed}"
        );
    }
    // Verify each sink call receives a distinct bucket slot.
    let extract_arg = |call_prefix: &str| -> String {
        let start = printed.find(call_prefix).expect("missing sink call") + call_prefix.len();
        let rest = &printed[start..];
        let end = rest.find(')').expect("missing closing paren");
        rest[..end].trim().to_owned()
    };
    let i_slot = extract_arg("sink_i(");
    let b_slot = extract_arg("sink_b(");
    let o_slot = extract_arg("sink_o(");
    assert_ne!(
        i_slot, b_slot,
        "Int32 must not coalesce with BigInt:\n{printed}"
    );
    assert_ne!(
        i_slot, o_slot,
        "Int32 must not coalesce with JS Array:\n{printed}"
    );
    assert_ne!(
        b_slot, o_slot,
        "BigInt must not coalesce with JS Array:\n{printed}"
    );
}

#[test]
fn outline_recognizes_local_int32_array_loads_as_strict_i32() {
    use std::collections::BTreeMap;

    // 1. Direct strict-i32 classification on `new Int32Array(...)`, `.slice()`, and negatives.
    let decl = Stmt::FunctionDecl {
        name: "typed_arr_loads".to_owned(),
        params: vec!["k".to_owned(), "ext_arr".to_owned()],
        body: vec![
            jsast::lets(vec![
                ("i_lo".to_owned(), None),
                ("i_lo_copy".to_owned(), None),
                ("v_direct".to_owned(), None),
                ("v_slice".to_owned(), None),
                ("v_chain".to_owned(), None),
                ("js_arr".to_owned(), None),
                ("v_js_arr".to_owned(), None),
                ("v_param_arr".to_owned(), None),
            ]),
            jsast::assign_stmt(
                jsast::AssignTarget::ident("i_lo"),
                jsast::new(jsast::id("Int32Array"), vec![jsast::num(16.0)]),
            ),
            jsast::assign_stmt(
                jsast::AssignTarget::ident("i_lo_copy"),
                jsast::call(jsast::member(jsast::id("i_lo"), "slice"), Vec::new()),
            ),
            jsast::assign_stmt(
                jsast::AssignTarget::ident("v_direct"),
                jsast::index(jsast::id("i_lo"), jsast::id("k")),
            ),
            jsast::assign_stmt(
                jsast::AssignTarget::ident("v_slice"),
                jsast::index(jsast::id("i_lo_copy"), jsast::num(0.0)),
            ),
            jsast::assign_stmt(jsast::AssignTarget::ident("v_chain"), jsast::id("v_direct")),
            jsast::assign_stmt(
                jsast::AssignTarget::ident("js_arr"),
                jsast::array(vec![jsast::num(1.0), jsast::num(2.0)]),
            ),
            jsast::assign_stmt(
                jsast::AssignTarget::ident("v_js_arr"),
                jsast::index(jsast::id("js_arr"), jsast::num(0.0)),
            ),
            jsast::assign_stmt(
                jsast::AssignTarget::ident("v_param_arr"),
                jsast::index(jsast::id("ext_arr"), jsast::num(0.0)),
            ),
            Stmt::Return(Some(jsast::binary(
                BinOp::BitXor,
                jsast::id("v_chain"),
                jsast::id("v_slice"),
            ))),
        ],
    };
    let strict = outline::strict_signed_i32_vars_for_test(&decl);
    assert!(
        strict.contains("v_direct"),
        "Int32Array[k] must be strict i32: {strict:?}"
    );
    assert!(
        strict.contains("v_slice"),
        "Int32Array.slice()[0] must be strict i32: {strict:?}"
    );
    assert!(
        strict.contains("v_chain"),
        "copy of Int32Array load must be strict i32: {strict:?}"
    );
    assert!(
        !strict.contains("v_js_arr"),
        "plain JS Array[0] must NOT be strict i32: {strict:?}"
    );
    assert!(
        !strict.contains("v_param_arr"),
        "param array[0] must NOT be strict i32: {strict:?}"
    );
    assert!(
        !strict.contains("i_lo"),
        "Int32Array object itself must NOT be strict i32: {strict:?}"
    );

    // 2. Shadowed `Int32Array` must disable recognition.
    let shadowed = Stmt::FunctionDecl {
        name: "shadowed_ta".to_owned(),
        params: vec!["Int32Array".to_owned(), "k".to_owned()],
        body: vec![
            jsast::lets(vec![("a".to_owned(), None), ("v".to_owned(), None)]),
            jsast::assign_stmt(
                jsast::AssignTarget::ident("a"),
                jsast::new(jsast::id("Int32Array"), vec![jsast::num(4.0)]),
            ),
            jsast::assign_stmt(
                jsast::AssignTarget::ident("v"),
                jsast::index(jsast::id("a"), jsast::id("k")),
            ),
            Stmt::Return(Some(jsast::id("v"))),
        ],
    };
    assert!(
        !outline::strict_signed_i32_vars_for_test(&shadowed).contains("v"),
        "shadowed Int32Array must not classify loads as strict i32"
    );

    // 3. End-to-end straight-line outlining: loads from local `new Int32Array(16)` cross chunk
    //    cuts via module-level `$ol_i32_*` Int32Array transport (never falling back to `$ol_v_`).
    let mut big_body = vec![
        jsast::lets(vec![
            ("w_lo".to_owned(), None),
            ("w_hi".to_owned(), None),
            ("l0".to_owned(), None),
            ("h0".to_owned(), None),
            ("l1".to_owned(), None),
            ("h1".to_owned(), None),
            ("acc".to_owned(), None),
        ]),
        jsast::assign_stmt(
            jsast::AssignTarget::ident("w_lo"),
            jsast::new(jsast::id("Int32Array"), vec![jsast::num(16.0)]),
        ),
        jsast::assign_stmt(
            jsast::AssignTarget::ident("w_hi"),
            jsast::new(jsast::id("Int32Array"), vec![jsast::num(16.0)]),
        ),
        jsast::assign_stmt(
            jsast::AssignTarget::ident("l0"),
            jsast::index(jsast::id("w_lo"), jsast::num(0.0)),
        ),
        jsast::assign_stmt(
            jsast::AssignTarget::ident("h0"),
            jsast::index(jsast::id("w_hi"), jsast::num(0.0)),
        ),
        jsast::assign_stmt(
            jsast::AssignTarget::ident("l1"),
            jsast::index(jsast::id("w_lo"), jsast::num(1.0)),
        ),
        jsast::assign_stmt(
            jsast::AssignTarget::ident("h1"),
            jsast::index(jsast::id("w_hi"), jsast::num(1.0)),
        ),
        jsast::assign_stmt(
            jsast::AssignTarget::ident("acc"),
            jsast::binary(BinOp::BitOr, jsast::id("seed"), jsast::num(0.0)),
        ),
    ];
    for r in 0..500usize {
        let slot = (r & 15) as f64;
        let slot2 = ((r + 1) & 15) as f64;
        // Consume `l0, h0, l1, h1, acc` BEFORE overwriting them so all 5 stay live across cuts!
        big_body.push(jsast::assign_stmt(
            jsast::AssignTarget::ident("acc"),
            jsast::binary(
                BinOp::BitOr,
                jsast::binary(
                    BinOp::Add,
                    jsast::binary(
                        BinOp::Add,
                        jsast::id("acc"),
                        jsast::binary(BinOp::BitXor, jsast::id("l0"), jsast::id("h0")),
                    ),
                    jsast::binary(BinOp::BitXor, jsast::id("l1"), jsast::id("h1")),
                ),
                jsast::num(0.0),
            ),
        ));
        big_body.push(jsast::assign_stmt(
            jsast::AssignTarget::index(jsast::id("w_lo"), jsast::num(slot)),
            jsast::id("acc"),
        ));
        big_body.push(jsast::assign_stmt(
            jsast::AssignTarget::index(jsast::id("w_hi"), jsast::num(slot2)),
            jsast::binary(BinOp::BitXor, jsast::id("acc"), jsast::num(r as f64)),
        ));
        // Reload `l0, h0, l1, h1` purely from local `Int32Array`s (no `| 0` wrapper!).
        big_body.push(jsast::assign_stmt(
            jsast::AssignTarget::ident("l0"),
            jsast::index(jsast::id("w_lo"), jsast::num(slot)),
        ));
        big_body.push(jsast::assign_stmt(
            jsast::AssignTarget::ident("h0"),
            jsast::index(jsast::id("w_hi"), jsast::num(slot2)),
        ));
        big_body.push(jsast::assign_stmt(
            jsast::AssignTarget::ident("l1"),
            jsast::index(jsast::id("w_lo"), jsast::num(slot2)),
        ));
        big_body.push(jsast::assign_stmt(
            jsast::AssignTarget::ident("h1"),
            jsast::index(jsast::id("w_hi"), jsast::num(slot)),
        ));
    }
    big_body.push(Stmt::Return(Some(jsast::binary(
        BinOp::BitXor,
        jsast::id("acc"),
        jsast::binary(
            BinOp::BitXor,
            jsast::binary(BinOp::BitXor, jsast::id("l0"), jsast::id("h0")),
            jsast::binary(BinOp::BitXor, jsast::id("l1"), jsast::id("h1")),
        ),
    ))));
    let mut big_decl = Stmt::FunctionDecl {
        name: "ta_unrolled".to_owned(),
        params: vec!["seed".to_owned()],
        body: big_body,
    };
    let mut hoisted = BTreeMap::new();
    outline_large_switch_arms(&mut big_decl, "ta_unrolled", &mut hoisted);
    let i32_globals: Vec<_> = hoisted
        .keys()
        .filter(|k| k.as_str().starts_with("$ol_i32_"))
        .collect();
    assert_eq!(
        i32_globals.len(),
        1,
        "expected module-level Int32Array scratch for outlined Int32Array-load kernel"
    );
    let i32_buf = i32_globals[0].as_str().to_owned();
    let parent_js = jsast::stmt_to_string(&big_decl);
    let helpers_js = hoisted
        .iter()
        .filter(|(k, _)| k.as_str().starts_with("$ol_ta_unrolled_"))
        .map(|(_, e)| jsast::expr_to_string(e))
        .collect::<Vec<_>>()
        .join("\n");
    for var in ["l0", "h0", "l1", "h1"] {
        assert!(
            parent_js.contains(&format!("{var} = {i32_buf}[")),
            "parent must read Int32Array-loaded `{var}` from {i32_buf}:\n{parent_js}"
        );
        assert!(
            helpers_js.contains(&format!("{i32_buf}["))
                && (helpers_js.contains(&format!("= {var};"))
                    || helpers_js.contains(&format!("{var} = {i32_buf}["))),
            "Int32Array-loaded `{var}` must transport via {i32_buf}:\n{helpers_js}"
        );
        assert!(
            !helpers_js
                .lines()
                .any(|line| line.contains("$ol_v_") && line.contains(var)),
            "`{var}` must never be boxed through $ol_v_:\n{helpers_js}"
        );
    }
}

#[test]
fn typed_array_store_strips_narrow_bitmasks_and_ushr_collapses_zero_wrap() {
    let mut decl = Stmt::FunctionDecl {
        name: "ta_masks".to_owned(),
        params: vec!["x".to_owned(), "k".to_owned()],
        body: vec![
            jsast::lets(vec![
                ("b8".to_owned(), None),
                ("b16".to_owned(), None),
                ("s8".to_owned(), None),
            ]),
            jsast::assign_stmt(
                jsast::AssignTarget::ident("b8"),
                jsast::new(jsast::id("Uint8Array"), vec![Expr::Num(8.0)]),
            ),
            jsast::assign_stmt(
                jsast::AssignTarget::ident("b16"),
                jsast::new(jsast::id("Uint16Array"), vec![Expr::Num(8.0)]),
            ),
            jsast::assign_stmt(
                jsast::AssignTarget::ident("s8"),
                jsast::new(jsast::id("Int8Array"), vec![Expr::Num(8.0)]),
            ),
            // 8-bit store with `& 255`: redundant.
            jsast::assign_stmt(
                jsast::AssignTarget::index(jsast::id("b8"), Expr::Num(0.0)),
                jsast::binary(BinOp::BitAnd, jsast::id("x"), Expr::Num(255.0)),
            ),
            // 16-bit store with `& 65535`: redundant.
            jsast::assign_stmt(
                jsast::AssignTarget::index(jsast::id("b16"), Expr::Num(0.0)),
                jsast::binary(BinOp::BitAnd, jsast::id("x"), Expr::Num(65535.0)),
            ),
            // 16-bit store with `& 255`: NOT redundant (clears bits 8..15), must stay!
            jsast::assign_stmt(
                jsast::AssignTarget::index(jsast::id("b16"), Expr::Num(1.0)),
                jsast::binary(BinOp::BitAnd, jsast::id("x"), Expr::Num(255.0)),
            ),
            // 8-bit sign-extend `(x << 24) >> 24`: redundant on Int8Array store.
            jsast::assign_stmt(
                jsast::AssignTarget::index(jsast::id("s8"), Expr::Num(0.0)),
                jsast::binary(
                    BinOp::Shr,
                    jsast::binary(BinOp::Shl, jsast::id("x"), Expr::Num(24.0)),
                    Expr::Num(24.0),
                ),
            ),
            // `(x >>> 0) >>> k` collapses to `x >>> k`.
            Stmt::Return(Some(jsast::array(vec![
                jsast::id("b8"),
                jsast::id("b16"),
                jsast::id("s8"),
                jsast::binary(
                    BinOp::UShr,
                    jsast::binary(BinOp::UShr, jsast::id("x"), Expr::Num(0.0)),
                    jsast::id("k"),
                ),
            ]))),
        ],
    };
    run_speed_post_opts(&mut decl);
    let printed = jsast::stmt_to_string(&decl);
    assert!(
        printed.contains("b8[0] = x;"),
        "expected `& 255` stripped on Uint8Array store:\n{printed}"
    );
    assert!(
        printed.contains("b16[0] = x;"),
        "expected `& 65535` stripped on Uint16Array store:\n{printed}"
    );
    assert!(
        printed.contains("b16[1] = x & 255;"),
        "narrower `& 255` on Uint16Array store must be preserved:\n{printed}"
    );
    assert!(
        printed.contains("s8[0] = x;"),
        "expected `(x << 24) >> 24` stripped on Int8Array store:\n{printed}"
    );
    assert!(
        printed.contains("x >>> k") && !printed.contains("x >>> 0 >>> k"),
        "expected `(x >>> 0) >>> k` folded to `x >>> k`:\n{printed}"
    );
    crate::lower::js::verify_ast::verify_decl(
        &decl,
        &crate::lower::js::verify_ast::VerifyConfig::default(),
    )
    .expect("folded function must pass verify_ast");
}

#[test]
fn strips_dead_write_only_cell_arrays_and_fails_closed_on_reads_or_escapes() {
    // Positive 1: dead `H = []; H[0] = n;` removed completely.
    let mut dead_decl = Stmt::FunctionDecl {
        name: "dead_cell".to_owned(),
        params: vec!["n".to_owned()],
        body: vec![
            Stmt::Let("H".to_owned(), None),
            jsast::assign_stmt(jsast::AssignTarget::ident("H"), jsast::array(Vec::new())),
            jsast::assign_stmt(
                jsast::AssignTarget::index(jsast::id("H"), Expr::Num(0.0)),
                jsast::id("n"),
            ),
            Stmt::Return(Some(Expr::Num(1.0))),
        ],
    };
    run_speed_post_opts(&mut dead_decl);
    let printed = jsast::stmt_to_string(&dead_decl);
    assert!(
        !printed.contains("[]") && !printed.contains("H[0]"),
        "dead write-only cell array must be removed:\n{printed}"
    );

    // Positive 2: side-effecting RHS `H[0] = side_effect()` keeps `side_effect()` while stripping `H`.
    let mut eff_decl = Stmt::FunctionDecl {
        name: "dead_cell_eff".to_owned(),
        params: Vec::new(),
        body: vec![
            Stmt::Let("H".to_owned(), Some(jsast::array(Vec::new()))),
            jsast::assign_stmt(
                jsast::AssignTarget::index(jsast::id("H"), Expr::Num(0.0)),
                jsast::call(jsast::id("side_effect"), Vec::new()),
            ),
            Stmt::Return(Some(Expr::Num(0.0))),
        ],
    };
    run_speed_post_opts(&mut eff_decl);
    let printed_eff = jsast::stmt_to_string(&eff_decl);
    assert!(
        !printed_eff.contains("H[0]")
            && !printed_eff.contains("[]")
            && printed_eff.contains("side_effect();"),
        "dead cell store must drop H while preserving side-effecting RHS:\n{printed_eff}"
    );

    // Negative 1: live read `H[0]` MUST NOT drop the store/value (it may unbox to a scalar local).
    let mut live_read = Stmt::FunctionDecl {
        name: "live_cell".to_owned(),
        params: vec!["n".to_owned()],
        body: vec![
            Stmt::Let("H".to_owned(), Some(jsast::array(Vec::new()))),
            jsast::assign_stmt(
                jsast::AssignTarget::index(jsast::id("H"), Expr::Num(0.0)),
                jsast::id("n"),
            ),
            Stmt::Return(Some(jsast::index(jsast::id("H"), Expr::Num(0.0)))),
        ],
    };
    run_speed_post_opts(&mut live_read);
    let printed_live = jsast::stmt_to_string(&live_read);
    assert!(
        (printed_live.contains("H[0] = n;") || printed_live.contains("H = n;"))
            && (printed_live.contains("return H[0];") || printed_live.contains("return H;")),
        "cell array with live read must preserve store and return value:\n{printed_live}"
    );

    // Negative 2: escaping `sink(H)` MUST preserve `H`.
    let mut escaped = Stmt::FunctionDecl {
        name: "escaped_cell".to_owned(),
        params: vec!["n".to_owned()],
        body: vec![
            Stmt::Let("H".to_owned(), Some(jsast::array(Vec::new()))),
            jsast::assign_stmt(
                jsast::AssignTarget::index(jsast::id("H"), Expr::Num(0.0)),
                jsast::id("n"),
            ),
            Stmt::ExprStmt(jsast::call(jsast::id("sink"), vec![jsast::id("H")])),
            Stmt::Return(None),
        ],
    };
    run_speed_post_opts(&mut escaped);
    let printed_esc = jsast::stmt_to_string(&escaped);
    assert!(
        printed_esc.contains("H[0] = n;"),
        "escaping cell array must NOT be stripped:\n{printed_esc}"
    );

    // Negative 3: non-dominating conditional `H = []` MUST NOT strip `H[0] = n` (could throw TypeError).
    let mut non_dom = Stmt::FunctionDecl {
        name: "nondom_cell".to_owned(),
        params: vec!["c".to_owned(), "n".to_owned()],
        body: vec![
            Stmt::Let("H".to_owned(), None),
            Stmt::If(
                jsast::id("c"),
                vec![jsast::assign_stmt(
                    jsast::AssignTarget::ident("H"),
                    jsast::array(Vec::new()),
                )],
                None,
            ),
            jsast::assign_stmt(
                jsast::AssignTarget::index(jsast::id("H"), Expr::Num(0.0)),
                jsast::id("n"),
            ),
            Stmt::Return(None),
        ],
    };
    run_speed_post_opts(&mut non_dom);
    let printed_nd = jsast::stmt_to_string(&non_dom);
    assert!(
        printed_nd.contains("H[0] = n;"),
        "non-dominating cell array init must NOT be stripped:\n{printed_nd}"
    );
}

#[test]
fn elides_redundant_native_vec_rewraps_and_preserves_aliases_and_loops() {
    let vec_lit = |b: Expr, l: Expr| jsast::object_of(vec![("buf", b), ("len", l)]);
    let rewrap_of = |name: &str| {
        vec_lit(
            jsast::member(jsast::id(name), "buf"),
            jsast::member(jsast::id(name), "len"),
        )
    };

    // Positive 1: self-rewrap `j = { buf: j.buf, len: j.len };` before any escape is deleted.
    let mut self_rewrap = Stmt::FunctionDecl {
        name: "self_rw".to_owned(),
        params: vec!["b".to_owned()],
        body: vec![
            Stmt::Let(
                "j".to_owned(),
                Some(vec_lit(jsast::id("b"), Expr::Num(1.0))),
            ),
            jsast::assign_stmt(jsast::AssignTarget::ident("j"), rewrap_of("j")),
            Stmt::Return(Some(jsast::id("j"))),
        ],
    };
    run_speed_post_opts(&mut self_rewrap);
    let printed_sr = jsast::stmt_to_string(&self_rewrap);
    assert!(
        !printed_sr.contains("j.buf"),
        "unaliased self-rewrap must be deleted:\n{printed_sr}"
    );

    // Positive 2: move-rewrap `{ query_terms: { buf: g.buf, len: g.len } }` after `.buf`/`.len`
    // loop mutation collapses to `{ query_terms: g }`.
    let mut move_rewrap = Stmt::FunctionDecl {
        name: "move_rw".to_owned(),
        params: vec!["b".to_owned(), "n".to_owned()],
        body: vec![
            Stmt::Let(
                "g".to_owned(),
                Some(vec_lit(jsast::id("b"), Expr::Num(0.0))),
            ),
            Stmt::While(
                jsast::binary(
                    BinOp::Lt,
                    jsast::member(jsast::id("g"), "len"),
                    jsast::id("n"),
                ),
                vec![
                    jsast::assign_stmt(
                        jsast::AssignTarget::index(
                            jsast::member(jsast::id("g"), "buf"),
                            jsast::member(jsast::id("g"), "len"),
                        ),
                        Expr::Num(1.0),
                    ),
                    Stmt::ExprStmt(Expr::CompoundAssign(
                        jsast::CompoundOp::Add,
                        jsast::AssignTarget::member(jsast::id("g"), "len"),
                        Box::new(Expr::Num(1.0)),
                    )),
                ],
            ),
            Stmt::Return(Some(jsast::object_of(vec![(
                "query_terms",
                rewrap_of("g"),
            )]))),
        ],
    };
    run_speed_post_opts(&mut move_rewrap);
    let printed_mr = jsast::stmt_to_string(&move_rewrap);
    assert!(
        printed_mr.contains("query_terms: g"),
        "terminal move-rewrap of unaliased NativeVec must elide wrapper object:\n{printed_mr}"
    );

    // Negative 1: aliased `let a = j; j = { buf: j.buf, len: j.len }; j.len = 0; return a;` MUST
    // keep the self-rewrap so mutating `j.len` does not mutate `a.len`.
    let mut aliased = Stmt::FunctionDecl {
        name: "aliased_rw".to_owned(),
        params: vec!["b".to_owned()],
        body: vec![
            Stmt::Let(
                "j".to_owned(),
                Some(vec_lit(jsast::id("b"), Expr::Num(1.0))),
            ),
            Stmt::Let("a".to_owned(), Some(jsast::id("j"))),
            jsast::assign_stmt(jsast::AssignTarget::ident("j"), rewrap_of("j")),
            jsast::assign_stmt(
                jsast::AssignTarget::member(jsast::id("j"), "len"),
                Expr::Num(0.0),
            ),
            Stmt::Return(Some(jsast::array(vec![jsast::id("a"), jsast::id("j")]))),
        ],
    };
    run_speed_post_opts(&mut aliased);
    let printed_al = jsast::stmt_to_string(&aliased);
    assert!(
        printed_al.contains("j.buf") && printed_al.contains("j.len"),
        "aliased self-rewrap MUST be preserved:\n{printed_al}"
    );

    // Negative 2: move-rewrap inside a loop MUST stay (otherwise loop iterations alias `g`).
    let mut loop_rw = Stmt::FunctionDecl {
        name: "loop_rw".to_owned(),
        params: vec!["b".to_owned(), "out".to_owned(), "c".to_owned()],
        body: vec![
            Stmt::Let(
                "g".to_owned(),
                Some(vec_lit(jsast::id("b"), Expr::Num(1.0))),
            ),
            Stmt::While(
                jsast::id("c"),
                vec![Stmt::ExprStmt(jsast::method_call(
                    jsast::id("out"),
                    "push",
                    vec![rewrap_of("g")],
                ))],
            ),
            Stmt::Return(None),
        ],
    };
    run_speed_post_opts(&mut loop_rw);
    let printed_lr = jsast::stmt_to_string(&loop_rw);
    assert!(
        printed_lr.contains("out.push({ buf:") && !printed_lr.contains("out.push(g)"),
        "move-rewrap inside a loop MUST allocate a fresh wrapper per iteration:\n{printed_lr}"
    );

    // Negative 3: `g` mutated after rewrap MUST keep rewrap.
    let mut post_mut = Stmt::FunctionDecl {
        name: "post_mut_rw".to_owned(),
        params: vec!["b".to_owned(), "out".to_owned()],
        body: vec![
            Stmt::Let(
                "g".to_owned(),
                Some(vec_lit(jsast::id("b"), Expr::Num(1.0))),
            ),
            Stmt::ExprStmt(jsast::method_call(
                jsast::id("out"),
                "push",
                vec![rewrap_of("g")],
            )),
            jsast::assign_stmt(
                jsast::AssignTarget::member(jsast::id("g"), "len"),
                Expr::Num(0.0),
            ),
            Stmt::Return(Some(jsast::id("g"))),
        ],
    };
    run_speed_post_opts(&mut post_mut);
    let printed_pm = jsast::stmt_to_string(&post_mut);
    assert!(
        printed_pm.contains("buf: g.buf"),
        "rewrap followed by mutation of g MUST be preserved:\n{printed_pm}"
    );

    // Negative 4: extra property added to `g` MUST keep rewrap (rewrap drops `extra`).
    let mut extra_prop = Stmt::FunctionDecl {
        name: "extra_prop_rw".to_owned(),
        params: vec!["b".to_owned()],
        body: vec![
            Stmt::Let(
                "g".to_owned(),
                Some(vec_lit(jsast::id("b"), Expr::Num(1.0))),
            ),
            jsast::assign_stmt(
                jsast::AssignTarget::member(jsast::id("g"), "extra"),
                Expr::Num(9.0),
            ),
            Stmt::Return(Some(rewrap_of("g"))),
        ],
    };
    run_speed_post_opts(&mut extra_prop);
    let printed_ep = jsast::stmt_to_string(&extra_prop);
    assert!(
        printed_ep.contains("buf: g.buf"),
        "NativeVec with extra property written MUST keep rewrap:\n{printed_ep}"
    );
}

#[test]
fn folds_duplicate_strict_eq_with_dead_temp_and_preserves_live_temp() {
    // Positive: `if (a === b) { p = true; } else { n = a; p = n === b; }` -> `p = a === b;`
    let mut dead_temp = Stmt::FunctionDecl {
        name: "eq_dead_temp".to_owned(),
        params: vec!["a".to_owned(), "b".to_owned()],
        body: vec![
            jsast::lets(vec![("n".to_owned(), None), ("p".to_owned(), None)]),
            Stmt::If(
                jsast::binary(BinOp::StrictEq, jsast::id("a"), jsast::id("b")),
                vec![jsast::assign_stmt(
                    jsast::AssignTarget::ident("p"),
                    Expr::Bool(true),
                )],
                Some(vec![
                    jsast::assign_stmt(jsast::AssignTarget::ident("n"), jsast::id("a")),
                    jsast::assign_stmt(
                        jsast::AssignTarget::ident("p"),
                        jsast::binary(BinOp::StrictEq, jsast::id("n"), jsast::id("b")),
                    ),
                ]),
            ),
            Stmt::Return(Some(jsast::id("p"))),
        ],
    };
    run_speed_post_opts(&mut dead_temp);
    let printed_ok = jsast::stmt_to_string(&dead_temp);
    assert!(
        !printed_ok.contains("if (") && printed_ok.contains("p = a === b;"),
        "duplicate === with dead temp must fold to `p = a === b;`:\n{printed_ok}"
    );

    // Negative 1: live `n` read after `if/else` MUST NOT fold.
    let mut live_temp = Stmt::FunctionDecl {
        name: "eq_live_temp".to_owned(),
        params: vec!["a".to_owned(), "b".to_owned()],
        body: vec![
            jsast::lets(vec![("n".to_owned(), None), ("p".to_owned(), None)]),
            Stmt::If(
                jsast::binary(BinOp::StrictEq, jsast::id("a"), jsast::id("b")),
                vec![jsast::assign_stmt(
                    jsast::AssignTarget::ident("p"),
                    Expr::Bool(true),
                )],
                Some(vec![
                    jsast::assign_stmt(jsast::AssignTarget::ident("n"), jsast::id("a")),
                    jsast::assign_stmt(
                        jsast::AssignTarget::ident("p"),
                        jsast::binary(BinOp::StrictEq, jsast::id("n"), jsast::id("b")),
                    ),
                ]),
            ),
            Stmt::Return(Some(jsast::array(vec![jsast::id("p"), jsast::id("n")]))),
        ],
    };
    run_speed_post_opts(&mut live_temp);
    let printed_live = jsast::stmt_to_string(&live_temp);
    assert!(
        printed_live.contains("if ("),
        "duplicate === with live temp read after if/else MUST NOT fold:\n{printed_live}"
    );

    // Negative 2: `E2` reads `n` (`if (a === n) { p = true; } else { n = a; p = n === n; }`) MUST NOT fold.
    let mut aliased_temp = Stmt::FunctionDecl {
        name: "eq_aliased_temp".to_owned(),
        params: vec!["a".to_owned()],
        body: vec![
            jsast::lets(vec![
                ("n".to_owned(), Some(Expr::Num(1.0))),
                ("p".to_owned(), None),
            ]),
            Stmt::If(
                jsast::binary(BinOp::StrictEq, jsast::id("a"), jsast::id("n")),
                vec![jsast::assign_stmt(
                    jsast::AssignTarget::ident("p"),
                    Expr::Bool(true),
                )],
                Some(vec![
                    jsast::assign_stmt(jsast::AssignTarget::ident("n"), jsast::id("a")),
                    jsast::assign_stmt(
                        jsast::AssignTarget::ident("p"),
                        jsast::binary(BinOp::StrictEq, jsast::id("n"), jsast::id("n")),
                    ),
                ]),
            ),
            Stmt::Return(Some(jsast::id("p"))),
        ],
    };
    run_speed_post_opts(&mut aliased_temp);
    let printed_al = jsast::stmt_to_string(&aliased_temp);
    assert!(
        printed_al.contains("if ("),
        "temp overwritten while read by E2 MUST NOT fold:\n{printed_al}"
    );

    // Negative 3: impure `f()` operand MUST NOT fold.
    let mut impure_temp = Stmt::FunctionDecl {
        name: "eq_impure_temp".to_owned(),
        params: vec!["b".to_owned()],
        body: vec![
            jsast::lets(vec![("n".to_owned(), None), ("p".to_owned(), None)]),
            Stmt::If(
                jsast::binary(
                    BinOp::StrictEq,
                    jsast::call(jsast::id("f"), Vec::new()),
                    jsast::id("b"),
                ),
                vec![jsast::assign_stmt(
                    jsast::AssignTarget::ident("p"),
                    Expr::Bool(true),
                )],
                Some(vec![
                    jsast::assign_stmt(
                        jsast::AssignTarget::ident("n"),
                        jsast::call(jsast::id("f"), Vec::new()),
                    ),
                    jsast::assign_stmt(
                        jsast::AssignTarget::ident("p"),
                        jsast::binary(BinOp::StrictEq, jsast::id("n"), jsast::id("b")),
                    ),
                ]),
            ),
            Stmt::Return(Some(jsast::id("p"))),
        ],
    };
    run_speed_post_opts(&mut impure_temp);
    let printed_imp = jsast::stmt_to_string(&impure_temp);
    assert!(
        printed_imp.contains("if ("),
        "impure call in temp-copy === MUST NOT fold:\n{printed_imp}"
    );
}

#[test]
fn unwraps_multi_write_string_wrapper_across_branches_and_fails_closed() {
    // 1. Positive A: Multi-write `{ s: ... }` across `if/else` join unboxes completely.
    let mut join_ok = Stmt::FunctionDecl {
        name: "str_join".to_owned(),
        params: vec!["cond".to_owned(), "x".to_owned()],
        body: vec![
            jsast::lets(vec![("e".to_owned(), None)]),
            Stmt::If(
                jsast::id("cond"),
                vec![jsast::assign_stmt(
                    jsast::AssignTarget::ident("e"),
                    jsast::object_of(vec![(
                        "s",
                        jsast::call(jsast::id("to_low"), vec![jsast::id("x")]),
                    )]),
                )],
                Some(vec![jsast::assign_stmt(
                    jsast::AssignTarget::ident("e"),
                    jsast::object_of(vec![("s", jsast::string(""))]),
                )]),
            ),
            Stmt::Return(Some(jsast::member(jsast::id("e"), "s"))),
        ],
    };
    run_speed_post_opts(&mut join_ok);
    let p_ok = jsast::stmt_to_string(&join_ok);
    assert!(
        !p_ok.contains("{ s:") && !p_ok.contains("e.s"),
        "multi-write {{ s: ... }} across if/else must unbox:\n{p_ok}"
    );

    // 2. Positive B: Labeled block with `{ s: ... }` and cold copy `f = { s: "" }; write(f); e = f;`
    //    followed immediately by `return e.s;` (no intervening call/heap-write).
    let mut copy_ok = Stmt::FunctionDecl {
        name: "str_copy_join".to_owned(),
        params: vec!["cond".to_owned(), "x".to_owned()],
        body: vec![
            jsast::lets(vec![("e".to_owned(), None), ("f".to_owned(), None)]),
            Stmt::Labeled(
                "blk".to_owned(),
                Box::new(Stmt::Block(vec![
                    Stmt::If(
                        jsast::id("cond"),
                        vec![
                            jsast::assign_stmt(
                                jsast::AssignTarget::ident("e"),
                                jsast::object_of(vec![("s", jsast::id("x"))]),
                            ),
                            Stmt::Break(Some("blk".to_owned())),
                        ],
                        None,
                    ),
                    jsast::assign_stmt(
                        jsast::AssignTarget::ident("f"),
                        jsast::object_of(vec![("s", jsast::string(""))]),
                    ),
                    Stmt::ExprStmt(jsast::call(jsast::id("fmt_write"), vec![jsast::id("f")])),
                    jsast::assign_stmt(jsast::AssignTarget::ident("e"), jsast::id("f")),
                ])),
            ),
            Stmt::Return(Some(jsast::member(jsast::id("e"), "s"))),
        ],
    };
    run_speed_post_opts(&mut copy_ok);
    let p_copy = jsast::stmt_to_string(&copy_ok);
    assert!(
        p_copy.contains("e = f.s;") && !p_copy.contains("return e.s;"),
        "multi-write with safe trailing copy must unwrap to e = f.s and return e:\n{p_copy}"
    );

    // 3. Negative A: Intervening call between `e = f;` (where `f` escaped) and `return e.s;` MUST
    //    fail closed!
    let mut copy_bad = Stmt::FunctionDecl {
        name: "str_copy_dirty".to_owned(),
        params: vec!["cond".to_owned(), "x".to_owned()],
        body: vec![
            jsast::lets(vec![("e".to_owned(), None), ("f".to_owned(), None)]),
            Stmt::If(
                jsast::id("cond"),
                vec![jsast::assign_stmt(
                    jsast::AssignTarget::ident("e"),
                    jsast::object_of(vec![("s", jsast::id("x"))]),
                )],
                Some(vec![
                    jsast::assign_stmt(
                        jsast::AssignTarget::ident("f"),
                        jsast::object_of(vec![("s", jsast::string(""))]),
                    ),
                    Stmt::ExprStmt(jsast::call(jsast::id("stash_f"), vec![jsast::id("f")])),
                    jsast::assign_stmt(jsast::AssignTarget::ident("e"), jsast::id("f")),
                ]),
            ),
            Stmt::ExprStmt(jsast::call(jsast::id("mutate_stashed_f"), Vec::new())),
            Stmt::Return(Some(jsast::member(jsast::id("e"), "s"))),
        ],
    };
    run_speed_post_opts(&mut copy_bad);
    let p_bad = jsast::stmt_to_string(&copy_bad);
    assert!(
        p_bad.contains("return e.s;"),
        "intervening call after escaped copy must fail closed:\n{p_bad}"
    );

    // 4. Negative B: Unassigned path (`if (cond) { e = { s: "a" }; }` without `else`) MUST fail
    //    closed (reading `undefined.s` throws TypeError)!
    let mut undef_bad = Stmt::FunctionDecl {
        name: "str_maybe_undef".to_owned(),
        params: vec!["c1".to_owned(), "c2".to_owned()],
        body: vec![
            jsast::lets(vec![("e".to_owned(), None)]),
            Stmt::If(
                jsast::id("c1"),
                vec![jsast::assign_stmt(
                    jsast::AssignTarget::ident("e"),
                    jsast::object_of(vec![("s", jsast::string("a"))]),
                )],
                Some(vec![Stmt::If(
                    jsast::id("c2"),
                    vec![jsast::assign_stmt(
                        jsast::AssignTarget::ident("e"),
                        jsast::object_of(vec![("s", jsast::string("b"))]),
                    )],
                    None,
                )]),
            ),
            Stmt::Return(Some(jsast::member(jsast::id("e"), "s"))),
        ],
    };
    run_speed_post_opts(&mut undef_bad);
    let p_undef = jsast::stmt_to_string(&undef_bad);
    assert!(
        p_undef.contains("return e.s;"),
        "possibly-unassigned multi-write object must fail closed:\n{p_undef}"
    );
}

#[test]
fn coalesces_consecutive_string_appends_and_preserves_numeric_and_alias_semantics() {
    use mires_jsast::jsast::{AssignTarget, CompoundOp};

    // 1. Positive A (`dagre` edge key pattern): `c = h; c += "\x01"; c += b; c += "\x01";`
    //    -> `c = h + "\x01" + b + "\x01";`
    let mut dagre_key = Stmt::FunctionDecl {
        name: "edge_key".to_owned(),
        params: vec!["h".to_owned(), "b".to_owned()],
        body: vec![
            jsast::lets(vec![("c".to_owned(), None)]),
            jsast::assign_stmt(AssignTarget::ident("c"), jsast::id("h")),
            Stmt::ExprStmt(jsast::compound_assign(
                CompoundOp::Add,
                AssignTarget::ident("c"),
                jsast::string("\x01"),
            )),
            Stmt::ExprStmt(jsast::compound_assign(
                CompoundOp::Add,
                AssignTarget::ident("c"),
                jsast::id("b"),
            )),
            Stmt::ExprStmt(jsast::compound_assign(
                CompoundOp::Add,
                AssignTarget::ident("c"),
                jsast::string("\x01"),
            )),
            Stmt::Return(Some(jsast::id("c"))),
        ],
    };
    run_speed_post_opts(&mut dagre_key);
    let p_dagre = jsast::stmt_to_string(&dagre_key);
    assert!(
        !p_dagre.contains("+=") && p_dagre.contains("h + \"\\x01\" + b + \"\\x01\""),
        "dagre edge key appends must coalesce into single concat:\n{p_dagre}"
    );

    // 2. Positive B: Standalone `c += "\x01"; c += b; c += "\x01";` (when `c` is a local from
    //    before an `if`) coalesces to `c += "\x01" + b + "\x01";`.
    let mut standalone = Stmt::FunctionDecl {
        name: "append_chain".to_owned(),
        params: vec!["cond".to_owned(), "b".to_owned()],
        body: vec![
            jsast::lets(vec![("c".to_owned(), None)]),
            Stmt::If(
                jsast::id("cond"),
                vec![jsast::assign_stmt(
                    AssignTarget::ident("c"),
                    jsast::string("p"),
                )],
                Some(vec![jsast::assign_stmt(
                    AssignTarget::ident("c"),
                    jsast::string("q"),
                )]),
            ),
            Stmt::ExprStmt(jsast::compound_assign(
                CompoundOp::Add,
                AssignTarget::ident("c"),
                jsast::string(":"),
            )),
            Stmt::ExprStmt(jsast::compound_assign(
                CompoundOp::Add,
                AssignTarget::ident("c"),
                jsast::id("b"),
            )),
            Stmt::ExprStmt(jsast::compound_assign(
                CompoundOp::Add,
                AssignTarget::ident("c"),
                jsast::string("!"),
            )),
            Stmt::Return(Some(jsast::id("c"))),
        ],
    };
    run_speed_post_opts(&mut standalone);
    let p_st = jsast::stmt_to_string(&standalone);
    assert_eq!(
        p_st.matches("+=").count(),
        1,
        "three consecutive string appends must merge into one +=:\n{p_st}"
    );

    // 3. Positive C: Member string literal appends `x.s += "a"; x.s += "b";` fold to `x.s += "ab";`.
    let mut mem_str = Stmt::FunctionDecl {
        name: "mem_append".to_owned(),
        params: vec!["obj".to_owned()],
        body: vec![
            jsast::lets(vec![("x".to_owned(), Some(jsast::id("obj")))]),
            Stmt::ExprStmt(jsast::compound_assign(
                CompoundOp::Add,
                AssignTarget::member(jsast::id("x"), "s"),
                jsast::string("foo"),
            )),
            Stmt::ExprStmt(jsast::compound_assign(
                CompoundOp::Add,
                AssignTarget::member(jsast::id("x"), "s"),
                jsast::string("bar"),
            )),
            Stmt::Return(Some(jsast::id("x"))),
        ],
    };
    run_speed_post_opts(&mut mem_str);
    let p_mem = jsast::stmt_to_string(&mem_str);
    assert!(
        p_mem.contains("+= \"foobar\""),
        "consecutive member string literal appends must fold to += \"foobar\":\n{p_mem}"
    );

    // 4. Negative A: Numeric + string `c = 1; c += 2; c += "x";` MUST preserve `"3x"` (NOT `"12x"`!).
    let mut num_then_str = Stmt::FunctionDecl {
        name: "num_str".to_owned(),
        params: vec!["n".to_owned()],
        body: vec![
            jsast::lets(vec![("c".to_owned(), None)]),
            jsast::assign_stmt(AssignTarget::ident("c"), jsast::id("n")),
            Stmt::ExprStmt(jsast::compound_assign(
                CompoundOp::Add,
                AssignTarget::ident("c"),
                jsast::num(2.0),
            )),
            Stmt::ExprStmt(jsast::compound_assign(
                CompoundOp::Add,
                AssignTarget::ident("c"),
                jsast::string("x"),
            )),
            Stmt::Return(Some(jsast::id("c"))),
        ],
    };
    run_speed_post_opts(&mut num_then_str);
    let p_ns = jsast::stmt_to_string(&num_then_str);
    assert!(
        !p_ns.contains("2 + \"x\""),
        "numeric += followed by string += must NOT reassociate into 2 + \"x\":\n{p_ns}"
    );

    // 5. Negative B: String + two numbers `c += "x"; c += a; c += b;` MUST NOT merge `a + b`!
    let mut str_then_two_unk = Stmt::FunctionDecl {
        name: "str_nums".to_owned(),
        params: vec!["init".to_owned(), "a".to_owned(), "b".to_owned()],
        body: vec![
            jsast::lets(vec![("c".to_owned(), Some(jsast::id("init")))]),
            Stmt::ExprStmt(jsast::compound_assign(
                CompoundOp::Add,
                AssignTarget::ident("c"),
                jsast::id("a"),
            )),
            Stmt::ExprStmt(jsast::compound_assign(
                CompoundOp::Add,
                AssignTarget::ident("c"),
                jsast::id("b"),
            )),
            Stmt::Return(Some(jsast::id("c"))),
        ],
    };
    run_speed_post_opts(&mut str_then_two_unk);
    let p_su = jsast::stmt_to_string(&str_then_two_unk);
    assert!(
        !p_su.contains("a + b"),
        "non-proven-string += a; += b must NOT reassociate into a + b:\n{p_su}"
    );

    // 6. Negative C: Aliased member append `x.s += "a"; x.s += y.s;` MUST NOT coalesce (`y === x`)!
    let mut alias_mem = Stmt::FunctionDecl {
        name: "alias_mem".to_owned(),
        params: vec!["x_in".to_owned(), "y".to_owned()],
        body: vec![
            jsast::lets(vec![("x".to_owned(), Some(jsast::id("x_in")))]),
            Stmt::ExprStmt(jsast::compound_assign(
                CompoundOp::Add,
                AssignTarget::member(jsast::id("x"), "s"),
                jsast::string("a"),
            )),
            Stmt::ExprStmt(jsast::compound_assign(
                CompoundOp::Add,
                AssignTarget::member(jsast::id("x"), "s"),
                jsast::member(jsast::id("y"), "s"),
            )),
            Stmt::Return(Some(jsast::id("x"))),
        ],
    };
    run_speed_post_opts(&mut alias_mem);
    let p_am = jsast::stmt_to_string(&alias_mem);
    assert_eq!(
        p_am.matches("+=").count(),
        2,
        "member append reading potentially-aliased y.s must NOT coalesce:\n{p_am}"
    );
}

#[test]
fn unboxes_non_escaping_single_slot_cell_arrays_and_fails_closed() {
    // 1. Positive A (`react-flow` `$bU` `Handle` pattern):
    //    `k = []; if (a === 0) { k[0] = "source"; } else { k[0] = "target"; } return "x-" + k[0];`
    let mut handle_cell = Stmt::FunctionDecl {
        name: "handle_cell".to_owned(),
        params: vec!["a".to_owned()],
        body: vec![
            jsast::lets(vec![("k".to_owned(), None)]),
            jsast::assign_stmt(jsast::AssignTarget::ident("k"), jsast::array(Vec::new())),
            Stmt::If(
                jsast::binary(BinOp::StrictEq, jsast::id("a"), jsast::num(0.0)),
                vec![jsast::assign_stmt(
                    jsast::AssignTarget::index(jsast::id("k"), jsast::num(0.0)),
                    jsast::string("source"),
                )],
                Some(vec![jsast::assign_stmt(
                    jsast::AssignTarget::index(jsast::id("k"), jsast::num(0.0)),
                    jsast::string("target"),
                )]),
            ),
            Stmt::Return(Some(jsast::binary(
                BinOp::Add,
                jsast::string("x-"),
                jsast::index(jsast::id("k"), jsast::num(0.0)),
            ))),
        ],
    };
    run_speed_post_opts(&mut handle_cell);
    let p_ok = jsast::stmt_to_string(&handle_cell);
    assert!(
        !p_ok.contains("[]") && !p_ok.contains("k[0]"),
        "non-escaping single-slot cell array must unbox to scalar local:\n{p_ok}"
    );

    // 2. Negative A: Calling `k[0]()` observes `this === k` -> MUST fail closed!
    let mut method_call_cell = Stmt::FunctionDecl {
        name: "method_call_cell".to_owned(),
        params: vec!["fn_val".to_owned()],
        body: vec![
            jsast::lets(vec![("k".to_owned(), None)]),
            jsast::assign_stmt(
                jsast::AssignTarget::ident("k"),
                jsast::array(vec![jsast::id("fn_val")]),
            ),
            Stmt::Return(Some(jsast::call(
                jsast::index(jsast::id("k"), jsast::num(0.0)),
                Vec::new(),
            ))),
        ],
    };
    run_speed_post_opts(&mut method_call_cell);
    let p_mc = jsast::stmt_to_string(&method_call_cell);
    assert!(
        p_mc.contains("[fn_val]") && p_mc.contains("k[0]()"),
        "k[0]() call observes Array `this` binding and must fail closed:\n{p_mc}"
    );

    // 3. Negative B: Escaping `k` passed to a call MUST fail closed!
    let mut escaping_cell = Stmt::FunctionDecl {
        name: "escaping_cell".to_owned(),
        params: vec!["v".to_owned()],
        body: vec![
            jsast::lets(vec![("k".to_owned(), None)]),
            jsast::assign_stmt(jsast::AssignTarget::ident("k"), jsast::array(Vec::new())),
            jsast::assign_stmt(
                jsast::AssignTarget::index(jsast::id("k"), jsast::num(0.0)),
                jsast::id("v"),
            ),
            Stmt::ExprStmt(jsast::call(jsast::id("escape"), vec![jsast::id("k")])),
            Stmt::Return(Some(jsast::index(jsast::id("k"), jsast::num(0.0)))),
        ],
    };
    run_speed_post_opts(&mut escaping_cell);
    let p_esc = jsast::stmt_to_string(&escaping_cell);
    assert!(
        p_esc.contains("k = []") && p_esc.contains("k[0]"),
        "escaping cell array must fail closed:\n{p_esc}"
    );

    // 4. Negative C: Non-zero index `k[1]` MUST fail closed!
    let mut multi_idx_cell = Stmt::FunctionDecl {
        name: "multi_idx_cell".to_owned(),
        params: vec!["v".to_owned()],
        body: vec![
            jsast::lets(vec![("k".to_owned(), None)]),
            jsast::assign_stmt(jsast::AssignTarget::ident("k"), jsast::array(Vec::new())),
            jsast::assign_stmt(
                jsast::AssignTarget::index(jsast::id("k"), jsast::num(0.0)),
                jsast::id("v"),
            ),
            jsast::assign_stmt(
                jsast::AssignTarget::index(jsast::id("k"), jsast::num(1.0)),
                jsast::num(2.0),
            ),
            Stmt::Return(Some(jsast::index(jsast::id("k"), jsast::num(0.0)))),
        ],
    };
    run_speed_post_opts(&mut multi_idx_cell);
    let p_mi = jsast::stmt_to_string(&multi_idx_cell);
    assert!(
        p_mi.contains("k = []") && p_mi.contains("k[0]"),
        "cell array accessing index 1 must fail closed:\n{p_mi}"
    );
}

#[test]
fn folds_flow_zero_add_bool_ternary_and_arrow_iifes_and_fails_closed() {
    use mires_jsast::jsast::AssignTarget;

    // 1. Positive A: flow-sensitive `0 + x` / `x + 0` on loop-assigned uninit local `A` and
    //    `if`/`else`-merged int local `m`.
    let mut flow_zero = Stmt::FunctionDecl {
        name: "flow_zero".to_owned(),
        params: vec!["l".to_owned(), "cond".to_owned()],
        body: vec![
            jsast::lets(vec![
                ("A".to_owned(), None),
                ("m".to_owned(), None),
                ("out".to_owned(), Some(jsast::num(0.0))),
            ]),
            Stmt::LoopForever(vec![
                jsast::assign_stmt(
                    AssignTarget::ident("A"),
                    jsast::binary(
                        BinOp::UShr,
                        jsast::binary(
                            BinOp::Sub,
                            jsast::binary(BinOp::UShr, jsast::id("l"), jsast::num(0.0)),
                            jsast::num(1.0),
                        ),
                        jsast::num(0.0),
                    ),
                ),
                jsast::assign_stmt(
                    AssignTarget::ident("out"),
                    jsast::binary(BinOp::Add, jsast::num(0.0), jsast::id("A")),
                ),
                Stmt::Break(None),
            ]),
            Stmt::If(
                jsast::id("cond"),
                vec![jsast::assign_stmt(
                    AssignTarget::ident("m"),
                    jsast::binary(BinOp::BitOr, jsast::id("l"), jsast::num(0.0)),
                )],
                Some(vec![jsast::assign_stmt(
                    AssignTarget::ident("m"),
                    jsast::num(7.0),
                )]),
            ),
            Stmt::Return(Some(jsast::binary(
                BinOp::Add,
                jsast::binary(BinOp::Add, jsast::id("out"), jsast::num(0.0)),
                jsast::binary(BinOp::Add, jsast::num(0.0), jsast::id("m")),
            ))),
        ],
    };
    let flow_zero_orig = jsast::stmt_to_string(&flow_zero);
    run_speed_post_opts(&mut flow_zero);
    let flow_zero_opt = jsast::stmt_to_string(&flow_zero);
    assert!(
        !flow_zero_opt.contains("0 +") && !flow_zero_opt.contains("+ 0"),
        "loop-assigned and if/else-merged int locals must drop dead `0 + x` / `x + 0`:\n{flow_zero_opt}"
    );

    // 2. Negative A: unknown param, string-assigned branch, `-0.0`, loop-break string write,
    //    and embedded `(x = "s", 0 + x)` MUST NOT drop `0 +`.
    let mut zero_neg = Stmt::FunctionDecl {
        name: "zero_neg".to_owned(),
        params: vec!["u".to_owned(), "flag".to_owned()],
        body: vec![
            jsast::lets(vec![
                ("x".to_owned(), Some(jsast::num(1.0))),
                ("y".to_owned(), None),
                ("z".to_owned(), Some(jsast::num(2.0))),
                ("w".to_owned(), Some(jsast::num(3.0))),
            ]),
            Stmt::If(
                jsast::id("flag"),
                vec![jsast::assign_stmt(
                    AssignTarget::ident("y"),
                    jsast::num(1.0),
                )],
                Some(vec![jsast::assign_stmt(
                    AssignTarget::ident("y"),
                    jsast::string("a"),
                )]),
            ),
            Stmt::LoopForever(vec![
                Stmt::If(
                    jsast::id("flag"),
                    vec![
                        jsast::assign_stmt(AssignTarget::ident("w"), jsast::string("brk")),
                        Stmt::Break(None),
                    ],
                    None,
                ),
                jsast::assign_stmt(AssignTarget::ident("w"), jsast::num(4.0)),
                Stmt::Break(None),
            ]),
            Stmt::Return(Some(jsast::array(vec![
                jsast::binary(BinOp::Add, jsast::num(0.0), jsast::id("u")),
                jsast::binary(BinOp::Add, jsast::num(0.0), jsast::id("y")),
                jsast::binary(BinOp::Add, jsast::num(0.0), jsast::num(-0.0)),
                jsast::seq(vec![
                    jsast::assign(AssignTarget::ident("z"), jsast::string("s")),
                    jsast::binary(BinOp::Add, jsast::num(0.0), jsast::id("z")),
                ]),
                jsast::binary(BinOp::Add, jsast::num(0.0), jsast::id("w")),
                jsast::binary(BinOp::Add, jsast::num(0.0), jsast::id("x")),
            ]))),
        ],
    };
    let zero_neg_orig = jsast::stmt_to_string(&zero_neg);
    run_speed_post_opts(&mut zero_neg);
    let zero_neg_opt = jsast::stmt_to_string(&zero_neg);
    assert!(
        zero_neg_opt.contains("0 + u")
            && zero_neg_opt.contains("0 + y")
            && zero_neg_opt.contains("0 + z")
            && zero_neg_opt.contains("0 + w"),
        "unknown/string/loop-break/embedded-assigned operands must preserve `0 +`:\n{zero_neg_opt}"
    );

    // 3. Positive B & Negative B: boolean-to-int ternary comparisons & `!(a === b)` folding.
    let mut bool_tern = Stmt::FunctionDecl {
        name: "bool_tern".to_owned(),
        params: vec![
            "a".to_owned(),
            "g".to_owned(),
            "m".to_owned(),
            "side".to_owned(),
        ],
        body: vec![Stmt::Return(Some(jsast::array(vec![
            // `(a === 0 ? 0 : 1) === 1` -> `a !== 0`
            jsast::binary(
                BinOp::StrictEq,
                jsast::cond(
                    jsast::binary(BinOp::StrictEq, jsast::id("a"), jsast::num(0.0)),
                    jsast::num(0.0),
                    jsast::num(1.0),
                ),
                jsast::num(1.0),
            ),
            // `!((g === null ? 0 : 1) === 1)` -> `g === null`
            jsast::unary(
                UnOp::Not,
                jsast::binary(
                    BinOp::StrictEq,
                    jsast::cond(
                        jsast::binary(BinOp::StrictEq, jsast::id("g"), Expr::Null),
                        jsast::num(0.0),
                        jsast::num(1.0),
                    ),
                    jsast::num(1.0),
                ),
            ),
            // `(m === null ? 0 : 1) === 1` -> `m !== null`
            jsast::binary(
                BinOp::StrictEq,
                jsast::cond(
                    jsast::binary(BinOp::StrictEq, jsast::id("m"), Expr::Null),
                    jsast::num(0.0),
                    jsast::num(1.0),
                ),
                jsast::num(1.0),
            ),
            // Negative: `(side() ? 1 : 1) === 1` must NOT drop `side()`!
            jsast::binary(
                BinOp::StrictEq,
                jsast::cond(
                    jsast::call(jsast::id("side"), Vec::new()),
                    jsast::num(1.0),
                    jsast::num(1.0),
                ),
                jsast::num(1.0),
            ),
        ])))],
    };
    let bool_tern_orig = jsast::stmt_to_string(&bool_tern);
    run_speed_post_opts(&mut bool_tern);
    let bool_tern_opt = jsast::stmt_to_string(&bool_tern);
    assert!(
        bool_tern_opt.contains("a !== 0")
            && bool_tern_opt.contains("g === null")
            && bool_tern_opt.contains("m !== null")
            && bool_tern_opt.contains("side()"),
        "boolean-to-int ternary comparisons must fold cleanly while preserving side effects:\n{bool_tern_opt}"
    );
    assert!(
        !bool_tern_opt.contains("? 0 : 1"),
        "redundant `? 0 : 1` ternaries must be eliminated:\n{bool_tern_opt}"
    );

    // 4. Positive C & Negative C: single-argument arrow IIFEs (`(e => e === 0 ? 0 : e)(w + 1 | 0)`
    //    and single-use pure beta-reduction), failing closed on `-0.0` / unknown arg.
    let mut arrow_iife = Stmt::FunctionDecl {
        name: "arrow_iife".to_owned(),
        params: vec!["w".to_owned(), "unk".to_owned()],
        body: vec![Stmt::Return(Some(jsast::array(vec![
            // Positive: `(e => e === 0 ? 0 : e)(w + 1 | 0)` -> `w + 1 | 0`
            jsast::call(
                jsast::arrow(
                    vec!["e".to_owned()],
                    jsast::cond(
                        jsast::binary(BinOp::StrictEq, jsast::id("e"), jsast::num(0.0)),
                        jsast::num(0.0),
                        jsast::id("e"),
                    ),
                ),
                vec![jsast::binary(
                    BinOp::BitOr,
                    jsast::binary(BinOp::Add, jsast::id("w"), jsast::num(1.0)),
                    jsast::num(0.0),
                )],
            ),
            // Positive: single-use pure arrow IIFE `(e => e + 2)(w | 0)` -> `(w | 0) + 2`
            jsast::call(
                jsast::arrow(
                    vec!["e".to_owned()],
                    jsast::binary(BinOp::Add, jsast::id("e"), jsast::num(2.0)),
                ),
                vec![jsast::binary(BinOp::BitOr, jsast::id("w"), jsast::num(0.0))],
            ),
            // Negative: unknown arg could be `-0.0` (`-0 === 0 ? 0 : -0` is `+0`, NOT `-0`)!
            jsast::call(
                jsast::arrow(
                    vec!["e".to_owned()],
                    jsast::cond(
                        jsast::binary(BinOp::StrictEq, jsast::id("e"), jsast::num(0.0)),
                        jsast::num(0.0),
                        jsast::id("e"),
                    ),
                ),
                vec![jsast::id("unk")],
            ),
        ])))],
    };
    let arrow_iife_orig = jsast::stmt_to_string(&arrow_iife);
    run_speed_post_opts(&mut arrow_iife);
    let arrow_iife_opt = jsast::stmt_to_string(&arrow_iife);
    assert_eq!(
        arrow_iife_opt.matches("=>").count(),
        1,
        "only the negative unknown-arg `-0.0`-sensitive IIFE should remain:\n{arrow_iife_opt}"
    );

    // Execute original vs optimized versions in Node to verify exact JS equivalence (incl. Object.is)!
    let script = format!(
        "const assert = require('node:assert/strict');\n\
         const orig = (() => {{ {flow_zero_orig}\n{zero_neg_orig}\n{bool_tern_orig}\n{arrow_iife_orig}\nreturn {{ flow_zero, zero_neg, bool_tern, arrow_iife }}; }})();\n\
         const opt = (() => {{ {flow_zero_opt}\n{zero_neg_opt}\n{bool_tern_opt}\n{arrow_iife_opt}\nreturn {{ flow_zero, zero_neg, bool_tern, arrow_iife }}; }})();\n\
         for (const [l, c] of [[5, true], [0, false], [4294967295, true]]) {{\n\
           assert.strictEqual(opt.flow_zero(l, c), orig.flow_zero(l, c));\n\
         }}\n\
         for (const [u, f] of [['foo', false], [-0, true], [3, true]]) {{\n\
           const a = orig.zero_neg(u, f), b = opt.zero_neg(u, f);\n\
           assert.strictEqual(a.length, b.length);\n\
           for (let i = 0; i < a.length; i++) assert.ok(Object.is(a[i], b[i]), `zero_neg[${{i}}]: ${{a[i]}} vs ${{b[i]}}`);\n\
         }}\n\
         let c1 = 0, c2 = 0;\n\
         for (const [a, g, m] of [[0, null, null], [1, null, 2], [0, 3, null], [7, 8, 9]]) {{\n\
           assert.deepStrictEqual(opt.bool_tern(a, g, m, () => (++c2, false)), orig.bool_tern(a, g, m, () => (++c1, false)));\n\
         }}\n\
         assert.strictEqual(c1, c2);\n\
         for (const [w, unk] of [[0, -0], [-1, 0], [41, 99]]) {{\n\
           const a = orig.arrow_iife(w, unk), b = opt.arrow_iife(w, unk);\n\
           assert.strictEqual(a.length, b.length);\n\
           for (let i = 0; i < a.length; i++) assert.ok(Object.is(a[i], b[i]), `arrow_iife[${{i}}]: ${{a[i]}} vs ${{b[i]}}`);\n\
         }}\n"
    );
    let out = std::process::Command::new("node")
        .arg("-e")
        .arg(&script)
        .output()
        .expect("node must execute");
    assert!(
        out.status.success(),
        "post_opt fold Node equivalence failed:\n{}\nscript:\n{script}",
        String::from_utf8_lossy(&out.stderr)
    );
}

#[test]
fn collapses_post_coalesce_ephemeral_rt_box_and_fails_closed() {
    use mires_jsast::jsast::AssignTarget;

    let mk_rt_box = |arg: Expr| jsast::call(jsast::member(jsast::id("__rt"), "box"), vec![arg]);
    let mk_box_deref = |var: &str, arg: Expr| {
        jsast::seq(vec![
            jsast::assign(AssignTarget::ident(var), mk_rt_box(arg)),
            jsast::index(
                jsast::member(jsast::id(var), "$b"),
                jsast::member(jsast::id(var), "$o"),
            ),
        ])
    };

    // 1. Positive A: directly coalesced `d = { $p: (d = __rt.box(d), d.$b[d.$o]), $m: m };`
    let mut direct_pos = Stmt::FunctionDecl {
        name: "direct_pos".to_owned(),
        params: vec!["d".to_owned(), "m".to_owned()],
        body: vec![
            jsast::assign_stmt(
                AssignTarget::ident("d"),
                jsast::object_of(vec![
                    ("$p", mk_box_deref("d", jsast::id("d"))),
                    ("$m", jsast::id("m")),
                ]),
            ),
            Stmt::Return(Some(jsast::id("d"))),
        ],
    };
    let direct_orig = jsast::stmt_to_string(&direct_pos);
    run_speed_post_opts(&mut direct_pos);
    let direct_opt = jsast::stmt_to_string(&direct_pos);
    assert!(
        !direct_opt.contains("__rt.box") && direct_opt.contains("$p: d"),
        "overwritten ephemeral __rt.box deref must collapse directly to inner value:\n{direct_opt}"
    );

    // 2. Positive B: exposed AFTER local coalescing merges dead temp `t` into `d`!
    let mut post_coal = Stmt::FunctionDecl {
        name: "post_coal".to_owned(),
        params: vec!["d_in".to_owned(), "m".to_owned()],
        body: vec![
            jsast::lets(vec![("d".to_owned(), None), ("t".to_owned(), None)]),
            jsast::assign_stmt(AssignTarget::ident("d"), jsast::id("d_in")),
            jsast::assign_stmt(
                AssignTarget::ident("d"),
                jsast::object_of(vec![
                    ("$p", mk_box_deref("t", jsast::id("d"))),
                    ("$m", jsast::id("m")),
                ]),
            ),
            Stmt::Return(Some(jsast::id("d"))),
        ],
    };
    coalesce_disjoint_locals_decl(&mut post_coal, CoalescePolicy::Size);
    let post_coal_opt = jsast::stmt_to_string(&post_coal);
    assert!(
        !post_coal_opt.contains("__rt.box") && post_coal_opt.contains("$p: d"),
        "ephemeral __rt.box exposed by local coalescing must collapse:\n{post_coal_opt}"
    );

    // 3. Negative A: `d` is read AFTER the box assignment in the SAME RHS -> MUST NOT collapse!
    let mut later_read = Stmt::FunctionDecl {
        name: "later_read".to_owned(),
        params: vec!["d".to_owned()],
        body: vec![
            jsast::assign_stmt(
                AssignTarget::ident("d"),
                jsast::object_of(vec![
                    ("$p", mk_box_deref("d", jsast::id("d"))),
                    ("$m", jsast::id("d")),
                ]),
            ),
            Stmt::Return(Some(jsast::id("d"))),
        ],
    };
    let later_orig = jsast::stmt_to_string(&later_read);
    run_speed_post_opts(&mut later_read);
    let later_opt = jsast::stmt_to_string(&later_read);
    assert!(
        later_opt.contains("__rt.box"),
        "later read of `d` in the same RHS observes the box object and must fail closed:\n{later_opt}"
    );

    // 4. Negative B: inside `try` where a later property expression may throw and `catch` reads `d`!
    let mut in_try = Stmt::FunctionDecl {
        name: "in_try".to_owned(),
        params: vec!["d".to_owned(), "boom".to_owned()],
        body: vec![
            Stmt::TryCatch {
                body: vec![jsast::assign_stmt(
                    AssignTarget::ident("d"),
                    jsast::object_of(vec![
                        ("$p", mk_box_deref("d", jsast::id("d"))),
                        ("$m", jsast::call(jsast::id("boom"), Vec::new())),
                    ]),
                )],
                binding: "e".to_owned(),
                handler: vec![Stmt::Return(Some(jsast::id("d")))],
            },
            Stmt::Return(Some(jsast::id("d"))),
        ],
    };
    let try_orig = jsast::stmt_to_string(&in_try);
    run_speed_post_opts(&mut in_try);
    let try_opt = jsast::stmt_to_string(&in_try);
    assert!(
        try_opt.contains("__rt.box"),
        "assignment inside `try` body can observe intermediate `d` on throw and must fail closed:\n{try_opt}"
    );

    // Execute all cases in Node verifying exact behavior!
    let script = format!(
        "const assert = require('node:assert/strict');\n\
         const __rt = {{ box(v) {{ return {{ $b: [v], $o: 0 }}; }} }};\n\
         const orig = (() => {{ {direct_orig}\n{later_orig}\n{try_orig}\nreturn {{ direct_pos, later_read, in_try }}; }})();\n\
         const opt = (() => {{ {direct_opt}\n{post_coal_opt}\n{later_opt}\n{try_opt}\nreturn {{ direct_pos, post_coal, later_read, in_try }}; }})();\n\
         assert.deepStrictEqual(opt.direct_pos(42, 'meta'), orig.direct_pos(42, 'meta'));\n\
         assert.deepStrictEqual(opt.post_coal(42, 'meta'), orig.direct_pos(42, 'meta'));\n\
         assert.deepStrictEqual(opt.later_read(42), orig.later_read(42));\n\
         assert.deepStrictEqual(opt.in_try(42, () => {{ throw new Error('x'); }}), orig.in_try(42, () => {{ throw new Error('x'); }}));\n"
    );
    let out = std::process::Command::new("node")
        .arg("-e")
        .arg(&script)
        .output()
        .expect("node must execute");
    assert!(
        out.status.success(),
        "ephemeral __rt.box collapse Node equivalence failed:\n{}\nscript:\n{script}",
        String::from_utf8_lossy(&out.stderr)
    );
}
