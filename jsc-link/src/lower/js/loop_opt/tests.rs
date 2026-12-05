#![allow(
    clippy::too_many_lines,
    reason = "unit tests build multi-statement loop AST fixtures inline"
)]

use std::collections::HashSet;

use mires_jsast::jsast::{self, BinOp, Expr, Stmt, UnOp};

use super::super::ast_util::collect_fn_locals;
use super::hoist_loop_invariant_props;

fn run_licm(decl: &mut Stmt, immutable_slices: &HashSet<String>) {
    let Stmt::FunctionDecl { params, body, .. } = decl else {
        panic!("expected FunctionDecl");
    };
    let (mut local_names, _) = collect_fn_locals(params, body);
    let mut extra_decls = Vec::new();
    hoist_loop_invariant_props(body, &mut local_names, &mut extra_decls, immutable_slices);
    if !extra_decls.is_empty() {
        if let Some(Stmt::Lets(existing)) = body.first_mut() {
            existing.extend(extra_decls);
        } else {
            body.insert(0, jsast::lets(extra_decls));
        }
    }
}

#[test]
fn hoists_slice_props_across_bounds_checks() {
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
    run_licm(&mut decl, &HashSet::new());
    let s = jsast::stmt_to_string(&decl);
    assert!(s.contains("$hb_0 = a.buf;"), "expected a.buf hoisted: {s}");
    assert!(s.contains("$ho_0 = a.off;"), "expected a.off hoisted: {s}");
    let while_pos = s.find("while (j < bh)").expect("while preserved");
    assert!(
        !s[while_pos..].contains("a.buf") && !s[while_pos..].contains("a.off"),
        "expected hoisted buf/off removed from loop body: {s}"
    );
}

#[test]
fn hoists_slice_props_from_as_mut_slice_in_labeled_loop() {
    let mut decl = Stmt::FunctionDecl {
        name: "probe_loop".to_owned(),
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
    run_licm(&mut decl, &HashSet::new());
    let s = jsast::stmt_to_string(&decl);
    assert!(s.contains("$hb_0 = r.buf;"), "expected r.buf hoisted: {s}");
    assert!(s.contains("$ho_0 = r.off;"), "expected r.off hoisted: {s}");
    assert!(s.contains("$hl_0 = r.len;"), "expected r.len hoisted: {s}");
}

#[test]
fn two_level_licm_hoists_container_field_and_slice_props_in_nested_loops() {
    let mut decl = Stmt::FunctionDecl {
        name: "nested_dp".to_owned(),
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
    run_licm(&mut decl, &HashSet::new());
    let s = jsast::stmt_to_string(&decl);
    assert!(
        s.contains("$hp_0 = a.matrix;"),
        "expected a.matrix hoisted out of outer loop: {s}"
    );
    assert!(
        s.contains("= $hp_0.buf;") && s.contains("= $hp_0.len;"),
        "expected second-level $hp_0.buf and $hp_0.len hoisted out of loops: {s}"
    );
    let outer_pos = s.find("outer: for (;;)").expect("outer loop present");
    assert!(
        !s[outer_pos..].contains("a.matrix")
            && !s[outer_pos..].contains("$hp_0.buf")
            && !s[outer_pos..].contains("$hp_0.len"),
        "expected a.matrix, $hp_0.buf, and $hp_0.len not reloaded inside outer/inner loops: {s}"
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
    let imm: HashSet<String> = ["s".to_owned()].into_iter().collect();
    run_licm(&mut decl, &imm);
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
fn hoists_single_use_slice_props_in_call_free_loop() {
    let mut decl = Stmt::FunctionDecl {
        name: "crc_loop".to_owned(),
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
                                jsast::id("crc_table"),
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
    run_licm(&mut decl, &HashSet::new());
    let s = jsast::stmt_to_string(&decl);
    assert!(
        s.contains("$hb_0 = a.buf;") && s.contains("$ho_0 = a.off;"),
        "expected single-use a.buf and a.off hoisted out of loop: {s}"
    );
    assert!(
        s.contains("$hb_0[$ho_0 + g]"),
        "expected hoisted buf/off inside nested table index: {s}"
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
    run_licm(&mut decl, &HashSet::new());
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
    run_licm(&mut aliased, &HashSet::new());
    let sa = jsast::stmt_to_string(&aliased);
    assert!(
        !sa.contains("$ho_0 = a.off;"),
        "mutated alias b.off must prevent hoisting a.off: {sa}"
    );
}

#[test]
fn hoists_slice_buf_and_off_through_seq_copy_alias_and_if_else_join() {
    let mut crc_fn = Stmt::FunctionDecl {
        name: "crc32_loop".to_owned(),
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
                jsast::member(jsast::id("D"), mires_jsast::ptr::LEN),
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
                                            jsast::member(jsast::id("D"), mires_jsast::ptr::BUF),
                                            jsast::binary(
                                                BinOp::Add,
                                                jsast::member(
                                                    jsast::id("D"),
                                                    mires_jsast::ptr::OFF,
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
    run_licm(&mut crc_fn, &HashSet::new());
    let sc = jsast::stmt_to_string(&crc_fn);
    let while_pos = sc.find("while (").expect("while loop present");
    let loop_part = &sc[while_pos..];
    assert!(
        sc.contains("$hb_0 = D.$b;")
            && sc.contains("$ho_0 = D.$o;")
            && !loop_part.contains("D.$b")
            && !loop_part.contains("D.$o"),
        "expected D.$b and D.$o hoisted out of loop: {sc}"
    );
}

#[test]
fn guaranteed_iter0_const_bounded_loop_hoists_unconditionally_and_respects_offset() {
    // Positive: `i = 0; while (i < 4)` definitely enters iteration 0, so `a.buf`/`a.off` are
    // hoisted unconditionally (no pre-loop `if (i < 4)` guard) even without a prior deref of `a`.
    let mut entered = Stmt::FunctionDecl {
        name: "entered".to_owned(),
        params: vec!["a".to_owned()],
        body: vec![
            jsast::lets(vec![("i".to_owned(), None), ("acc".to_owned(), None)]),
            jsast::assign_stmt(jsast::id("i"), Expr::Num(0.0)),
            jsast::assign_stmt(jsast::id("acc"), Expr::Num(0.0)),
            Stmt::While(
                jsast::binary(BinOp::Lt, jsast::id("i"), Expr::Num(4.0)),
                vec![
                    jsast::assign_stmt(
                        jsast::id("acc"),
                        jsast::binary(
                            BinOp::Add,
                            jsast::id("acc"),
                            jsast::index(
                                jsast::member(jsast::id("a"), "buf"),
                                jsast::binary(
                                    BinOp::Add,
                                    jsast::member(jsast::id("a"), "off"),
                                    jsast::id("i"),
                                ),
                            ),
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
    run_licm(&mut entered, &HashSet::new());
    let se = jsast::stmt_to_string(&entered);
    assert!(
        se.contains("$hb_0 = a.buf;") && se.contains("$ho_0 = a.off;") && !se.contains("if ("),
        "expected unconditional hoist without pre-loop guard when iter0 is guaranteed: {se}"
    );

    // Negative: `i = 3; while ((i + 1) < 4)` does NOT enter iteration 0 (`3 + 1 < 4` is false),
    // so `a.buf`/`a.off` must NOT be hoisted unconditionally before the loop.
    let mut skipped = Stmt::FunctionDecl {
        name: "skipped".to_owned(),
        params: vec!["a".to_owned()],
        body: vec![
            jsast::lets(vec![("i".to_owned(), None), ("acc".to_owned(), None)]),
            jsast::assign_stmt(jsast::id("i"), Expr::Num(3.0)),
            jsast::assign_stmt(jsast::id("acc"), Expr::Num(0.0)),
            Stmt::While(
                jsast::binary(
                    BinOp::Lt,
                    jsast::binary(BinOp::Add, jsast::id("i"), Expr::Num(1.0)),
                    Expr::Num(4.0),
                ),
                vec![
                    jsast::assign_stmt(
                        jsast::id("acc"),
                        jsast::binary(
                            BinOp::Add,
                            jsast::id("acc"),
                            jsast::index(
                                jsast::member(jsast::id("a"), "buf"),
                                jsast::binary(
                                    BinOp::Add,
                                    jsast::member(jsast::id("a"), "off"),
                                    jsast::id("i"),
                                ),
                            ),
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
    run_licm(&mut skipped, &HashSet::new());
    let ss = jsast::stmt_to_string(&skipped);
    assert!(
        ss.contains("if (i + 1 < 4)"),
        "expected guarded pre-loop hoist (not unconditional) when c_start + off >= c_end: {ss}"
    );
}

#[test]
fn hoists_nested_window_slot_fields_and_aliases_across_cold_call_before_outer_loop() {
    let mk_unw = |t: &str, arg: Expr, idx: Expr| {
        jsast::index(
            jsast::seq(vec![
                jsast::assign(jsast::id(t), jsast::rt_call("unwindow", vec![arg])),
                jsast::member(jsast::id(t), mires_jsast::ptr::BUF),
            ]),
            jsast::binary(
                BinOp::Add,
                jsast::member(jsast::id(t), mires_jsast::ptr::OFF),
                idx,
            ),
        )
    };

    // 1. Nested labeled loop after a prior mutating call that invalidated `non_null_props`:
    //    `helper(a, x); a: { H = a.b; d: for (;;) { D = am - 1 >>> 0; if (D === 0) break a;
    //      else { E = 0; o = ao; for (;;) { if (E < 3) { if (!(o < 32768)) throw err();
    //      z = (Q = __rt.unwindow(H.next), Q.$b)[Q.$o + o]; if (z !== 0) { T = H.dict;
    //      at = (R = __rt.unwindow(T), R.$b)[R.$o + p]; } E = E + 1 >>> 0; } else break; } } } }`
    //    Both `H.next` and aliased `T = H.dict` must be hoisted with exception-free guards
    //    BEFORE `d: for (;;)`.
    let mut decl = Stmt::FunctionDecl {
        name: "nested_window_slots".to_owned(),
        params: vec![
            "a".to_owned(),
            "x".to_owned(),
            "am".to_owned(),
            "ao".to_owned(),
            "p".to_owned(),
        ],
        body: vec![
            jsast::lets(vec![
                ("H".to_owned(), None),
                ("D".to_owned(), None),
                ("E".to_owned(), None),
                ("o".to_owned(), None),
                ("z".to_owned(), None),
                ("Q".to_owned(), None),
                ("T".to_owned(), None),
                ("R".to_owned(), None),
                ("at".to_owned(), None),
            ]),
            Stmt::ExprStmt(jsast::call(
                jsast::id("helper"),
                vec![jsast::id("a"), jsast::id("x")],
            )),
            Stmt::Labeled(
                "a_lbl".to_owned(),
                Box::new(Stmt::Block(vec![
                    jsast::assign_stmt(jsast::id("H"), jsast::member(jsast::id("a"), "b")),
                    Stmt::Labeled(
                        "d_lbl".to_owned(),
                        Box::new(Stmt::LoopForever(
                            None,
                            vec![
                                jsast::assign_stmt(
                                    jsast::id("D"),
                                    jsast::binary(
                                        BinOp::UShr,
                                        jsast::binary(BinOp::Sub, jsast::id("am"), Expr::Num(1.0)),
                                        Expr::Num(0.0),
                                    ),
                                ),
                                Stmt::If(
                                    jsast::binary(BinOp::StrictEq, jsast::id("D"), Expr::Num(0.0)),
                                    vec![Stmt::Break(Some("a_lbl".to_owned()))],
                                    Some(vec![
                                        jsast::assign_stmt(jsast::id("E"), Expr::Num(0.0)),
                                        jsast::assign_stmt(jsast::id("o"), jsast::id("ao")),
                                        Stmt::LoopForever(
                                            None,
                                            vec![Stmt::If(
                                                jsast::binary(
                                                    BinOp::Lt,
                                                    jsast::id("E"),
                                                    Expr::Num(3.0),
                                                ),
                                                vec![
                                                    Stmt::If(
                                                        Expr::Unary(
                                                            UnOp::Not,
                                                            Box::new(jsast::binary(
                                                                BinOp::Lt,
                                                                jsast::id("o"),
                                                                Expr::Num(32768.0),
                                                            )),
                                                        ),
                                                        vec![Stmt::Throw(jsast::call(
                                                            jsast::id("oob"),
                                                            vec![],
                                                        ))],
                                                        None,
                                                    ),
                                                    jsast::assign_stmt(
                                                        jsast::id("z"),
                                                        mk_unw(
                                                            "Q",
                                                            jsast::member(jsast::id("H"), "next"),
                                                            jsast::id("o"),
                                                        ),
                                                    ),
                                                    Stmt::If(
                                                        jsast::binary(
                                                            BinOp::StrictNe,
                                                            jsast::id("z"),
                                                            Expr::Num(0.0),
                                                        ),
                                                        vec![
                                                            jsast::assign_stmt(
                                                                jsast::id("T"),
                                                                jsast::member(
                                                                    jsast::id("H"),
                                                                    "dict",
                                                                ),
                                                            ),
                                                            jsast::assign_stmt(
                                                                jsast::id("at"),
                                                                mk_unw(
                                                                    "R",
                                                                    jsast::id("T"),
                                                                    jsast::id("p"),
                                                                ),
                                                            ),
                                                        ],
                                                        None,
                                                    ),
                                                    jsast::assign_stmt(
                                                        jsast::id("E"),
                                                        jsast::binary(
                                                            BinOp::UShr,
                                                            jsast::binary(
                                                                BinOp::Add,
                                                                jsast::id("E"),
                                                                Expr::Num(1.0),
                                                            ),
                                                            Expr::Num(0.0),
                                                        ),
                                                    ),
                                                ],
                                                Some(vec![Stmt::Break(None)]),
                                            )],
                                        ),
                                        jsast::assign_stmt(jsast::id("am"), jsast::id("D")),
                                    ]),
                                ),
                            ],
                        )),
                    ),
                ])),
            ),
            Stmt::Return(Some(jsast::id("at"))),
        ],
    };
    run_licm(&mut decl, &HashSet::new());
    let s = jsast::stmt_to_string(&decl);
    let outer_loop = s.find("d_lbl:").expect("outer loop preserved");
    let before_outer = &s[..outer_loop];
    assert!(
        before_outer.contains("H !== null && typeof H === \"object\" ? H.dict : undefined")
            && before_outer.contains("H !== null && typeof H === \"object\" ? H.next : undefined")
            && before_outer.contains("$hw_0")
            && before_outer.contains("$hw_1"),
        "expected both H.dict and H.next window ops hoisted with exception-free guards before outer loop:\n{s}"
    );
    assert!(
        !s[outer_loop..].contains("$hw_2"),
        "inner loop must not redundantly re-hoist already-hoisted outer window ops:\n{s}"
    );

    // 2. Inner-loop-only hoisting when outer loop has a mutating call:
    //    `E = 0` + `if (E < 3)` guarantees iter 0 enters `z = (Q = __rt.unwindow(H.next), ...)`
    //    so `H` is proven non-null on the inner loop despite `__rt.unwindow`, and both `H.next`
    //    and single-use `T = H.dict; __rt.unwindow(T)` hoist cleanly out of the inner loop.
    let mut inner_only = Stmt::FunctionDecl {
        name: "inner_window_slots".to_owned(),
        params: vec!["H".to_owned(), "o".to_owned(), "p".to_owned()],
        body: vec![
            jsast::lets(vec![
                ("E".to_owned(), None),
                ("z".to_owned(), None),
                ("Q".to_owned(), None),
                ("T".to_owned(), None),
                ("R".to_owned(), None),
                ("at".to_owned(), None),
            ]),
            Stmt::LoopForever(
                None,
                vec![
                    Stmt::ExprStmt(jsast::call(jsast::id("mutate"), vec![])),
                    jsast::assign_stmt(jsast::id("E"), Expr::Num(0.0)),
                    Stmt::LoopForever(
                        None,
                        vec![Stmt::If(
                            jsast::binary(BinOp::Lt, jsast::id("E"), Expr::Num(3.0)),
                            vec![
                                jsast::assign_stmt(
                                    jsast::id("z"),
                                    mk_unw(
                                        "Q",
                                        jsast::member(jsast::id("H"), "next"),
                                        jsast::id("o"),
                                    ),
                                ),
                                Stmt::If(
                                    jsast::binary(BinOp::StrictNe, jsast::id("z"), Expr::Num(0.0)),
                                    vec![
                                        jsast::assign_stmt(
                                            jsast::id("T"),
                                            jsast::member(jsast::id("H"), "dict"),
                                        ),
                                        jsast::assign_stmt(
                                            jsast::id("at"),
                                            mk_unw("R", jsast::id("T"), jsast::id("p")),
                                        ),
                                    ],
                                    None,
                                ),
                                jsast::assign_stmt(
                                    jsast::id("E"),
                                    jsast::binary(BinOp::Add, jsast::id("E"), Expr::Num(1.0)),
                                ),
                            ],
                            Some(vec![Stmt::Break(None)]),
                        )],
                    ),
                    Stmt::Break(None),
                ],
            ),
            Stmt::Return(Some(jsast::id("at"))),
        ],
    };
    run_licm(&mut inner_only, &HashSet::new());
    let si = jsast::stmt_to_string(&inner_only);
    assert!(
        si.contains("$hp_0 = H.dict;")
            && si.contains("$hp_1 = H.next;")
            && si.contains("$hw_0")
            && si.contains("$hw_1"),
        "expected inner loop iter0 non-null proof + single-use alias hoisting for H.dict and H.next:\n{si}"
    );

    // 3. Negative: if alias `T` is overwritten (`T = other;`) before `__rt.unwindow(T)`, `T` must
    //    NOT be hoisted as `H.dict` when `other` is loop-variant.
    let mut overwritten = Stmt::FunctionDecl {
        name: "overwritten_alias".to_owned(),
        params: vec!["H".to_owned(), "p".to_owned(), "n".to_owned()],
        body: vec![
            jsast::lets(vec![
                ("T".to_owned(), None),
                ("R".to_owned(), None),
                ("other".to_owned(), None),
                ("at".to_owned(), None),
            ]),
            Stmt::While(
                jsast::binary(BinOp::Gt, jsast::id("n"), Expr::Num(0.0)),
                vec![
                    jsast::assign_stmt(jsast::id("T"), jsast::member(jsast::id("H"), "dict")),
                    jsast::assign_stmt(
                        jsast::id("other"),
                        jsast::index(jsast::id("p"), jsast::id("n")),
                    ),
                    jsast::assign_stmt(jsast::id("T"), jsast::id("other")),
                    jsast::assign_stmt(
                        jsast::id("at"),
                        mk_unw("R", jsast::id("T"), Expr::Num(0.0)),
                    ),
                    jsast::assign_stmt(
                        jsast::id("n"),
                        jsast::binary(BinOp::Sub, jsast::id("n"), Expr::Num(1.0)),
                    ),
                ],
            ),
            Stmt::Return(Some(jsast::id("at"))),
        ],
    };
    run_licm(&mut overwritten, &HashSet::new());
    let so = jsast::stmt_to_string(&overwritten);
    assert!(
        !so.contains("$hw_"),
        "overwritten alias T must NOT hoist window op:\n{so}"
    );
}
