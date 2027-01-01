use super::*;
use crate::lower::js::ast_util::call_rt;
use mires_jsast::jsast::{self, BinOp, Expr, Stmt, UnOp};
use mires_runtime::rt_helper::ShimHelper;
use std::collections::HashSet;

#[test]
fn speculative_slice_alloc_sinks_into_cold_branch() {
    // Speculative slice literal `A = { $b, $o, $l }` computed before a hot/cold branch inside a
    // loop must sink into the cold `else` arm that consumes it.
    let mut body = vec![
        jsast::assign_stmt(jsast::AssignTarget::ident("d"), jsast::num(0.0)),
        jsast::assign_stmt(
            jsast::AssignTarget::ident("e"),
            call_rt(ShimHelper::BstrBytes, vec![jsast::id("b")]),
        ),
        Stmt::LoopForever(vec![
            jsast::assign_stmt(
                jsast::AssignTarget::ident("z"),
                jsast::member(jsast::id("e"), mires_jsast::ptr::LEN),
            ),
            Stmt::If(
                jsast::binary(BinOp::Lt, jsast::id("d"), jsast::id("z")),
                vec![
                    jsast::assign_stmt(
                        jsast::AssignTarget::ident("ao"),
                        jsast::member(jsast::id("e"), mires_jsast::ptr::BUF),
                    ),
                    jsast::assign_stmt(
                        jsast::AssignTarget::ident("aq"),
                        jsast::member(jsast::id("e"), mires_jsast::ptr::OFF),
                    ),
                    Stmt::ExprStmt(Expr::Seq(vec![
                        jsast::assign(
                            jsast::AssignTarget::ident("A"),
                            jsast::object_of(vec![
                                (mires_jsast::ptr::BUF, jsast::id("ao")),
                                (mires_jsast::ptr::OFF, jsast::id("aq")),
                                (mires_jsast::ptr::LEN, jsast::id("d")),
                            ]),
                        ),
                        jsast::assign(
                            jsast::AssignTarget::ident("R"),
                            Expr::Index(
                                Box::new(jsast::id("ao")),
                                Box::new(jsast::binary(
                                    BinOp::Add,
                                    jsast::id("aq"),
                                    jsast::id("d"),
                                )),
                            ),
                        ),
                    ])),
                    jsast::assign_stmt(
                        jsast::AssignTarget::ident("S"),
                        Expr::Index(Box::new(jsast::id("tbl")), Box::new(jsast::id("R"))),
                    ),
                    jsast::assign_stmt(
                        jsast::AssignTarget::ident("aC"),
                        jsast::binary(
                            BinOp::UShr,
                            jsast::binary(BinOp::Add, jsast::id("d"), jsast::num(1.0)),
                            jsast::num(0.0),
                        ),
                    ),
                    Stmt::If(
                        jsast::binary(BinOp::StrictEq, jsast::id("S"), jsast::num(0.0)),
                        vec![jsast::assign_stmt(
                            jsast::AssignTarget::ident("d"),
                            jsast::id("aC"),
                        )],
                        Some(vec![
                            Stmt::ExprStmt(jsast::call(
                                jsast::id("emit"),
                                vec![jsast::id("A"), jsast::id("R")],
                            )),
                            jsast::assign_stmt(jsast::AssignTarget::ident("d"), jsast::num(0.0)),
                            jsast::assign_stmt(
                                jsast::AssignTarget::ident("e"),
                                jsast::object_of(vec![
                                    (mires_jsast::ptr::BUF, jsast::id("ao")),
                                    (
                                        mires_jsast::ptr::OFF,
                                        jsast::binary(BinOp::Add, jsast::id("aq"), jsast::id("aC")),
                                    ),
                                    (
                                        mires_jsast::ptr::LEN,
                                        jsast::binary(BinOp::Sub, jsast::id("z"), jsast::id("aC")),
                                    ),
                                ]),
                            ),
                        ]),
                    ),
                ],
                Some(vec![Stmt::Break(None)]),
            ),
        ]),
    ];

    let mut locals: HashSet<String> = ["d", "e", "z", "ao", "aq", "A", "R", "S", "aC"]
        .into_iter()
        .map(str::to_owned)
        .collect();
    let mut extra_decls = Vec::new();
    hoist_loop_invariant_props(
        &mut body,
        &mut locals,
        &mut extra_decls,
        &HashSet::new(),
        None,
    );

    let js = jsast::stmt_to_string(&jsast::function(
        "ser",
        vec!["b".into(), "tbl".into(), "emit".into()],
        body,
    ));
    // `A = { ... }` must be sunk AFTER `if (S === 0) { d = aC; } else { ... }`, NOT before it!
    let pos_hot_if = js.find("if (S === 0)").expect("if (S === 0) present");
    let pos_a_alloc = js.find("A = {").expect("A = { ... } present in cold else");
    assert!(
        pos_a_alloc > pos_hot_if,
        "speculative prefix slice A must sink into cold else arm:\n{js}"
    );
}

#[test]
fn sink_does_not_move_non_local_i64_hi_read_across_call() {
    let mut body = vec![Stmt::LoopForever(vec![
        jsast::assign_stmt(
            jsast::AssignTarget::ident("lo"),
            jsast::call(
                jsast::id("$__mires_i64_mul"),
                vec![jsast::id("a"), jsast::id("b")],
            ),
        ),
        jsast::assign_stmt(
            jsast::AssignTarget::ident("hi"),
            jsast::id("$__mires_i64_hi"),
        ),
        jsast::assign_stmt(
            jsast::AssignTarget::ident("ok"),
            jsast::call(jsast::id("helper"), vec![]),
        ),
        Stmt::If(
            jsast::id("ok"),
            vec![
                jsast::assign_stmt(
                    jsast::AssignTarget::ident("out"),
                    jsast::binary(BinOp::Add, jsast::id("lo"), jsast::id("hi")),
                ),
                Stmt::Break(None),
            ],
            Some(vec![Stmt::Break(None)]),
        ),
    ])];
    let mut locals: HashSet<String> = ["a", "b", "lo", "hi", "ok", "out"]
        .into_iter()
        .map(str::to_owned)
        .collect();
    let mut extra_decls = Vec::new();
    hoist_loop_invariant_props(
        &mut body,
        &mut locals,
        &mut extra_decls,
        &HashSet::new(),
        None,
    );

    let js = jsast::stmt_to_string(&jsast::function("f", vec!["a".into(), "b".into()], body));
    let pos_hi = js.find("hi = $__mires_i64_hi").expect("hi read preserved");
    let pos_helper = js.find("helper()").expect("helper call preserved");
    assert!(
        pos_hi < pos_helper,
        "hi = $__mires_i64_hi must stay before helper() call:\n{js}"
    );
}

#[test]
fn bracket_index_prop_write_blocks_field_hoisting() {
    // `mem::swap(&mut f.i1, &mut f.i2)` lowers to `f["i1"] = f["i2"]`, which mutates `f.i1`
    // inside the loop; LICM must NOT hoist `f.i1` out of the loop.
    let mut body = vec![
        jsast::assign_stmt(
            jsast::AssignTarget::ident("init"),
            Expr::Member(Box::new(jsast::id("f")), "i1".to_owned()),
        ),
        Stmt::LoopForever(vec![
            jsast::assign_stmt(
                jsast::AssignTarget::ident("a"),
                Expr::Member(Box::new(jsast::id("f")), "i1".to_owned()),
            ),
            jsast::assign_stmt(
                jsast::AssignTarget::ident("b"),
                Expr::Member(Box::new(jsast::id("f")), "i1".to_owned()),
            ),
            jsast::assign_stmt(
                AssignTarget::index(jsast::id("f"), jsast::string("i1")),
                Expr::Index(Box::new(jsast::id("f")), Box::new(jsast::string("i2"))),
            ),
            Stmt::If(
                jsast::binary(BinOp::StrictEq, jsast::id("a"), jsast::id("b")),
                vec![Stmt::Break(None)],
                None,
            ),
        ]),
    ];
    let mut locals: HashSet<String> = ["init", "a", "b"].into_iter().map(str::to_owned).collect();
    let mut extra_decls = Vec::new();
    hoist_loop_invariant_props(
        &mut body,
        &mut locals,
        &mut extra_decls,
        &HashSet::new(),
        None,
    );
    let js = jsast::stmt_to_string(&jsast::function("swap_loop", vec!["f".into()], body));
    assert!(
        !js.contains("$hp_"),
        "f.i1 written via f[\"i1\"] = ... must not be hoisted out of loop:\n{js}"
    );
}

#[test]
fn hoisted_field_alias_does_not_hoist_mutated_len_across_other_alias() {
    // `a.entries` is loaded twice inside the loop (`b = a.entries` reads `.buf`/`.len`;
    // `c = a.entries` mutates `c.len`). Round 1 hoists `a.entries` to `$hp_0`; Round 2 MUST
    // NOT hoist `$hp_0.len` because `$hp_0` aliases `c` whose `.len` is mutated in the loop.
    let mut body = vec![
        jsast::assign_stmt(
            jsast::AssignTarget::ident("init"),
            jsast::member(jsast::member(jsast::id("a"), "entries"), "len"),
        ),
        Stmt::LoopForever(vec![
            jsast::assign_stmt(
                jsast::AssignTarget::ident("b"),
                jsast::member(jsast::id("a"), "entries"),
            ),
            jsast::assign_stmt(
                jsast::AssignTarget::ident("buf"),
                jsast::member(jsast::id("b"), "buf"),
            ),
            jsast::assign_stmt(
                jsast::AssignTarget::ident("len"),
                jsast::member(jsast::id("b"), "len"),
            ),
            Stmt::If(
                jsast::binary(BinOp::Ge, jsast::id("len"), Expr::Num(1.0)),
                vec![
                    jsast::assign_stmt(
                        jsast::AssignTarget::ident("c"),
                        jsast::member(jsast::id("a"), "entries"),
                    ),
                    jsast::assign_stmt(
                        jsast::AssignTarget::member(jsast::id("c"), "len"),
                        jsast::binary(
                            BinOp::Sub,
                            jsast::member(jsast::id("c"), "len"),
                            Expr::Num(1.0),
                        ),
                    ),
                ],
                Some(vec![Stmt::Break(None)]),
            ),
        ]),
    ];
    let mut locals: HashSet<String> = ["a", "init", "b", "c", "buf", "len"]
        .into_iter()
        .map(str::to_owned)
        .collect();
    let mut extra_decls = Vec::new();
    hoist_loop_invariant_props(
        &mut body,
        &mut locals,
        &mut extra_decls,
        &HashSet::new(),
        None,
    );
    let js = jsast::stmt_to_string(&jsast::function("shrink_like", vec!["a".into()], body));
    assert!(
        !js.contains("$hl_"),
        "mutated `entries.len` must NOT be hoisted out of the loop:\n{js}"
    );
}

#[test]
fn non_fresh_local_alias_does_not_hoist_len_across_call_or_len_write() {
    // `v = a.entries` before the loop aliases `a.entries`: a call `mutate(a)` inside the loop
    // may mutate `a.entries.len`, so `v.len` must not be hoisted.
    let mut body = vec![
        jsast::assign_stmt(
            jsast::AssignTarget::ident("v"),
            jsast::member(jsast::id("a"), "entries"),
        ),
        Stmt::LoopForever(vec![
            Stmt::If(
                jsast::binary(
                    BinOp::StrictEq,
                    jsast::member(jsast::id("v"), "len"),
                    Expr::Num(0.0),
                ),
                vec![Stmt::Break(None)],
                None,
            ),
            Stmt::ExprStmt(jsast::call(jsast::id("mutate"), vec![jsast::id("a")])),
        ]),
    ];
    let mut locals: HashSet<String> = ["a", "v"].into_iter().map(str::to_owned).collect();
    let mut extra_decls = Vec::new();
    hoist_loop_invariant_props(
        &mut body,
        &mut locals,
        &mut extra_decls,
        &HashSet::new(),
        None,
    );
    let js = jsast::stmt_to_string(&jsast::function("call_mut", vec!["a".into()], body));
    assert!(
        !js.contains("$hl_"),
        "non-fresh field alias `v = a.entries` must not hoist `v.len` across a call:\n{js}"
    );
}

#[test]
fn sink_does_not_move_write_past_intermediate_write_to_same_local() {
    // WAW hazard regression: `had_errors = false` before an inner loop that conditionally sets
    // `had_errors = true`, followed by an `if` reading `had_errors` in only one arm. Sinking
    // `had_errors = false` past the inner loop would clobber `had_errors = true`.
    let mut body = vec![Stmt::LoopForever(vec![
        jsast::assign_stmt(jsast::AssignTarget::ident("had_errors"), Expr::Bool(false)),
        Stmt::LoopForever(vec![Stmt::If(
            jsast::id("bad"),
            vec![
                jsast::assign_stmt(jsast::AssignTarget::ident("had_errors"), Expr::Bool(true)),
                Stmt::Break(None),
            ],
            Some(vec![Stmt::Break(None)]),
        )]),
        Stmt::If(
            jsast::id("done"),
            vec![
                jsast::assign_stmt(jsast::AssignTarget::ident("out"), jsast::id("had_errors")),
                Stmt::Break(None),
            ],
            Some(vec![Stmt::Break(None)]),
        ),
    ])];
    let mut locals: HashSet<String> = ["bad", "done", "had_errors", "out"]
        .into_iter()
        .map(str::to_owned)
        .collect();
    let mut extra_decls = Vec::new();
    hoist_loop_invariant_props(
        &mut body,
        &mut locals,
        &mut extra_decls,
        &HashSet::new(),
        None,
    );
    let js = jsast::stmt_to_string(&jsast::function(
        "decode_like",
        vec!["bad".into(), "done".into()],
        body,
    ));
    let pos_false = js
        .find("had_errors = false")
        .expect("had_errors = false preserved");
    let pos_true = js
        .find("had_errors = true")
        .expect("had_errors = true preserved");
    assert!(
        pos_false < pos_true,
        "had_errors = false must stay BEFORE inner loop's had_errors = true:\n{js}"
    );
}

#[test]
fn bracket_string_two_level_slice_prop_licm() {
    // Bracket-string field prefix-compare loop: `Y = i["label"].$l; ... while (c < lim)
    // { ... i["label"].$b[i["label"].$o + c] ... }`.
    let label = || Expr::Index(Box::new(jsast::id("i")), Box::new(jsast::string("label")));
    let mut body = vec![
        jsast::assign_stmt(
            jsast::AssignTarget::ident("Y"),
            jsast::member(label(), mires_jsast::ptr::LEN),
        ),
        jsast::assign_stmt(jsast::AssignTarget::ident("c"), Expr::Num(1.0)),
        Stmt::While(
            jsast::binary(BinOp::Lt, jsast::id("c"), jsast::id("lim")),
            vec![
                jsast::assign_stmt(
                    jsast::AssignTarget::ident("ap"),
                    Expr::Index(
                        Box::new(jsast::member(jsast::id("b"), mires_jsast::ptr::BUF)),
                        Box::new(jsast::binary(
                            BinOp::Add,
                            jsast::member(jsast::id("b"), mires_jsast::ptr::OFF),
                            jsast::id("c"),
                        )),
                    ),
                ),
                Stmt::If(
                    jsast::binary(
                        BinOp::StrictEq,
                        jsast::id("ap"),
                        Expr::Index(
                            Box::new(jsast::member(label(), mires_jsast::ptr::BUF)),
                            Box::new(jsast::binary(
                                BinOp::Add,
                                jsast::member(label(), mires_jsast::ptr::OFF),
                                jsast::id("c"),
                            )),
                        ),
                    ),
                    vec![jsast::assign_stmt(
                        jsast::AssignTarget::ident("c"),
                        jsast::binary(
                            BinOp::UShr,
                            jsast::binary(BinOp::Add, jsast::id("c"), Expr::Num(1.0)),
                            Expr::Num(0.0),
                        ),
                    )],
                    Some(vec![Stmt::Break(None)]),
                ),
            ],
        ),
    ];
    let mut locals: HashSet<String> = ["Y", "c", "ap", "lim"]
        .into_iter()
        .map(str::to_owned)
        .collect();
    let mut extra_decls = Vec::new();
    hoist_loop_invariant_props(
        &mut body,
        &mut locals,
        &mut extra_decls,
        &HashSet::new(),
        None,
    );
    let js = jsast::stmt_to_string(&jsast::function(
        "prefix_cmp",
        vec!["i".into(), "b".into()],
        body,
    ));
    assert!(
        js.contains("$hp_0 = i.label;")
            && js.contains("$hb_0 = $hp_0.$b;")
            && js.contains("$ho_0 = $hp_0.$o;"),
        "expected 2-level LICM for i[\"label\"].$b/$o:\n{js}"
    );
    let while_pos = js.find("while (c < lim)").expect("while preserved");
    assert!(
        !js[while_pos..].contains("label"),
        "loop body must not reload i[\"label\"]:\n{js}"
    );
}

#[test]
fn bracket_string_prop_write_blocks_two_level_licm() {
    let label = || Expr::Index(Box::new(jsast::id("i")), Box::new(jsast::string("label")));
    let mut body = vec![
        jsast::assign_stmt(
            jsast::AssignTarget::ident("Y"),
            jsast::member(label(), mires_jsast::ptr::LEN),
        ),
        Stmt::While(
            jsast::binary(BinOp::Lt, jsast::id("c"), jsast::id("lim")),
            vec![
                jsast::assign_stmt(
                    jsast::AssignTarget::ident("x"),
                    Expr::Index(
                        Box::new(jsast::member(label(), mires_jsast::ptr::BUF)),
                        Box::new(jsast::id("c")),
                    ),
                ),
                jsast::assign_stmt(
                    AssignTarget::index(jsast::id("i"), jsast::string("label")),
                    jsast::id("other"),
                ),
                jsast::assign_stmt(
                    jsast::AssignTarget::ident("c"),
                    jsast::binary(BinOp::Add, jsast::id("c"), Expr::Num(1.0)),
                ),
            ],
        ),
    ];
    let mut locals: HashSet<String> = ["Y", "c", "x", "lim"]
        .into_iter()
        .map(str::to_owned)
        .collect();
    let mut extra_decls = Vec::new();
    hoist_loop_invariant_props(
        &mut body,
        &mut locals,
        &mut extra_decls,
        &HashSet::new(),
        None,
    );
    let js = jsast::stmt_to_string(&jsast::function(
        "mut_label",
        vec!["i".into(), "other".into()],
        body,
    ));
    assert!(
        !js.contains("$hp_") && !js.contains("$hb_"),
        "mutated i[\"label\"] must NOT be hoisted:\n{js}"
    );
}

/// Regression test (std-ast seed 1015): in `for (;;) { if (d === g) { k = b.$b[b.$o]; return k; } else { d = d + 1 >>> 0; } }`,
/// the `else` branch continues the loop (mutating `d`) rather than exiting it, so `d === g`
/// can be false on iteration 0 and become true on a later iteration. Hoisting `b.$b` / `b.$o`
/// under a pre-loop `if (d === g)` leaves the hoisted temps `undefined` when `d === g` finally
/// fires!
#[test]
fn non_exiting_else_blocks_iter0_guarded_licm() {
    let mut body = vec![
        jsast::assign_stmt(
            jsast::AssignTarget::ident("g"),
            jsast::member(jsast::id("a"), mires_jsast::ptr::LEN),
        ),
        jsast::assign_stmt(jsast::AssignTarget::ident("d"), Expr::Num(0.0)),
        Stmt::LoopForever(vec![Stmt::If(
            jsast::binary(BinOp::StrictEq, jsast::id("d"), jsast::id("g")),
            vec![
                jsast::assign_stmt(
                    jsast::AssignTarget::ident("k"),
                    Expr::Index(
                        Box::new(jsast::member(jsast::id("b"), mires_jsast::ptr::BUF)),
                        Box::new(jsast::member(jsast::id("b"), mires_jsast::ptr::OFF)),
                    ),
                ),
                Stmt::Return(Some(jsast::id("k"))),
            ],
            Some(vec![jsast::assign_stmt(
                jsast::AssignTarget::ident("d"),
                jsast::binary(
                    BinOp::UShr,
                    jsast::binary(BinOp::Add, jsast::id("d"), Expr::Num(1.0)),
                    Expr::Num(0.0),
                ),
            )]),
        )]),
    ];
    let mut locals: HashSet<String> = ["g", "d", "k"].into_iter().map(str::to_owned).collect();
    let mut extra_decls = Vec::new();
    hoist_loop_invariant_props(
        &mut body,
        &mut locals,
        &mut extra_decls,
        &HashSet::new(),
        None,
    );
    let js = jsast::stmt_to_string(&jsast::function(
        "exit_in_then",
        vec!["a".into(), "b".into()],
        body,
    ));
    assert!(
        !js.contains("$hb_") && !js.contains("$ho_"),
        "must NOT hoist b.$b/b.$o under pre-loop `if (d === g)` when else does not exit:\n{js}"
    );
}

#[test]
fn hoists_nested_loop_unwindow_and_raw_array_to_ref_across_diverging_tails() {
    let mk_unw = |t: &str, arg: Expr, idx: Expr| {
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
    let mk_raw_arr = |p: &str| {
        let p_id = || jsast::id(p);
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
        let sub = jsast::cond(
            and(
                jsast::binary(BinOp::StrictEq, p_o(), jsast::num(0.0)),
                jsast::binary(
                    BinOp::StrictEq,
                    jsast::member(p_b(), "length"),
                    jsast::num(33026.0),
                ),
            ),
            p_b(),
            jsast::method_call(
                p_b(),
                "subarray",
                vec![p_o(), jsast::binary(BinOp::Add, p_o(), jsast::num(33026.0))],
            ),
        );
        jsast::cond(
            cond,
            sub,
            call_rt(
                ShimHelper::ArrayRef,
                vec![p_id(), jsast::num(33026.0), jsast::num(1.0)],
            ),
        )
    };

    // Positive: `a.b.dict` deref before nested loop + diverging tail `$panic(); throw $err();`
    let mut body = vec![
        jsast::assign_stmt(
            jsast::AssignTarget::ident("m"),
            jsast::member(jsast::member(jsast::id("a"), "b"), "dict"),
        ),
        jsast::assign_stmt(
            jsast::AssignTarget::ident("v"),
            mk_unw("t0", jsast::id("m"), jsast::num(0.0)),
        ),
        Stmt::LoopForever(vec![
            Stmt::LoopForever(vec![
                jsast::assign_stmt(
                    jsast::AssignTarget::ident("g"),
                    jsast::member(jsast::member(jsast::id("a"), "b"), "dict"),
                ),
                Stmt::If(
                    jsast::binary(BinOp::Lt, jsast::id("i"), jsast::num(8.0)),
                    vec![
                        jsast::assign_stmt(jsast::AssignTarget::ident("r"), mk_raw_arr("g")),
                        jsast::assign_stmt(
                            jsast::AssignTarget::ident("v"),
                            mk_unw(
                                "t1",
                                jsast::member(jsast::member(jsast::id("a"), "b"), "next"),
                                jsast::id("i"),
                            ),
                        ),
                        Stmt::Break(None),
                    ],
                    None,
                ),
                Stmt::ExprStmt(jsast::call(jsast::id("panic_oob"), vec![])),
                Stmt::Throw(jsast::call(jsast::id("abort"), vec![])),
            ]),
            Stmt::Break(None),
        ]),
        Stmt::Return(Some(jsast::id("v"))),
    ];
    let mut locals: HashSet<String> = ["a", "i", "m", "v", "g", "r", "t0", "t1"]
        .into_iter()
        .map(str::to_owned)
        .collect();
    let mut extra_decls = Vec::new();
    hoist_loop_invariant_props(
        &mut body,
        &mut locals,
        &mut extra_decls,
        &HashSet::new(),
        None,
    );
    let js = jsast::stmt_to_string(&jsast::function(
        "find_match_like",
        vec!["a".into(), "i".into()],
        body,
    ));
    assert!(
        js.contains("$hw_") && js.contains("$hb_") && js.contains("$ho_") && js.contains("$ha_"),
        "expected window-slot unwindow + raw_array_to_ref hoisted outside outer loop:\n{js}"
    );
    // Ensure hoisting happened BEFORE the outer `for (;;)`, not only inside it:
    let first_for = js.find("for (;;)").expect("outer loop");
    let first_hw = js.find("$hw_").expect("$hw_");
    let first_ha = js.find("$ha_").expect("$ha_");
    assert!(
        first_hw < first_for && first_ha < first_for,
        "expected $hw_ and $ha_ hoisted before outer loop:\n{js}"
    );

    // Negative: `try { mutate(); throw e; } catch (e) {}` inside loop must block hoisting!
    let mut neg_body = vec![
        jsast::assign_stmt(
            jsast::AssignTarget::ident("m"),
            jsast::member(jsast::member(jsast::id("a"), "b"), "dict"),
        ),
        Stmt::LoopForever(vec![
            Stmt::TryCatch {
                body: vec![
                    Stmt::ExprStmt(jsast::call(jsast::id("mutate"), vec![jsast::id("a")])),
                    Stmt::Throw(jsast::num(1.0)),
                ],
                binding: "e".to_owned(),
                handler: vec![],
            },
            jsast::assign_stmt(
                jsast::AssignTarget::ident("v"),
                mk_unw("t0", jsast::id("m"), jsast::id("i")),
            ),
            Stmt::Break(None),
        ]),
        Stmt::Return(Some(jsast::id("v"))),
    ];
    let mut neg_locals: HashSet<String> = ["a", "i", "m", "v", "t0", "e"]
        .into_iter()
        .map(str::to_owned)
        .collect();
    let mut neg_extra = Vec::new();
    hoist_loop_invariant_props(
        &mut neg_body,
        &mut neg_locals,
        &mut neg_extra,
        &HashSet::new(),
        None,
    );
    let neg_js = jsast::stmt_to_string(&jsast::function(
        "caught_try_blocks_hoist",
        vec!["a".into(), "i".into()],
        neg_body,
    ));
    assert!(
        !neg_js.contains("$hw_"),
        "caught throw inside try must block window-op LICM:\n{neg_js}"
    );
}

#[test]
fn hoists_resolve_fn_addr_across_mutating_call_and_blocks_reassigned_or_shadowed() {
    use crate::jsast::ArrowBody;

    let mk_resolve = |arg: &str| call_rt(ShimHelper::ResolveFnAddr, vec![jsast::id(arg)]);

    // 1. Positive (`tanstack-virtual` `$ba` pattern): `__rt.resolve_fn_addr(e)(o)` inside a
    //    `while (b > o)` loop WITH a mutating indirect call hoists `$fn_0 = __rt.resolve_fn_addr(e)`.
    let mut body = vec![
        Stmt::While(
            jsast::binary(BinOp::Gt, jsast::id("b"), jsast::id("o")),
            vec![
                jsast::assign_stmt(
                    jsast::AssignTarget::ident("sum"),
                    jsast::binary(
                        BinOp::Add,
                        jsast::id("sum"),
                        jsast::call(mk_resolve("e"), vec![jsast::id("o")]),
                    ),
                ),
                jsast::assign_stmt(
                    jsast::AssignTarget::ident("o"),
                    jsast::binary(BinOp::Add, jsast::id("o"), jsast::num(1.0)),
                ),
            ],
        ),
        Stmt::Return(Some(jsast::id("sum"))),
    ];
    let mut locals: HashSet<String> = ["e", "b", "o", "sum"]
        .into_iter()
        .map(str::to_owned)
        .collect();
    let mut extra = Vec::new();
    hoist_loop_invariant_props(&mut body, &mut locals, &mut extra, &HashSet::new(), None);
    let js = jsast::stmt_to_string(&jsast::function(
        "hoist_fn_ptr",
        vec!["e".into(), "b".into(), "o".into(), "sum".into()],
        body,
    ));
    let first_while = js.find("while").expect("while");
    let first_fn = js.find("$fn_").expect("$fn_ hoisted local");
    let first_resolve = js.find("resolve_fn_addr").expect("resolve_fn_addr");
    assert!(
        first_fn < first_while && first_resolve < first_while,
        "expected __rt.resolve_fn_addr(e) hoisted before while:\n{js}"
    );
    assert!(
        !js[first_while..].contains("resolve_fn_addr"),
        "expected no resolve_fn_addr remaining inside loop:\n{js}"
    );
    assert!(
        js[first_while..].contains("$fn_0(o)"),
        "expected loop body to call hoisted $fn_0(o):\n{js}"
    );

    // 2. Negative 1: `e` reassigned inside loop MUST NOT hoist.
    let mut reassigned_body = vec![
        Stmt::While(
            jsast::binary(BinOp::Gt, jsast::id("b"), jsast::id("o")),
            vec![
                jsast::assign_stmt(
                    jsast::AssignTarget::ident("sum"),
                    jsast::call(mk_resolve("e"), vec![jsast::id("o")]),
                ),
                jsast::assign_stmt(jsast::AssignTarget::ident("e"), jsast::id("next_fn")),
                jsast::assign_stmt(
                    jsast::AssignTarget::ident("o"),
                    jsast::binary(BinOp::Add, jsast::id("o"), jsast::num(1.0)),
                ),
            ],
        ),
        Stmt::Return(Some(jsast::id("sum"))),
    ];
    let mut r_locals: HashSet<String> = ["e", "b", "o", "sum", "next_fn"]
        .into_iter()
        .map(str::to_owned)
        .collect();
    let mut r_extra = Vec::new();
    hoist_loop_invariant_props(
        &mut reassigned_body,
        &mut r_locals,
        &mut r_extra,
        &HashSet::new(),
        None,
    );
    let r_js = jsast::stmt_to_string(&jsast::function(
        "no_hoist_reassigned",
        vec![
            "e".into(),
            "b".into(),
            "o".into(),
            "sum".into(),
            "next_fn".into(),
        ],
        reassigned_body,
    ));
    assert!(
        !r_js.contains("$fn_"),
        "reassigned fn ptr ident must NOT hoist:\n{r_js}"
    );

    // 3. Negative 2: `e` declared inside loop (`let e = ...`) or inside nested arrow MUST NOT hoist.
    let mut shadowed_body = vec![
        Stmt::While(
            jsast::binary(BinOp::Gt, jsast::id("b"), jsast::id("o")),
            vec![
                Stmt::Let("e".to_owned(), Some(jsast::id("other"))),
                Stmt::ExprStmt(jsast::call(mk_resolve("e"), vec![jsast::id("o")])),
                Stmt::ExprStmt(Expr::Arrow(
                    vec!["f".to_owned()],
                    ArrowBody::Expr(Box::new(jsast::call(mk_resolve("f"), vec![jsast::id("o")]))),
                )),
                jsast::assign_stmt(
                    jsast::AssignTarget::ident("o"),
                    jsast::binary(BinOp::Add, jsast::id("o"), jsast::num(1.0)),
                ),
            ],
        ),
        Stmt::Return(Some(jsast::id("o"))),
    ];
    let mut s_locals: HashSet<String> = ["e", "b", "o", "other"]
        .into_iter()
        .map(str::to_owned)
        .collect();
    let mut s_extra = Vec::new();
    hoist_loop_invariant_props(
        &mut shadowed_body,
        &mut s_locals,
        &mut s_extra,
        &HashSet::new(),
        None,
    );
    let s_js = jsast::stmt_to_string(&jsast::function(
        "no_hoist_shadowed",
        vec!["e".into(), "b".into(), "o".into(), "other".into()],
        shadowed_body,
    ));
    assert!(
        !s_js.contains("$fn_"),
        "loop-declared or arrow-scoped fn ptr ident must NOT hoist:\n{s_js}"
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end guarded Map.get + viewport float math LICM test with Node semantic verification"
)]
fn hoists_guarded_map_get_viewport_math_and_fails_closed_on_custom_get_or_bigint() {
    use mires_jsast::jsast::{AssignTarget, UnOp};

    // Build `$cN`-like loop: fresh `h = { buf: __rt._nv_ea(4), len: 0 }`, pre-loop `t[0]` + `k.borrow`,
    // `while (!(s === u))` reading `k["value"].index.get(edge_src)`, `c.slots.len`, `c.slots.buf[b]`,
    // `t[2]`/`t[3]`/`t[4]`, `b.x`/`b.y`/`b.zoom`, `-r / b`, `-l / b`, `r + d / b`, `l + c / b`,
    // `Math.ceil(...)`, and pushing into fresh `h` via `nv_grow_one_arr` + `nv_box_track_slot`.
    let mut body = vec![
        jsast::assign_stmt(
            AssignTarget::ident("h"),
            jsast::object_of(vec![
                ("buf", call_rt(ShimHelper::NvEa, vec![jsast::num(4.0)])),
                ("len", jsast::num(0.0)),
            ]),
        ),
        Stmt::If(
            jsast::index(jsast::id("t"), jsast::num(0.0)),
            vec![
                jsast::assign_stmt(
                    AssignTarget::ident("o"),
                    jsast::binary(
                        BinOp::BitOr,
                        jsast::binary(
                            BinOp::Add,
                            jsast::member(jsast::id("k"), "borrow"),
                            jsast::num(1.0),
                        ),
                        jsast::num(0.0),
                    ),
                ),
                jsast::assign_stmt(AssignTarget::ident("s"), jsast::num(0.0)),
                Stmt::While(
                    jsast::unary(
                        UnOp::Not,
                        jsast::binary(BinOp::StrictEq, jsast::id("s"), jsast::id("u")),
                    ),
                    vec![
                        jsast::assign_stmt(
                            AssignTarget::ident("o"),
                            jsast::binary(
                                BinOp::BitOr,
                                jsast::binary(BinOp::Add, jsast::id("s"), jsast::num(1.0)),
                                jsast::num(0.0),
                            ),
                        ),
                        jsast::assign_stmt(
                            AssignTarget::ident("c"),
                            jsast::index(jsast::id("k"), jsast::string("value")),
                        ),
                        jsast::assign_stmt(
                            AssignTarget::ident("d"),
                            jsast::member(jsast::id("c"), "index"),
                        ),
                        jsast::assign_stmt(
                            AssignTarget::ident("b"),
                            jsast::method_call(
                                jsast::id("d"),
                                "get",
                                vec![jsast::index(jsast::id("edges"), jsast::id("s"))],
                            ),
                        ),
                        Stmt::If(
                            jsast::binary(BinOp::StrictNe, jsast::id("b"), jsast::undefined()),
                            vec![
                                jsast::assign_stmt(
                                    AssignTarget::ident("d"),
                                    jsast::member(jsast::id("c"), "slots"),
                                ),
                                jsast::assign_stmt(
                                    AssignTarget::ident("c"),
                                    jsast::member(jsast::id("d"), "len"),
                                ),
                                Stmt::If(
                                    jsast::unary(
                                        UnOp::Not,
                                        jsast::binary(BinOp::Lt, jsast::id("b"), jsast::id("c")),
                                    ),
                                    vec![Stmt::Throw(jsast::new(
                                        jsast::id("Error"),
                                        vec![jsast::string("oob")],
                                    ))],
                                    None,
                                ),
                                jsast::assign_stmt(
                                    AssignTarget::ident("c"),
                                    jsast::index(
                                        jsast::member(jsast::id("d"), "buf"),
                                        jsast::id("b"),
                                    ),
                                ),
                            ],
                            Some(vec![jsast::assign_stmt(
                                AssignTarget::ident("c"),
                                jsast::null(),
                            )]),
                        ),
                        Stmt::If(
                            jsast::binary(BinOp::StrictNe, jsast::id("c"), jsast::null()),
                            vec![
                                jsast::assign_stmt(
                                    AssignTarget::ident("d"),
                                    jsast::index(jsast::id("t"), jsast::num(3.0)),
                                ),
                                jsast::assign_stmt(
                                    AssignTarget::ident("c"),
                                    jsast::index(jsast::id("t"), jsast::num(4.0)),
                                ),
                                jsast::assign_stmt(
                                    AssignTarget::ident("b"),
                                    jsast::index(jsast::id("t"), jsast::num(2.0)),
                                ),
                                jsast::assign_stmt(
                                    AssignTarget::ident("r"),
                                    jsast::member(jsast::id("b"), "x"),
                                ),
                                jsast::assign_stmt(
                                    AssignTarget::ident("l"),
                                    jsast::member(jsast::id("b"), "y"),
                                ),
                                jsast::assign_stmt(
                                    AssignTarget::ident("b"),
                                    jsast::member(jsast::id("b"), "zoom"),
                                ),
                                jsast::assign_stmt(
                                    AssignTarget::ident("r"),
                                    jsast::binary(
                                        BinOp::Div,
                                        jsast::unary(UnOp::Neg, jsast::id("r")),
                                        jsast::id("b"),
                                    ),
                                ),
                                jsast::assign_stmt(
                                    AssignTarget::ident("l"),
                                    jsast::binary(
                                        BinOp::Div,
                                        jsast::unary(UnOp::Neg, jsast::id("l")),
                                        jsast::id("b"),
                                    ),
                                ),
                                jsast::assign_stmt(
                                    AssignTarget::ident("d"),
                                    jsast::binary(
                                        BinOp::Add,
                                        jsast::id("r"),
                                        jsast::binary(BinOp::Div, jsast::id("d"), jsast::id("b")),
                                    ),
                                ),
                                jsast::assign_stmt(
                                    AssignTarget::ident("c"),
                                    jsast::binary(
                                        BinOp::Add,
                                        jsast::id("l"),
                                        jsast::binary(BinOp::Div, jsast::id("c"), jsast::id("b")),
                                    ),
                                ),
                                Stmt::If(
                                    jsast::binary(
                                        BinOp::Gt,
                                        jsast::method_call(
                                            jsast::id("Math"),
                                            "ceil",
                                            vec![jsast::binary(
                                                BinOp::Add,
                                                jsast::id("d"),
                                                jsast::id("c"),
                                            )],
                                        ),
                                        jsast::num(0.0),
                                    ),
                                    vec![
                                        jsast::assign_stmt(
                                            AssignTarget::ident("b"),
                                            jsast::member(jsast::id("h"), "len"),
                                        ),
                                        Stmt::If(
                                            jsast::binary(
                                                BinOp::StrictEq,
                                                jsast::id("b"),
                                                jsast::member(
                                                    jsast::member(jsast::id("h"), "buf"),
                                                    "length",
                                                ),
                                            ),
                                            vec![Stmt::ExprStmt(call_rt(
                                                ShimHelper::NvGrowOneArr,
                                                vec![
                                                    jsast::id("h"),
                                                    jsast::num(4.0),
                                                    jsast::num(1024.0),
                                                ],
                                            ))],
                                            None,
                                        ),
                                        Stmt::ExprStmt(call_rt(
                                            ShimHelper::NvBoxTrackSlot,
                                            vec![
                                                jsast::member(jsast::id("h"), "buf"),
                                                jsast::id("b"),
                                                jsast::binary(
                                                    BinOp::Add,
                                                    jsast::id("d"),
                                                    jsast::id("c"),
                                                ),
                                            ],
                                        )),
                                        jsast::assign_stmt(
                                            AssignTarget::member(jsast::id("h"), "len"),
                                            jsast::binary(
                                                BinOp::Add,
                                                jsast::id("b"),
                                                jsast::num(1.0),
                                            ),
                                        ),
                                    ],
                                    None,
                                ),
                            ],
                            None,
                        ),
                        jsast::assign_stmt(AssignTarget::ident("s"), jsast::id("o")),
                    ],
                ),
            ],
            None,
        ),
        Stmt::Return(Some(jsast::id("h"))),
    ];
    let mut locals: HashSet<String> = [
        "t", "k", "edges", "u", "h", "o", "s", "b", "c", "d", "r", "l",
    ]
    .into_iter()
    .map(str::to_owned)
    .collect();
    let mut extra = Vec::new();
    hoist_loop_invariant_props(&mut body, &mut locals, &mut extra, &HashSet::new(), None);
    let mut decls = vec![
        ("h".to_owned(), None),
        ("o".to_owned(), None),
        ("s".to_owned(), None),
        ("b".to_owned(), None),
        ("c".to_owned(), None),
        ("d".to_owned(), None),
        ("r".to_owned(), None),
        ("l".to_owned(), None),
    ];
    decls.extend(extra);
    body.insert(0, jsast::lets(decls));
    let js = jsast::stmt_to_string(&jsast::function(
        "visible_edges_like",
        vec!["t".into(), "k".into(), "edges".into(), "u".into()],
        body,
    ));

    let first_while = js.find("while (").expect("fast-path while");
    let else_pos = js.find("} else {").expect("fallback else");
    let fast_while = &js[first_while..else_pos];
    assert!(
        js.contains("Map.prototype.get")
            && js.contains("$gm_")
            && js.contains("$hm_")
            && js.contains("$hi_")
            && js.contains("typeof ")
            && js[..first_while].contains(".zoom"),
        "expected guarded Map.prototype.get + viewport const-index + pure float math hoisted before loop:\n{js}"
    );
    assert!(
        !fast_while.contains(".index")
            && !fast_while.contains(".slots")
            && !fast_while.contains(".zoom")
            && !fast_while.contains("t[2]")
            && !fast_while.contains(" / "),
        "fast-path loop body must not re-load .index/.slots/.zoom/t[2] or recompute viewport division:\n{fast_while}"
    );

    let script = format!(
        "'use strict';\n\
         const assert = require('node:assert/strict');\n\
         const __rt = {{\n\
           _nv_ea() {{ return Object.freeze([]); }},\n\
           nv_grow_one_arr(v) {{ v.buf = v.buf.length === 0 ? new Array(4) : v.buf.concat(new Array(4)); }},\n\
           nv_box_track_slot(b, i, x) {{ b[i] = x; }},\n\
         }};\n\
         {js}\n\
         // 1. Native Map fast path.\n\
         const m = new Map([['a', 0], ['b', 1]]);\n\
         const k1 = {{ borrow: 0, value: {{ index: m, slots: {{ buf: [10, 20], len: 2 }} }} }};\n\
         const t1 = [true, null, {{ x: -20, y: -40, zoom: 2 }}, 100, 200];\n\
         const r1 = visible_edges_like(t1, k1, ['a', 'miss', 'b'], 3);\n\
         // r=-(-20)/2=10, l=-(-40)/2=20, d=10+100/2=60, c=20+200/2=120 => d+c=180\n\
         assert.strictEqual(r1.len, 2);\n\
         assert.deepStrictEqual(r1.buf.slice(0, 2), [180, 180]);\n\
         // 2. Custom mutating .get() object MUST fall back to else loop and see mutated t[2].x!\n\
         const t2 = [true, null, {{ x: -20, y: -40, zoom: 2 }}, 100, 200];\n\
         let calls = 0;\n\
         const customIdx = {{ get() {{ calls++; t2[2].x -= 20; return 0; }} }};\n\
         const k2 = {{ borrow: 0, value: {{ index: customIdx, slots: {{ buf: [1], len: 1 }} }} }};\n\
         const r2 = visible_edges_like(t2, k2, ['a', 'b'], 2);\n\
         assert.strictEqual(calls, 2);\n\
         assert.strictEqual(r2.len, 2);\n\
         assert.deepStrictEqual(r2.buf.slice(0, 2), [190, 200]);\n\
         // 3. Zero-trip loop with null k.value MUST NOT throw!\n\
         const r3 = visible_edges_like([true, null, null, 0, 0], {{ borrow: 0, value: null }}, [], 0);\n\
         assert.strictEqual(r3.len, 0);\n\
         // 4. Untaken inner branch (all misses) with t[2] = null MUST NOT throw!\n\
         const r4 = visible_edges_like([true, null, null, 0, 0], k1, ['miss1', 'miss2'], 2);\n\
         assert.strictEqual(r4.len, 0);\n\
         // 5. Non-number (BigInt) t[2].x fails typeof === 'number' guard cleanly -> falls back!\n\
         const t5 = [true, null, {{ x: 10n, y: 20n, zoom: 2n }}, 100n, 200n];\n\
         assert.throws(() => visible_edges_like(t5, k1, ['a'], 1), TypeError);\n\
         assert.strictEqual(visible_edges_like(t5, k1, ['miss'], 1).len, 0);\n"
    );
    let out = std::process::Command::new("node")
        .arg("-e")
        .arg(&script)
        .output()
        .expect("node must execute");
    assert!(
        out.status.success(),
        "Node guarded Map.get test failed:\n{}\nJS:\n{js}",
        String::from_utf8_lossy(&out.stderr)
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "end-to-end guarded dyn-PIC deref + proven-int32 write LICM test with Node verification and fail-closed checks"
)]
fn hoists_guarded_dyn_pic_deref_and_proven_int32_writes_and_fails_closed() {
    use mires_jsast::jsast::{AssignTarget, UnOp};

    let build_dyn_pic_seq = |obj: &str, idx_var: &str, vt: &str, out_var: &str| -> Vec<Stmt> {
        vec![
            jsast::assign_stmt(
                AssignTarget::ident("g"),
                jsast::member(jsast::id(obj), "estimate_size"),
            ),
            jsast::assign_stmt(
                AssignTarget::ident("e"),
                jsast::member(jsast::id("g"), "$p"),
            ),
            jsast::assign_stmt(
                AssignTarget::ident("u"),
                jsast::cond(
                    jsast::binary(
                        BinOp::And,
                        jsast::binary(BinOp::StrictNe, jsast::id("e"), jsast::null()),
                        jsast::binary(
                            BinOp::StrictEq,
                            jsast::unary(UnOp::TypeOf, jsast::id("e")),
                            jsast::string("object"),
                        ),
                    ),
                    jsast::index(
                        jsast::member(jsast::id("e"), "$b"),
                        jsast::member(jsast::id("e"), "$o"),
                    ),
                    jsast::id("e"),
                ),
            ),
            // Pre-coalesce distinct scratch temp `vt_tmp` != `e`!
            jsast::assign_stmt(
                AssignTarget::ident("e"),
                jsast::cond(
                    jsast::binary(
                        BinOp::And,
                        jsast::binary(BinOp::StrictNe, jsast::id("u"), jsast::null()),
                        jsast::binary(
                            BinOp::StrictEq,
                            jsast::unary(UnOp::TypeOf, jsast::id("u")),
                            jsast::string("object"),
                        ),
                    ),
                    jsast::seq(vec![
                        jsast::assign(
                            AssignTarget::ident("vt_tmp"),
                            jsast::member(jsast::id("u"), "value"),
                        ),
                        jsast::cond(
                            jsast::binary(
                                BinOp::Or,
                                jsast::binary(BinOp::StrictEq, jsast::id("vt_tmp"), jsast::null()),
                                jsast::binary(
                                    BinOp::StrictNe,
                                    jsast::unary(UnOp::TypeOf, jsast::id("vt_tmp")),
                                    jsast::string("object"),
                                ),
                            ),
                            jsast::object_of(vec![
                                ("$b", jsast::id("u")),
                                ("$o", jsast::string("value")),
                            ]),
                            jsast::id("vt_tmp"),
                        ),
                    ]),
                    jsast::id("u"),
                ),
            ),
            jsast::assign_stmt(
                AssignTarget::ident("g"),
                jsast::member(jsast::id("g"), "$m"),
            ),
            Stmt::If(
                jsast::binary(BinOp::StrictEq, jsast::id("g"), jsast::id(vt)),
                vec![
                    jsast::assign_stmt(
                        AssignTarget::ident("e"),
                        jsast::index(jsast::id("e"), jsast::num(0.0)),
                    ),
                    jsast::assign_stmt(
                        AssignTarget::ident("g"),
                        jsast::member(jsast::id("e"), "len"),
                    ),
                    Stmt::If(
                        jsast::unary(
                            UnOp::Not,
                            jsast::binary(BinOp::Lt, jsast::id(idx_var), jsast::id("g")),
                        ),
                        vec![Stmt::Throw(jsast::new(
                            jsast::id("Error"),
                            vec![jsast::string("oob")],
                        ))],
                        None,
                    ),
                    jsast::assign_stmt(
                        AssignTarget::ident(out_var),
                        jsast::index(jsast::member(jsast::id("e"), "buf"), jsast::id(idx_var)),
                    ),
                ],
                Some(vec![jsast::assign_stmt(
                    AssignTarget::ident(out_var),
                    jsast::call(
                        jsast::index(jsast::id("g"), jsast::num(5.0)),
                        vec![jsast::id("e"), jsast::id(idx_var)],
                    ),
                )]),
            ),
        ]
    };

    // Case 1 (Positive — `$bb` pattern): `T1FindU32` + `tail_place_dynamic_untracked` + vtable PIC
    // + fresh `f = __rt.nv_with_cap_f64(...)` + proven-int32 `i = o.buf; n = 0 + rr; i[n] = g`.
    let mut body = vec![
        jsast::assign_stmt(
            AssignTarget::ident("f"),
            call_rt(
                ShimHelper::NvWithCapF64,
                vec![jsast::num(4.0), jsast::num(1024.0)],
            ),
        ),
        jsast::assign_stmt(AssignTarget::ident("r"), jsast::num(0.0)),
        Stmt::While(
            jsast::unary(
                UnOp::Not,
                jsast::binary(BinOp::StrictEq, jsast::id("r"), jsast::id("v")),
            ),
            vec![
                jsast::assign_stmt(
                    AssignTarget::ident("j"),
                    jsast::binary(
                        BinOp::BitOr,
                        jsast::binary(BinOp::Add, jsast::id("r"), jsast::num(1.0)),
                        jsast::num(0.0),
                    ),
                ),
                jsast::assign_stmt(
                    AssignTarget::ident("i"),
                    jsast::index(jsast::id("m"), jsast::id("r")),
                ),
                jsast::assign_stmt(
                    AssignTarget::ident("g"),
                    jsast::member(jsast::id("p"), "buf"),
                ),
                jsast::assign_stmt(
                    AssignTarget::ident("e"),
                    jsast::member(jsast::id("p"), "len"),
                ),
                Stmt::If(
                    jsast::unary(
                        UnOp::Not,
                        jsast::binary(BinOp::Lt, jsast::id("i"), jsast::id("e")),
                    ),
                    vec![Stmt::Throw(jsast::new(
                        jsast::id("Error"),
                        vec![jsast::string("oob")],
                    ))],
                    None,
                ),
                jsast::assign_stmt(
                    AssignTarget::ident("g"),
                    call_rt(
                        ShimHelper::T1FindU32,
                        vec![jsast::id("c"), jsast::index(jsast::id("g"), jsast::id("i"))],
                    ),
                ),
                Stmt::If(
                    jsast::binary(BinOp::Ge, jsast::id("g"), jsast::num(0.0)),
                    vec![jsast::assign_stmt(
                        AssignTarget::ident("g"),
                        jsast::index(jsast::member(jsast::id("c"), "v"), jsast::id("g")),
                    )],
                    Some(build_dyn_pic_seq("d", "i", "$vt_est", "g")),
                ),
                jsast::assign_stmt(
                    AssignTarget::ident("rr"),
                    jsast::binary(
                        BinOp::BitOr,
                        jsast::binary(
                            BinOp::Add,
                            jsast::method_call(
                                jsast::id("Math"),
                                "imul",
                                vec![jsast::id("i"), jsast::num(2.0)],
                            ),
                            jsast::num(1.0),
                        ),
                        jsast::num(0.0),
                    ),
                ),
                jsast::assign_stmt(
                    AssignTarget::ident("idx_b"),
                    jsast::member(jsast::id("o"), "buf"),
                ),
                jsast::assign_stmt(
                    AssignTarget::ident("idx_l"),
                    jsast::member(jsast::id("o"), "len"),
                ),
                Stmt::If(
                    jsast::unary(
                        UnOp::Not,
                        jsast::binary(BinOp::Lt, jsast::id("rr"), jsast::id("idx_l")),
                    ),
                    vec![Stmt::Throw(jsast::new(
                        jsast::id("Error"),
                        vec![jsast::string("oob")],
                    ))],
                    None,
                ),
                jsast::assign_stmt(
                    AssignTarget::ident("e"),
                    jsast::member(jsast::id("f"), "len"),
                ),
                Stmt::If(
                    jsast::binary(
                        BinOp::StrictEq,
                        jsast::id("e"),
                        jsast::member(jsast::member(jsast::id("f"), "buf"), "length"),
                    ),
                    vec![Stmt::ExprStmt(call_rt(
                        ShimHelper::NvGrowF64,
                        vec![jsast::id("f"), jsast::num(4.0), jsast::num(1024.0)],
                    ))],
                    None,
                ),
                jsast::assign_stmt(
                    AssignTarget::index(jsast::member(jsast::id("f"), "buf"), jsast::id("e")),
                    jsast::binary(
                        BinOp::Sub,
                        jsast::id("g"),
                        jsast::index(jsast::id("idx_b"), jsast::id("rr")),
                    ),
                ),
                jsast::assign_stmt(
                    AssignTarget::member(jsast::id("f"), "len"),
                    jsast::binary(BinOp::Add, jsast::id("e"), jsast::num(1.0)),
                ),
                jsast::assign_stmt(
                    AssignTarget::ident("idx_b"),
                    jsast::member(jsast::id("o"), "buf"),
                ),
                jsast::assign_stmt(
                    AssignTarget::ident("n"),
                    jsast::binary(BinOp::Add, jsast::num(0.0), jsast::id("rr")),
                ),
                jsast::assign_stmt(
                    AssignTarget::index(jsast::id("idx_b"), jsast::id("n")),
                    jsast::id("g"),
                ),
                jsast::assign_stmt(AssignTarget::ident("r"), jsast::id("j")),
            ],
        ),
        Stmt::Return(Some(jsast::id("f"))),
    ];
    let mut locals: HashSet<String> = [
        "m", "v", "p", "c", "d", "o", "f", "r", "j", "i", "g", "e", "u", "vt_tmp", "rr", "idx_b",
        "idx_l", "n",
    ]
    .into_iter()
    .map(str::to_owned)
    .collect();
    let mut extra = Vec::new();
    hoist_loop_invariant_props(&mut body, &mut locals, &mut extra, &HashSet::new(), None);
    let mut decls = vec![
        ("f".to_owned(), None),
        ("r".to_owned(), None),
        ("j".to_owned(), None),
        ("i".to_owned(), None),
        ("g".to_owned(), None),
        ("e".to_owned(), None),
        ("u".to_owned(), None),
        ("vt_tmp".to_owned(), None),
        ("rr".to_owned(), None),
        ("idx_b".to_owned(), None),
        ("idx_l".to_owned(), None),
        ("n".to_owned(), None),
    ];
    decls.extend(extra);
    body.insert(0, jsast::lets(decls));
    let js = jsast::stmt_to_string(&jsast::function(
        "shifted_like",
        vec![
            "m".into(),
            "v".into(),
            "p".into(),
            "c".into(),
            "d".into(),
            "o".into(),
        ],
        body,
    ));

    let first_while = js.find("while (").expect("fast while");
    let else_pos = js.find("} else {").expect("fallback else");
    let fast_while = &js[first_while..else_pos];
    assert!(
        js[..first_while].contains("$df_")
            && js[..first_while].contains("$dd_")
            && js[..first_while].contains("$hi_")
            && js[..first_while].contains("!== $hb_"),
        "expected dyn-PIC deref, $dd_[0] with non-aliasing guard, and slice props hoisted before loop:\n{js}"
    );
    assert!(
        !fast_while.contains("estimate_size")
            && !fast_while.contains(".$m")
            && !fast_while.contains("g[5]("),
        "fast-path loop body must eliminate per-iteration estimate_size deref and virtual dispatch:\n{fast_while}"
    );

    let script = format!(
        "'use strict';\n\
         const assert = require('node:assert/strict');\n\
         const $vt_est = [null, null, 8, null, null, (data, idx) => data[0].buf[idx]];\n\
         const $vt_alt = [null, null, 8, null, null, (data, idx) => 500 + idx];\n\
         const __rt = {{\n\
           nv_with_cap_f64(cap) {{ return {{ buf: new Float64Array(cap), len: 0 }}; }},\n\
           nv_grow_f64(v) {{ const nb = new Float64Array(v.buf.length * 2 + 4); nb.set(v.buf); v.buf = nb; }},\n\
           t1_find_u32(tbl, key) {{ return tbl.k.indexOf(key); }},\n\
         }};\n\
         {js}\n\
         // 1. Fast path: $m === $vt_est with slot-wrapped $p.\n\
         const estArr = [{{ buf: [10, 20, 30, 40], len: 4 }}];\n\
         const rcInner = {{ value: estArr }};\n\
         const d1 = {{ estimate_size: {{ $p: {{ $b: [rcInner], $o: 0 }}, $m: $vt_est }} }};\n\
         const p1 = {{ buf: [100, 101, 102, 103], len: 4 }};\n\
         const c1 = {{ k: [101], v: [99] }};\n\
         const o1 = {{ buf: new Float64Array([0, 5, 0, 6, 0, 7, 0, 8]), len: 8 }};\n\
         const res1 = shifted_like([0, 1, 2], 3, p1, c1, d1, o1);\n\
         assert.deepStrictEqual(Array.from(res1.buf.slice(0, res1.len)), [5, 93, 23]);\n\
         assert.deepStrictEqual(Array.from(o1.buf), [0, 10, 0, 99, 0, 30, 0, 8]);\n\
         // 2. Fallback: different vtable $vt_alt.\n\
         const d2 = {{ estimate_size: {{ $p: {{ $b: [rcInner], $o: 0 }}, $m: $vt_alt }} }};\n\
         const o2 = {{ buf: new Float64Array([0, 0, 0, 0, 0, 0, 0, 0]), len: 8 }};\n\
         const res2 = shifted_like([0, 2], 2, p1, c1, d2, o2);\n\
         assert.deepStrictEqual(Array.from(res2.buf.slice(0, res2.len)), [500, 502]);\n\
         // 3. Aliasing fallback: o.buf === estArr -> guard sends to else loop.\n\
         const aliased = [{{ buf: [10, 20, 30, 40], len: 4 }}, 1, 0, 2, 0, 3];\n\
         const d3 = {{ estimate_size: {{ $p: {{ $b: [{{ value: aliased }}], $o: 0 }}, $m: $vt_est }} }};\n\
         const o3 = {{ buf: aliased, len: 6 }};\n\
         const res3 = shifted_like([0, 2], 2, p1, {{ k: [], v: [] }}, d3, o3);\n\
         assert.deepStrictEqual(Array.from(res3.buf.slice(0, res3.len)), [9, 27]);\n\
         // 4. Zero-trip with d = null MUST NOT throw.\n\
         const res4 = shifted_like([], 0, p1, c1, null, o1);\n\
         assert.strictEqual(res4.len, 0);\n\
         // 5. All cache hits (else arm untaken) with d = {{ estimate_size: null }} MUST NOT throw.\n\
         const o5 = {{ buf: new Float64Array([0, 0, 0, 10]), len: 4 }};\n\
         const res5 = shifted_like([1], 1, p1, c1, {{ estimate_size: null }}, o5);\n\
         assert.deepStrictEqual(Array.from(res5.buf.slice(0, res5.len)), [89]);\n"
    );
    let out = std::process::Command::new("node")
        .arg("-e")
        .arg(&script)
        .output()
        .expect("node must execute");
    assert!(
        out.status.success(),
        "Node guarded dyn-PIC test failed:\n{}\nJS:\n{js}",
        String::from_utf8_lossy(&out.stderr)
    );

    // Case 2 (Negative fail-closed + fresh-local positive — `$ba` with opaque `p(r)`):
    // Fresh `v_vec.buf`/`v_vec.len` hoist across opaque `p(r)`, while escaped `l.estimate_size`
    // MUST fail closed and NOT hoist!
    let mut opaque_body = vec![
        jsast::assign_stmt(
            AssignTarget::ident("v_vec"),
            call_rt(
                ShimHelper::NvZeroedU32,
                vec![jsast::id("b"), jsast::num(1024.0)],
            ),
        ),
        Stmt::While(jsast::binary(BinOp::Gt, jsast::id("b"), jsast::id("r")), {
            let mut st = vec![
                jsast::assign_stmt(
                    AssignTarget::ident("key"),
                    jsast::call(jsast::id("p"), vec![jsast::id("r")]),
                ),
                jsast::assign_stmt(
                    AssignTarget::index(jsast::member(jsast::id("v_vec"), "buf"), jsast::id("r")),
                    jsast::id("key"),
                ),
                Stmt::If(
                    jsast::unary(
                        UnOp::Not,
                        jsast::binary(
                            BinOp::Lt,
                            jsast::id("r"),
                            jsast::member(jsast::id("v_vec"), "len"),
                        ),
                    ),
                    vec![Stmt::Throw(jsast::new(
                        jsast::id("Error"),
                        vec![jsast::string("oob")],
                    ))],
                    None,
                ),
            ];
            st.extend(build_dyn_pic_seq("l", "r", "$vt_est", "g"));
            st.push(jsast::assign_stmt(
                AssignTarget::ident("r"),
                jsast::binary(BinOp::Add, jsast::id("r"), jsast::num(1.0)),
            ));
            st
        }),
        Stmt::Return(Some(jsast::id("v_vec"))),
    ];
    let mut o_locals: HashSet<String> =
        ["b", "r", "p", "l", "v_vec", "key", "g", "e", "u", "vt_tmp"]
            .into_iter()
            .map(str::to_owned)
            .collect();
    let mut o_extra = Vec::new();
    hoist_loop_invariant_props(
        &mut opaque_body,
        &mut o_locals,
        &mut o_extra,
        &HashSet::new(),
        None,
    );
    let o_js = jsast::stmt_to_string(&jsast::function(
        "opaque_call_fail_closed",
        vec!["b".into(), "r".into(), "p".into(), "l".into()],
        opaque_body,
    ));
    let o_while = o_js.find("while (").expect("while");
    assert!(
        o_js[..o_while].contains("$hb_") && o_js[..o_while].contains("$hl_"),
        "fresh pre-loop v_vec.buf/.len must hoist even across opaque p(r):\n{o_js}"
    );
    assert!(
        !o_js.contains("$df_") && !o_js.contains("$dd_"),
        "escaped l.estimate_size dyn-PIC MUST fail closed across opaque p(r):\n{o_js}"
    );

    // Case 3 (Negative fail-closed — live-in `k` before `k = 0 | 0` on iter 0):
    // `arr[k] = 1` on iter 0 could write `a["count"]` if `k === "count"` on entry -> MUST NOT hoist `a.count`!
    let mut live_in_body = vec![Stmt::While(
        jsast::binary(
            BinOp::Lt,
            jsast::id("i"),
            jsast::member(jsast::id("a"), "count"),
        ),
        vec![
            jsast::assign_stmt(
                AssignTarget::index(jsast::id("arr"), jsast::id("k")),
                jsast::num(1.0),
            ),
            jsast::assign_stmt(
                AssignTarget::ident("k"),
                jsast::binary(BinOp::BitOr, jsast::num(0.0), jsast::num(0.0)),
            ),
            jsast::assign_stmt(
                AssignTarget::ident("i"),
                jsast::binary(BinOp::Add, jsast::id("i"), jsast::num(1.0)),
            ),
        ],
    )];
    let mut li_locals: HashSet<String> = ["a", "arr", "k", "i"]
        .into_iter()
        .map(str::to_owned)
        .collect();
    let mut li_extra = Vec::new();
    hoist_loop_invariant_props(
        &mut live_in_body,
        &mut li_locals,
        &mut li_extra,
        &HashSet::new(),
        None,
    );
    let li_js = jsast::stmt_to_string(&jsast::function(
        "live_in_key_fails_closed",
        vec!["a".into(), "arr".into(), "k".into(), "i".into()],
        live_in_body,
    ));
    assert!(
        !li_js.contains("$hp_"),
        "live-in non-int32 key `k` written before `k = 0 | 0` MUST block a.count hoisting:\n{li_js}"
    );
}

#[test]
fn does_not_hoist_vec_buf_across_nv_reserve_or_mutating_call_on_fresh_vec() {
    use mires_jsast::jsast::{self, AssignTarget, BinOp, Expr, Stmt};
    use mires_runtime::rt_helper::ShimHelper;

    // Regression test for `rbush` `collect`: a fresh local `Vec<u32>` (`e = __rt.nv_with_cap_u32(1)`)
    // grows via `__rt.nv_reserve_u32(e, q, 1, 4, false, 536870911)` inside a `for (;;)` loop,
    // which reallocates `e.buf`. Hoisting `e.buf` out of the loop leaves a stale 1-element
    // `Uint32Array`, causing out-of-bounds corruption/abort on iterations 1..20!
    // Meanwhile, a read-only sibling slice (`src.buf`) MUST still be safe to hoist.
    let call_rt = |helper: ShimHelper, args: Vec<Expr>| {
        jsast::call(jsast::member(jsast::id("__rt"), helper.name()), args)
    };
    let mut body = vec![
        jsast::assign_stmt(
            AssignTarget::ident("e"),
            call_rt(ShimHelper::NvWithCapU32, vec![jsast::num(1.0)]),
        ),
        jsast::assign_stmt(AssignTarget::ident("i"), jsast::num(0.0)),
        Stmt::LoopForever(vec![
            jsast::if_(
                jsast::binary(
                    BinOp::Ge,
                    jsast::id("i"),
                    jsast::member(jsast::id("src"), "len"),
                ),
                vec![Stmt::Break(None)],
            ),
            jsast::assign_stmt(
                AssignTarget::ident("q"),
                jsast::member(jsast::id("e"), "len"),
            ),
            jsast::expr_stmt(call_rt(
                ShimHelper::NvReserveU32,
                vec![
                    jsast::id("e"),
                    jsast::id("q"),
                    jsast::num(1.0),
                    jsast::num(4.0),
                    Expr::Bool(false),
                    jsast::num(536_870_911.0),
                ],
            )),
            jsast::assign_stmt(
                AssignTarget::ident("f"),
                jsast::member(jsast::id("e"), "buf"),
            ),
            jsast::if_(
                jsast::binary(
                    BinOp::Ge,
                    jsast::id("q"),
                    jsast::member(jsast::id("f"), "length"),
                ),
                vec![Stmt::Throw(jsast::new(
                    jsast::id("Error"),
                    vec![jsast::string("stale e.buf OOB")],
                ))],
            ),
            jsast::assign_stmt(
                AssignTarget::index(jsast::id("f"), jsast::id("q")),
                jsast::index(jsast::member(jsast::id("src"), "buf"), jsast::id("i")),
            ),
            jsast::assign_stmt(
                AssignTarget::member(jsast::id("e"), "len"),
                jsast::binary(BinOp::Add, jsast::id("q"), jsast::num(1.0)),
            ),
            jsast::assign_stmt(
                AssignTarget::ident("i"),
                jsast::binary(BinOp::Add, jsast::id("i"), jsast::num(1.0)),
            ),
        ]),
        Stmt::Return(Some(jsast::id("e"))),
    ];
    let mut locals: HashSet<String> = ["src", "e", "i", "q", "f"]
        .into_iter()
        .map(str::to_owned)
        .collect();
    let mut extra = Vec::new();
    let imm = HashSet::from(["src".to_owned()]);
    hoist_loop_invariant_props(&mut body, &mut locals, &mut extra, &imm, None);

    let mut fn_body = Vec::new();
    for (n, _) in &extra {
        fn_body.push(Stmt::Let(n.clone(), None));
    }
    for n in ["e", "i", "q", "f"] {
        fn_body.push(Stmt::Let(n.to_owned(), None));
    }
    fn_body.extend(body);
    let js = jsast::stmt_to_string(&jsast::function("collect_u32", vec!["src".into()], fn_body));
    let loop_pos = js
        .find("while (")
        .or_else(|| js.find("for (;;)"))
        .expect("loop header");
    assert!(
        !js[..loop_pos].contains("e.buf"),
        "e.buf MUST NOT be hoisted across __rt.nv_reserve_u32(e, ...):\n{js}"
    );
    assert!(
        js[..loop_pos].contains("src.buf"),
        "immutable src.buf should still hoist safely across fresh e nv_reserve_u32:\n{js}"
    );

    // Execute in Node across multiple Uint32Array reallocations (cap 1 -> 4 -> 8 -> 16 -> 32).
    let probe = format!(
        "const __rt = {{\n\
           nv_with_cap_u32(c) {{ return {{ buf: new Uint32Array(c), len: 0 }}; }},\n\
           nv_reserve_u32(v, used, add, minCap) {{\n\
             const old = v.buf.length, req = used + add;\n\
             if (req <= old) return;\n\
             const next = Math.max(old * 2, req, minCap);\n\
             const nb = new Uint32Array(next);\n\
             if (old > 0) nb.set(v.buf);\n\
             v.buf = nb;\n\
           }},\n\
         }};\n\
         {js}\n\
         const src = {{ buf: new Uint32Array(20).map((_, i) => i * 7 + 3), len: 20 }};\n\
         const out = collect_u32(src);\n\
         if (out.len !== 20) throw new Error('bad len ' + out.len);\n\
         for (let k = 0; k < 20; k++) {{\n\
           if (out.buf[k] !== k * 7 + 3) throw new Error('mismatch at ' + k + ': ' + out.buf[k]);\n\
         }}\n\
         console.log('ok:' + out.len + ':' + out.buf[19]);\n"
    );
    let out = std::process::Command::new("node")
        .arg("-e")
        .arg(&probe)
        .output()
        .expect("run node");
    assert!(
        out.status.success(),
        "node failed:\nstdout: {}\nstderr: {}\njs:\n{js}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr),
    );
    assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "ok:20:136");

    // Negative control 2: `try { __rt.nv_grow_u32(e, 4, 536870911); } catch (_) {}` AND
    // `__rt.nv_try_reserve_ta(e, ...)` MUST ALSO never hoist `e.buf`.
    let mut try_body = vec![
        jsast::assign_stmt(
            AssignTarget::ident("e"),
            call_rt(ShimHelper::NvWithCapU32, vec![jsast::num(1.0)]),
        ),
        Stmt::While(
            jsast::binary(BinOp::Lt, jsast::id("i"), jsast::num(10.0)),
            vec![
                Stmt::TryCatch {
                    body: vec![jsast::expr_stmt(call_rt(
                        ShimHelper::NvGrowU32,
                        vec![jsast::id("e"), jsast::num(4.0), jsast::num(536_870_911.0)],
                    ))],
                    binding: "err".to_owned(),
                    handler: vec![],
                },
                jsast::assign_stmt(
                    AssignTarget::ident("f"),
                    jsast::member(jsast::id("e"), "buf"),
                ),
                jsast::assign_stmt(
                    AssignTarget::index(jsast::id("f"), jsast::id("i")),
                    jsast::id("i"),
                ),
                jsast::assign_stmt(
                    AssignTarget::ident("i"),
                    jsast::binary(BinOp::Add, jsast::id("i"), jsast::num(1.0)),
                ),
            ],
        ),
        Stmt::Return(Some(jsast::id("e"))),
    ];
    let mut t_locals: HashSet<String> = ["e", "i", "f", "err"]
        .into_iter()
        .map(str::to_owned)
        .collect();
    let mut t_extra = Vec::new();
    hoist_loop_invariant_props(
        &mut try_body,
        &mut t_locals,
        &mut t_extra,
        &HashSet::new(),
        None,
    );
    let t_js = jsast::stmt_to_string(&jsast::function("try_grow", vec!["i".into()], try_body));
    let t_while = t_js.find("while (").expect("while");
    assert!(
        !t_js[..t_while].contains("e.buf"),
        "e.buf MUST NOT hoist across nv_grow_u32 inside try block:\n{t_js}"
    );
}

#[test]
fn hoist_does_not_hoist_indexed_read_across_write_inside_labeled_stmt() {
    let mut body = vec![
        Stmt::LoopForever(vec![
            jsast::assign_stmt(
                AssignTarget::ident("x"),
                jsast::index(jsast::id("k"), jsast::num(0.0)),
            ),
            jsast::if_(
                jsast::binary(BinOp::StrictEq, jsast::id("x"), jsast::num(0.0)),
                vec![Stmt::Break(None)],
            ),
            Stmt::Labeled(
                "a".to_owned(),
                Box::new(Stmt::Block(vec![
                    jsast::assign_stmt(
                        AssignTarget::index(jsast::id("k"), jsast::num(0.0)),
                        jsast::binary(BinOp::Sub, jsast::id("x"), jsast::num(1.0)),
                    ),
                    Stmt::Break(Some("a".to_owned())),
                ])),
            ),
        ]),
        Stmt::Return(Some(jsast::id("x"))),
    ];
    let mut locals: HashSet<String> = ["k", "x"].into_iter().map(str::to_owned).collect();
    let mut extra = Vec::new();
    hoist_loop_invariant_props(&mut body, &mut locals, &mut extra, &HashSet::new(), None);
    let js = jsast::stmt_to_string(&jsast::function("slab_rev", vec!["k".into()], body));
    let loop_pos = js.find("for (;;)").expect("loop");
    assert!(
        !js[..loop_pos].contains("k[0]"),
        "k[0] MUST NOT hoist when mutated inside a Stmt::Labeled block:\n{js}"
    );
}

#[test]
fn guarded_map_set_second_pass_does_not_respecialize_else_fallback() {
    let mut body = vec![
        jsast::assign_stmt(AssignTarget::ident("c"), jsast::num(0.0)),
        Stmt::LoopForever(vec![jsast::if_else(
            jsast::binary(BinOp::Lt, jsast::id("c"), jsast::id("d")),
            vec![
                jsast::assign_stmt(
                    AssignTarget::ident("g"),
                    jsast::index(
                        jsast::member(jsast::id("f"), "$b"),
                        jsast::binary(
                            BinOp::Add,
                            jsast::member(jsast::id("f"), "$o"),
                            jsast::id("c"),
                        ),
                    ),
                ),
                jsast::if_(
                    jsast::method_call(jsast::id("h"), "has", vec![jsast::id("g")]),
                    vec![
                        jsast::assign_stmt(
                            AssignTarget::ident("c"),
                            jsast::binary(BinOp::Add, jsast::id("c"), jsast::num(1.0)),
                        ),
                        Stmt::Continue(None),
                    ],
                ),
                Stmt::Break(None),
            ],
            vec![Stmt::Break(None)],
        )]),
        Stmt::Return(Some(jsast::id("c"))),
    ];
    let mut locals: HashSet<String> = ["f", "h", "d", "c", "g"]
        .into_iter()
        .map(str::to_owned)
        .collect();
    let mut extra = Vec::new();
    hoist_loop_invariant_props(&mut body, &mut locals, &mut extra, &HashSet::new(), None);
    let after_round1 = jsast::stmt_to_string(&jsast::function(
        "set_eq_r1",
        vec!["f".into(), "h".into(), "d".into()],
        body.clone(),
    ));
    assert_eq!(
        after_round1.matches("Set.prototype.has").count(),
        1,
        "round 1 must specialize Set.prototype.has once:\n{after_round1}"
    );
    // Simulate a second `post_opt` round (e.g. after `resplit`): the `else` fallback must stay untouched.
    hoist_loop_invariant_props(&mut body, &mut locals, &mut extra, &HashSet::new(), None);
    let after_round2 = jsast::stmt_to_string(&jsast::function(
        "set_eq_r2",
        vec!["f".into(), "h".into(), "d".into()],
        body,
    ));
    assert_eq!(
        after_round2.matches("Set.prototype.has").count(),
        1,
        "round 2 must NOT re-specialize the else fallback loop:\n{after_round2}"
    );
}

#[test]
fn self_referencing_cached_loop_cond_does_not_emit_guarded_hoist() {
    // `for (;;) { c = c < n; if (c) { ... s.$b ... } else break; }` must not hoist `s.$b`
    // under `if (c < n)` because assigning `c` clobbers `c` before `if (c)`.
    let mut body = vec![
        Stmt::LoopForever(vec![
            jsast::assign_stmt(
                AssignTarget::ident("c"),
                jsast::binary(BinOp::Lt, jsast::id("c"), jsast::id("n")),
            ),
            jsast::if_else(
                jsast::id("c"),
                vec![jsast::assign_stmt(
                    AssignTarget::ident("acc"),
                    jsast::binary(
                        BinOp::Add,
                        jsast::id("acc"),
                        jsast::index(
                            jsast::member(jsast::id("s"), "$b"),
                            jsast::member(jsast::id("s"), "$o"),
                        ),
                    ),
                )],
                vec![Stmt::Break(None)],
            ),
        ]),
        Stmt::Return(Some(jsast::id("acc"))),
    ];
    let mut locals: HashSet<String> = ["s", "c", "n", "acc"]
        .into_iter()
        .map(str::to_owned)
        .collect();
    let mut extra = Vec::new();
    hoist_loop_invariant_props(&mut body, &mut locals, &mut extra, &HashSet::new(), None);
    let js = jsast::stmt_to_string(&jsast::function(
        "self_ref_cond",
        vec!["s".into(), "c".into(), "n".into(), "acc".into()],
        body,
    ));
    let loop_pos = js.find("for (;;)").expect("loop");
    assert!(
        !js[..loop_pos].contains("$hb_") && !js[..loop_pos].contains("$ho_"),
        "self-referencing `c = c < n` must not emit guarded pre-loop hoist:\n{js}"
    );
}
