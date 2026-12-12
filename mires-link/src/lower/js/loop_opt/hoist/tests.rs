use super::*;
use crate::lower::js::ast_util::call_rt;
use mires_jsast::jsast::{self, BinOp, Expr, Stmt, UnOp};
use mires_runtime::rt_helper::ShimHelper;
use std::collections::HashSet;

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "explicit JS AST fixture for split_at + split_first loop"
)]
fn bstr_split_loop_sinks_speculative_slices_and_eliminates_hot_allocs() {
    // Byte-slice `split_at` + `split_first` loop rooted at `__rt.bstr_bytes`.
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
                    jsast::assign_stmt(
                        jsast::AssignTarget::ident("ap"),
                        jsast::member(jsast::id("e"), mires_jsast::ptr::LEN),
                    ),
                    jsast::assign_stmt(
                        jsast::AssignTarget::ident("h"),
                        jsast::object_of(vec![
                            (mires_jsast::ptr::BUF, jsast::id("ao")),
                            (mires_jsast::ptr::OFF, jsast::id("aq")),
                            (mires_jsast::ptr::LEN, jsast::id("ap")),
                        ]),
                    ),
                    jsast::assign_stmt(
                        jsast::AssignTarget::ident("u"),
                        call_rt(
                            ShimHelper::SliceFromParts,
                            vec![jsast::id("h"), jsast::id("d"), jsast::num(1.0)],
                        ),
                    ),
                    jsast::assign_stmt(
                        jsast::AssignTarget::ident("ar"),
                        jsast::member(jsast::id("u"), mires_jsast::ptr::BUF),
                    ),
                    jsast::assign_stmt(
                        jsast::AssignTarget::ident("at"),
                        jsast::member(jsast::id("u"), mires_jsast::ptr::OFF),
                    ),
                    jsast::assign_stmt(
                        jsast::AssignTarget::ident("as"),
                        jsast::member(jsast::id("u"), mires_jsast::ptr::LEN),
                    ),
                    jsast::assign_stmt(
                        jsast::AssignTarget::ident("v"),
                        call_rt(
                            ShimHelper::SliceFromParts,
                            vec![
                                jsast::cond(
                                    jsast::binary(BinOp::StrictEq, jsast::id("d"), jsast::num(0.0)),
                                    jsast::id("h"),
                                    jsast::object_of(vec![
                                        (
                                            mires_jsast::ptr::BUF,
                                            jsast::member(jsast::id("h"), mires_jsast::ptr::BUF),
                                        ),
                                        (
                                            mires_jsast::ptr::OFF,
                                            jsast::binary(
                                                BinOp::Add,
                                                jsast::member(
                                                    jsast::id("h"),
                                                    mires_jsast::ptr::OFF,
                                                ),
                                                jsast::id("d"),
                                            ),
                                        ),
                                        (
                                            mires_jsast::ptr::SCALE,
                                            jsast::member(jsast::id("h"), mires_jsast::ptr::SCALE),
                                        ),
                                    ]),
                                ),
                                jsast::binary(
                                    BinOp::UShr,
                                    jsast::binary(BinOp::Sub, jsast::id("z"), jsast::id("d")),
                                    jsast::num(0.0),
                                ),
                                jsast::num(1.0),
                            ],
                        ),
                    ),
                    jsast::assign_stmt(
                        jsast::AssignTarget::ident("au"),
                        jsast::member(jsast::id("v"), mires_jsast::ptr::BUF),
                    ),
                    jsast::assign_stmt(
                        jsast::AssignTarget::ident("aw"),
                        jsast::member(jsast::id("v"), mires_jsast::ptr::OFF),
                    ),
                    jsast::assign_stmt(
                        jsast::AssignTarget::ident("av"),
                        jsast::member(jsast::id("v"), mires_jsast::ptr::LEN),
                    ),
                    Stmt::ExprStmt(Expr::Seq(vec![
                        jsast::assign(
                            jsast::AssignTarget::ident("A"),
                            call_rt(
                                ShimHelper::ByteSliceRef,
                                vec![jsast::object_of(vec![
                                    (mires_jsast::ptr::BUF, jsast::id("ar")),
                                    (mires_jsast::ptr::OFF, jsast::id("at")),
                                    (mires_jsast::ptr::LEN, jsast::id("as")),
                                ])],
                            ),
                        ),
                        jsast::assign(
                            jsast::AssignTarget::ident("B"),
                            call_rt(
                                ShimHelper::ByteSliceRef,
                                vec![jsast::object_of(vec![
                                    (mires_jsast::ptr::BUF, jsast::id("au")),
                                    (mires_jsast::ptr::OFF, jsast::id("aw")),
                                    (mires_jsast::ptr::LEN, jsast::id("av")),
                                ])],
                            ),
                        ),
                    ])),
                    jsast::assign_stmt(
                        jsast::AssignTarget::ident("O"),
                        jsast::member(jsast::id("B"), mires_jsast::ptr::BUF),
                    ),
                    jsast::assign_stmt(
                        jsast::AssignTarget::ident("Q"),
                        jsast::member(jsast::id("B"), mires_jsast::ptr::OFF),
                    ),
                    jsast::assign_stmt(
                        jsast::AssignTarget::ident("P"),
                        jsast::member(jsast::id("B"), mires_jsast::ptr::LEN),
                    ),
                    Stmt::If(
                        jsast::binary(BinOp::Ge, jsast::id("P"), jsast::num(1.0)),
                        vec![
                            Stmt::ExprStmt(Expr::Seq(vec![
                                Expr::Seq(vec![
                                    jsast::assign(jsast::AssignTarget::ident("ax"), jsast::id("O")),
                                    jsast::assign(jsast::AssignTarget::ident("ay"), jsast::id("Q")),
                                ]),
                                jsast::assign(
                                    jsast::AssignTarget::ident("C"),
                                    call_rt(
                                        ShimHelper::ByteSliceRef,
                                        vec![jsast::object_of(vec![
                                            (mires_jsast::ptr::BUF, jsast::id("O")),
                                            (
                                                mires_jsast::ptr::OFF,
                                                jsast::binary(
                                                    BinOp::Add,
                                                    jsast::id("Q"),
                                                    jsast::num(1.0),
                                                ),
                                            ),
                                            (
                                                mires_jsast::ptr::LEN,
                                                jsast::binary(
                                                    BinOp::Sub,
                                                    jsast::id("P"),
                                                    jsast::num(1.0),
                                                ),
                                            ),
                                        ])],
                                    ),
                                ),
                            ])),
                            jsast::assign_stmt(
                                jsast::AssignTarget::ident("az"),
                                jsast::member(jsast::id("C"), mires_jsast::ptr::BUF),
                            ),
                            jsast::assign_stmt(
                                jsast::AssignTarget::ident("aB"),
                                jsast::member(jsast::id("C"), mires_jsast::ptr::OFF),
                            ),
                            jsast::assign_stmt(
                                jsast::AssignTarget::ident("aA"),
                                jsast::member(jsast::id("C"), mires_jsast::ptr::LEN),
                            ),
                            jsast::assign_stmt(
                                jsast::AssignTarget::ident("R"),
                                Expr::Index(Box::new(jsast::id("ax")), Box::new(jsast::id("ay"))),
                            ),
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
                                    jsast::assign_stmt(
                                        jsast::AssignTarget::ident("d"),
                                        jsast::num(0.0),
                                    ),
                                    jsast::assign_stmt(
                                        jsast::AssignTarget::ident("e"),
                                        jsast::object_of(vec![
                                            (mires_jsast::ptr::BUF, jsast::id("az")),
                                            (mires_jsast::ptr::OFF, jsast::id("aB")),
                                            (mires_jsast::ptr::LEN, jsast::id("aA")),
                                        ]),
                                    ),
                                ]),
                            ),
                        ],
                        Some(vec![Stmt::Throw(jsast::num(0.0))]),
                    ),
                ],
                Some(vec![Stmt::Break(None)]),
            ),
        ]),
    ];

    let mut locals: HashSet<String> = [
        "d", "e", "z", "ao", "aq", "ap", "h", "u", "ar", "at", "as", "v", "au", "aw", "av", "A",
        "B", "O", "Q", "P", "ax", "ay", "C", "az", "aB", "aA", "R", "S", "aC",
    ]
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
    assert!(
        !js.contains("slice_from_parts") && !js.contains("byte_slice_ref"),
        "clean bstr_bytes slice_from_parts and byte_slice_ref should be eliminated:\n{js}"
    );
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
