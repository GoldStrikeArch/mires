use crate::jsast::{self, AssignTarget, BinOp, Expr, Stmt};
use rcgjs_object::opts::{EcmaTarget, OptimizerMode, StrRepr};

use super::alias::{forward_stable_aliases, rewrite_expr, rewrite_stmt, FreshAllocations};
use super::rewrite::split_locals;
use super::{
    analyze_jir, has_sroa_candidates, optimize_jir_for_inline_probe_tracked,
    optimize_jir_for_probe_tracked, optimize_jir_for_speed_tracked,
};

fn rewrite(expr: Expr) -> Expr {
    rewrite_expr(expr)
}

fn bytes_to_int(operand: Expr) -> Expr {
    let read = |index| jsast::index(jsast::id("$b"), jsast::num(f64::from(index)));
    let body = jsast::binary(
        BinOp::BitOr,
        read(0),
        jsast::binary(BinOp::Shl, read(1), jsast::num(8.0)),
    );
    jsast::call(jsast::arrow(vec!["$b".to_owned()], body), vec![operand])
}

#[test]
fn a_copy_of_a_fresh_literal_is_the_literal() {
    let literal = jsast::array(vec![jsast::id("a"), jsast::id("b")]);
    let copy = jsast::method_call(literal.clone(), "slice", vec![]);
    assert_eq!(rewrite(copy), literal);
}

#[test]
fn a_copy_of_a_named_array_is_kept() {
    let copy = jsast::method_call(jsast::id("xs"), "slice", vec![]);
    assert_eq!(rewrite(copy.clone()), copy);
}

#[test]
fn chained_copies_of_a_fresh_literal_collapse() {
    let literal = jsast::array(vec![jsast::id("a")]);
    let copy = jsast::method_call(
        jsast::method_call(literal.clone(), "slice", vec![]),
        "slice",
        vec![],
    );
    assert_eq!(rewrite(copy), literal);
}

#[test]
fn a_literal_operand_becomes_the_elements() {
    let call = bytes_to_int(jsast::array(vec![jsast::id("x"), jsast::id("y")]));
    assert_eq!(
        rewrite(call).to_string(),
        jsast::binary(
            BinOp::BitOr,
            jsast::id("x"),
            jsast::binary(BinOp::Shl, jsast::id("y"), jsast::num(8.0)),
        )
        .to_string()
    );
}

#[test]
fn an_effectful_element_keeps_its_position() {
    let call = bytes_to_int(jsast::array(vec![
        jsast::call(jsast::id("f"), vec![]),
        jsast::call(jsast::id("g"), vec![]),
    ]));
    assert_eq!(rewrite(call).to_string(), "f() | g() << 8");
}

#[test]
fn a_copied_literal_operand_is_forwarded_too() {
    let call = bytes_to_int(jsast::method_call(
        jsast::array(vec![jsast::id("x"), jsast::id("y")]),
        "slice",
        vec![],
    ));
    assert_eq!(rewrite(call).to_string(), "x | y << 8");
}

#[test]
fn a_named_operand_keeps_its_binding() {
    let call = bytes_to_int(jsast::id("bytes"));
    assert_eq!(rewrite(call.clone()), call);
}

#[test]
fn a_wrong_length_operand_is_declined() {
    let call = bytes_to_int(jsast::array(vec![jsast::id("x")]));
    assert_eq!(rewrite(call.clone()), call);
}

#[test]
fn an_out_of_order_read_is_declined() {
    let read = |index| jsast::index(jsast::id("$b"), jsast::num(f64::from(index)));
    let body = jsast::binary(BinOp::BitOr, read(1), read(0));
    let call = jsast::call(
        jsast::arrow(vec!["$b".to_owned()], body),
        vec![jsast::array(vec![jsast::id("x"), jsast::id("y")])],
    );
    assert_eq!(rewrite(call.clone()), call);
}

#[test]
fn a_repeated_read_is_declined() {
    let read = |index| jsast::index(jsast::id("$b"), jsast::num(f64::from(index)));
    let body = jsast::binary(
        BinOp::BitOr,
        read(0),
        jsast::binary(BinOp::BitOr, read(0), read(1)),
    );
    let call = jsast::call(
        jsast::arrow(vec!["$b".to_owned()], body),
        vec![jsast::array(vec![jsast::id("x"), jsast::id("y")])],
    );
    assert_eq!(rewrite(call.clone()), call);
}

#[test]
fn a_whole_parameter_use_is_declined() {
    let call = jsast::call(
        jsast::arrow(vec!["$b".to_owned()], jsast::id("$b")),
        vec![jsast::array(vec![jsast::id("x")])],
    );
    assert_eq!(rewrite(call.clone()), call);
}

#[test]
fn a_conditional_body_is_declined() {
    let read = |index| jsast::index(jsast::id("$b"), jsast::num(f64::from(index)));
    let body = jsast::cond(jsast::id("t"), read(0), read(1));
    let call = jsast::call(
        jsast::arrow(vec!["$b".to_owned()], body),
        vec![jsast::array(vec![jsast::id("x"), jsast::id("y")])],
    );
    assert_eq!(rewrite(call.clone()), call);
}

#[test]
fn rewrites_reach_into_statements() {
    let literal = jsast::array(vec![jsast::id("a")]);
    let decl = Stmt::FunctionDecl {
        name: "f".to_owned(),
        params: Vec::new(),
        body: vec![Stmt::Return(Some(jsast::method_call(
            literal.clone(),
            "slice",
            vec![],
        )))],
    };
    let Stmt::FunctionDecl { body, .. } = rewrite_stmt(decl) else {
        panic!("expected a function declaration")
    };
    assert_eq!(body, vec![Stmt::Return(Some(literal))]);
}

/// `function f(p) { let <locals>; <body> }` after splitting, printed.
fn split(locals: &[&str], params: &[&str], body: Vec<Stmt>) -> String {
    let mut statements = vec![Stmt::Lets(
        locals
            .iter()
            .map(|name| ((*name).to_owned(), None))
            .collect(),
    )];
    statements.extend(body);
    split_locals(
        Stmt::FunctionDecl {
            name: "f".to_owned(),
            params: params.iter().map(|name| (*name).to_owned()).collect(),
            body: statements,
        },
        true,
    )
    .to_string()
}

fn pair(target: &str, high: Expr, low: Expr) -> Stmt {
    jsast::assign_stmt(
        AssignTarget::ident(target),
        jsast::object(vec![("high".to_owned(), high), ("low".to_owned(), low)]),
    )
}

#[test]
fn a_field_only_local_becomes_one_local_per_field() {
    let printed = split(
        &["v"],
        &[],
        vec![
            pair("v", jsast::id("a"), jsast::id("b")),
            Stmt::Return(Some(jsast::binary(
                BinOp::BitOr,
                jsast::member(jsast::id("v"), "high"),
                jsast::member(jsast::id("v"), "low"),
            ))),
        ],
    );
    assert!(printed.contains("let v$high, v$low;"), "{printed}");
    assert!(printed.contains("v$high = a, v$low = b;"), "{printed}");
    assert!(printed.contains("return v$high | v$low;"), "{printed}");
}

#[test]
fn a_whole_assignment_inside_a_sequence_can_be_split() {
    let printed = split(
        &["v"],
        &[],
        vec![
            Stmt::ExprStmt(Expr::Seq(vec![jsast::assign(
                AssignTarget::ident("v"),
                jsast::object(vec![
                    ("high".to_owned(), jsast::id("a")),
                    ("low".to_owned(), jsast::id("b")),
                ]),
            )])),
            Stmt::Return(Some(jsast::member(jsast::id("v"), "high"))),
        ],
    );
    assert!(printed.contains("let v$high, v$low;"), "{printed}");
    assert!(printed.contains("v$high = a, v$low = b"), "{printed}");
    assert!(printed.contains("return v$high;"), "{printed}");
}

#[test]
fn a_stable_object_alias_exposes_the_root_fields() {
    let decl = Stmt::FunctionDecl {
        name: "f".to_owned(),
        params: Vec::new(),
        body: vec![
            Stmt::Lets(vec![("v".to_owned(), None), ("alias".to_owned(), None)]),
            pair("v", jsast::id("a"), jsast::id("b")),
            jsast::assign_stmt(AssignTarget::ident("alias"), jsast::id("v")),
            jsast::assign_stmt(
                AssignTarget::member(jsast::id("alias"), "low"),
                jsast::id("c"),
            ),
            Stmt::Return(Some(jsast::member(jsast::id("alias"), "high"))),
        ],
    };
    let printed = split_locals(forward_stable_aliases(decl), true).to_string();
    assert!(!printed.contains("alias = v"), "{printed}");
    assert!(printed.contains("v$low = c;"), "{printed}");
    assert!(printed.contains("return v$high;"), "{printed}");
}

#[test]
fn stable_scalar_alias_chains_are_forwarded() {
    let decl = Stmt::FunctionDecl {
        name: "f".to_owned(),
        params: vec!["input".to_owned()],
        body: vec![
            Stmt::Lets(vec![
                ("first".to_owned(), None),
                ("second".to_owned(), None),
                ("third".to_owned(), None),
            ]),
            jsast::assign_stmt(AssignTarget::ident("first"), jsast::id("input")),
            jsast::assign_stmt(AssignTarget::ident("second"), jsast::id("first")),
            jsast::assign_stmt(AssignTarget::ident("third"), jsast::id("second")),
            Stmt::Return(Some(jsast::id("third"))),
        ],
    };

    let printed = forward_stable_aliases(decl).to_string();

    assert!(!printed.contains("first = input"), "{printed}");
    assert!(!printed.contains("second = first"), "{printed}");
    assert!(!printed.contains("third = second"), "{printed}");
    assert!(printed.contains("return input;"), "{printed}");
}

#[test]
fn an_alias_of_a_reassigned_value_keeps_its_snapshot() {
    let decl = Stmt::FunctionDecl {
        name: "f".to_owned(),
        params: Vec::new(),
        body: vec![
            Stmt::Lets(vec![("value".to_owned(), None), ("alias".to_owned(), None)]),
            jsast::assign_stmt(AssignTarget::ident("value"), jsast::num(1.0)),
            jsast::assign_stmt(AssignTarget::ident("alias"), jsast::id("value")),
            jsast::assign_stmt(AssignTarget::ident("value"), jsast::num(2.0)),
            Stmt::Return(Some(jsast::id("alias"))),
        ],
    };

    let printed = forward_stable_aliases(decl).to_string();

    assert!(printed.contains("alias = value;"), "{printed}");
    assert!(printed.contains("return alias;"), "{printed}");
}

#[test]
fn a_single_anchor_copy_cycle_is_forwarded() {
    let decl = Stmt::FunctionDecl {
        name: "f".to_owned(),
        params: vec!["input".to_owned()],
        body: vec![
            Stmt::Lets(vec![("cursor".to_owned(), None), ("copy".to_owned(), None)]),
            jsast::assign_stmt(AssignTarget::ident("cursor"), jsast::id("input")),
            Stmt::LoopForever(vec![
                jsast::assign_stmt(AssignTarget::ident("copy"), jsast::id("cursor")),
                jsast::assign_stmt(AssignTarget::ident("cursor"), jsast::id("copy")),
                jsast::assign_stmt(AssignTarget::ident("copy"), jsast::id("cursor")),
                jsast::assign_stmt(AssignTarget::ident("cursor"), jsast::id("copy")),
                jsast::assign_stmt(AssignTarget::ident("copy"), jsast::id("cursor")),
                jsast::assign_stmt(AssignTarget::ident("cursor"), jsast::id("copy")),
                jsast::assign_stmt(AssignTarget::ident("copy"), jsast::id("cursor")),
                jsast::assign_stmt(AssignTarget::ident("cursor"), jsast::id("copy")),
                Stmt::Break(None),
            ]),
            Stmt::Return(Some(jsast::id("copy"))),
        ],
    };

    let printed = forward_stable_aliases(decl).to_string();

    assert!(!printed.contains("cursor ="), "{printed}");
    assert!(!printed.contains("copy ="), "{printed}");
    assert!(printed.contains("return input;"), "{printed}");
}

#[test]
fn a_small_copy_cycle_is_below_the_profitability_floor() {
    let decl = Stmt::FunctionDecl {
        name: "f".to_owned(),
        params: vec!["input".to_owned()],
        body: vec![
            Stmt::Lets(vec![("cursor".to_owned(), None), ("copy".to_owned(), None)]),
            jsast::assign_stmt(AssignTarget::ident("cursor"), jsast::id("input")),
            Stmt::LoopForever(vec![
                jsast::assign_stmt(AssignTarget::ident("copy"), jsast::id("cursor")),
                jsast::assign_stmt(AssignTarget::ident("cursor"), jsast::id("copy")),
                Stmt::Break(None),
            ]),
            Stmt::Return(Some(jsast::id("copy"))),
        ],
    };

    let printed = forward_stable_aliases(decl).to_string();

    assert!(printed.contains("cursor = input;"), "{printed}");
    assert!(printed.contains("copy = cursor;"), "{printed}");
}

#[test]
fn a_copy_cycle_does_not_use_a_property_snapshot_as_its_anchor() {
    let decl = Stmt::FunctionDecl {
        name: "f".to_owned(),
        params: vec!["input".to_owned()],
        body: vec![
            Stmt::Lets(vec![
                ("anchor".to_owned(), None),
                ("cursor".to_owned(), None),
                ("copy".to_owned(), None),
            ]),
            jsast::assign_stmt(
                AssignTarget::ident("anchor"),
                jsast::member(jsast::id("input"), "field"),
            ),
            jsast::assign_stmt(AssignTarget::ident("cursor"), jsast::id("anchor")),
            jsast::assign_stmt(AssignTarget::ident("copy"), jsast::id("cursor")),
            jsast::assign_stmt(AssignTarget::ident("cursor"), jsast::id("copy")),
            Stmt::Return(Some(jsast::id("copy"))),
        ],
    };

    let printed = forward_stable_aliases(decl).to_string();

    assert!(printed.contains("anchor = input.field;"), "{printed}");
    assert!(printed.contains("cursor = anchor;"), "{printed}");
    assert!(printed.contains("copy = cursor;"), "{printed}");
}

#[test]
fn a_copy_component_with_two_anchors_is_kept() {
    let decl = Stmt::FunctionDecl {
        name: "f".to_owned(),
        params: vec!["left".to_owned(), "right".to_owned()],
        body: vec![
            Stmt::Lets(vec![("value".to_owned(), None), ("copy".to_owned(), None)]),
            jsast::assign_stmt(AssignTarget::ident("value"), jsast::id("left")),
            jsast::assign_stmt(AssignTarget::ident("copy"), jsast::id("value")),
            jsast::assign_stmt(AssignTarget::ident("value"), jsast::id("right")),
            Stmt::Return(Some(jsast::id("copy"))),
        ],
    };

    let printed = forward_stable_aliases(decl).to_string();

    assert!(printed.contains("copy = value;"), "{printed}");
    assert!(printed.contains("return copy;"), "{printed}");
}

#[test]
fn a_copy_component_with_a_non_copy_write_is_kept() {
    let decl = Stmt::FunctionDecl {
        name: "f".to_owned(),
        params: vec!["input".to_owned()],
        body: vec![
            Stmt::Lets(vec![("value".to_owned(), None), ("copy".to_owned(), None)]),
            jsast::assign_stmt(AssignTarget::ident("value"), jsast::id("input")),
            jsast::assign_stmt(AssignTarget::ident("copy"), jsast::id("value")),
            jsast::assign_stmt(AssignTarget::ident("value"), jsast::num(1.0)),
            Stmt::Return(Some(jsast::id("copy"))),
        ],
    };

    let printed = forward_stable_aliases(decl).to_string();

    assert!(printed.contains("copy = value;"), "{printed}");
    assert!(printed.contains("return copy;"), "{printed}");
}

#[test]
fn field_snapshots_survive_mutation_through_an_alias() {
    let mutations = [
        jsast::call(jsast::id("mutate"), vec![jsast::id("alias")]),
        jsast::assign(
            AssignTarget::Index(
                Box::new(jsast::id("alias")),
                Box::new(Expr::Str("high".to_owned())),
            ),
            jsast::num(7.0),
        ),
        jsast::call(
            jsast::id("mutate_nested"),
            vec![jsast::object(vec![(
                "value".to_owned(),
                jsast::id("alias"),
            )])],
        ),
    ];
    for mutation in mutations {
        let decl = Stmt::FunctionDecl {
            name: "f".to_owned(),
            params: Vec::new(),
            body: vec![
                Stmt::Lets(vec![
                    ("v".to_owned(), None),
                    ("alias".to_owned(), None),
                    ("snapshot".to_owned(), None),
                ]),
                pair("v", jsast::num(1.0), jsast::num(2.0)),
                jsast::assign_stmt(AssignTarget::ident("alias"), jsast::id("v")),
                jsast::assign_stmt(
                    AssignTarget::ident("snapshot"),
                    jsast::member(jsast::id("alias"), "high"),
                ),
                Stmt::ExprStmt(mutation),
                Stmt::Return(Some(jsast::id("snapshot"))),
            ],
        };
        let printed = forward_stable_aliases(decl).to_string();
        assert!(printed.contains("snapshot = v.high;"), "{printed}");
        assert!(printed.contains("return snapshot;"), "{printed}");
        assert!(!printed.contains("alias = v;"), "{printed}");
    }
}

#[test]
fn only_private_own_field_snapshots_are_forwarded() {
    for nested in [false, true] {
        let field = jsast::member(jsast::id("v"), "high");
        let read = if nested {
            jsast::member(field, "off")
        } else {
            field
        };
        let decl = Stmt::FunctionDecl {
            name: "f".to_owned(),
            params: vec!["input".to_owned()],
            body: vec![
                Stmt::Lets(vec![("v".to_owned(), None), ("snapshot".to_owned(), None)]),
                pair("v", jsast::id("input"), jsast::num(2.0)),
                jsast::assign_stmt(AssignTarget::ident("snapshot"), read),
                Stmt::ExprStmt(jsast::call(jsast::id("mutate"), vec![jsast::id("input")])),
                Stmt::Return(Some(jsast::id("snapshot"))),
            ],
        };
        let printed = forward_stable_aliases(decl).to_string();
        if nested {
            assert!(printed.contains("snapshot = v.high.off;"), "{printed}");
            assert!(printed.contains("return snapshot;"), "{printed}");
        } else {
            assert!(printed.contains("return v.high;"), "{printed}");
            assert!(!printed.contains("snapshot ="), "{printed}");
        }
    }
}

#[test]
fn an_alias_of_a_replaced_field_keeps_its_snapshot() {
    let pointer = |offset| jsast::object(vec![("off".to_owned(), jsast::num(f64::from(offset)))]);
    let decl = Stmt::FunctionDecl {
        name: "f".to_owned(),
        params: Vec::new(),
        body: vec![
            Stmt::Lets(vec![("v".to_owned(), None), ("alias".to_owned(), None)]),
            jsast::assign_stmt(
                AssignTarget::ident("v"),
                jsast::object(vec![("ptr".to_owned(), pointer(0))]),
            ),
            jsast::assign_stmt(
                AssignTarget::ident("alias"),
                jsast::member(jsast::id("v"), "ptr"),
            ),
            jsast::assign_stmt(AssignTarget::member(jsast::id("v"), "ptr"), pointer(1)),
            Stmt::Return(Some(jsast::member(jsast::id("alias"), "off"))),
        ],
    };
    let printed = forward_stable_aliases(decl).to_string();
    assert!(printed.contains("alias = v.ptr;"), "{printed}");
    assert!(printed.contains("return alias.off;"), "{printed}");
}

#[test]
fn a_field_write_is_split_too() {
    let printed = split(
        &["v"],
        &[],
        vec![
            pair("v", jsast::num(0.0), jsast::num(1.0)),
            jsast::assign_stmt(AssignTarget::member(jsast::id("v"), "low"), jsast::num(2.0)),
        ],
    );
    assert!(printed.contains("v$low = 2;"), "{printed}");
}

#[test]
fn a_local_used_whole_is_kept() {
    let printed = split(
        &["v"],
        &[],
        vec![
            pair("v", jsast::id("a"), jsast::id("b")),
            Stmt::ExprStmt(jsast::call(jsast::id("g"), vec![jsast::id("v")])),
        ],
    );
    assert!(printed.contains("v = { high: a, low: b };"), "{printed}");
}

#[test]
fn variant_assignments_use_tag_and_payload_lanes() {
    let printed = split(
        &["v"],
        &[],
        vec![
            jsast::assign_stmt(
                AssignTarget::ident("v"),
                jsast::object(vec![
                    ("TAG".to_owned(), jsast::num(0.0)),
                    ("_0".to_owned(), jsast::id("a")),
                ]),
            ),
            jsast::assign_stmt(
                AssignTarget::ident("v"),
                jsast::object(vec![
                    ("TAG".to_owned(), jsast::num(1.0)),
                    ("_1".to_owned(), jsast::id("c")),
                ]),
            ),
            Stmt::Return(Some(jsast::member(jsast::id("v"), "_1"))),
        ],
    );
    assert!(!printed.contains("v = {"), "{printed}");
    assert!(
        printed.contains("v$TAG = 1, v$_1 = c, v$_0 = undefined;"),
        "{printed}"
    );
}

#[test]
fn a_literal_that_reads_the_local_is_kept() {
    let printed = split(
        &["v"],
        &[],
        vec![
            pair("v", jsast::id("a"), jsast::id("b")),
            pair(
                "v",
                jsast::member(jsast::id("v"), "low"),
                jsast::member(jsast::id("v"), "high"),
            ),
            Stmt::Return(Some(jsast::member(jsast::id("v"), "high"))),
        ],
    );
    assert!(
        printed.contains("v = { high: v.low, low: v.high };"),
        "{printed}"
    );
}

#[test]
fn a_missing_payload_field_reads_as_undefined() {
    let printed = split(
        &["v"],
        &[],
        vec![
            jsast::assign_stmt(
                AssignTarget::ident("v"),
                jsast::object(vec![
                    ("TAG".to_owned(), jsast::num(0.0)),
                    ("_0".to_owned(), jsast::id("a")),
                ]),
            ),
            Stmt::Return(Some(jsast::member(jsast::id("v"), "_1"))),
        ],
    );
    assert!(!printed.contains("v = {"), "{printed}");
    assert!(printed.contains("v$_1 = undefined;"), "{printed}");
}

#[test]
fn copied_pointer_records_and_pointer_equality_stay_in_lanes() {
    let ptr = |name: &str, off: Expr| {
        jsast::assign_stmt(
            AssignTarget::ident(name),
            jsast::object(vec![
                ("$b".to_owned(), jsast::id("bytes")),
                ("$o".to_owned(), off),
            ]),
        )
    };
    let printed = split(
        &["cursor", "snapshot", "end"],
        &[],
        vec![
            ptr("cursor", jsast::num(0.0)),
            ptr("end", jsast::num(4.0)),
            jsast::assign_stmt(AssignTarget::ident("snapshot"), jsast::id("cursor")),
            jsast::assign_stmt(
                AssignTarget::ident("cursor"),
                jsast::object(vec![
                    ("$b".to_owned(), jsast::member(jsast::id("snapshot"), "$b")),
                    (
                        "$o".to_owned(),
                        jsast::binary(
                            BinOp::Add,
                            jsast::member(jsast::id("snapshot"), "$o"),
                            jsast::num(1.0),
                        ),
                    ),
                ]),
            ),
            Stmt::Return(Some(jsast::rt_call(
                "ptr_eq",
                vec![jsast::id("cursor"), jsast::id("end")],
            ))),
        ],
    );
    assert!(!printed.contains("{ $b:"), "{printed}");
    assert!(!printed.contains("__rt.ptr_eq"), "{printed}");
    assert!(printed.contains("snapshot$$b = cursor$$b"), "{printed}");
    assert!(printed.contains("cursor$$o = snapshot$$o + 1"), "{printed}");
}

#[test]
fn a_field_local_pointer_update_stays_in_lanes() {
    let printed = split(
        &["cursor"],
        &[],
        vec![
            jsast::assign_stmt(
                AssignTarget::ident("cursor"),
                jsast::object(vec![
                    ("$b".to_owned(), jsast::id("bytes")),
                    ("$o".to_owned(), jsast::num(0.0)),
                ]),
            ),
            jsast::assign_stmt(
                AssignTarget::ident("cursor"),
                jsast::object(vec![
                    ("$b".to_owned(), jsast::member(jsast::id("cursor"), "$b")),
                    (
                        "$o".to_owned(),
                        jsast::binary(
                            BinOp::Add,
                            jsast::member(jsast::id("cursor"), "$o"),
                            jsast::num(1.0),
                        ),
                    ),
                ]),
            ),
            Stmt::Return(Some(jsast::member(jsast::id("cursor"), "$o"))),
        ],
    );
    assert!(!printed.contains("{ $b:"), "{printed}");
    assert!(printed.contains("cursor$$o = cursor$$o + 1"), "{printed}");
}

#[test]
fn a_parameter_is_never_split() {
    let printed = split(
        &[],
        &["v"],
        vec![
            pair("v", jsast::id("a"), jsast::id("b")),
            Stmt::Return(Some(jsast::member(jsast::id("v"), "high"))),
        ],
    );
    assert!(printed.contains("v = { high: a, low: b };"), "{printed}");
}

#[test]
fn verbatim_javascript_blocks_every_split() {
    let printed = split(
        &["v"],
        &[],
        vec![
            pair("v", jsast::id("a"), jsast::id("b")),
            Stmt::Raw("v.high = 1;".to_owned()),
            Stmt::Return(Some(jsast::member(jsast::id("v"), "high"))),
        ],
    );
    assert!(printed.contains("v = { high: a, low: b };"), "{printed}");
}

#[test]
fn a_shadowing_arrow_parameter_blocks_the_split() {
    let printed = split(
        &["v"],
        &[],
        vec![
            pair("v", jsast::id("a"), jsast::id("b")),
            Stmt::Return(Some(jsast::arrow(
                vec!["v".to_owned()],
                jsast::member(jsast::id("v"), "high"),
            ))),
        ],
    );
    assert!(printed.contains("v = { high: a, low: b };"), "{printed}");
}

#[test]
fn a_split_name_never_collides_with_an_existing_local() {
    let printed = split(
        &["v", "v$high"],
        &[],
        vec![
            pair("v", jsast::id("a"), jsast::id("b")),
            jsast::assign_stmt(AssignTarget::ident("v$high"), jsast::num(1.0)),
            Stmt::Return(Some(jsast::member(jsast::id("v"), "high"))),
        ],
    );
    assert!(printed.contains("v$high$ = a"), "{printed}");
    assert!(printed.contains("return v$high$;"), "{printed}");
}

/// `function f(c, x, y, v)` that builds `a` on two paths, names its object twice more, stores
/// one field through the last name with `store`, and returns `a.f`.
///
/// This is what an inlined `fn set(s: &mut S, v: u8) { s.f = v }` leaves behind: the
/// callee's `&mut S` parameter is bound to the caller's object through `t = a; s = t`. The
/// two paths keep `a` from being a once-written root whose aliases could be forwarded.
fn store_through_alias(store: Expr) -> Stmt {
    let single = |value: &str| {
        jsast::assign_stmt(
            AssignTarget::ident("a"),
            jsast::object(vec![("f".to_owned(), jsast::id(value))]),
        )
    };
    Stmt::FunctionDecl {
        name: "f".to_owned(),
        params: ["c", "x", "y", "v"].map(str::to_owned).to_vec(),
        body: vec![
            Stmt::Lets(["a", "t", "s"].map(|name| (name.to_owned(), None)).to_vec()),
            Stmt::If(jsast::id("c"), vec![single("x")], Some(vec![single("y")])),
            jsast::assign_stmt(AssignTarget::ident("t"), jsast::id("a")),
            jsast::assign_stmt(AssignTarget::ident("s"), jsast::id("t")),
            Stmt::ExprStmt(store),
            Stmt::Return(Some(jsast::member(jsast::id("a"), "f"))),
        ],
    }
}

#[test]
fn a_store_through_a_second_name_reaches_the_object() {
    let field = || AssignTarget::member(jsast::id("s"), "f");
    for (store, spelled) in [
        (jsast::assign(field(), jsast::id("v")), "s.f = v;"),
        (
            Expr::CompoundAssign(jsast::CompoundOp::Add, field(), Box::new(jsast::id("v"))),
            "s.f += v;",
        ),
    ] {
        let decl = store_through_alias(store);
        let printed = split_locals(forward_stable_aliases(decl.clone()), true).to_string();
        assert!(printed.contains(spelled), "{printed}");
        assert!(printed.contains("return a.f;"), "{printed}");
        assert!(!printed.contains("a$f"), "{printed}");
        // The bounded JIR rounds pick among split candidates by size; none may lose the store.
        let printed = analyze_jir(decl, OptimizerMode::On).decl.to_string();
        assert!(printed.contains(spelled), "{printed}");
        assert!(printed.contains("return a.f;"), "{printed}");
    }
}

#[test]
fn copies_without_a_store_are_still_split() {
    let read = jsast::assign(AssignTarget::ident("v"), jsast::member(jsast::id("s"), "f"));
    let printed = split_locals(forward_stable_aliases(store_through_alias(read)), true).to_string();
    assert!(printed.contains("t$f = a$f"), "{printed}");
    assert!(printed.contains("s$f = t$f"), "{printed}");
    assert!(printed.contains("return a$f;"), "{printed}");
}

#[test]
fn a_store_into_a_fields_own_object_does_not_block_the_split() {
    // `s.f.g = v` changes the object both lanes `a$f` and `s$f` name, not a lane.
    let store = jsast::assign(
        AssignTarget::member(jsast::member(jsast::id("s"), "f"), "g"),
        jsast::id("v"),
    );
    let printed =
        split_locals(forward_stable_aliases(store_through_alias(store)), true).to_string();
    assert!(printed.contains("s$f.g = v;"), "{printed}");
    assert!(printed.contains("return a$f;"), "{printed}");
}

#[test]
fn a_store_without_a_second_name_is_split() {
    // Pointer equality connects two records without naming one object twice.
    let ptr = |name: &str, off: f64| {
        jsast::assign_stmt(
            AssignTarget::ident(name),
            jsast::object(vec![
                ("$b".to_owned(), jsast::id("bytes")),
                ("$o".to_owned(), jsast::num(off)),
            ]),
        )
    };
    let printed = split(
        &["cursor", "end"],
        &[],
        vec![
            ptr("cursor", 0.0),
            ptr("end", 4.0),
            jsast::assign_stmt(
                AssignTarget::member(jsast::id("cursor"), "$o"),
                jsast::num(4.0),
            ),
            Stmt::Return(Some(jsast::rt_call(
                "ptr_eq",
                vec![jsast::id("cursor"), jsast::id("end")],
            ))),
        ],
    );
    assert!(!printed.contains("{ $b:"), "{printed}");
    assert!(printed.contains("cursor$$o = 4;"), "{printed}");
}

#[test]
fn scaled_pointer_eq_keeps_rt_ptr_eq_call() {
    let mk_scaled = |name: &str, base: &str| {
        jsast::assign_stmt(
            AssignTarget::ident(name),
            jsast::object(vec![
                ("$b".to_owned(), jsast::member(jsast::id(base), "$b")),
                (
                    "$o".to_owned(),
                    jsast::binary(
                        BinOp::Add,
                        jsast::member(jsast::id(base), "$o"),
                        jsast::num(8.0),
                    ),
                ),
                ("$s".to_owned(), jsast::member(jsast::id(base), "$s")),
            ]),
        )
    };
    let printed = split(
        &["lhs", "rhs"],
        &["a", "b"],
        vec![
            mk_scaled("lhs", "a"),
            mk_scaled("rhs", "b"),
            Stmt::Return(Some(jsast::rt_call(
                "ptr_eq",
                vec![jsast::id("lhs"), jsast::id("rhs")],
            ))),
        ],
    );
    assert!(
        printed.contains("__rt.ptr_eq(lhs, rhs)"),
        "scaled ptr_eq must not be lowered to raw field === comparison: {printed}"
    );
}

#[test]
fn a_local_that_is_only_read_is_kept() {
    let printed = split(
        &["v"],
        &[],
        vec![Stmt::Return(Some(jsast::member(jsast::id("v"), "high")))],
    );
    assert!(printed.contains("return v.high;"), "{printed}");
}

#[test]
fn optimize_jir_tracked_matches_analyze_jir_across_noop_alias_and_split() {
    let noop = jsast::function(
        "noop",
        vec!["x".to_owned()],
        vec![jsast::ret(jsast::binary(
            BinOp::Add,
            jsast::id("x"),
            jsast::num(1.0),
        ))],
    );
    let (noop_opt, noop_changed) = optimize_jir_for_speed_tracked(
        noop.clone(),
        OptimizerMode::On,
        EcmaTarget::Es2018,
        StrRepr::Bytes,
        false,
    );
    let noop_ana = analyze_jir(noop, OptimizerMode::On);
    assert_eq!(noop_opt, noop_ana.decl);
    assert!(!noop_changed);
    assert!(!noop_ana.changed);

    let split_case = jsast::function(
        "split_case",
        vec!["a".to_owned(), "b".to_owned()],
        vec![
            Stmt::Lets(vec![("pair".to_owned(), None), ("alias".to_owned(), None)]),
            jsast::assign_stmt(
                AssignTarget::ident("pair"),
                jsast::object(vec![
                    ("x".to_owned(), jsast::id("a")),
                    ("y".to_owned(), jsast::id("b")),
                ]),
            ),
            jsast::assign_stmt(AssignTarget::ident("alias"), jsast::id("pair")),
            jsast::ret(jsast::binary(
                BinOp::Add,
                jsast::member(jsast::id("alias"), "x"),
                jsast::member(jsast::id("alias"), "y"),
            )),
        ],
    );
    let (split_opt, split_changed) = optimize_jir_for_speed_tracked(
        split_case.clone(),
        OptimizerMode::On,
        EcmaTarget::Es2018,
        StrRepr::Bytes,
        false,
    );
    let split_ana = analyze_jir(split_case, OptimizerMode::On);
    assert_eq!(split_opt, split_ana.decl);
    assert!(split_changed);
    assert!(split_ana.changed);
    let printed = split_opt.to_string();
    assert!(!printed.contains("{ x:"), "{printed}");
}

#[test]
fn fixed_length_array_literal_and_nested_boxes_split() {
    // Simple 2-tuple `[a, b]`
    let printed = split(
        &["t"],
        &["a", "b"],
        vec![
            jsast::assign_stmt(
                AssignTarget::ident("t"),
                jsast::array(vec![jsast::id("a"), jsast::id("b")]),
            ),
            Stmt::Return(Some(jsast::binary(
                BinOp::Add,
                jsast::index(jsast::id("t"), jsast::num(0.0)),
                jsast::index(jsast::id("t"), jsast::num(1.0)),
            ))),
        ],
    );
    assert!(printed.contains("let t$0, t$1;"), "{printed}");
    assert!(printed.contains("t$0 = a, t$1 = b;"), "{printed}");
    assert!(printed.contains("return t$0 + t$1;"), "{printed}");

    // Triple-nested closure boxes (`ar = [[a]]; aq = [[[ar[0][0]]], undefined]`) peel across rounds
    let nested = jsast::function(
        "nested",
        vec!["a".to_owned()],
        vec![
            Stmt::Lets(vec![("ar".to_owned(), None), ("aq".to_owned(), None)]),
            jsast::assign_stmt(
                AssignTarget::ident("ar"),
                jsast::array(vec![jsast::array(vec![jsast::id("a")])]),
            ),
            jsast::assign_stmt(
                AssignTarget::ident("aq"),
                jsast::array(vec![
                    jsast::array(vec![jsast::array(vec![jsast::index(
                        jsast::index(jsast::id("ar"), jsast::num(0.0)),
                        jsast::num(0.0),
                    )])]),
                    jsast::undefined(),
                ]),
            ),
            jsast::ret(jsast::index(
                jsast::index(
                    jsast::index(jsast::id("aq"), jsast::num(0.0)),
                    jsast::num(0.0),
                ),
                jsast::num(0.0),
            )),
        ],
    );
    let opt = optimize_jir_for_speed_tracked(
        nested,
        OptimizerMode::On,
        EcmaTarget::Es2018,
        StrRepr::Bytes,
        true,
    )
    .0
    .to_string();
    assert!(
        !opt.contains('['),
        "all nested array boxes must peel away: {opt}"
    );
    assert!(opt.contains("return a;"), "{opt}");

    // Small `[T; 10]` stack array splits cleanly
    let elems: Vec<Expr> = (0..10).map(|i| jsast::num(f64::from(i))).collect();
    let printed_10 = split(
        &["arr"],
        &[],
        vec![
            jsast::assign_stmt(AssignTarget::ident("arr"), jsast::array(elems)),
            Stmt::Return(Some(jsast::binary(
                BinOp::Add,
                jsast::index(jsast::id("arr"), jsast::num(0.0)),
                jsast::index(jsast::id("arr"), jsast::num(9.0)),
            ))),
        ],
    );
    assert!(printed_10.contains("arr$0 = 0"), "{printed_10}");
    assert!(printed_10.contains("arr$9 = 9"), "{printed_10}");
    assert!(printed_10.contains("return arr$0 + arr$9;"), "{printed_10}");
}

#[test]
fn array_sroa_disqualifies_unsound_shapes() {
    // 1. `.length` access
    let len_used = split(
        &["v"],
        &["a", "b"],
        vec![
            jsast::assign_stmt(
                AssignTarget::ident("v"),
                jsast::array(vec![jsast::id("a"), jsast::id("b")]),
            ),
            Stmt::Return(Some(jsast::member(jsast::id("v"), "length"))),
        ],
    );
    assert!(len_used.contains("v = [a, b];"), "{len_used}");

    // 2. Dynamic index `v[i]`
    let dyn_idx = split(
        &["v"],
        &["a", "b", "i"],
        vec![
            jsast::assign_stmt(
                AssignTarget::ident("v"),
                jsast::array(vec![jsast::id("a"), jsast::id("b")]),
            ),
            Stmt::Return(Some(jsast::index(jsast::id("v"), jsast::id("i")))),
        ],
    );
    assert!(dyn_idx.contains("v = [a, b];"), "{dyn_idx}");

    // 3. Mixed lengths across assignments
    let mixed = split(
        &["v"],
        &["c", "a", "b"],
        vec![
            Stmt::If(
                jsast::id("c"),
                vec![jsast::assign_stmt(
                    AssignTarget::ident("v"),
                    jsast::array(vec![jsast::id("a")]),
                )],
                Some(vec![jsast::assign_stmt(
                    AssignTarget::ident("v"),
                    jsast::array(vec![jsast::id("a"), jsast::id("b")]),
                )]),
            ),
            Stmt::Return(Some(jsast::index(jsast::id("v"), jsast::num(0.0)))),
        ],
    );
    assert!(mixed.contains("v = [a];"), "{mixed}");
    assert!(mixed.contains("v = [a, b];"), "{mixed}");

    // 4. Spread element
    let spread = split(
        &["v"],
        &["xs"],
        vec![
            jsast::assign_stmt(
                AssignTarget::ident("v"),
                jsast::array_with_elems(vec![jsast::spread(jsast::id("xs"))]),
            ),
            Stmt::Return(Some(jsast::index(jsast::id("v"), jsast::num(0.0)))),
        ],
    );
    assert!(spread.contains("[...xs]"), "{spread}");

    // 5. Cross-index self-update `v = [v[1], v[0]]`
    let cross = split(
        &["v"],
        &["a", "b"],
        vec![
            jsast::assign_stmt(
                AssignTarget::ident("v"),
                jsast::array(vec![jsast::id("a"), jsast::id("b")]),
            ),
            jsast::assign_stmt(
                AssignTarget::ident("v"),
                jsast::array(vec![
                    jsast::index(jsast::id("v"), jsast::num(1.0)),
                    jsast::index(jsast::id("v"), jsast::num(0.0)),
                ]),
            ),
            Stmt::Return(Some(jsast::index(jsast::id("v"), jsast::num(0.0)))),
        ],
    );
    assert!(cross.contains("v = [v[1], v[0]];"), "{cross}");

    // 6. Store through an aliased array copy `s = v; s[0] = 9; return v[0];`
    let aliased_store = split(
        &["v", "s"],
        &["a", "b"],
        vec![
            jsast::assign_stmt(
                AssignTarget::ident("v"),
                jsast::array(vec![jsast::id("a"), jsast::id("b")]),
            ),
            jsast::assign_stmt(AssignTarget::ident("s"), jsast::id("v")),
            jsast::assign_stmt(
                AssignTarget::index(jsast::id("s"), jsast::num(0.0)),
                jsast::num(9.0),
            ),
            Stmt::Return(Some(jsast::index(jsast::id("v"), jsast::num(0.0)))),
        ],
    );
    assert!(aliased_store.contains("v = [a, b];"), "{aliased_store}");
    assert!(aliased_store.contains("s[0] = 9;"), "{aliased_store}");

    // 7. Out-of-bounds constant index `v[2]` on 2-element array
    let oob = split(
        &["v"],
        &["a", "b"],
        vec![
            jsast::assign_stmt(
                AssignTarget::ident("v"),
                jsast::array(vec![jsast::id("a"), jsast::id("b")]),
            ),
            Stmt::Return(Some(jsast::index(jsast::id("v"), jsast::num(2.0)))),
        ],
    );
    assert!(oob.contains("v = [a, b];"), "{oob}");

    // 8. Own-lane array self-update `v = [v[0] + 1, v[1] + 2]` IS allowed
    let own_update = split(
        &["v"],
        &["a", "b"],
        vec![
            jsast::assign_stmt(
                AssignTarget::ident("v"),
                jsast::array(vec![jsast::id("a"), jsast::id("b")]),
            ),
            jsast::assign_stmt(
                AssignTarget::ident("v"),
                jsast::array(vec![
                    jsast::binary(
                        BinOp::Add,
                        jsast::index(jsast::id("v"), jsast::num(0.0)),
                        jsast::num(1.0),
                    ),
                    jsast::binary(
                        BinOp::Add,
                        jsast::index(jsast::id("v"), jsast::num(1.0)),
                        jsast::num(2.0),
                    ),
                ]),
            ),
            Stmt::Return(Some(jsast::index(jsast::id("v"), jsast::num(0.0)))),
        ],
    );
    assert!(own_update.contains("v$0 = v$0 + 1"), "{own_update}");
    assert!(own_update.contains("v$1 = v$1 + 2"), "{own_update}");
}

#[test]
fn speed_priority_accepts_partial_loop_allocation_reduction() {
    // Loop contains BOTH an un-splittable escaping allocation `escape({ k: i })` AND a
    // splittable tuple `t = [a, b]` whose split slightly increases compact byte length.
    let make_decl = || {
        jsast::function(
            "hot",
            vec!["n".to_owned(), "a".to_owned(), "b".to_owned()],
            vec![
                Stmt::Lets(vec![
                    ("t".to_owned(), None),
                    ("u".to_owned(), None),
                    ("i".to_owned(), Some(jsast::num(0.0))),
                ]),
                Stmt::While(
                    jsast::binary(BinOp::Lt, jsast::id("i"), jsast::id("n")),
                    vec![
                        Stmt::ExprStmt(jsast::call(
                            jsast::id("escape"),
                            vec![jsast::object(vec![("k".to_owned(), jsast::id("i"))])],
                        )),
                        jsast::assign_stmt(
                            AssignTarget::ident("t"),
                            jsast::array(vec![
                                jsast::binary(BinOp::Add, jsast::id("a"), jsast::id("i")),
                                jsast::binary(BinOp::Add, jsast::id("b"), jsast::id("i")),
                            ]),
                        ),
                        jsast::assign_stmt(AssignTarget::ident("u"), jsast::id("t")),
                        jsast::assign_stmt(AssignTarget::ident("t"), jsast::id("u")),
                        jsast::assign_stmt(
                            AssignTarget::ident("a"),
                            jsast::index(jsast::id("t"), jsast::num(0.0)),
                        ),
                        jsast::assign_stmt(
                            AssignTarget::ident("b"),
                            jsast::index(jsast::id("t"), jsast::num(1.0)),
                        ),
                        jsast::assign_stmt(
                            AssignTarget::ident("i"),
                            jsast::binary(BinOp::Add, jsast::id("i"), jsast::num(1.0)),
                        ),
                    ],
                ),
                jsast::ret(jsast::binary(BinOp::Add, jsast::id("a"), jsast::id("b"))),
            ],
        )
    };
    let speed_out = optimize_jir_for_speed_tracked(
        make_decl(),
        OptimizerMode::On,
        EcmaTarget::Es2018,
        StrRepr::Bytes,
        true,
    )
    .0;
    let size_out = optimize_jir_for_speed_tracked(
        make_decl(),
        OptimizerMode::On,
        EcmaTarget::Es2018,
        StrRepr::Bytes,
        false,
    )
    .0;
    assert_eq!(FreshAllocations::of(&speed_out).in_loop, 1, "{speed_out}");
    assert!(
        FreshAllocations::of(&speed_out).in_loop < FreshAllocations::of(&make_decl()).in_loop,
        "speed_priority must eliminate splittable loop tuple even when another loop alloc remains: {speed_out}"
    );
    assert!(FreshAllocations::of(&size_out).in_loop >= FreshAllocations::of(&speed_out).in_loop);
}

#[test]
fn try_catch_scoped_opacity_splits_safe_locals_and_preserves_observed_writes() {
    // 1. Safe locals: before try, after try, read-only across try, strictly inside try.
    let safe_printed = split(
        &["before", "across", "inside", "after", "ok"],
        &["a", "b"],
        vec![
            jsast::assign_stmt(
                AssignTarget::ident("before"),
                jsast::array(vec![jsast::id("a"), jsast::id("b")]),
            ),
            jsast::assign_stmt(
                AssignTarget::ident("across"),
                jsast::array(vec![jsast::id("a"), jsast::id("b")]),
            ),
            Stmt::ExprStmt(jsast::call(
                jsast::id("sink"),
                vec![jsast::index(jsast::id("before"), jsast::num(0.0))],
            )),
            Stmt::TryCatch {
                body: vec![
                    jsast::assign_stmt(
                        AssignTarget::ident("inside"),
                        jsast::array(vec![jsast::id("a"), jsast::id("b")]),
                    ),
                    Stmt::ExprStmt(jsast::call(
                        jsast::id("may_throw"),
                        vec![jsast::index(jsast::id("inside"), jsast::num(1.0))],
                    )),
                    jsast::assign_stmt(AssignTarget::ident("ok"), jsast::num(1.0)),
                ],
                binding: "e".to_owned(),
                handler: vec![jsast::assign_stmt(
                    AssignTarget::ident("ok"),
                    jsast::num(0.0),
                )],
            },
            jsast::assign_stmt(
                AssignTarget::ident("after"),
                jsast::array(vec![
                    jsast::index(jsast::id("across"), jsast::num(0.0)),
                    jsast::id("ok"),
                ]),
            ),
            Stmt::Return(Some(jsast::index(jsast::id("after"), jsast::num(0.0)))),
        ],
    );
    assert!(
        !safe_printed.contains('['),
        "all 4 safe arrays must split: {safe_printed}"
    );

    // 2. Unsafe: read in catch handler MUST stay whole.
    let read_in_catch = split(
        &["v"],
        &[],
        vec![
            jsast::assign_stmt(
                AssignTarget::ident("v"),
                jsast::array(vec![jsast::num(1.0), jsast::num(2.0)]),
            ),
            Stmt::TryCatch {
                body: vec![jsast::assign_stmt(
                    AssignTarget::ident("v"),
                    jsast::array(vec![
                        jsast::call(jsast::id("f"), vec![]),
                        jsast::call(jsast::id("g"), vec![]),
                    ]),
                )],
                binding: "e".to_owned(),
                handler: vec![Stmt::Return(Some(jsast::index(
                    jsast::id("v"),
                    jsast::num(0.0),
                )))],
            },
            Stmt::Return(Some(jsast::num(0.0))),
        ],
    );
    assert!(read_in_catch.contains("v = [f(), g()];"), "{read_in_catch}");

    // 3. Unsafe: written inside try AND read after try MUST stay whole.
    let written_try_read_after = split(
        &["v"],
        &[],
        vec![
            jsast::assign_stmt(
                AssignTarget::ident("v"),
                jsast::array(vec![jsast::num(1.0), jsast::num(2.0)]),
            ),
            Stmt::TryCatch {
                body: vec![jsast::assign_stmt(
                    AssignTarget::ident("v"),
                    jsast::array(vec![
                        jsast::call(jsast::id("f"), vec![]),
                        jsast::call(jsast::id("g"), vec![]),
                    ]),
                )],
                binding: "e".to_owned(),
                handler: Vec::new(),
            },
            Stmt::Return(Some(jsast::index(jsast::id("v"), jsast::num(0.0)))),
        ],
    );
    assert!(
        written_try_read_after.contains("v = [f(), g()];"),
        "{written_try_read_after}"
    );

    // 4. Unsafe: written inside try inside a loop where subsequent iteration reads v.
    let loop_try = split(
        &["v"],
        &["cond"],
        vec![
            jsast::assign_stmt(
                AssignTarget::ident("v"),
                jsast::array(vec![jsast::num(1.0), jsast::num(2.0)]),
            ),
            Stmt::While(
                jsast::id("cond"),
                vec![Stmt::TryCatch {
                    body: vec![
                        Stmt::ExprStmt(jsast::call(
                            jsast::id("use"),
                            vec![jsast::index(jsast::id("v"), jsast::num(0.0))],
                        )),
                        jsast::assign_stmt(
                            AssignTarget::ident("v"),
                            jsast::array(vec![
                                jsast::call(jsast::id("f"), vec![]),
                                jsast::call(jsast::id("g"), vec![]),
                            ]),
                        ),
                    ],
                    binding: "e".to_owned(),
                    handler: Vec::new(),
                }],
            ),
        ],
    );
    assert!(loop_try.contains("v = [f(), g()];"), "{loop_try}");
}

#[test]
fn value_position_alias_assignment_substitutes_source_not_undefined() {
    // Repro for `117_overflow_arith`: `m = [$t26 = Math.imul($t25 = cur[0], x), $t26 !== $t25 * x]`
    // after round-1 splits `cur` into `cur$0`/`cur$1` must substitute `cur$0` (NOT `undefined`)
    // in `Math.imul(...)`.
    let decl = Stmt::FunctionDecl {
        name: "f".to_owned(),
        params: vec!["a".to_owned(), "x".to_owned()],
        body: vec![
            Stmt::Lets(
                ["cur", "m", "$t25", "$t26"]
                    .map(|n| (n.to_owned(), None))
                    .to_vec(),
            ),
            jsast::assign_stmt(
                AssignTarget::ident("cur"),
                jsast::array(vec![
                    jsast::binary(BinOp::Add, jsast::id("a"), jsast::id("x")),
                    jsast::boolean(false),
                ]),
            ),
            jsast::assign_stmt(
                AssignTarget::ident("m"),
                jsast::array(vec![
                    jsast::assign(
                        AssignTarget::ident("$t26"),
                        jsast::imul(
                            jsast::assign(
                                AssignTarget::ident("$t25"),
                                jsast::index(jsast::id("cur"), jsast::num(0.0)),
                            ),
                            jsast::id("x"),
                        ),
                    ),
                    jsast::binary(
                        BinOp::StrictNe,
                        jsast::id("$t26"),
                        jsast::binary(BinOp::Mul, jsast::id("$t25"), jsast::id("x")),
                    ),
                ]),
            ),
            Stmt::Return(Some(jsast::index(jsast::id("m"), jsast::num(0.0)))),
        ],
    };
    let printed = analyze_jir(decl, OptimizerMode::On).decl.to_string();
    assert!(
        !printed.contains("undefined"),
        "value-position alias assignment must never produce `undefined`: {printed}"
    );
    assert!(
        printed.contains("Math.imul(cur$0, x)"),
        "expected forwarded source inside Math.imul: {printed}"
    );
}

#[test]
fn split_avoids_colliding_with_unreferenced_declared_local() {
    // Repro for `441_slice_rotate_vecdeque`: an unused `tmp$1` already declared in `let`
    // must be reserved in `allocated` so splitting `tmp` does not emit duplicate `let tmp$1`.
    let printed = split(
        &["tmp", "tmp$1"],
        &["a", "b"],
        vec![
            jsast::assign_stmt(
                AssignTarget::ident("tmp"),
                jsast::array(vec![jsast::id("a"), jsast::id("b")]),
            ),
            Stmt::Return(Some(jsast::binary(
                BinOp::Add,
                jsast::index(jsast::id("tmp"), jsast::num(0.0)),
                jsast::index(jsast::id("tmp"), jsast::num(1.0)),
            ))),
        ],
    );
    assert!(
        printed.contains("tmp$1$"),
        "split lane must disambiguate against unreferenced `let tmp$1`: {printed}"
    );
}

#[test]
fn distinct_buffer_pointer_eq_keeps_rt_ptr_eq_call() {
    // Repro for `417_array_subslice_mut_aliasing`: comparing pointers backed by two distinct
    // JS buffers (`c = __rt.array_ref(...)` vs `a`) must NOT fold to `c === a && 0 === 1`.
    let printed = split(
        &["p", "q"],
        &["a", "c"],
        vec![
            jsast::assign_stmt(
                AssignTarget::ident("p"),
                jsast::object(vec![
                    ("$b".to_owned(), jsast::id("c")),
                    ("$o".to_owned(), jsast::num(0.0)),
                ]),
            ),
            jsast::assign_stmt(
                AssignTarget::ident("q"),
                jsast::object(vec![
                    ("$b".to_owned(), jsast::id("a")),
                    ("$o".to_owned(), jsast::num(1.0)),
                ]),
            ),
            Stmt::Return(Some(jsast::rt_call(
                "ptr_eq",
                vec![jsast::id("p"), jsast::id("q")],
            ))),
        ],
    );
    assert!(
        printed.contains("__rt.ptr_eq(p, q)"),
        "distinct-buffer ptr_eq must keep __rt.ptr_eq call: {printed}"
    );
}

#[test]
fn scalarizes_pod_init_slot_copy_struct_slice_swap() {
    let dag = || {
        jsast::array(vec![
            jsast::num(0.0),
            jsast::array(vec![
                jsast::string("s"),
                jsast::array(vec![]),
                jsast::array(vec![
                    jsast::num(0.0),
                    jsast::string("x"),
                    jsast::num(0.0),
                    jsast::num(1.0),
                ]),
                jsast::array(vec![
                    jsast::num(1.0),
                    jsast::string("y"),
                    jsast::num(0.0),
                    jsast::num(1.0),
                ]),
                jsast::array(vec![
                    jsast::num(2.0),
                    jsast::string("r"),
                    jsast::num(0.0),
                    jsast::num(1.0),
                ]),
            ]),
        ])
    };
    let slot_of = |name: &str| {
        jsast::index(
            jsast::member(jsast::id(name), crate::ptr::BUF),
            jsast::member(jsast::id(name), crate::ptr::OFF),
        )
    };
    let circle_copy = |src: &str| {
        jsast::object(vec![
            ("x".to_owned(), jsast::member(jsast::id(src), "x")),
            ("y".to_owned(), jsast::member(jsast::id(src), "y")),
            ("r".to_owned(), jsast::member(jsast::id(src), "r")),
        ])
    };
    let bg_slot = || {
        jsast::object(vec![
            (crate::ptr::BUF.to_owned(), jsast::id("bg")),
            (crate::ptr::OFF.to_owned(), jsast::num(0.0)),
        ])
    };
    let func = Stmt::FunctionDecl {
        name: "swap_circles".to_owned(),
        params: vec!["C".to_owned(), "D".to_owned()],
        body: vec![
            Stmt::Lets(vec![
                ("bg".to_owned(), Some(jsast::array(vec![]))),
                ("bn".to_owned(), None),
                ("bo".to_owned(), None),
                ("Y".to_owned(), None),
                ("Z".to_owned(), None),
                ("T".to_owned(), None),
            ]),
            Stmt::LoopForever(vec![
                jsast::assign_stmt(
                    AssignTarget::index(jsast::id("bg"), jsast::num(0.0)),
                    Expr::Undefined,
                ),
                jsast::assign_stmt(
                    AssignTarget::ident("bn"),
                    jsast::rt_call("pod_init_slot", vec![bg_slot(), dag()]),
                ),
                jsast::assign_stmt(AssignTarget::ident("Y"), slot_of("C")),
                jsast::assign_stmt(
                    AssignTarget::try_from_expr(slot_of("bn")).unwrap(),
                    circle_copy("Y"),
                ),
                jsast::assign_stmt(AssignTarget::ident("Z"), slot_of("D")),
                jsast::assign_stmt(
                    AssignTarget::try_from_expr(slot_of("C")).unwrap(),
                    circle_copy("Z"),
                ),
                jsast::assign_stmt(
                    AssignTarget::ident("bo"),
                    jsast::rt_call("pod_init_slot", vec![bg_slot(), dag()]),
                ),
                jsast::assign_stmt(AssignTarget::ident("T"), slot_of("bo")),
                jsast::assign_stmt(
                    AssignTarget::try_from_expr(slot_of("D")).unwrap(),
                    circle_copy("T"),
                ),
                Stmt::Break(None),
            ]),
        ],
    };
    let optimized = optimize_jir_for_speed_tracked(
        func,
        OptimizerMode::On,
        EcmaTarget::Es2018,
        StrRepr::Bytes,
        true,
    )
    .0;
    let printed = jsast::program_to_string(std::slice::from_ref(&optimized));
    assert!(
        !printed.contains("pod_init_slot"),
        "swap pod_init_slot must be eliminated:\n{printed}"
    );
    assert!(
        !printed.contains("bg = []"),
        "temp array slot must be scalarized:\n{printed}"
    );
    assert!(
        printed.contains("bg$0$x") && printed.contains("bg$0$y") && printed.contains("bg$0$r"),
        "temp Copy struct must split into scalar lanes:\n{printed}"
    );
}

#[test]
fn refuses_pod_init_slot_elision_when_read_before_write() {
    let dag = jsast::array(vec![jsast::num(0.0)]);
    let bg_slot = jsast::object(vec![
        (crate::ptr::BUF.to_owned(), jsast::id("bg")),
        (crate::ptr::OFF.to_owned(), jsast::num(0.0)),
    ]);
    let func = Stmt::FunctionDecl {
        name: "read_uninit".to_owned(),
        params: vec![],
        body: vec![
            Stmt::Lets(vec![
                ("bg".to_owned(), Some(jsast::array(vec![]))),
                ("bn".to_owned(), None),
            ]),
            jsast::assign_stmt(
                AssignTarget::index(jsast::id("bg"), jsast::num(0.0)),
                Expr::Undefined,
            ),
            jsast::assign_stmt(
                AssignTarget::ident("bn"),
                jsast::rt_call("pod_init_slot", vec![bg_slot, dag]),
            ),
            // Mutating a field reads the zero-initialized object first — MUST keep pod_init_slot!
            jsast::assign_stmt(
                AssignTarget::member(
                    jsast::index(
                        jsast::member(jsast::id("bn"), crate::ptr::BUF),
                        jsast::member(jsast::id("bn"), crate::ptr::OFF),
                    ),
                    "x",
                ),
                jsast::num(1.0),
            ),
        ],
    };
    let optimized = optimize_jir_for_speed_tracked(
        func,
        OptimizerMode::On,
        EcmaTarget::Es2018,
        StrRepr::Bytes,
        true,
    )
    .0;
    let printed = jsast::program_to_string(std::slice::from_ref(&optimized));
    assert!(
        printed.contains("pod_init_slot"),
        "pod_init_slot whose zero-init value is read MUST be preserved:\n{printed}"
    );
}

#[test]
fn sinks_cold_panic_boxed_arrays_and_keeps_loop_carried_boxes_hoisted() {
    let func = Stmt::FunctionDecl {
        name: "scan".to_owned(),
        params: vec!["bad".to_owned(), "v".to_owned()],
        body: vec![
            Stmt::Lets(vec![
                ("cold".to_owned(), Some(jsast::array(vec![]))),
                ("dead".to_owned(), Some(jsast::array(vec![]))),
                ("hot".to_owned(), Some(jsast::array(vec![]))),
            ]),
            Stmt::LoopForever(vec![
                jsast::if_(
                    jsast::id("bad"),
                    vec![
                        jsast::assign_stmt(
                            AssignTarget::index(jsast::id("cold"), jsast::num(0.0)),
                            jsast::id("v"),
                        ),
                        jsast::expr_stmt(jsast::call(
                            jsast::id("panic_fmt"),
                            vec![jsast::id("cold")],
                        )),
                        Stmt::Throw(jsast::call(jsast::id("abort"), vec![])),
                    ],
                ),
                jsast::if_(
                    jsast::id("v"),
                    vec![
                        jsast::assign_stmt(
                            AssignTarget::index(jsast::id("hot"), jsast::num(0.0)),
                            jsast::id("v"),
                        ),
                        jsast::expr_stmt(jsast::call(jsast::id("use_box"), vec![jsast::id("hot")])),
                    ],
                ),
                Stmt::Break(None),
            ]),
        ],
    };
    let optimized = optimize_jir_for_speed_tracked(
        func,
        OptimizerMode::On,
        EcmaTarget::Es2018,
        StrRepr::Bytes,
        true,
    )
    .0;
    let printed = jsast::program_to_string(std::slice::from_ref(&optimized));
    assert!(
        !printed.contains("cold = []") && printed.contains("cold = [v]"),
        "cold diverging panic box must sink and fold into cold = [v]:\n{printed}"
    );
    assert!(
        !printed.contains("dead = []"),
        "unused boxed slot must drop = []:\n{printed}"
    );
    assert!(
        printed.contains("hot = []"),
        "non-diverging loop-body box must remain hoisted out of loop:\n{printed}"
    );
}

#[test]
fn box_sink_multi_candidate_lca_preserves_exact_order_folding_and_nesting() {
    use super::analyze::TryCatchOpaqueCache;
    use super::box_sink::sink_boxed_array_inits_in_place;

    let run = |mut func: Stmt| -> String {
        let mut cache = TryCatchOpaqueCache::for_decl(&func);
        sink_boxed_array_inits_in_place(&mut func, &mut cache);
        jsast::program_to_string(std::slice::from_ref(&func))
    };

    // 1. Multiple candidates targeting the same statement, including fold + non-fold in BOTH
    //    prelude declaration orders (`[a, b]` and `[b, a]`), plus ancestor + descendant sinking,
    //    `pre_loop` hoisting inside an outer branch, switch single-case vs test-mention, and
    //    top-level `let` mentioning another candidate.
    for b_before_a in [false, true] {
        let mut lets = Vec::new();
        if b_before_a {
            lets.push(("b".to_owned(), Some(jsast::array(vec![]))));
            lets.push(("a".to_owned(), Some(jsast::array(vec![]))));
        } else {
            lets.push(("a".to_owned(), Some(jsast::array(vec![]))));
            lets.push(("b".to_owned(), Some(jsast::array(vec![]))));
        }
        lets.extend([
            ("c1".to_owned(), Some(jsast::array(vec![]))),
            ("c2".to_owned(), Some(jsast::array(vec![]))),
            ("outer".to_owned(), Some(jsast::array(vec![]))),
            ("inner".to_owned(), Some(jsast::array(vec![]))),
            ("pre".to_owned(), Some(jsast::array(vec![]))),
            ("sw_one".to_owned(), Some(jsast::array(vec![]))),
            ("sw_test".to_owned(), Some(jsast::array(vec![]))),
            ("top_ref".to_owned(), Some(jsast::array(vec![]))),
            (
                "escaped_init".to_owned(),
                Some(jsast::call(jsast::id("peek"), vec![jsast::id("top_ref")])),
            ),
        ]);
        let func = Stmt::FunctionDecl {
            name: "multi_sink".to_owned(),
            params: vec!["p".to_owned(), "q".to_owned(), "k".to_owned()],
            body: vec![
                Stmt::Lets(lets),
                // Fold `b[0] = a[0]` while inserting `a = []` immediately before it.
                jsast::if_(
                    jsast::id("p"),
                    vec![
                        jsast::assign_stmt(
                            AssignTarget::index(jsast::id("b"), jsast::num(0.0)),
                            jsast::index(jsast::id("a"), jsast::num(0.0)),
                        ),
                        jsast::expr_stmt(jsast::call(
                            jsast::id("use2"),
                            vec![jsast::id("a"), jsast::id("b")],
                        )),
                        // Both `c1` and `c2` insert before the same call in prelude order.
                        jsast::expr_stmt(jsast::call(
                            jsast::id("use_pair"),
                            vec![jsast::id("c1"), jsast::id("c2")],
                        )),
                    ],
                ),
                // Ancestor (`outer` at index 0) + descendant (`inner` inside child `if` at index 1).
                jsast::if_(
                    jsast::id("q"),
                    vec![
                        jsast::expr_stmt(jsast::call(
                            jsast::id("use_outer"),
                            vec![jsast::id("outer")],
                        )),
                        jsast::if_(
                            jsast::id("k"),
                            vec![
                                jsast::assign_stmt(
                                    AssignTarget::index(jsast::id("inner"), jsast::num(0.0)),
                                    jsast::num(7.0),
                                ),
                                jsast::expr_stmt(jsast::call(
                                    jsast::id("use_inner"),
                                    vec![jsast::id("inner")],
                                )),
                            ],
                        ),
                        // Non-diverging loop inside outer branch -> `pre` hoists to `pre_loop`
                        // right before `while` inside `if (q)`.
                        Stmt::While(
                            jsast::id("k"),
                            vec![jsast::expr_stmt(jsast::call(
                                jsast::id("use_pre"),
                                vec![jsast::id("pre")],
                            ))],
                        ),
                    ],
                ),
                // Switch: `sw_one` only in case 0 -> sinks into case 0; `sw_test` in case 0 body
                // AND case 1 test -> stops at the switch (top-level), so stays in prelude.
                Stmt::Switch(
                    jsast::id("k"),
                    vec![
                        jsast::case(
                            jsast::num(0.0),
                            vec![
                                jsast::expr_stmt(jsast::call(
                                    jsast::id("use_sw"),
                                    vec![jsast::id("sw_one"), jsast::id("sw_test")],
                                )),
                                Stmt::Break(None),
                            ],
                        ),
                        jsast::case(jsast::id("sw_test"), vec![Stmt::Break(None)]),
                    ],
                ),
                // `top_ref` was already mentioned in `escaped_init`, so stays at top-level.
                jsast::if_(
                    jsast::id("p"),
                    vec![jsast::expr_stmt(jsast::call(
                        jsast::id("use_top"),
                        vec![jsast::id("top_ref")],
                    ))],
                ),
            ],
        };
        let printed = run(func);
        assert!(
            printed.contains("a = [];\n    b = [a[0]];"),
            "b_before_a={b_before_a}: expected `a = []; b = [a[0]];`:\n{printed}"
        );
        assert!(
            printed.contains("c1 = [];\n    c2 = [];\n    use_pair(c1, c2);"),
            "b_before_a={b_before_a}: expected prelude order for c1, c2:\n{printed}"
        );
        assert!(
            printed.contains("outer = [];\n    use_outer(outer);"),
            "outer must sink to start of if(q):\n{printed}"
        );
        assert!(
            printed.contains("inner = [7];\n      use_inner(inner);"),
            "inner must still sink into nested if(k) after outer inserts in ancestor:\n{printed}"
        );
        assert!(
            printed.contains("pre = [];\n    while (k)"),
            "loop-carried box inside outer branch must sink to pre_loop:\n{printed}"
        );
        assert!(
            printed.contains("case 0:\n      sw_one = [];\n      use_sw(sw_one, sw_test);"),
            "sw_one must sink into case 0:\n{printed}"
        );
        assert!(
            printed.contains("sw_test = []"),
            "sw_test referenced in case 1 test must stay in prelude:\n{printed}"
        );
        assert!(
            printed.contains("top_ref = []"),
            "top_ref referenced in top-level let init must stay in prelude:\n{printed}"
        );
    }
}

#[test]
fn pod_init_slot_verifies_many_candidates_and_control_flow_invalidation() {
    // Exercises `CandBits::Heap` (> 64 candidates) as well as control-flow `defined` preservation
    // vs invalidation across branches.
    let dag = || jsast::array(vec![jsast::num(0.0)]);
    let slot_obj = |name: &str| {
        jsast::object(vec![
            (crate::ptr::BUF.to_owned(), jsast::id(name)),
            (crate::ptr::OFF.to_owned(), jsast::num(0.0)),
        ])
    };
    let slot_deref = |w: &str| {
        jsast::index(
            jsast::member(jsast::id(w), crate::ptr::BUF),
            jsast::member(jsast::id(w), crate::ptr::OFF),
        )
    };

    let mut lets = Vec::new();
    let mut stmts = Vec::new();
    for i in 0..70 {
        let arr = format!("a{i}");
        let w = format!("w{i}");
        lets.push((arr.clone(), Some(jsast::array(vec![]))));
        lets.push((w.clone(), None));
        // Define slot `a{i}` with a definite value before an unrelated `if`.
        stmts.push(jsast::assign_stmt(
            AssignTarget::index(jsast::id(arr.clone()), jsast::num(0.0)),
            jsast::num(i as f64),
        ));
    }
    // `a0` is touched inside `if(c)` (invalidates `defined` for `a0`), while `a1..a69` are not!
    stmts.push(jsast::if_(
        jsast::id("c"),
        vec![jsast::assign_stmt(
            AssignTarget::index(jsast::id("a0"), jsast::num(0.0)),
            jsast::id("unknown_val"),
        )],
    ));
    for i in 0..70 {
        let arr = format!("a{i}");
        let w = format!("w{i}");
        stmts.push(jsast::assign_stmt(
            AssignTarget::ident(w.clone()),
            jsast::rt_call("pod_init_slot", vec![slot_obj(&arr), dag()]),
        ));
        // Read `w{i}.$b[w{i}.$o]` without overwriting first: valid for `a1..a69` (still definitely
        // defined across the unrelated `if`), INVALID for `a0` (invalidated by the `if`).
        stmts.push(jsast::expr_stmt(jsast::call(
            jsast::id("sink"),
            vec![slot_deref(&w)],
        )));
    }
    let mut body = vec![Stmt::Lets(lets)];
    body.extend(stmts);
    let func = Stmt::FunctionDecl {
        name: "many_pods".to_owned(),
        params: vec!["c".to_owned(), "unknown_val".to_owned()],
        body,
    };

    let optimized = optimize_jir_for_speed_tracked(
        func,
        OptimizerMode::On,
        EcmaTarget::Es2018,
        StrRepr::Bytes,
        true,
    )
    .0;
    let printed = jsast::program_to_string(std::slice::from_ref(&optimized));
    // `a0` must keep its `pod_init_slot` because `if(c)` invalidated its `defined` fact.
    assert!(
        printed.contains("a0 = []") && printed.contains("pod_init_slot({ $b: a0"),
        "a0 invalidated by branch must keep pod_init_slot:\n{printed}"
    );
    // `a1` and `a69` (above the 64-bit inline bitset boundary) must both scalarize.
    assert!(
        !printed.contains("a1 = []") && !printed.contains("pod_init_slot({ $b: a1"),
        "a1 untouched by branch must scalarize:\n{printed}"
    );
    assert!(
        !printed.contains("a69 = []") && !printed.contains("pod_init_slot({ $b: a69"),
        "a69 (>64 bitset lane) untouched by branch must scalarize:\n{printed}"
    );
}

#[test]
fn inline_probe_scalarizes_small_shapes_and_skips_box_sink() {
    // 1. Small object (2 fields) + small array (2 elements): scalarized directly in InlineProbe.
    let small_fn = jsast::function(
        "small",
        vec!["a".to_owned(), "b".to_owned()],
        vec![
            jsast::lets(vec![("p".to_owned(), None), ("q".to_owned(), None)]),
            jsast::assign_stmt(
                AssignTarget::ident("p"),
                jsast::object(vec![
                    ("x".to_owned(), jsast::id("a")),
                    ("y".to_owned(), jsast::id("b")),
                ]),
            ),
            jsast::assign_stmt(
                AssignTarget::ident("q"),
                jsast::array(vec![
                    jsast::member(jsast::id("p"), "x"),
                    jsast::member(jsast::id("p"), "y"),
                ]),
            ),
            jsast::ret(jsast::binary(
                BinOp::Add,
                jsast::index(jsast::id("q"), jsast::num(0.0)),
                jsast::index(jsast::id("q"), jsast::num(1.0)),
            )),
        ],
    );
    let (inline_out, inline_changed) = optimize_jir_for_inline_probe_tracked(
        small_fn.clone(),
        OptimizerMode::On,
        EcmaTarget::Es2018,
        StrRepr::Bytes,
        false,
    );
    assert!(inline_changed);
    let inline_js = jsast::stmt_to_string(&inline_out);
    assert!(
        !inline_js.contains("{ x:") && !inline_js.contains("q = ["),
        "small object and array should both scalarize in InlineProbe:\n{inline_js}"
    );
    // Full / Probe still scalarize identically.
    let (probe_out, probe_changed) = optimize_jir_for_probe_tracked(
        small_fn,
        OptimizerMode::On,
        EcmaTarget::Es2018,
        StrRepr::Bytes,
        false,
    );
    assert!(probe_changed);
    assert_eq!(jsast::stmt_to_string(&probe_out), inline_js);

    // 2. Oversized 5-element array: skipped in size-priority InlineProbe, split in speed_priority.
    let big_arr_fn = jsast::function(
        "big_arr",
        vec!["a".to_owned()],
        vec![
            jsast::lets(vec![("arr".to_owned(), None)]),
            jsast::assign_stmt(
                AssignTarget::ident("arr"),
                jsast::array(vec![
                    jsast::id("a"),
                    jsast::num(1.0),
                    jsast::num(2.0),
                    jsast::num(3.0),
                    jsast::num(4.0),
                ]),
            ),
            jsast::ret(jsast::binary(
                BinOp::Add,
                jsast::index(jsast::id("arr"), jsast::num(0.0)),
                jsast::index(jsast::id("arr"), jsast::num(4.0)),
            )),
        ],
    );
    let (size_probe_out, size_probe_changed) = optimize_jir_for_inline_probe_tracked(
        big_arr_fn.clone(),
        OptimizerMode::On,
        EcmaTarget::Es2018,
        StrRepr::Bytes,
        false,
    );
    assert!(!size_probe_changed);
    assert!(
        jsast::stmt_to_string(&size_probe_out).contains("arr = [a, 1, 2, 3, 4]"),
        "5-lane array must not split in non-speed InlineProbe"
    );
    let (speed_probe_out, speed_probe_changed) = optimize_jir_for_inline_probe_tracked(
        big_arr_fn,
        OptimizerMode::On,
        EcmaTarget::Es2018,
        StrRepr::Bytes,
        true,
    );
    assert!(speed_probe_changed);
    assert!(
        !jsast::stmt_to_string(&speed_probe_out).contains("arr = ["),
        "5-lane array must split in speed_priority InlineProbe"
    );

    // 3. Boxed array init sinking is skipped in InlineProbe but preserved in Probe and Full.
    let sink_fn = jsast::function(
        "cold_box",
        vec!["c".to_owned(), "v".to_owned()],
        vec![
            jsast::lets(vec![("b".to_owned(), Some(jsast::array(Vec::new())))]),
            jsast::if_(
                jsast::id("c"),
                vec![
                    jsast::assign_stmt(
                        AssignTarget::index(jsast::id("b"), jsast::num(0.0)),
                        jsast::id("v"),
                    ),
                    jsast::expr_stmt(jsast::call(jsast::id("use_box"), vec![jsast::id("b")])),
                ],
            ),
        ],
    );
    let (inline_sink_out, _) = optimize_jir_for_inline_probe_tracked(
        sink_fn.clone(),
        OptimizerMode::On,
        EcmaTarget::Es2018,
        StrRepr::Bytes,
        false,
    );
    assert!(
        jsast::stmt_to_string(&inline_sink_out).contains("let b = [];"),
        "InlineProbe must skip sink_boxed_array_inits_in_place"
    );
    let (probe_sink_out, _) = optimize_jir_for_probe_tracked(
        sink_fn,
        OptimizerMode::On,
        EcmaTarget::Es2018,
        StrRepr::Bytes,
        false,
    );
    assert!(
        !jsast::stmt_to_string(&probe_sink_out).contains("let b = [];")
            && jsast::stmt_to_string(&probe_sink_out).contains("b = [v];"),
        "Probe must still sink boxed array inits"
    );
}

#[test]
fn sroa_candidate_prescan_is_exact() {
    // Pure scalar function: no SROA candidates.
    let scalar_body = vec![jsast::ret(jsast::binary(
        BinOp::Add,
        jsast::id("a"),
        jsast::id("b"),
    ))];
    assert!(!has_sroa_candidates(&scalar_body));

    // Constructor returning an object literal with no uninit locals and no arrays: no candidates.
    let ctor_body = vec![jsast::ret(jsast::object(vec![(
        "x".to_owned(),
        jsast::id("a"),
    )]))];
    assert!(!has_sroa_candidates(&ctor_body));

    // Uninit local with identifier copy (`x = a.f`): candidate for alias forwarding.
    let alias_body = vec![
        jsast::lets(vec![("x".to_owned(), None)]),
        jsast::assign_stmt(AssignTarget::ident("x"), jsast::member(jsast::id("a"), "f")),
        jsast::ret(jsast::id("x")),
    ];
    assert!(has_sroa_candidates(&alias_body));

    // Fresh array slice copy with no uninit locals: candidate for `rewrite_stmt`.
    let slice_copy_body = vec![jsast::ret(jsast::method_call(
        jsast::array(vec![jsast::id("a")]),
        "slice",
        Vec::new(),
    ))];
    assert!(has_sroa_candidates(&slice_copy_body));
}
