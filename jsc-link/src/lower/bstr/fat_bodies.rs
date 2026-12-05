//! Fat-slice `{ $b, $o, $l }` JS AST body builders for `NativeString` bridges and fast
//! zero-WeakMap `Uint8Array` `core::str` comparison/search operations (`is_fast_str_op`).

use crate::item::LinkItem;
use crate::jir::semantic::StandardOperation;
use crate::jsast::{self, BinOp, CompoundOp, Expr, Stmt};
use crate::plan::native_types::NativeBody;

/// `(Less, Equal, Greater)` JS expressions for `core::cmp::Ordering`.
pub type OrderingExprs = (Expr, Expr, Expr);

/// Whether `op` is a `NativeString` / `str` case-mapping operation whose signature crosses
/// between owned `String` (`{ s, cap }`) and `&str` (`{ $b, $o, $l }` under `fat_str = true`).
pub fn is_fat_str_bridged_nstr_op(op: StandardOperation) -> bool {
    matches!(
        op,
        StandardOperation::NativeStrFromStr
            | StandardOperation::NativeStrAsStr
            | StandardOperation::StringAsStr
            | StandardOperation::NativeStrPushStr
            | StandardOperation::NativeStrReplaceSlice
            | StandardOperation::NativeStrToAsciiLowercase
            | StandardOperation::NativeStrToAsciiUppercase
            | StandardOperation::NativeStrRepeat
            | StandardOperation::StrToLowercase
            | StandardOperation::StrToUppercase
    )
}

/// Helper expression: `s.$l === 0 ? "" : __rt.bstr_of(s.$b, s.$o, s.$l)`.
pub fn fat_slice_to_bstr(s: Expr) -> Expr {
    use mires_jsast::ptr;
    jsast::cond(
        jsast::binary(
            BinOp::StrictEq,
            jsast::member(s.clone(), ptr::LEN),
            jsast::num(0),
        ),
        jsast::string(""),
        jsast::rt_call(
            "bstr_of",
            vec![
                jsast::member(s.clone(), ptr::BUF),
                jsast::member(s.clone(), ptr::OFF),
                jsast::member(s, ptr::LEN),
            ],
        ),
    )
}

/// Synthesizes the fat-slice bridge `NativeBody` for one `&str`-crossing `NativeString` operation.
pub fn build_fat_str_nstr_bridge_body(op: StandardOperation) -> NativeBody {
    use mires_jsast::ptr;
    match op {
        StandardOperation::NativeStrFromStr => {
            let s = jsast::id("$p0");
            let t = jsast::id("$t");
            NativeBody {
                parameters: vec!["$p0".to_owned()],
                statements: vec![
                    jsast::const_("$t", fat_slice_to_bstr(s)),
                    jsast::ret(jsast::object_of(vec![
                        ("s", t.clone()),
                        ("cap", jsast::member(t, "length")),
                    ])),
                ],
            }
        }
        StandardOperation::NativeStrAsStr | StandardOperation::StringAsStr => NativeBody {
            parameters: vec!["$p0".to_owned()],
            statements: vec![jsast::ret(jsast::rt_call(
                "bstr_bytes",
                vec![jsast::member(jsast::id("$p0"), "s")],
            ))],
        },
        StandardOperation::NativeStrPushStr => {
            let dst = jsast::id("$p0");
            let rhs = jsast::id("$p1");
            NativeBody {
                parameters: vec!["$p0".to_owned(), "$p1".to_owned()],
                statements: vec![jsast::if_(
                    jsast::binary(
                        BinOp::StrictNe,
                        jsast::member(rhs.clone(), ptr::LEN),
                        jsast::num(0),
                    ),
                    vec![jsast::expr_stmt(jsast::compound_assign(
                        CompoundOp::Add,
                        jsast::member(dst, "s"),
                        jsast::rt_call(
                            "bstr_of",
                            vec![
                                jsast::member(rhs.clone(), ptr::BUF),
                                jsast::member(rhs.clone(), ptr::OFF),
                                jsast::member(rhs, ptr::LEN),
                            ],
                        ),
                    ))],
                )],
            }
        }
        StandardOperation::NativeStrReplaceSlice => {
            let s = jsast::id("$p0");
            let start = jsast::id("$p1");
            let end = jsast::id("$p2");
            let rep = jsast::id("$p3");
            let field = jsast::member(s, "s");
            let t = jsast::id("$t");
            let head = jsast::method_call(field.clone(), "slice", vec![jsast::num(0), start]);
            let tail = jsast::method_call(field.clone(), "slice", vec![end]);
            NativeBody {
                parameters: vec![
                    "$p0".to_owned(),
                    "$p1".to_owned(),
                    "$p2".to_owned(),
                    "$p3".to_owned(),
                ],
                statements: vec![
                    jsast::const_("$t", fat_slice_to_bstr(rep)),
                    jsast::assign_stmt(
                        field,
                        jsast::binary(BinOp::Add, jsast::binary(BinOp::Add, head, t), tail),
                    ),
                ],
            }
        }
        StandardOperation::NativeStrToAsciiLowercase => NativeBody {
            parameters: vec!["$p0".to_owned()],
            statements: vec![jsast::ret(jsast::rt_call(
                "nstr_ascii_lower",
                vec![fat_slice_to_bstr(jsast::id("$p0"))],
            ))],
        },
        StandardOperation::NativeStrToAsciiUppercase => NativeBody {
            parameters: vec!["$p0".to_owned()],
            statements: vec![jsast::ret(jsast::rt_call(
                "nstr_ascii_upper",
                vec![fat_slice_to_bstr(jsast::id("$p0"))],
            ))],
        },
        StandardOperation::NativeStrRepeat => NativeBody {
            parameters: vec!["$p0".to_owned(), "$p1".to_owned()],
            statements: vec![jsast::ret(jsast::rt_call(
                "nstr_repeat",
                vec![fat_slice_to_bstr(jsast::id("$p0")), jsast::id("$p1")],
            ))],
        },
        StandardOperation::StrToLowercase | StandardOperation::StrToUppercase => {
            let helper = if op == StandardOperation::StrToLowercase {
                "bstr_to_lowercase"
            } else {
                "bstr_to_uppercase"
            };
            let t = jsast::id("$t");
            NativeBody {
                parameters: vec!["$p0".to_owned()],
                statements: vec![
                    jsast::const_(
                        "$t",
                        jsast::rt_call(helper, vec![fat_slice_to_bstr(jsast::id("$p0"))]),
                    ),
                    jsast::ret(jsast::object_of(vec![
                        ("s", t.clone()),
                        ("cap", jsast::member(t, "length")),
                    ])),
                ],
            }
        }
        _ => unreachable!("non-bridged StandardOperation passed to build_fat_str_nstr_bridge_body"),
    }
}

/// Resolves the `(Less, Equal, Greater)` enum values of `core::cmp::Ordering` for `BstrCmp`.
fn ordering_variant_exprs(item: &LinkItem, body: &crate::jir::Body) -> Option<OrderingExprs> {
    let interns = item.jir.interns()?;
    let table = &interns.types;
    let ordering_ty = body.signature.result;
    let variant = |name: &str| -> Option<Expr> {
        let index = table
            .variants(table.peeled(ordering_ty))
            .iter()
            .position(|v| crate::lower::js::value::variant_name(interns, v) == name)?;
        crate::lower::js::value::enum_value(table, interns, ordering_ty, index as u32, Vec::new())
    };
    let less = variant("Less")?;
    let equal = variant("Equal")?;
    let greater = variant("Greater")?;
    Some((less, equal, greater))
}

fn expr_has_free_idents(expr: &Expr) -> bool {
    let mut found = false;
    jsast::visit_free_idents(&jsast::expr_stmt(expr.clone()), &mut |_| found = true);
    found
}

/// Synthesizes a fast zero-WeakMap `Uint8Array` fat-slice `NativeBody` for one `is_fast_str_op()`
/// item (`rcgjs_str_eq`, `rcgjs_str_cmp`, `rcgjs_str_starts_with`, `rcgjs_str_ends_with`,
/// `rcgjs_str_contains`, `rcgjs_str_find_char`, `rcgjs_str_rfind_char`, `rcgjs_str_find_str`,
/// `rcgjs_str_rfind_str`).
pub fn build_fat_str_fast_op_body(
    op: StandardOperation,
    item: &LinkItem,
    body: &crate::jir::Body,
) -> Option<(NativeBody, Option<OrderingExprs>)> {
    use mires_jsast::ptr;

    let a = jsast::id("$a");
    let b = jsast::id("$b");
    let unscaled_ab = jsast::binary(
        BinOp::And,
        jsast::binary(
            BinOp::StrictEq,
            jsast::member(a.clone(), ptr::SCALE),
            jsast::undefined(),
        ),
        jsast::binary(
            BinOp::StrictEq,
            jsast::member(b.clone(), ptr::SCALE),
            jsast::undefined(),
        ),
    );

    match op {
        StandardOperation::BstrEq => {
            (body.signature.arguments.len() == 2).then(|| (build_eq_body(a, b, unscaled_ab), None))
        }
        StandardOperation::BstrCmp => {
            if body.signature.arguments.len() != 2 {
                return None;
            }
            build_cmp_body(item, body, a, b, unscaled_ab)
        }
        StandardOperation::BstrStartsWith | StandardOperation::BstrEndsWith => {
            (body.signature.arguments.len() == 2).then(|| {
                (
                    build_affix_body(op == StandardOperation::BstrEndsWith, a, b, unscaled_ab),
                    None,
                )
            })
        }
        StandardOperation::BstrContains => {
            (body.signature.arguments.len() == 2).then(|| (build_contains_body(a, b), None))
        }
        StandardOperation::BstrFindChar | StandardOperation::BstrRfindChar => {
            (body.signature.arguments.len() == 4).then(|| {
                (
                    build_find_char_body(op == StandardOperation::BstrRfindChar),
                    None,
                )
            })
        }
        StandardOperation::BstrFindStr | StandardOperation::BstrRfindStr => {
            (body.signature.arguments.len() == 4).then(|| {
                (
                    build_find_str_body(op == StandardOperation::BstrRfindStr),
                    None,
                )
            })
        }
        _ => None,
    }
}

fn build_eq_body(a: Expr, b: Expr, unscaled_ab: Expr) -> NativeBody {
    use mires_jsast::ptr;
    let n = jsast::id("$n");
    let ab = jsast::id("$ab");
    let bb = jsast::id("$bb");
    let ao = jsast::id("$ao");
    let bo = jsast::id("$bo");
    let i = jsast::id("$i");
    let stmts = vec![
        jsast::const_("$n", jsast::member(a.clone(), ptr::LEN)),
        jsast::if_(
            jsast::binary(
                BinOp::StrictNe,
                n.clone(),
                jsast::member(b.clone(), ptr::LEN),
            ),
            vec![jsast::ret(jsast::boolean(false))],
        ),
        jsast::if_(
            jsast::binary(BinOp::StrictEq, n.clone(), jsast::num(0)),
            vec![jsast::ret(jsast::boolean(true))],
        ),
        jsast::const_("$ab", jsast::member(a.clone(), ptr::BUF)),
        jsast::const_("$bb", jsast::member(b.clone(), ptr::BUF)),
        jsast::const_("$ao", jsast::member(a.clone(), ptr::OFF)),
        jsast::const_("$bo", jsast::member(b.clone(), ptr::OFF)),
        jsast::if_(
            jsast::binary(
                BinOp::And,
                jsast::binary(BinOp::StrictEq, ab.clone(), bb.clone()),
                jsast::binary(BinOp::StrictEq, ao.clone(), bo.clone()),
            ),
            vec![jsast::ret(jsast::boolean(true))],
        ),
        jsast::if_(
            unscaled_ab,
            vec![
                jsast::let_("$i", jsast::num(0)),
                jsast::while_(
                    jsast::binary(BinOp::Lt, i.clone(), n.clone()),
                    vec![
                        jsast::if_(
                            jsast::binary(
                                BinOp::StrictNe,
                                jsast::index(ab, jsast::binary(BinOp::Add, ao, i.clone())),
                                jsast::index(bb, jsast::binary(BinOp::Add, bo, i.clone())),
                            ),
                            vec![jsast::ret(jsast::boolean(false))],
                        ),
                        jsast::expr_stmt(jsast::compound_assign(CompoundOp::Add, i, jsast::num(1))),
                    ],
                ),
                jsast::ret(jsast::boolean(true)),
            ],
        ),
        jsast::ret(jsast::binary(
            BinOp::StrictEq,
            jsast::rt_call("compare_bytes", vec![a, b, n]),
            jsast::num(0),
        )),
    ];
    NativeBody {
        parameters: vec!["$a".to_owned(), "$b".to_owned()],
        statements: stmts,
    }
}

fn build_cmp_body(
    item: &LinkItem,
    body: &crate::jir::Body,
    a: Expr,
    b: Expr,
    unscaled_ab: Expr,
) -> Option<(NativeBody, Option<OrderingExprs>)> {
    use mires_jsast::ptr;
    let (less, equal, greater) = ordering_variant_exprs(item, body)?;
    let inline_variants = (!expr_has_free_idents(&less)
        && !expr_has_free_idents(&equal)
        && !expr_has_free_idents(&greater))
    .then(|| (less.clone(), equal.clone(), greater.clone()));
    let al = jsast::id("$al");
    let bl = jsast::id("$bl");
    let n = jsast::id("$n");
    let ab = jsast::id("$ab");
    let bb = jsast::id("$bb");
    let ao = jsast::id("$ao");
    let bo = jsast::id("$bo");
    let i = jsast::id("$i");
    let d = jsast::id("$d");
    let c = jsast::id("$c");
    let stmts = vec![
        jsast::const_("$al", jsast::member(a.clone(), ptr::LEN)),
        jsast::const_("$bl", jsast::member(b.clone(), ptr::LEN)),
        jsast::const_(
            "$n",
            jsast::cond(
                jsast::binary(BinOp::Lt, al.clone(), bl.clone()),
                al.clone(),
                bl.clone(),
            ),
        ),
        jsast::if_(
            jsast::binary(BinOp::StrictNe, n.clone(), jsast::num(0)),
            vec![
                jsast::const_("$ab", jsast::member(a.clone(), ptr::BUF)),
                jsast::const_("$bb", jsast::member(b.clone(), ptr::BUF)),
                jsast::const_("$ao", jsast::member(a.clone(), ptr::OFF)),
                jsast::const_("$bo", jsast::member(b.clone(), ptr::OFF)),
                jsast::if_(
                    jsast::binary(
                        BinOp::Or,
                        jsast::binary(BinOp::StrictNe, ab.clone(), bb.clone()),
                        jsast::binary(BinOp::StrictNe, ao.clone(), bo.clone()),
                    ),
                    vec![jsast::if_else(
                        unscaled_ab,
                        vec![
                            jsast::let_("$i", jsast::num(0)),
                            jsast::while_(
                                jsast::binary(BinOp::Lt, i.clone(), n.clone()),
                                vec![
                                    jsast::const_(
                                        "$d",
                                        jsast::binary(
                                            BinOp::Sub,
                                            jsast::index(
                                                ab,
                                                jsast::binary(BinOp::Add, ao, i.clone()),
                                            ),
                                            jsast::index(
                                                bb,
                                                jsast::binary(BinOp::Add, bo, i.clone()),
                                            ),
                                        ),
                                    ),
                                    jsast::if_(
                                        jsast::binary(BinOp::StrictNe, d.clone(), jsast::num(0)),
                                        vec![jsast::ret(jsast::cond(
                                            jsast::binary(BinOp::Lt, d, jsast::num(0)),
                                            less.clone(),
                                            greater.clone(),
                                        ))],
                                    ),
                                    jsast::expr_stmt(jsast::compound_assign(
                                        CompoundOp::Add,
                                        i,
                                        jsast::num(1),
                                    )),
                                ],
                            ),
                        ],
                        vec![
                            jsast::const_("$c", jsast::rt_call("compare_bytes", vec![a, b, n])),
                            jsast::if_(
                                jsast::binary(BinOp::StrictNe, c.clone(), jsast::num(0)),
                                vec![jsast::ret(jsast::cond(
                                    jsast::binary(BinOp::Lt, c, jsast::num(0)),
                                    less.clone(),
                                    greater.clone(),
                                ))],
                            ),
                        ],
                    )],
                ),
            ],
        ),
        jsast::ret(jsast::cond(
            jsast::binary(BinOp::Lt, al.clone(), bl.clone()),
            less,
            jsast::cond(jsast::binary(BinOp::Gt, al, bl), greater, equal),
        )),
    ];
    Some((
        NativeBody {
            parameters: vec!["$a".to_owned(), "$b".to_owned()],
            statements: stmts,
        },
        inline_variants,
    ))
}

fn build_affix_body(is_ends: bool, a: Expr, b: Expr, unscaled_ab: Expr) -> NativeBody {
    use mires_jsast::ptr;
    let pl = jsast::id("$pl");
    let hl = jsast::id("$hl");
    let hb = jsast::id("$hb");
    let pb = jsast::id("$pb");
    let ho = jsast::id("$ho");
    let po = jsast::id("$po");
    let i = jsast::id("$i");
    let ho_init = if is_ends {
        jsast::binary(
            BinOp::Sub,
            jsast::binary(BinOp::Add, jsast::member(a.clone(), ptr::OFF), hl.clone()),
            pl.clone(),
        )
    } else {
        jsast::member(a.clone(), ptr::OFF)
    };
    let fallback_a = if is_ends {
        jsast::object_of(vec![(ptr::BUF, hb.clone()), (ptr::OFF, ho.clone())])
    } else {
        a.clone()
    };
    let stmts = vec![
        jsast::const_("$pl", jsast::member(b.clone(), ptr::LEN)),
        jsast::if_(
            jsast::binary(BinOp::StrictEq, pl.clone(), jsast::num(0)),
            vec![jsast::ret(jsast::boolean(true))],
        ),
        jsast::const_("$hl", jsast::member(a.clone(), ptr::LEN)),
        jsast::if_(
            jsast::binary(BinOp::Lt, hl, pl.clone()),
            vec![jsast::ret(jsast::boolean(false))],
        ),
        jsast::const_("$hb", jsast::member(a, ptr::BUF)),
        jsast::const_("$pb", jsast::member(b.clone(), ptr::BUF)),
        jsast::const_("$ho", ho_init),
        jsast::const_("$po", jsast::member(b.clone(), ptr::OFF)),
        jsast::if_(
            jsast::binary(
                BinOp::And,
                jsast::binary(BinOp::StrictEq, hb.clone(), pb.clone()),
                jsast::binary(BinOp::StrictEq, ho.clone(), po.clone()),
            ),
            vec![jsast::ret(jsast::boolean(true))],
        ),
        jsast::if_(
            unscaled_ab,
            vec![
                jsast::let_("$i", jsast::num(0)),
                jsast::while_(
                    jsast::binary(BinOp::Lt, i.clone(), pl.clone()),
                    vec![
                        jsast::if_(
                            jsast::binary(
                                BinOp::StrictNe,
                                jsast::index(hb, jsast::binary(BinOp::Add, ho, i.clone())),
                                jsast::index(pb, jsast::binary(BinOp::Add, po, i.clone())),
                            ),
                            vec![jsast::ret(jsast::boolean(false))],
                        ),
                        jsast::expr_stmt(jsast::compound_assign(CompoundOp::Add, i, jsast::num(1))),
                    ],
                ),
                jsast::ret(jsast::boolean(true)),
            ],
        ),
        jsast::ret(jsast::binary(
            BinOp::StrictEq,
            jsast::rt_call("compare_bytes", vec![fallback_a, b, pl]),
            jsast::num(0),
        )),
    ];
    NativeBody {
        parameters: vec!["$a".to_owned(), "$b".to_owned()],
        statements: stmts,
    }
}

fn build_contains_body(a: Expr, b: Expr) -> NativeBody {
    use mires_jsast::ptr;
    let pl = jsast::id("$pl");
    let hl = jsast::id("$hl");
    let hb = jsast::id("$hb");
    let pb = jsast::id("$pb");
    let ho = jsast::id("$ho");
    let po = jsast::id("$po");
    let b0 = jsast::id("$b0");
    let lim = jsast::id("$lim");
    let i = jsast::id("$i");
    let j = jsast::id("$j");
    let ok = jsast::id("$ok");
    let stmts = vec![
        jsast::const_("$pl", jsast::member(b.clone(), ptr::LEN)),
        jsast::if_(
            jsast::binary(BinOp::StrictEq, pl.clone(), jsast::num(0)),
            vec![jsast::ret(jsast::boolean(true))],
        ),
        jsast::const_("$hl", jsast::member(a.clone(), ptr::LEN)),
        jsast::if_(
            jsast::binary(BinOp::Lt, hl.clone(), pl.clone()),
            vec![jsast::ret(jsast::boolean(false))],
        ),
        jsast::const_("$hb", jsast::member(a.clone(), ptr::BUF)),
        jsast::const_("$pb", jsast::member(b.clone(), ptr::BUF)),
        jsast::const_("$ho", jsast::member(a, ptr::OFF)),
        jsast::const_("$po", jsast::member(b, ptr::OFF)),
        jsast::const_("$b0", jsast::index(pb.clone(), po.clone())),
        jsast::const_(
            "$lim",
            jsast::binary(
                BinOp::Sub,
                jsast::binary(BinOp::Add, ho.clone(), hl),
                pl.clone(),
            ),
        ),
        jsast::let_("$i", ho),
        jsast::while_(
            jsast::binary(BinOp::Le, i.clone(), lim),
            vec![
                jsast::if_(
                    jsast::binary(BinOp::StrictEq, jsast::index(hb.clone(), i.clone()), b0),
                    vec![
                        jsast::let_("$ok", jsast::boolean(true)),
                        jsast::let_("$j", jsast::num(1)),
                        jsast::while_(
                            jsast::binary(BinOp::Lt, j.clone(), pl),
                            vec![
                                jsast::if_(
                                    jsast::binary(
                                        BinOp::StrictNe,
                                        jsast::index(
                                            hb,
                                            jsast::binary(BinOp::Add, i.clone(), j.clone()),
                                        ),
                                        jsast::index(pb, jsast::binary(BinOp::Add, po, j.clone())),
                                    ),
                                    vec![
                                        jsast::assign_stmt(ok.clone(), jsast::boolean(false)),
                                        Stmt::Break(None),
                                    ],
                                ),
                                jsast::expr_stmt(jsast::compound_assign(
                                    CompoundOp::Add,
                                    j,
                                    jsast::num(1),
                                )),
                            ],
                        ),
                        jsast::if_(ok, vec![jsast::ret(jsast::boolean(true))]),
                    ],
                ),
                jsast::expr_stmt(jsast::compound_assign(CompoundOp::Add, i, jsast::num(1))),
            ],
        ),
        jsast::ret(jsast::boolean(false)),
    ];
    NativeBody {
        parameters: vec!["$a".to_owned(), "$b".to_owned()],
        statements: stmts,
    }
}

fn build_find_char_body(reverse: bool) -> NativeBody {
    use mires_jsast::ptr;
    let h = jsast::id("$h");
    let start = jsast::id("$s");
    let end = jsast::id("$e");
    let ch = jsast::id("$c");
    let hb = jsast::id("$hb");
    let ho = jsast::id("$ho");
    let i = jsast::id("$i");
    let p = jsast::id("$p");
    let pl = jsast::id("$pl");
    let b0 = jsast::id("$b0");
    let j = jsast::id("$j");
    let ok = jsast::id("$ok");
    let not_found = jsast::num(4_294_967_295.0);
    let ascii_loop = if reverse {
        vec![
            jsast::let_("$i", jsast::binary(BinOp::Sub, end.clone(), jsast::num(1))),
            jsast::while_(
                jsast::binary(BinOp::Ge, i.clone(), start.clone()),
                vec![
                    jsast::if_(
                        jsast::binary(
                            BinOp::StrictEq,
                            jsast::index(
                                hb.clone(),
                                jsast::binary(BinOp::Add, ho.clone(), i.clone()),
                            ),
                            ch.clone(),
                        ),
                        vec![jsast::ret(i.clone())],
                    ),
                    jsast::expr_stmt(jsast::compound_assign(
                        CompoundOp::Sub,
                        i.clone(),
                        jsast::num(1),
                    )),
                ],
            ),
            jsast::ret(not_found.clone()),
        ]
    } else {
        vec![
            jsast::let_("$i", start.clone()),
            jsast::while_(
                jsast::binary(BinOp::Lt, i.clone(), end.clone()),
                vec![
                    jsast::if_(
                        jsast::binary(
                            BinOp::StrictEq,
                            jsast::index(
                                hb.clone(),
                                jsast::binary(BinOp::Add, ho.clone(), i.clone()),
                            ),
                            ch.clone(),
                        ),
                        vec![jsast::ret(i.clone())],
                    ),
                    jsast::expr_stmt(jsast::compound_assign(
                        CompoundOp::Add,
                        i.clone(),
                        jsast::num(1),
                    )),
                ],
            ),
            jsast::ret(not_found.clone()),
        ]
    };
    let multi_init = if reverse {
        jsast::binary(BinOp::Sub, end.clone(), pl.clone())
    } else {
        start.clone()
    };
    let multi_cond = if reverse {
        jsast::binary(BinOp::Ge, i.clone(), start.clone())
    } else {
        jsast::binary(
            BinOp::Le,
            i.clone(),
            jsast::binary(BinOp::Sub, end.clone(), pl.clone()),
        )
    };
    let multi_step = if reverse {
        CompoundOp::Sub
    } else {
        CompoundOp::Add
    };
    let stmts = vec![
        jsast::if_(
            jsast::binary(
                BinOp::Or,
                jsast::binary(BinOp::Gt, start, end.clone()),
                jsast::binary(BinOp::Gt, end, jsast::member(h.clone(), ptr::LEN)),
            ),
            vec![jsast::ret(not_found.clone())],
        ),
        jsast::const_("$hb", jsast::member(h.clone(), ptr::BUF)),
        jsast::const_("$ho", jsast::member(h, ptr::OFF)),
        jsast::if_(
            jsast::binary(BinOp::Lt, ch.clone(), jsast::num(128)),
            ascii_loop,
        ),
        jsast::const_("$p", jsast::rt_call("bstr_char", vec![ch])),
        jsast::const_("$pl", jsast::member(p.clone(), "length")),
        jsast::const_(
            "$b0",
            jsast::method_call(p.clone(), "charCodeAt", vec![jsast::num(0)]),
        ),
        jsast::let_("$i", multi_init),
        jsast::while_(
            multi_cond,
            vec![
                jsast::if_(
                    jsast::binary(
                        BinOp::StrictEq,
                        jsast::index(hb.clone(), jsast::binary(BinOp::Add, ho.clone(), i.clone())),
                        b0,
                    ),
                    vec![
                        jsast::let_("$ok", jsast::boolean(true)),
                        jsast::let_("$j", jsast::num(1)),
                        jsast::while_(
                            jsast::binary(BinOp::Lt, j.clone(), pl),
                            vec![
                                jsast::if_(
                                    jsast::binary(
                                        BinOp::StrictNe,
                                        jsast::index(
                                            hb,
                                            jsast::binary(
                                                BinOp::Add,
                                                jsast::binary(BinOp::Add, ho, i.clone()),
                                                j.clone(),
                                            ),
                                        ),
                                        jsast::method_call(p, "charCodeAt", vec![j.clone()]),
                                    ),
                                    vec![
                                        jsast::assign_stmt(ok.clone(), jsast::boolean(false)),
                                        Stmt::Break(None),
                                    ],
                                ),
                                jsast::expr_stmt(jsast::compound_assign(
                                    CompoundOp::Add,
                                    j,
                                    jsast::num(1),
                                )),
                            ],
                        ),
                        jsast::if_(ok, vec![jsast::ret(i.clone())]),
                    ],
                ),
                jsast::expr_stmt(jsast::compound_assign(multi_step, i, jsast::num(1))),
            ],
        ),
        jsast::ret(not_found),
    ];
    NativeBody {
        parameters: vec![
            "$h".to_owned(),
            "$s".to_owned(),
            "$e".to_owned(),
            "$c".to_owned(),
        ],
        statements: stmts,
    }
}

fn build_find_str_body(reverse: bool) -> NativeBody {
    use mires_jsast::ptr;
    let h = jsast::id("$h");
    let start = jsast::id("$s");
    let end = jsast::id("$e");
    let needle = jsast::id("$p");
    let pl = jsast::id("$pl");
    let hb = jsast::id("$hb");
    let ho = jsast::id("$ho");
    let pb = jsast::id("$pb");
    let po = jsast::id("$po");
    let b0 = jsast::id("$b0");
    let lim = jsast::id("$lim");
    let i = jsast::id("$i");
    let j = jsast::id("$j");
    let ok = jsast::id("$ok");
    let not_found = jsast::num(4_294_967_295.0);
    let init_i = if reverse { lim.clone() } else { start.clone() };
    let cond_i = if reverse {
        jsast::binary(BinOp::Ge, i.clone(), start.clone())
    } else {
        jsast::binary(BinOp::Le, i.clone(), lim)
    };
    let step_i = if reverse {
        CompoundOp::Sub
    } else {
        CompoundOp::Add
    };
    let invalid = jsast::binary(
        BinOp::Or,
        jsast::binary(
            BinOp::Or,
            jsast::binary(BinOp::StrictEq, pl.clone(), jsast::num(0)),
            jsast::binary(BinOp::Gt, start.clone(), end.clone()),
        ),
        jsast::binary(
            BinOp::Or,
            jsast::binary(BinOp::Gt, end.clone(), jsast::member(h.clone(), ptr::LEN)),
            jsast::binary(
                BinOp::Lt,
                jsast::binary(BinOp::Sub, end.clone(), start),
                pl.clone(),
            ),
        ),
    );
    let stmts = vec![
        jsast::const_("$pl", jsast::member(needle.clone(), ptr::LEN)),
        jsast::if_(invalid, vec![jsast::ret(not_found.clone())]),
        jsast::const_("$hb", jsast::member(h.clone(), ptr::BUF)),
        jsast::const_("$ho", jsast::member(h, ptr::OFF)),
        jsast::const_("$pb", jsast::member(needle.clone(), ptr::BUF)),
        jsast::const_("$po", jsast::member(needle, ptr::OFF)),
        jsast::const_("$b0", jsast::index(pb.clone(), po.clone())),
        jsast::const_("$lim", jsast::binary(BinOp::Sub, end, pl.clone())),
        jsast::let_("$i", init_i),
        jsast::while_(
            cond_i,
            vec![
                jsast::if_(
                    jsast::binary(
                        BinOp::StrictEq,
                        jsast::index(hb.clone(), jsast::binary(BinOp::Add, ho.clone(), i.clone())),
                        b0,
                    ),
                    vec![
                        jsast::let_("$ok", jsast::boolean(true)),
                        jsast::let_("$j", jsast::num(1)),
                        jsast::while_(
                            jsast::binary(BinOp::Lt, j.clone(), pl),
                            vec![
                                jsast::if_(
                                    jsast::binary(
                                        BinOp::StrictNe,
                                        jsast::index(
                                            hb,
                                            jsast::binary(
                                                BinOp::Add,
                                                jsast::binary(BinOp::Add, ho, i.clone()),
                                                j.clone(),
                                            ),
                                        ),
                                        jsast::index(pb, jsast::binary(BinOp::Add, po, j.clone())),
                                    ),
                                    vec![
                                        jsast::assign_stmt(ok.clone(), jsast::boolean(false)),
                                        Stmt::Break(None),
                                    ],
                                ),
                                jsast::expr_stmt(jsast::compound_assign(
                                    CompoundOp::Add,
                                    j,
                                    jsast::num(1),
                                )),
                            ],
                        ),
                        jsast::if_(ok, vec![jsast::ret(i.clone())]),
                    ],
                ),
                jsast::expr_stmt(jsast::compound_assign(step_i, i, jsast::num(1))),
            ],
        ),
        jsast::ret(not_found),
    ];
    NativeBody {
        parameters: vec![
            "$h".to_owned(),
            "$s".to_owned(),
            "$e".to_owned(),
            "$p".to_owned(),
        ],
        statements: stmts,
    }
}
