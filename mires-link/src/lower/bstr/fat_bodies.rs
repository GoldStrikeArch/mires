//! Fat-slice `{ $b, $o, $l }` JS AST body builders for `NativeString` bridges and fast
//! zero-WeakMap `Uint8Array` `core::str` comparison/search operations (`is_fast_str_op`).

use mires_jsast::ptr;
use mires_runtime::rt_helper::ShimHelper;

use crate::item::LinkItem;
use crate::jir::semantic::StandardOperation;
use crate::jsast::{self, BinOp, CompoundOp, Expr, Stmt};
use crate::plan::native_types::NativeBody;

use super::{rt_call, ByteStrExpr, FatStrSliceExpr};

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
    FatStrSliceExpr::from_slice(s).into_byte_str().into_expr()
}

/// Synthesizes the fat-slice bridge `NativeBody` for one `&str`-crossing `NativeString` operation.
pub fn build_fat_str_nstr_bridge_body(
    op: StandardOperation,
    track_string_capacity: bool,
) -> NativeBody {
    match op {
        StandardOperation::NativeStrFromStr => {
            let s = FatStrSliceExpr::from_slice(jsast::id("$p0"));
            let t = jsast::id("$t");
            NativeBody {
                parameters: vec!["$p0".to_owned()],
                statements: vec![
                    jsast::const_("$t", s.into_byte_str().into_expr()),
                    jsast::ret(jsast::object_of(vec![
                        ("s", t.clone()),
                        ("cap", jsast::member(t, "length")),
                    ])),
                ],
            }
        }
        StandardOperation::NativeStrAsStr | StandardOperation::StringAsStr => NativeBody {
            parameters: vec!["$p0".to_owned()],
            statements: vec![jsast::ret(
                ByteStrExpr::from_nstr_field(jsast::id("$p0"))
                    .into_fat_slice()
                    .into_expr(),
            )],
        },
        StandardOperation::NativeStrPushStr => {
            let dst = jsast::id("$p0");
            let rhs = FatStrSliceExpr::from_slice(jsast::id("$p1"));
            let rhs_bstr = ByteStrExpr::from_slice_parts(rhs.buf(), rhs.off(), rhs.len());
            let push_stmt = if track_string_capacity {
                jsast::expr_stmt(rt_call(
                    ShimHelper::NstrPush,
                    vec![dst, rhs_bstr.into_expr()],
                ))
            } else {
                jsast::expr_stmt(jsast::compound_assign(
                    CompoundOp::Add,
                    jsast::AssignTarget::member(dst, "s"),
                    rhs_bstr.into_expr(),
                ))
            };
            NativeBody {
                parameters: vec!["$p0".to_owned(), "$p1".to_owned()],
                statements: vec![jsast::if_(
                    jsast::binary(BinOp::StrictNe, rhs.len(), jsast::num(0)),
                    vec![push_stmt],
                )],
            }
        }
        StandardOperation::NativeStrReplaceSlice => {
            let s = jsast::id("$p0");
            let start = jsast::id("$p1");
            let end = jsast::id("$p2");
            let rep = FatStrSliceExpr::from_slice(jsast::id("$p3"));
            let field = ByteStrExpr::from_nstr_field(s.clone()).into_expr();
            let t = jsast::id("$t");
            let head = jsast::method_call(field.clone(), "slice", vec![jsast::num(0), start]);
            let tail = jsast::method_call(field, "slice", vec![end]);
            let mut stmts = vec![
                jsast::const_("$t", rep.into_byte_str().into_expr()),
                jsast::assign_stmt(
                    jsast::AssignTarget::member(s.clone(), "s"),
                    jsast::binary(BinOp::Add, jsast::binary(BinOp::Add, head, t), tail),
                ),
            ];
            if track_string_capacity {
                stmts.push(jsast::expr_stmt(rt_call(ShimHelper::NstrGrow, vec![s])));
            }
            NativeBody {
                parameters: vec![
                    "$p0".to_owned(),
                    "$p1".to_owned(),
                    "$p2".to_owned(),
                    "$p3".to_owned(),
                ],
                statements: stmts,
            }
        }
        StandardOperation::NativeStrToAsciiLowercase => {
            let arg = FatStrSliceExpr::from_slice(jsast::id("$p0")).into_byte_str();
            NativeBody {
                parameters: vec!["$p0".to_owned()],
                statements: vec![jsast::ret(rt_call(
                    ShimHelper::NstrAsciiLower,
                    vec![arg.into_expr()],
                ))],
            }
        }
        StandardOperation::NativeStrToAsciiUppercase => {
            let arg = FatStrSliceExpr::from_slice(jsast::id("$p0")).into_byte_str();
            NativeBody {
                parameters: vec!["$p0".to_owned()],
                statements: vec![jsast::ret(rt_call(
                    ShimHelper::NstrAsciiUpper,
                    vec![arg.into_expr()],
                ))],
            }
        }
        StandardOperation::NativeStrRepeat => {
            let arg = FatStrSliceExpr::from_slice(jsast::id("$p0")).into_byte_str();
            NativeBody {
                parameters: vec!["$p0".to_owned(), "$p1".to_owned()],
                statements: vec![jsast::ret(rt_call(
                    ShimHelper::NstrRepeat,
                    vec![arg.into_expr(), jsast::id("$p1")],
                ))],
            }
        }
        StandardOperation::StrToLowercase | StandardOperation::StrToUppercase => {
            let arg = FatStrSliceExpr::from_slice(jsast::id("$p0")).into_byte_str();
            let mapped = arg.into_case(op == StandardOperation::StrToUppercase);
            let t = jsast::id("$t");
            NativeBody {
                parameters: vec!["$p0".to_owned()],
                statements: vec![
                    jsast::const_("$t", mapped.into_expr()),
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
fn ordering_variant_exprs(
    item: &LinkItem,
    body: crate::item::BodyRef<'_>,
) -> Option<OrderingExprs> {
    let interns = item.jir.interns()?;
    let table = &interns.types;
    let ordering_ty = body.fn_signature()?.result;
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
/// item (`mires_str_eq`, `mires_str_cmp`, `mires_str_starts_with`, `mires_str_ends_with`,
/// `mires_str_contains`, `mires_str_find_char`, `mires_str_rfind_char`, `mires_str_find_str`,
/// `mires_str_rfind_str`).
pub fn build_fat_str_fast_op_body(
    op: StandardOperation,
    item: &LinkItem,
    body: crate::item::BodyRef<'_>,
) -> Option<(NativeBody, Option<OrderingExprs>)> {
    let a = FatStrSliceExpr::from_slice(jsast::id("$a"));
    let b = FatStrSliceExpr::from_slice(jsast::id("$b"));
    let unscaled_ab = jsast::binary(
        BinOp::And,
        jsast::binary(BinOp::StrictEq, a.scale(), jsast::undefined()),
        jsast::binary(BinOp::StrictEq, b.scale(), jsast::undefined()),
    );

    let sig = body.fn_signature()?;
    match op {
        StandardOperation::BstrEq => {
            (sig.arguments.len() == 2).then(|| (build_eq_body(a, b, unscaled_ab), None))
        }
        StandardOperation::BstrCmp => {
            if sig.arguments.len() != 2 {
                return None;
            }
            build_cmp_body(item, body, a, b, unscaled_ab)
        }
        StandardOperation::BstrStartsWith | StandardOperation::BstrEndsWith => {
            (sig.arguments.len() == 2).then(|| {
                (
                    build_affix_body(op == StandardOperation::BstrEndsWith, a, b, unscaled_ab),
                    None,
                )
            })
        }
        StandardOperation::BstrContains => {
            (sig.arguments.len() == 2).then(|| (build_contains_body(a, b), None))
        }
        StandardOperation::BstrFindChar | StandardOperation::BstrRfindChar => {
            (sig.arguments.len() == 4).then(|| {
                (
                    build_find_char_body(op == StandardOperation::BstrRfindChar),
                    None,
                )
            })
        }
        StandardOperation::BstrFindStr | StandardOperation::BstrRfindStr => {
            (sig.arguments.len() == 4).then(|| {
                (
                    build_find_str_body(op == StandardOperation::BstrRfindStr),
                    None,
                )
            })
        }
        _ => None,
    }
}

fn build_eq_body(a: FatStrSliceExpr, b: FatStrSliceExpr, unscaled_ab: Expr) -> NativeBody {
    let n = jsast::id("$n");
    let ab = jsast::id("$ab");
    let bb = jsast::id("$bb");
    let ao = jsast::id("$ao");
    let bo = jsast::id("$bo");
    let i = jsast::id("$i");
    let stmts = vec![
        jsast::const_("$n", a.len()),
        jsast::if_(
            jsast::binary(BinOp::StrictNe, n.clone(), b.len()),
            vec![jsast::ret(jsast::boolean(false))],
        ),
        jsast::if_(
            jsast::binary(BinOp::StrictEq, n.clone(), jsast::num(0)),
            vec![jsast::ret(jsast::boolean(true))],
        ),
        jsast::const_("$ab", a.buf()),
        jsast::const_("$bb", b.buf()),
        jsast::const_("$ao", a.off()),
        jsast::const_("$bo", b.off()),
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
                                jsast::index(bb, jsast::binary(BinOp::Add, bo, i)),
                            ),
                            vec![jsast::ret(jsast::boolean(false))],
                        ),
                        jsast::expr_stmt(jsast::compound_assign(
                            CompoundOp::Add,
                            jsast::AssignTarget::ident("$i"),
                            jsast::num(1),
                        )),
                    ],
                ),
                jsast::ret(jsast::boolean(true)),
            ],
        ),
        jsast::ret(jsast::binary(
            BinOp::StrictEq,
            rt_call(
                ShimHelper::CompareBytes,
                vec![a.into_expr(), b.into_expr(), n],
            ),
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
    body: crate::item::BodyRef<'_>,
    a: FatStrSliceExpr,
    b: FatStrSliceExpr,
    unscaled_ab: Expr,
) -> Option<(NativeBody, Option<OrderingExprs>)> {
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
        jsast::const_("$al", a.len()),
        jsast::const_("$bl", b.len()),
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
                jsast::const_("$ab", a.buf()),
                jsast::const_("$bb", b.buf()),
                jsast::const_("$ao", a.off()),
                jsast::const_("$bo", b.off()),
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
                                            jsast::index(bb, jsast::binary(BinOp::Add, bo, i)),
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
                                        jsast::AssignTarget::ident("$i"),
                                        jsast::num(1),
                                    )),
                                ],
                            ),
                        ],
                        vec![
                            jsast::const_(
                                "$c",
                                rt_call(
                                    ShimHelper::CompareBytes,
                                    vec![a.into_expr(), b.into_expr(), n],
                                ),
                            ),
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

fn build_affix_body(
    is_ends: bool,
    a: FatStrSliceExpr,
    b: FatStrSliceExpr,
    unscaled_ab: Expr,
) -> NativeBody {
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
            jsast::binary(BinOp::Add, a.off(), hl.clone()),
            pl.clone(),
        )
    } else {
        a.off()
    };
    let fallback_a = if is_ends {
        ptr::slot(hb.clone(), ho.clone())
    } else {
        a.clone().into_expr()
    };
    let stmts = vec![
        jsast::const_("$pl", b.len()),
        jsast::if_(
            jsast::binary(BinOp::StrictEq, pl.clone(), jsast::num(0)),
            vec![jsast::ret(jsast::boolean(true))],
        ),
        jsast::const_("$hl", a.len()),
        jsast::if_(
            jsast::binary(BinOp::Lt, hl, pl.clone()),
            vec![jsast::ret(jsast::boolean(false))],
        ),
        jsast::const_("$hb", a.buf()),
        jsast::const_("$pb", b.buf()),
        jsast::const_("$ho", ho_init),
        jsast::const_("$po", b.off()),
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
                                jsast::index(pb, jsast::binary(BinOp::Add, po, i)),
                            ),
                            vec![jsast::ret(jsast::boolean(false))],
                        ),
                        jsast::expr_stmt(jsast::compound_assign(
                            CompoundOp::Add,
                            jsast::AssignTarget::ident("$i"),
                            jsast::num(1),
                        )),
                    ],
                ),
                jsast::ret(jsast::boolean(true)),
            ],
        ),
        jsast::ret(jsast::binary(
            BinOp::StrictEq,
            rt_call(
                ShimHelper::CompareBytes,
                vec![fallback_a, b.into_expr(), pl],
            ),
            jsast::num(0),
        )),
    ];
    NativeBody {
        parameters: vec!["$a".to_owned(), "$b".to_owned()],
        statements: stmts,
    }
}

fn build_contains_body(a: FatStrSliceExpr, b: FatStrSliceExpr) -> NativeBody {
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
        jsast::const_("$pl", b.len()),
        jsast::if_(
            jsast::binary(BinOp::StrictEq, pl.clone(), jsast::num(0)),
            vec![jsast::ret(jsast::boolean(true))],
        ),
        jsast::const_("$hl", a.len()),
        jsast::if_(
            jsast::binary(BinOp::Lt, hl.clone(), pl.clone()),
            vec![jsast::ret(jsast::boolean(false))],
        ),
        jsast::const_("$hb", a.buf()),
        jsast::const_("$pb", b.buf()),
        jsast::const_("$ho", a.off()),
        jsast::const_("$po", b.off()),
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
                                        jsast::index(hb, jsast::binary(BinOp::Add, i, j.clone())),
                                        jsast::index(pb, jsast::binary(BinOp::Add, po, j)),
                                    ),
                                    vec![
                                        jsast::assign_stmt(
                                            jsast::AssignTarget::ident("$ok"),
                                            jsast::boolean(false),
                                        ),
                                        Stmt::Break(None),
                                    ],
                                ),
                                jsast::expr_stmt(jsast::compound_assign(
                                    CompoundOp::Add,
                                    jsast::AssignTarget::ident("$j"),
                                    jsast::num(1),
                                )),
                            ],
                        ),
                        jsast::if_(ok, vec![jsast::ret(jsast::boolean(true))]),
                    ],
                ),
                jsast::expr_stmt(jsast::compound_assign(
                    CompoundOp::Add,
                    jsast::AssignTarget::ident("$i"),
                    jsast::num(1),
                )),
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
    let h = FatStrSliceExpr::from_slice(jsast::id("$h"));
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
                        jsast::AssignTarget::ident("$i"),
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
                        jsast::AssignTarget::ident("$i"),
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
                jsast::binary(BinOp::Gt, end, h.len()),
            ),
            vec![jsast::ret(not_found.clone())],
        ),
        jsast::const_("$hb", h.buf()),
        jsast::const_("$ho", h.off()),
        jsast::if_(
            jsast::binary(BinOp::Lt, ch.clone(), jsast::num(128)),
            ascii_loop,
        ),
        jsast::const_("$p", ByteStrExpr::from_char(ch).into_expr()),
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
                                        jsast::method_call(p, "charCodeAt", vec![j]),
                                    ),
                                    vec![
                                        jsast::assign_stmt(
                                            jsast::AssignTarget::ident("$ok"),
                                            jsast::boolean(false),
                                        ),
                                        Stmt::Break(None),
                                    ],
                                ),
                                jsast::expr_stmt(jsast::compound_assign(
                                    CompoundOp::Add,
                                    jsast::AssignTarget::ident("$j"),
                                    jsast::num(1),
                                )),
                            ],
                        ),
                        jsast::if_(ok, vec![jsast::ret(i)]),
                    ],
                ),
                jsast::expr_stmt(jsast::compound_assign(
                    multi_step,
                    jsast::AssignTarget::ident("$i"),
                    jsast::num(1),
                )),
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
    let h = FatStrSliceExpr::from_slice(jsast::id("$h"));
    let start = jsast::id("$s");
    let end = jsast::id("$e");
    let needle = FatStrSliceExpr::from_slice(jsast::id("$p"));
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
            jsast::binary(BinOp::Gt, end.clone(), h.len()),
            jsast::binary(
                BinOp::Lt,
                jsast::binary(BinOp::Sub, end.clone(), start),
                pl.clone(),
            ),
        ),
    );
    let stmts = vec![
        jsast::const_("$pl", needle.len()),
        jsast::if_(invalid, vec![jsast::ret(not_found.clone())]),
        jsast::const_("$hb", h.buf()),
        jsast::const_("$ho", h.off()),
        jsast::const_("$pb", needle.buf()),
        jsast::const_("$po", needle.off()),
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
                                        jsast::index(pb, jsast::binary(BinOp::Add, po, j)),
                                    ),
                                    vec![
                                        jsast::assign_stmt(
                                            jsast::AssignTarget::ident("$ok"),
                                            jsast::boolean(false),
                                        ),
                                        Stmt::Break(None),
                                    ],
                                ),
                                jsast::expr_stmt(jsast::compound_assign(
                                    CompoundOp::Add,
                                    jsast::AssignTarget::ident("$j"),
                                    jsast::num(1),
                                )),
                            ],
                        ),
                        jsast::if_(ok, vec![jsast::ret(i)]),
                    ],
                ),
                jsast::expr_stmt(jsast::compound_assign(
                    step_i,
                    jsast::AssignTarget::ident("$i"),
                    jsast::num(1),
                )),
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;
    use std::num::NonZeroU64;
    use std::sync::Arc;

    use mires_object::index_vec::IndexVec;
    use mires_object::item::JsName;
    use mires_object::jir::interns::Interns;
    use mires_object::jir::semantic::{
        AbiSignature, BasicBlock, Body, BodySemantic, DefinitionId, FnBody, ItemId, Local,
        LocalRole, Signature, Terminator,
    };
    use mires_object::jir::types::{
        AdtKind, AdtMeta, EnumTagLayout, JsFacts, LayoutFacts, TypeDescriptor, TypeId, TypeKind,
        VariantDescriptor, WireEnumRepr,
    };
    use mires_object::jir::OriginTable;
    use mires_object::object::ItemKind;

    use crate::item::{AllocatorProvider, BodyRef, ItemMap, LinkJir, Linkage, OptimizationInfo};

    const U32: TypeId = TypeId(1);
    const ORDERING: TypeId = TypeId(2);
    const BAD_ORDERING: TypeId = TypeId(3);

    fn base_js(id: TypeId) -> JsFacts {
        JsFacts {
            int: None,
            is_indirect: false,
            needs_clone: false,
            crosses_transparent_union: false,
            transparent: None,
            peeled: id,
            unsized_tail: None,
            enum_repr: None,
            pointer_form: None,
            byte_element: false,
            fields: Vec::new(),
        }
    }

    fn make_ordering_interns(include_greater: bool) -> Interns {
        let mut interns = Interns::new();
        let align4 = NonZeroU64::new(4).unwrap();
        let s_less = interns.intern_str("Less");
        let s_equal = interns.intern_str("Equal");
        let s_greater = interns.intern_str("Greater");
        interns.intern_type(TypeDescriptor {
            id: U32,
            name: None,
            kind: TypeKind::Integer {
                signed: false,
                width: mires_object::jir::types::IntWidth::W32,
            },
            layout: LayoutFacts::sized(4, align4),
            js: base_js(U32),
        });
        let mut variants = vec![
            VariantDescriptor {
                name: s_less,
                fields: Vec::new(),
                logical_discr: -1,
            },
            VariantDescriptor {
                name: s_equal,
                fields: Vec::new(),
                logical_discr: 0,
            },
        ];
        if include_greater {
            variants.push(VariantDescriptor {
                name: s_greater,
                fields: Vec::new(),
                logical_discr: 1,
            });
        }
        let mut ord_js = base_js(ORDERING);
        ord_js.enum_repr = Some(WireEnumRepr::Number {
            width: mires_object::jir::types::IntWidth::W8,
            signed: true,
        });
        interns.intern_type(TypeDescriptor {
            id: ORDERING,
            name: None,
            kind: TypeKind::Adt {
                def: DefinitionId {
                    crate_id: 1,
                    local_hash: 2,
                },
                args: Vec::new(),
                kind: AdtKind::Enum {
                    variants,
                    tag_layout: EnumTagLayout::Direct(mires_object::jir::types::IntWidth::W8),
                    result_ok_variant: None,
                    tag_key: None,
                },
                meta: AdtMeta::default(),
            },
            layout: LayoutFacts::sized(1, NonZeroU64::MIN),
            js: ord_js,
        });
        interns.intern_type(TypeDescriptor {
            id: BAD_ORDERING,
            name: None,
            kind: TypeKind::Tuple(Vec::new()),
            layout: LayoutFacts::zst(),
            js: base_js(BAD_ORDERING),
        });
        interns
    }

    fn make_item_and_body(
        name: &str,
        argc: usize,
        result: TypeId,
        interns: Interns,
    ) -> (LinkItem, Body) {
        let mut interns = interns;
        let path = interns.intern_str("fat_bodies_test.rs");
        let item_id = ItemId {
            definition: DefinitionId {
                crate_id: 1,
                local_hash: 1,
            },
            instantiation: 0,
        };
        let body = Body::Function(FnBody {
            item: item_id,
            semantic: BodySemantic::Ordinary,
            signature: Signature {
                arguments: vec![U32; argc],
                result,
                abi: AbiSignature {
                    parameters: argc as u16,
                    ..AbiSignature::default()
                },
            },
            locals: IndexVec::from(vec![Local {
                role: LocalRole::Return,
                ty: result,
            }]),
            blocks: IndexVec::from(vec![BasicBlock {
                cleanup: false,
                statements: Vec::new(),
                terminator: Terminator::Return,
            }]),
        });
        let item = LinkItem {
            name: JsName::new(name.to_owned()),
            kind: ItemKind::Fn,
            js: String::new(),
            refs: BTreeSet::new(),
            zombies: Vec::new(),
            linkage: Linkage::internal(),
            debug_path: name.to_owned(),
            crate_name: "test".to_owned(),
            synthesized: None,
            map: ItemMap::default(),
            dts: None,
            optimization: OptimizationInfo::default(),
            allocator_provider: AllocatorProvider::Unknown,
            jir: LinkJir::from_decoded(
                crate::jir::summary::ItemSummary::synthetic_available(
                    JsName::from(name),
                    Some(item_id),
                ),
                body.clone(),
                OriginTable::empty(path),
                Arc::new(interns),
            ),
        };
        (item, body)
    }

    fn body_to_js(name: &str, body: &NativeBody) -> String {
        jsast::stmt_to_string(&jsast::function(
            name,
            body.parameters.clone(),
            body.statements.clone(),
        ))
    }

    #[test]
    fn bridged_nstr_predicate_and_fat_slice_to_bstr_match_contract() {
        let bridged = [
            StandardOperation::NativeStrFromStr,
            StandardOperation::NativeStrAsStr,
            StandardOperation::StringAsStr,
            StandardOperation::NativeStrPushStr,
            StandardOperation::NativeStrReplaceSlice,
            StandardOperation::NativeStrToAsciiLowercase,
            StandardOperation::NativeStrToAsciiUppercase,
            StandardOperation::NativeStrRepeat,
            StandardOperation::StrToLowercase,
            StandardOperation::StrToUppercase,
        ];
        for op in bridged {
            assert!(is_fat_str_bridged_nstr_op(op), "{op:?} must be bridged");
        }
        for non_bridged in [
            StandardOperation::BstrEq,
            StandardOperation::BstrCmp,
            StandardOperation::VecLen,
            StandardOperation::F64FromStr,
        ] {
            assert!(
                !is_fat_str_bridged_nstr_op(non_bridged),
                "{non_bridged:?} must not be bridged"
            );
        }

        let js = jsast::expr_to_string(&fat_slice_to_bstr(jsast::id("$s")));
        assert!(js.contains("$s.$l") && js.contains("__rt.bstr_of("), "{js}");
    }

    #[test]
    fn build_fat_str_nstr_bridge_body_emits_every_bridged_operation_with_and_without_capacity() {
        let ops: &[(StandardOperation, usize, &str)] = &[
            (StandardOperation::NativeStrFromStr, 1, "__rt.bstr_of"),
            (StandardOperation::NativeStrAsStr, 1, "__rt.bstr_bytes"),
            (StandardOperation::StringAsStr, 1, "__rt.bstr_bytes"),
            (StandardOperation::NativeStrPushStr, 2, "$p1.$l"),
            (StandardOperation::NativeStrReplaceSlice, 4, ".slice("),
            (
                StandardOperation::NativeStrToAsciiLowercase,
                1,
                "__rt.nstr_ascii_lower",
            ),
            (
                StandardOperation::NativeStrToAsciiUppercase,
                1,
                "__rt.nstr_ascii_upper",
            ),
            (StandardOperation::NativeStrRepeat, 2, "__rt.nstr_repeat"),
            (StandardOperation::StrToLowercase, 1, "__rt.bstr_to_lower"),
            (StandardOperation::StrToUppercase, 1, "__rt.bstr_to_upper"),
        ];

        for &(op, expected_params, needle) in ops {
            for track_cap in [false, true] {
                let nb = build_fat_str_nstr_bridge_body(op, track_cap);
                assert_eq!(nb.parameters.len(), expected_params, "{op:?}");
                let js = body_to_js("bridge", &nb);
                assert!(js.contains(needle), "{op:?} (cap={track_cap}):\n{js}");
                if op == StandardOperation::NativeStrPushStr {
                    assert_eq!(js.contains("__rt.nstr_push"), track_cap, "{js}");
                    assert_eq!(js.contains("$p0.s +="), !track_cap, "{js}");
                }
                if op == StandardOperation::NativeStrReplaceSlice {
                    assert_eq!(js.contains("__rt.nstr_grow"), track_cap, "{js}");
                }
            }
        }
    }

    #[test]
    fn build_fat_str_fast_op_body_covers_all_fast_ops_and_rejects_bad_arity_or_ordering() {
        // 1. BstrEq (2 args valid, 1 arg rejected).
        let (item2, body2) = make_item_and_body("eq", 2, U32, make_ordering_interns(true));
        let (nb, ord) =
            build_fat_str_fast_op_body(StandardOperation::BstrEq, &item2, BodyRef::Decoded(&body2))
                .expect("BstrEq");
        assert!(ord.is_none());
        let eq_js = body_to_js("str_eq", &nb);
        assert!(eq_js.contains("__rt.compare_bytes") && eq_js.contains("$a.$s === undefined"));
        let (item1, body1) = make_item_and_body("eq1", 1, U32, make_ordering_interns(true));
        assert!(build_fat_str_fast_op_body(
            StandardOperation::BstrEq,
            &item1,
            BodyRef::Decoded(&body1)
        )
        .is_none());

        // 2. BstrCmp (valid Ordering -> inline variants; missing Greater / non-enum / bad arity -> None).
        let (item_cmp, body_cmp) =
            make_item_and_body("cmp", 2, ORDERING, make_ordering_interns(true));
        let (nb_cmp, ord_cmp) = build_fat_str_fast_op_body(
            StandardOperation::BstrCmp,
            &item_cmp,
            BodyRef::Decoded(&body_cmp),
        )
        .expect("BstrCmp");
        assert!(
            ord_cmp.is_some(),
            "scalar Ordering variants have no free idents and should be inlineable"
        );
        let cmp_js = body_to_js("str_cmp", &nb_cmp);
        assert!(cmp_js.contains("__rt.compare_bytes") && cmp_js.contains("$al < $bl"));

        let (item_cmp_inc, body_cmp_inc) =
            make_item_and_body("cmp_inc", 2, ORDERING, make_ordering_interns(false));
        assert!(build_fat_str_fast_op_body(
            StandardOperation::BstrCmp,
            &item_cmp_inc,
            BodyRef::Decoded(&body_cmp_inc)
        )
        .is_none());
        let (item_cmp_bad, body_cmp_bad) =
            make_item_and_body("cmp_bad", 2, BAD_ORDERING, make_ordering_interns(true));
        assert!(build_fat_str_fast_op_body(
            StandardOperation::BstrCmp,
            &item_cmp_bad,
            BodyRef::Decoded(&body_cmp_bad)
        )
        .is_none());
        assert!(build_fat_str_fast_op_body(
            StandardOperation::BstrCmp,
            &item1,
            BodyRef::Decoded(&body1)
        )
        .is_none());

        // 3. BstrStartsWith, BstrEndsWith, BstrContains.
        for op in [
            StandardOperation::BstrStartsWith,
            StandardOperation::BstrEndsWith,
            StandardOperation::BstrContains,
        ] {
            let (nb, ord) =
                build_fat_str_fast_op_body(op, &item2, BodyRef::Decoded(&body2)).expect("2-arg op");
            assert!(ord.is_none());
            let js = body_to_js("op", &nb);
            assert!(js.contains("const $pl = $b.$l"), "{op:?}:\n{js}");
            if op == StandardOperation::BstrEndsWith {
                assert!(js.contains("$a.$o + $hl - $pl"), "{js}");
            }
            assert!(
                build_fat_str_fast_op_body(op, &item1, BodyRef::Decoded(&body1)).is_none(),
                "1-arg {op:?} must return None"
            );
        }

        // 4. BstrFindChar, BstrRfindChar, BstrFindStr, BstrRfindStr (4 args valid, 2 args rejected).
        let (item4, body4) = make_item_and_body("find4", 4, U32, make_ordering_interns(true));
        for op in [
            StandardOperation::BstrFindChar,
            StandardOperation::BstrRfindChar,
            StandardOperation::BstrFindStr,
            StandardOperation::BstrRfindStr,
        ] {
            let (nb, ord) =
                build_fat_str_fast_op_body(op, &item4, BodyRef::Decoded(&body4)).expect("4-arg op");
            assert!(ord.is_none());
            assert_eq!(nb.parameters.len(), 4);
            let js = body_to_js("find_op", &nb);
            assert!(js.contains("4294967295"), "{op:?}:\n{js}");
            assert!(
                build_fat_str_fast_op_body(op, &item2, BodyRef::Decoded(&body2)).is_none(),
                "2-arg {op:?} must return None"
            );
        }

        // 5. Non-fast StandardOperation returns None.
        assert!(build_fat_str_fast_op_body(
            StandardOperation::VecLen,
            &item2,
            BodyRef::Decoded(&body2)
        )
        .is_none());
    }
}
