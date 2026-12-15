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
