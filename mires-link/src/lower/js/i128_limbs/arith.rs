//! 128-bit 4-limb arithmetic (`Add`, `Sub`, `Neg`, `Mul`, overflow, saturating) and comparison
//! lowerings.

use mires_jir_ssa::repr::{OpKind, ValueId};
use mires_jsast::jsast::{self, BinOp as JsBinOp, Expr, Stmt};
use mires_object::jir::semantic::{BinaryOp, CastKind};

use super::super::i64_pair::{materialize, Int32Expr};
use super::super::JsCx;
use super::bitwise::{fold_bit_or_i32, fold_shl_i32, shl_limbs_typed};
use super::carriers::{discard_i32_effect, discard_limbs_effects, I128LimbsExpr};

#[derive(Clone, Copy)]
struct LimbStepCfg {
    need_carry: bool,
    need_ovf: bool,
    signed: bool,
}

fn add_limbs_core(
    cx: &mut JsCx<'_>,
    stmts: &mut Vec<Stmt>,
    a: I128LimbsExpr,
    b: I128LimbsExpr,
    need_ovf: bool,
    signed: bool,
) -> (I128LimbsExpr, Option<Expr>) {
    if let (Some(av), Some(bv)) = (a.const_u128(), b.const_u128()) {
        let (res, ovf) = if signed {
            let (r, o) = (av as i128).overflowing_add(bv as i128);
            (r as u128, o)
        } else {
            av.overflowing_add(bv)
        };
        return (
            I128LimbsExpr::literal(res),
            need_ovf.then(|| jsast::boolean(ovf)),
        );
    }
    if !need_ovf {
        if b.is_zero() {
            discard_limbs_effects(stmts, b);
            return (a, None);
        }
        if a.is_zero() {
            discard_limbs_effects(stmts, a);
            return (b, None);
        }
    }

    let [a0, a1, a2, a3] = a.0;
    let [b0, b1, b2, b3] = b.0;
    let mut a_lanes = [a0, a1, a2, a3];
    let mut b_lanes = [b0, b1, b2, b3];
    let mut out = [
        Int32Expr::zero(),
        Int32Expr::zero(),
        Int32Expr::zero(),
        Int32Expr::zero(),
    ];
    let mut carry: Option<Int32Expr> = None;
    let mut ovf_expr: Option<Expr> = None;

    for k in 0..4usize {
        let ak = std::mem::replace(&mut a_lanes[k], Int32Expr::zero());
        let bk = std::mem::replace(&mut b_lanes[k], Int32Expr::zero());
        let cfg = LimbStepCfg {
            need_carry: k < 3,
            need_ovf: need_ovf && k == 3,
            signed,
        };
        let (rk, next_carry, lane_ovf) = add_one_limb(cx, stmts, ak, bk, carry.take(), cfg);
        out[k] = rk;
        carry = next_carry;
        if cfg.need_ovf {
            ovf_expr = lane_ovf;
        }
    }
    (I128LimbsExpr::new(out), ovf_expr)
}

fn add_one_limb(
    cx: &mut JsCx<'_>,
    stmts: &mut Vec<Stmt>,
    ak: Int32Expr,
    bk: Int32Expr,
    c_in: Option<Int32Expr>,
    cfg: LimbStepCfg,
) -> (Int32Expr, Option<Int32Expr>, Option<Expr>) {
    let LimbStepCfg {
        need_carry,
        need_ovf,
        signed,
    } = cfg;
    let az = ak.is_zero();
    let bz = bk.is_zero();
    match c_in {
        None => {
            if az && bz {
                discard_i32_effect(stmts, ak);
                discard_i32_effect(stmts, bk);
                return (
                    Int32Expr::zero(),
                    None,
                    need_ovf.then(|| jsast::boolean(false)),
                );
            }
            if bz {
                discard_i32_effect(stmts, bk);
                return (ak, None, need_ovf.then(|| jsast::boolean(false)));
            }
            if az {
                discard_i32_effect(stmts, ak);
                return (bk, None, need_ovf.then(|| jsast::boolean(false)));
            }
            let ak = if need_carry || need_ovf {
                ak.materialize(cx, stmts)
            } else {
                ak
            };
            let bk = if need_ovf && signed {
                bk.materialize(cx, stmts)
            } else {
                bk
            };
            let sum = Int32Expr::wrap(jsast::binary(
                JsBinOp::Add,
                ak.as_expr().clone(),
                bk.as_expr().clone(),
            ));
            let rk = if need_carry || need_ovf {
                sum.materialize(cx, stmts)
            } else {
                sum
            };
            let next_carry = if need_carry {
                Some(Int32Expr::from_bool(jsast::binary(
                    JsBinOp::Lt,
                    rk.clone().into_u32_expr(),
                    ak.clone().into_u32_expr(),
                )))
            } else {
                None
            };
            let ovf = need_ovf.then(|| {
                if signed {
                    signed_add_ovf(ak, bk, rk.clone())
                } else {
                    jsast::binary(JsBinOp::Lt, rk.clone().into_u32_expr(), ak.into_u32_expr())
                }
            });
            (rk, next_carry, ovf)
        }
        Some(cin) => {
            if az && bz {
                discard_i32_effect(stmts, ak);
                discard_i32_effect(stmts, bk);
                // `0 + 0 + cin <= 1 < 2^31`: never overflows unsigned or signed.
                return (cin, None, need_ovf.then(|| jsast::boolean(false)));
            }
            if bz {
                discard_i32_effect(stmts, bk);
                let ak = if need_carry || need_ovf {
                    ak.materialize(cx, stmts)
                } else {
                    ak
                };
                let sum = Int32Expr::wrap(jsast::binary(
                    JsBinOp::Add,
                    ak.as_expr().clone(),
                    cin.into_expr(),
                ));
                let rk = if need_carry || need_ovf {
                    sum.materialize(cx, stmts)
                } else {
                    sum
                };
                // With `bk == 0` and `cin in {0, 1}`, wrap-around lands on `0 < ak` (never `== ak`).
                let next_carry = if need_carry {
                    Some(Int32Expr::from_bool(jsast::binary(
                        JsBinOp::Lt,
                        rk.clone().into_u32_expr(),
                        ak.clone().into_u32_expr(),
                    )))
                } else {
                    None
                };
                let ovf = need_ovf.then(|| {
                    if signed {
                        signed_add_ovf(ak, Int32Expr::zero(), rk.clone())
                    } else {
                        jsast::binary(JsBinOp::Lt, rk.clone().into_u32_expr(), ak.into_u32_expr())
                    }
                });
                return (rk, next_carry, ovf);
            }
            if az {
                discard_i32_effect(stmts, ak);
                let bk = if need_carry || need_ovf {
                    bk.materialize(cx, stmts)
                } else {
                    bk
                };
                let sum = Int32Expr::wrap(jsast::binary(
                    JsBinOp::Add,
                    bk.as_expr().clone(),
                    cin.into_expr(),
                ));
                let rk = if need_carry || need_ovf {
                    sum.materialize(cx, stmts)
                } else {
                    sum
                };
                let next_carry = if need_carry {
                    Some(Int32Expr::from_bool(jsast::binary(
                        JsBinOp::Lt,
                        rk.clone().into_u32_expr(),
                        bk.clone().into_u32_expr(),
                    )))
                } else {
                    None
                };
                let ovf = need_ovf.then(|| {
                    if signed {
                        signed_add_ovf(Int32Expr::zero(), bk, rk.clone())
                    } else {
                        jsast::binary(JsBinOp::Lt, rk.clone().into_u32_expr(), bk.into_u32_expr())
                    }
                });
                return (rk, next_carry, ovf);
            }
            let ak = if need_carry || need_ovf {
                ak.materialize(cx, stmts)
            } else {
                ak
            };
            let bk = if need_ovf && signed {
                bk.materialize(cx, stmts)
            } else {
                bk
            };
            let cin = if need_carry || (need_ovf && !signed) {
                cin.materialize(cx, stmts)
            } else {
                cin
            };
            let sum = Int32Expr::wrap(jsast::binary(
                JsBinOp::Add,
                jsast::binary(JsBinOp::Add, ak.as_expr().clone(), bk.as_expr().clone()),
                cin.as_expr().clone(),
            ));
            let rk = if need_carry || need_ovf {
                sum.materialize(cx, stmts)
            } else {
                sum
            };
            // Carry propagation: when `bk == -1 (0xffffffff)` and `cin == 1`, `rk === ak` wraps
            // with carry 1. `rk < ak ? 1 : (rk === ak ? cin : 0)` is exact for all `(ak, bk, cin)`.
            let next_carry = if need_carry {
                let lt = jsast::binary(
                    JsBinOp::Lt,
                    rk.clone().into_u32_expr(),
                    ak.clone().into_u32_expr(),
                );
                let eq = jsast::binary(
                    JsBinOp::StrictEq,
                    rk.as_expr().clone(),
                    ak.as_expr().clone(),
                );
                let eq_carry = jsast::cond(eq, cin.as_expr().clone(), jsast::num(0.0));
                Some(Int32Expr::from_i32(jsast::cond(
                    lt,
                    jsast::num(1.0),
                    eq_carry,
                )))
            } else {
                None
            };
            let ovf = need_ovf.then(|| {
                if signed {
                    signed_add_ovf(ak, bk, rk.clone())
                } else {
                    let lt = jsast::binary(
                        JsBinOp::Lt,
                        rk.clone().into_u32_expr(),
                        ak.clone().into_u32_expr(),
                    );
                    let edge = jsast::binary(
                        JsBinOp::And,
                        jsast::binary(JsBinOp::StrictNe, cin.into_expr(), jsast::num(0.0)),
                        jsast::binary(JsBinOp::StrictEq, rk.as_expr().clone(), ak.into_expr()),
                    );
                    jsast::binary(JsBinOp::Or, lt, edge)
                }
            });
            (rk, next_carry, ovf)
        }
    }
}

fn signed_add_ovf(a3: Int32Expr, b3: Int32Expr, r3: Int32Expr) -> Expr {
    let ax = if a3.is_zero() {
        r3.as_expr().clone()
    } else {
        jsast::binary(JsBinOp::BitXor, a3.into_expr(), r3.as_expr().clone())
    };
    let bx = if b3.is_zero() {
        r3.into_expr()
    } else {
        jsast::binary(JsBinOp::BitXor, b3.into_expr(), r3.into_expr())
    };
    jsast::binary(
        JsBinOp::Lt,
        jsast::binary(JsBinOp::BitAnd, ax, bx),
        jsast::num(0.0),
    )
}

fn add_limbs_typed(
    cx: &mut JsCx<'_>,
    stmts: &mut Vec<Stmt>,
    a: I128LimbsExpr,
    b: I128LimbsExpr,
) -> I128LimbsExpr {
    add_limbs_core(cx, stmts, a, b, false, false).0
}

pub fn add_limbs(
    cx: &mut JsCx<'_>,
    stmts: &mut Vec<Stmt>,
    a: [Expr; 4],
    b: [Expr; 4],
) -> [Expr; 4] {
    add_limbs_typed(
        cx,
        stmts,
        I128LimbsExpr::from_array(a),
        I128LimbsExpr::from_array(b),
    )
    .into_array()
}

fn sub_limbs_core(
    cx: &mut JsCx<'_>,
    stmts: &mut Vec<Stmt>,
    a: I128LimbsExpr,
    b: I128LimbsExpr,
    need_ovf: bool,
    signed: bool,
) -> (I128LimbsExpr, Option<Expr>) {
    if let (Some(av), Some(bv)) = (a.const_u128(), b.const_u128()) {
        let (res, ovf) = if signed {
            let (r, o) = (av as i128).overflowing_sub(bv as i128);
            (r as u128, o)
        } else {
            av.overflowing_sub(bv)
        };
        return (
            I128LimbsExpr::literal(res),
            need_ovf.then(|| jsast::boolean(ovf)),
        );
    }
    if !need_ovf && b.is_zero() {
        discard_limbs_effects(stmts, b);
        return (a, None);
    }

    let [a0, a1, a2, a3] = a.0;
    let [b0, b1, b2, b3] = b.0;
    let mut a_lanes = [a0, a1, a2, a3];
    let mut b_lanes = [b0, b1, b2, b3];
    let mut out = [
        Int32Expr::zero(),
        Int32Expr::zero(),
        Int32Expr::zero(),
        Int32Expr::zero(),
    ];
    let mut borrow: Option<Int32Expr> = None;
    let mut ovf_expr: Option<Expr> = None;

    for k in 0..4usize {
        let ak = std::mem::replace(&mut a_lanes[k], Int32Expr::zero());
        let bk = std::mem::replace(&mut b_lanes[k], Int32Expr::zero());
        let cfg = LimbStepCfg {
            need_carry: k < 3,
            need_ovf: need_ovf && k == 3,
            signed,
        };
        let (rk, next_borrow, lane_ovf) = sub_one_limb(cx, stmts, ak, bk, borrow.take(), cfg);
        out[k] = rk;
        borrow = next_borrow;
        if cfg.need_ovf {
            ovf_expr = lane_ovf;
        }
    }
    (I128LimbsExpr::new(out), ovf_expr)
}

fn sub_one_limb(
    cx: &mut JsCx<'_>,
    stmts: &mut Vec<Stmt>,
    ak: Int32Expr,
    bk: Int32Expr,
    b_in: Option<Int32Expr>,
    cfg: LimbStepCfg,
) -> (Int32Expr, Option<Int32Expr>, Option<Expr>) {
    let LimbStepCfg {
        need_carry: need_borrow,
        need_ovf,
        signed,
    } = cfg;
    let az = ak.is_zero();
    let bz = bk.is_zero();
    match b_in {
        None => {
            if bz {
                discard_i32_effect(stmts, bk);
                return (ak, None, need_ovf.then(|| jsast::boolean(false)));
            }
            let ak = if need_borrow || need_ovf {
                ak.materialize(cx, stmts)
            } else {
                ak
            };
            let bk = if need_borrow || need_ovf {
                bk.materialize(cx, stmts)
            } else {
                bk
            };
            let diff = Int32Expr::wrap(jsast::binary(
                JsBinOp::Sub,
                ak.as_expr().clone(),
                bk.as_expr().clone(),
            ));
            let rk = if need_ovf && signed {
                diff.materialize(cx, stmts)
            } else {
                diff
            };
            let next_borrow = if need_borrow {
                Some(Int32Expr::from_bool(jsast::binary(
                    JsBinOp::Lt,
                    ak.clone().into_u32_expr(),
                    bk.clone().into_u32_expr(),
                )))
            } else {
                None
            };
            let ovf = need_ovf.then(|| {
                if signed {
                    signed_sub_ovf(ak, bk, rk.clone())
                } else {
                    jsast::binary(JsBinOp::Lt, ak.into_u32_expr(), bk.into_u32_expr())
                }
            });
            (rk, next_borrow, ovf)
        }
        Some(bin) => {
            if az && bz {
                discard_i32_effect(stmts, ak);
                discard_i32_effect(stmts, bk);
                let bin = if need_borrow || (need_ovf && !signed) {
                    bin.materialize(cx, stmts)
                } else {
                    bin
                };
                let rk = Int32Expr::wrap(jsast::neg(bin.as_expr().clone()));
                let next_borrow = if need_borrow { Some(bin.clone()) } else { None };
                let ovf = need_ovf.then(|| {
                    if signed {
                        jsast::boolean(false)
                    } else {
                        jsast::binary(JsBinOp::StrictNe, bin.into_expr(), jsast::num(0.0))
                    }
                });
                return (rk, next_borrow, ovf);
            }
            if bz {
                discard_i32_effect(stmts, bk);
                let ak = if need_borrow || need_ovf {
                    ak.materialize(cx, stmts)
                } else {
                    ak
                };
                let bin = if need_borrow || (need_ovf && !signed) {
                    bin.materialize(cx, stmts)
                } else {
                    bin
                };
                let diff = Int32Expr::wrap(jsast::binary(
                    JsBinOp::Sub,
                    ak.as_expr().clone(),
                    bin.as_expr().clone(),
                ));
                let rk = if need_ovf && signed {
                    diff.materialize(cx, stmts)
                } else {
                    diff
                };
                let next_borrow = if need_borrow {
                    Some(Int32Expr::from_i32(jsast::cond(
                        jsast::binary(JsBinOp::StrictEq, ak.as_expr().clone(), jsast::num(0.0)),
                        bin.as_expr().clone(),
                        jsast::num(0.0),
                    )))
                } else {
                    None
                };
                let ovf = need_ovf.then(|| {
                    if signed {
                        signed_sub_ovf(ak, Int32Expr::zero(), rk.clone())
                    } else {
                        jsast::binary(
                            JsBinOp::And,
                            jsast::binary(JsBinOp::StrictNe, bin.into_expr(), jsast::num(0.0)),
                            jsast::binary(JsBinOp::StrictEq, ak.into_expr(), jsast::num(0.0)),
                        )
                    }
                });
                return (rk, next_borrow, ovf);
            }
            let ak = if need_borrow || need_ovf {
                ak.materialize(cx, stmts)
            } else {
                ak
            };
            let bk = if need_borrow || need_ovf {
                bk.materialize(cx, stmts)
            } else {
                bk
            };
            let bin = if need_borrow || (need_ovf && !signed) {
                bin.materialize(cx, stmts)
            } else {
                bin
            };
            let diff = Int32Expr::wrap(jsast::binary(
                JsBinOp::Sub,
                jsast::binary(JsBinOp::Sub, ak.as_expr().clone(), bk.as_expr().clone()),
                bin.as_expr().clone(),
            ));
            let rk = if need_ovf && signed {
                diff.materialize(cx, stmts)
            } else {
                diff
            };
            // Borrow propagation: `ak < bk + bin` iff `ak < bk || (ak === bk && bin !== 0)`.
            let next_borrow = if need_borrow {
                let lt = jsast::binary(
                    JsBinOp::Lt,
                    ak.clone().into_u32_expr(),
                    bk.clone().into_u32_expr(),
                );
                let eq = jsast::binary(
                    JsBinOp::StrictEq,
                    ak.as_expr().clone(),
                    bk.as_expr().clone(),
                );
                let eq_borrow = jsast::cond(eq, bin.as_expr().clone(), jsast::num(0.0));
                Some(Int32Expr::from_i32(jsast::cond(
                    lt,
                    jsast::num(1.0),
                    eq_borrow,
                )))
            } else {
                None
            };
            let ovf = need_ovf.then(|| {
                if signed {
                    signed_sub_ovf(ak, bk, rk.clone())
                } else {
                    let lt = jsast::binary(
                        JsBinOp::Lt,
                        ak.clone().into_u32_expr(),
                        bk.clone().into_u32_expr(),
                    );
                    let edge = jsast::binary(
                        JsBinOp::And,
                        jsast::binary(JsBinOp::StrictNe, bin.into_expr(), jsast::num(0.0)),
                        jsast::binary(JsBinOp::StrictEq, ak.into_expr(), bk.into_expr()),
                    );
                    jsast::binary(JsBinOp::Or, lt, edge)
                }
            });
            (rk, next_borrow, ovf)
        }
    }
}

fn signed_sub_ovf(a3: Int32Expr, b3: Int32Expr, r3: Int32Expr) -> Expr {
    let ab = if a3.is_zero() {
        b3.into_expr()
    } else if b3.is_zero() {
        a3.as_expr().clone()
    } else {
        jsast::binary(JsBinOp::BitXor, a3.as_expr().clone(), b3.into_expr())
    };
    let ar = if a3.is_zero() {
        r3.into_expr()
    } else {
        jsast::binary(JsBinOp::BitXor, a3.into_expr(), r3.into_expr())
    };
    jsast::binary(
        JsBinOp::Lt,
        jsast::binary(JsBinOp::BitAnd, ab, ar),
        jsast::num(0.0),
    )
}

pub fn sub_limbs(
    cx: &mut JsCx<'_>,
    stmts: &mut Vec<Stmt>,
    a: [Expr; 4],
    b: [Expr; 4],
) -> [Expr; 4] {
    sub_limbs_core(
        cx,
        stmts,
        I128LimbsExpr::from_array(a),
        I128LimbsExpr::from_array(b),
        false,
        false,
    )
    .0
    .into_array()
}

fn neg_limbs_typed(cx: &mut JsCx<'_>, stmts: &mut Vec<Stmt>, a: I128LimbsExpr) -> I128LimbsExpr {
    if let Some(av) = a.const_u128() {
        return I128LimbsExpr::literal(av.wrapping_neg());
    }
    let [a0, a1, a2, a3] = a.0;
    let a0 = a0.materialize(cx, stmts);
    let r0 = Int32Expr::wrap(jsast::neg(a0.as_expr().clone()));
    let c0 = Int32Expr::from_bool(jsast::binary(
        JsBinOp::StrictEq,
        a0.into_expr(),
        jsast::num(0.0),
    ))
    .materialize(cx, stmts);

    let a1 = a1.materialize(cx, stmts);
    let r1 = Int32Expr::wrap(jsast::binary(
        JsBinOp::Add,
        jsast::bit_not(a1.as_expr().clone()),
        c0.as_expr().clone(),
    ));
    let c1 = Int32Expr::from_i32(jsast::cond(
        jsast::binary(JsBinOp::StrictEq, a1.into_expr(), jsast::num(0.0)),
        c0.into_expr(),
        jsast::num(0.0),
    ))
    .materialize(cx, stmts);

    let a2 = a2.materialize(cx, stmts);
    let r2 = Int32Expr::wrap(jsast::binary(
        JsBinOp::Add,
        jsast::bit_not(a2.as_expr().clone()),
        c1.as_expr().clone(),
    ));
    let c2 = Int32Expr::from_i32(jsast::cond(
        jsast::binary(JsBinOp::StrictEq, a2.into_expr(), jsast::num(0.0)),
        c1.into_expr(),
        jsast::num(0.0),
    ));

    let r3 = Int32Expr::wrap(jsast::binary(
        JsBinOp::Add,
        jsast::bit_not(a3.into_expr()),
        c2.into_expr(),
    ));
    I128LimbsExpr::new([r0, r1, r2, r3])
}

pub fn neg_limbs(cx: &mut JsCx<'_>, stmts: &mut Vec<Stmt>, a: [Expr; 4]) -> [Expr; 4] {
    neg_limbs_typed(cx, stmts, I128LimbsExpr::from_array(a)).into_array()
}

pub fn with_overflow_limbs(
    cx: &mut JsCx<'_>,
    stmts: &mut Vec<Stmt>,
    op: BinaryOp,
    signed: bool,
    a: [Expr; 4],
    b: [Expr; 4],
) -> ([Expr; 4], Expr) {
    let a = I128LimbsExpr::from_array(a);
    let b = I128LimbsExpr::from_array(b);
    let (res, ovf) = match op {
        BinaryOp::AddWithOverflow => add_limbs_core(cx, stmts, a, b, true, signed),
        BinaryOp::SubWithOverflow => sub_limbs_core(cx, stmts, a, b, true, signed),
        _ => unreachable!(),
    };
    (res.into_array(), ovf.expect("overflow requested"))
}

pub fn saturating_limbs(
    cx: &mut JsCx<'_>,
    stmts: &mut Vec<Stmt>,
    add: bool,
    signed: bool,
    a: [Expr; 4],
    b: [Expr; 4],
) -> [Expr; 4] {
    let op = if add {
        BinaryOp::AddWithOverflow
    } else {
        BinaryOp::SubWithOverflow
    };
    let (res_arr, ovf) = with_overflow_limbs(cx, stmts, op, signed, a, b);
    let ovf = materialize(cx, stmts, ovf);
    let [r0, r1, r2, r3] = I128LimbsExpr::from_array(res_arr).0;
    if !signed {
        let sat = Int32Expr::lit(if add { -1 } else { 0 });
        return [
            jsast::cond(ovf.clone(), sat.as_expr().clone(), r0.into_expr()),
            jsast::cond(ovf.clone(), sat.as_expr().clone(), r1.into_expr()),
            jsast::cond(ovf.clone(), sat.as_expr().clone(), r2.into_expr()),
            jsast::cond(ovf, sat.into_expr(), r3.into_expr()),
        ];
    }
    let r3 = r3.materialize(cx, stmts);
    let sign_mask = Int32Expr::from_i32(jsast::binary(
        JsBinOp::Shr,
        r3.as_expr().clone(),
        jsast::num(31.0),
    ))
    .materialize(cx, stmts);
    let sat_hi = jsast::binary(
        JsBinOp::BitXor,
        sign_mask.as_expr().clone(),
        jsast::num(f64::from(i32::MIN)),
    );
    [
        jsast::cond(ovf.clone(), sign_mask.as_expr().clone(), r0.into_expr()),
        jsast::cond(ovf.clone(), sign_mask.as_expr().clone(), r1.into_expr()),
        jsast::cond(ovf.clone(), sign_mask.into_expr(), r2.into_expr()),
        jsast::cond(ovf, sat_hi, r3.into_expr()),
    ]
}

fn canonical_mul128_source(cx: &JsCx<'_>, mut v: ValueId) -> Option<ValueId> {
    for _ in 0..8 {
        if cx.env.i128_analysis.setfield_bases.contains(&v) {
            return None;
        }
        let Some(def) = cx.def_of(v) else {
            return Some(v);
        };
        match &def.kind {
            OpKind::Copy(src) | OpKind::Move(src) => v = *src,
            OpKind::Cast {
                kind: CastKind::IntToInt | CastKind::Transmute | CastKind::Subtype,
                v: src,
                from,
                to,
            } if super::is_i128(cx.table, *from) && super::is_i128(cx.table, *to) => {
                v = *src;
            }
            _ => return Some(v),
        }
    }
    (!cx.env.i128_analysis.setfield_bases.contains(&v)).then_some(v)
}

fn split_limb_u16_halves(
    cx: &mut JsCx<'_>,
    stmts: &mut Vec<Stmt>,
    lane: Int32Expr,
    canon: Option<ValueId>,
    limb_idx: u8,
) -> (Int32Expr, Int32Expr) {
    if let Some(v) = lane.const_val() {
        return (
            Int32Expr::lit(v & 0xffff),
            Int32Expr::lit(((v as u32) >> 16) as i32),
        );
    }
    if let Some(canon) = canon {
        if let Some((lo16, hi16)) = cx.state.mul128_u16_halves.get(&(canon, limb_idx)) {
            return (
                Int32Expr::ident(lo16.clone()),
                Int32Expr::ident(hi16.clone()),
            );
        }
        let lane = lane.materialize(cx, stmts);
        let (bind0, id0) = cx.temp_var(jsast::binary(
            JsBinOp::BitAnd,
            lane.as_expr().clone(),
            jsast::num(65535.0),
        ));
        let (bind1, id1) = cx.temp_var(jsast::binary(
            JsBinOp::UShr,
            lane.into_expr(),
            jsast::num(16.0),
        ));
        stmts.push(bind0);
        stmts.push(bind1);
        cx.state
            .mul128_u16_halves
            .insert((canon, limb_idx), (id0.clone(), id1.clone()));
        return (Int32Expr::ident(id0), Int32Expr::ident(id1));
    }
    let lane = lane.materialize(cx, stmts);
    let lo16 = Int32Expr::from_i32(jsast::binary(
        JsBinOp::BitAnd,
        lane.as_expr().clone(),
        jsast::num(65535.0),
    ))
    .materialize(cx, stmts);
    let hi16 = Int32Expr::from_i32(jsast::binary(
        JsBinOp::UShr,
        lane.into_expr(),
        jsast::num(16.0),
    ))
    .materialize(cx, stmts);
    (lo16, hi16)
}

fn mask16_i32(x: Int32Expr) -> Int32Expr {
    match x.const_val() {
        Some(v) => Int32Expr::lit(v & 0xffff),
        None => Int32Expr::from_i32(jsast::binary(
            JsBinOp::BitAnd,
            x.into_expr(),
            jsast::num(65535.0),
        )),
    }
}

fn ushr16_i32(x: Int32Expr) -> Int32Expr {
    match x.const_val() {
        Some(v) => Int32Expr::lit(((v as u32) >> 16) as i32),
        None => Int32Expr::from_i32(jsast::binary(
            JsBinOp::UShr,
            x.into_expr(),
            jsast::num(16.0),
        )),
    }
}

fn imul16_i32(x: Int32Expr, y: Int32Expr) -> Int32Expr {
    match (x.const_val(), y.const_val()) {
        (Some(0), _) | (_, Some(0)) => Int32Expr::zero(),
        (Some(1), _) => y,
        (_, Some(1)) => x,
        (Some(xv), Some(yv)) => Int32Expr::lit(xv.wrapping_mul(yv)),
        _ => Int32Expr::from_i32(jsast::imul(x.into_expr(), y.into_expr())),
    }
}

fn apply_zero_mask(stmts: &mut Vec<Stmt>, mut limbs: I128LimbsExpr, mask: u8) -> I128LimbsExpr {
    for (k, limb) in limbs.0.iter_mut().enumerate() {
        if (mask & (1 << k)) != 0 && !limb.is_zero() {
            let old = std::mem::replace(limb, Int32Expr::zero());
            discard_i32_effect(stmts, old);
        }
    }
    limbs
}

/// Pure-Smi 8x8 16-bit schoolbook 128-bit wrapping multiply with automatic zero-limb and constant
/// pruning plus per-block 16-bit half caching.
///
/// Soundness invariant: `Math.imul(65535, 65535)` is signed `-131071` in JS, so every partial
/// product `p` is immediately decomposed into non-negative `p & 65535` (in `[0, 65535]`) and
/// `p >>> 16` (in `[0, 65534]`). Peak column sum is at most `983,031 < 2^20` (pure V8/JSC Smi,
/// zero `Float64`, zero overflow).
fn mul_limbs_typed(
    cx: &mut JsCx<'_>,
    stmts: &mut Vec<Stmt>,
    a: I128LimbsExpr,
    b: I128LimbsExpr,
    lhs_val: Option<ValueId>,
    rhs_val: Option<ValueId>,
) -> I128LimbsExpr {
    let a_zmask = lhs_val.map_or(0, |v| cx.env.i128_analysis.zero_mask(v));
    let b_zmask = rhs_val.map_or(0, |v| cx.env.i128_analysis.zero_mask(v));
    let a = apply_zero_mask(stmts, a, a_zmask);
    let b = apply_zero_mask(stmts, b, b_zmask);

    if let (Some(av), Some(bv)) = (a.const_u128(), b.const_u128()) {
        return I128LimbsExpr::literal(av.wrapping_mul(bv));
    }
    if a.is_zero() || b.is_zero() {
        discard_limbs_effects(stmts, a);
        discard_limbs_effects(stmts, b);
        return I128LimbsExpr::zero();
    }
    if b.is_one() {
        return a;
    }
    if a.is_one() {
        return b;
    }
    if b.const_u128() == Some(u128::MAX) {
        return neg_limbs_typed(cx, stmts, a);
    }
    if a.const_u128() == Some(u128::MAX) {
        return neg_limbs_typed(cx, stmts, b);
    }
    if let Some(c) = b.const_u128().filter(|c| c.is_power_of_two()) {
        return shl_limbs_typed(cx, stmts, a, Int32Expr::lit(c.trailing_zeros() as i32));
    }
    if let Some(c) = a.const_u128().filter(|c| c.is_power_of_two()) {
        return shl_limbs_typed(cx, stmts, b, Int32Expr::lit(c.trailing_zeros() as i32));
    }

    // Identify which 16-bit halves can possibly be non-zero before emitting splits.
    let half_nonzero = |limbs: &I128LimbsExpr| -> [bool; 8] {
        let mut nz = [false; 8];
        for k in 0..4usize {
            match limbs.0[k].const_val() {
                Some(v) => {
                    nz[2 * k] = (v & 0xffff) != 0;
                    nz[2 * k + 1] = ((v as u32) >> 16) != 0;
                }
                None => {
                    nz[2 * k] = true;
                    nz[2 * k + 1] = true;
                }
            }
        }
        nz
    };
    let a_nz = half_nonzero(&a);
    let b_nz = half_nonzero(&b);
    let mut a_needed = [false; 4];
    let mut b_needed = [false; 4];
    for i in 0..8usize {
        if !a_nz[i] {
            continue;
        }
        for j in 0..(8 - i) {
            if b_nz[j] {
                a_needed[i / 2] = true;
                b_needed[j / 2] = true;
            }
        }
    }

    let a_canon = lhs_val.and_then(|v| canonical_mul128_source(cx, v));
    let b_canon = rhs_val.and_then(|v| canonical_mul128_source(cx, v));
    let mut ah: [Int32Expr; 8] = std::array::from_fn(|_| Int32Expr::zero());
    let mut bh: [Int32Expr; 8] = std::array::from_fn(|_| Int32Expr::zero());
    for (k, lane) in a.0.into_iter().enumerate() {
        if a_needed[k] {
            let (lo, hi) = split_limb_u16_halves(cx, stmts, lane, a_canon, k as u8);
            ah[2 * k] = lo;
            ah[2 * k + 1] = hi;
        } else {
            discard_i32_effect(stmts, lane);
        }
    }
    for (k, lane) in b.0.into_iter().enumerate() {
        if b_needed[k] {
            let (lo, hi) = split_limb_u16_halves(cx, stmts, lane, b_canon, k as u8);
            bh[2 * k] = lo;
            bh[2 * k + 1] = hi;
        } else {
            discard_i32_effect(stmts, lane);
        }
    }

    let mut out = [
        Int32Expr::zero(),
        Int32Expr::zero(),
        Int32Expr::zero(),
        Int32Expr::zero(),
    ];
    let mut carry: Option<Int32Expr> = None;
    let mut prev_hi_terms: Vec<Int32Expr> = Vec::new();
    let mut even_lo = Int32Expr::zero();

    for col in 0..8usize {
        let mut col_terms: Vec<Int32Expr> = Vec::with_capacity(col * 2 + 2);
        if let Some(c) = carry.take() {
            if !c.is_zero() {
                col_terms.push(c);
            }
        }
        col_terms.append(&mut prev_hi_terms);
        let mut next_hi_terms: Vec<Int32Expr> = Vec::with_capacity(col + 1);

        for (i, ai) in ah.iter().enumerate().take(col + 1) {
            let j = col - i;
            if ai.is_zero() || bh[j].is_zero() {
                continue;
            }
            if let (Some(av), Some(bv)) = (ai.const_val(), bh[j].const_val()) {
                let prod = (av as u32) * (bv as u32);
                let lo = (prod & 0xffff) as i32;
                let hi = (prod >> 16) as i32;
                if lo != 0 {
                    col_terms.push(Int32Expr::lit(lo));
                }
                if col < 7 && hi != 0 {
                    next_hi_terms.push(Int32Expr::lit(hi));
                }
            } else if col == 7 {
                // Top 16 bits of the 128-bit product: only low 16 bits contribute.
                col_terms.push(mask16_i32(imul16_i32(ai.clone(), bh[j].clone())));
            } else {
                let p = imul16_i32(ai.clone(), bh[j].clone()).materialize(cx, stmts);
                col_terms.push(mask16_i32(p.clone()));
                next_hi_terms.push(ushr16_i32(p));
            }
        }
        prev_hi_terms = next_hi_terms;

        let mut const_sum: u32 = 0;
        let mut dyn_terms: Vec<Int32Expr> = Vec::with_capacity(col_terms.len());
        for t in col_terms {
            if let Some(v) = t.const_val() {
                const_sum = const_sum.wrapping_add(v as u32);
            } else {
                dyn_terms.push(t);
            }
        }

        let (col_val, next_carry) = if dyn_terms.is_empty() {
            let lo = Int32Expr::lit((const_sum & 0xffff) as i32);
            let hi = (col < 7 && (const_sum >> 16) != 0)
                .then(|| Int32Expr::lit((const_sum >> 16) as i32));
            (lo, hi)
        } else if dyn_terms.len() == 1 && const_sum == 0 {
            // Single dynamic term is already in `[0, 65535]`, so carry out is statically 0.
            (dyn_terms.pop().expect("len 1"), None)
        } else {
            let mut iter = dyn_terms.into_iter().map(Int32Expr::into_expr);
            let first = iter.next().expect("non-empty");
            let mut sum_expr = iter.fold(first, |acc, t| jsast::binary(JsBinOp::Add, acc, t));
            if const_sum != 0 {
                sum_expr = jsast::binary(JsBinOp::Add, sum_expr, jsast::num(f64::from(const_sum)));
            }
            let sum_i32 = Int32Expr::wrap(sum_expr);
            if col < 7 {
                let mat = sum_i32.materialize(cx, stmts);
                let hi = ushr16_i32(mat.clone());
                let lo = if col.is_multiple_of(2) {
                    mask16_i32(mat)
                } else {
                    mat
                };
                (lo, Some(hi))
            } else {
                (sum_i32, None)
            }
        };
        carry = next_carry;

        if col.is_multiple_of(2) {
            even_lo = col_val;
        } else {
            let hi_part = fold_shl_i32(col_val, Int32Expr::lit(16));
            out[col / 2] =
                fold_bit_or_i32(std::mem::replace(&mut even_lo, Int32Expr::zero()), hi_part);
        }
    }
    I128LimbsExpr::new(out)
}

pub fn mul_limbs(
    cx: &mut JsCx<'_>,
    stmts: &mut Vec<Stmt>,
    a: [Expr; 4],
    b: [Expr; 4],
) -> [Expr; 4] {
    mul_limbs_typed(
        cx,
        stmts,
        I128LimbsExpr::from_array(a),
        I128LimbsExpr::from_array(b),
        None,
        None,
    )
    .into_array()
}

pub fn mul_limbs_values(
    cx: &mut JsCx<'_>,
    stmts: &mut Vec<Stmt>,
    lhs_val: ValueId,
    rhs_val: ValueId,
    a: [Expr; 4],
    b: [Expr; 4],
) -> [Expr; 4] {
    mul_limbs_typed(
        cx,
        stmts,
        I128LimbsExpr::from_array(a),
        I128LimbsExpr::from_array(b),
        Some(lhs_val),
        Some(rhs_val),
    )
    .into_array()
}

fn cmp_limbs_typed(
    cx: &mut JsCx<'_>,
    stmts: &mut Vec<Stmt>,
    op: BinaryOp,
    signed: bool,
    a: I128LimbsExpr,
    b: I128LimbsExpr,
) -> Expr {
    if matches!(op, BinaryOp::Eq | BinaryOp::Ne) {
        if a.is_zero() || b.is_zero() {
            let x = if b.is_zero() { a } else { b };
            let non_zero: Vec<Expr> =
                x.0.into_iter()
                    .filter(|l| !l.is_zero())
                    .map(Int32Expr::into_expr)
                    .collect();
            let cmp = if op == BinaryOp::Eq {
                JsBinOp::StrictEq
            } else {
                JsBinOp::StrictNe
            };
            let mut iter = non_zero.into_iter();
            let Some(first) = iter.next() else {
                return jsast::boolean(op == BinaryOp::Eq);
            };
            let ored = iter.fold(first, |acc, l| jsast::binary(JsBinOp::BitOr, acc, l));
            return jsast::binary(cmp, ored, jsast::num(0.0));
        }
        let (cmp_op, join_op) = if op == BinaryOp::Eq {
            (JsBinOp::StrictEq, JsBinOp::And)
        } else {
            (JsBinOp::StrictNe, JsBinOp::Or)
        };
        let mut checks = Vec::with_capacity(4);
        let mut pairs = a.0.into_iter().zip(b.0);
        while let Some((la, lb)) = pairs.next() {
            if let (Some(av), Some(bv)) = (la.const_val(), lb.const_val()) {
                if av != bv {
                    for (ra, rb) in pairs {
                        discard_i32_effect(stmts, ra);
                        discard_i32_effect(stmts, rb);
                    }
                    return jsast::boolean(op == BinaryOp::Ne);
                }
                continue;
            }
            checks.push(jsast::binary(cmp_op, la.into_expr(), lb.into_expr()));
        }
        let mut iter = checks.into_iter();
        let Some(first) = iter.next() else {
            return jsast::boolean(op == BinaryOp::Eq);
        };
        return iter.fold(first, |acc, c| jsast::binary(join_op, acc, c));
    }

    let js_ord = match op {
        BinaryOp::Lt => JsBinOp::Lt,
        BinaryOp::Le => JsBinOp::Le,
        BinaryOp::Gt => JsBinOp::Gt,
        BinaryOp::Ge => JsBinOp::Ge,
        _ => unreachable!(),
    };
    let strict_ord = match op {
        BinaryOp::Lt | BinaryOp::Le => JsBinOp::Lt,
        BinaryOp::Gt | BinaryOp::Ge => JsBinOp::Gt,
        _ => unreachable!(),
    };

    let mut active: Vec<(usize, Int32Expr, Int32Expr)> = Vec::with_capacity(4);
    for (idx, (la, lb)) in a.0.into_iter().zip(b.0).enumerate() {
        if let (Some(av), Some(bv)) = (la.const_val(), lb.const_val()) {
            if av == bv {
                continue;
            }
        }
        active.push((idx, la, lb));
    }
    if active.is_empty() {
        return jsast::boolean(matches!(op, BinaryOp::Le | BinaryOp::Ge));
    }
    // Materialize every limb above the lowest active limb since each is read twice (`!==` and `<`/`>`).
    for (pos, (_, la, lb)) in active.iter_mut().enumerate() {
        if pos > 0 {
            let ta = std::mem::replace(la, Int32Expr::zero());
            *la = ta.materialize(cx, stmts);
            let tb = std::mem::replace(lb, Int32Expr::zero());
            *lb = tb.materialize(cx, stmts);
        }
    }
    // Build nested ternary from lowest active limb upward to highest active limb.
    let mut iter = active.into_iter();
    let (low_idx, low_a, low_b) = iter.next().expect("non-empty");
    let low_signed = signed && low_idx == 3;
    let mut acc = if low_signed {
        jsast::binary(js_ord, low_a.into_expr(), low_b.into_expr())
    } else {
        jsast::binary(js_ord, low_a.into_u32_expr(), low_b.into_u32_expr())
    };
    for (idx, la, lb) in iter {
        let ne = jsast::binary(
            JsBinOp::StrictNe,
            la.as_expr().clone(),
            lb.as_expr().clone(),
        );
        // Limb 3 is signed iff `signed`; limbs 0, 1, 2 are ALWAYS unsigned (`>>> 0`).
        let ord = if signed && idx == 3 {
            jsast::binary(strict_ord, la.into_expr(), lb.into_expr())
        } else {
            jsast::binary(strict_ord, la.into_u32_expr(), lb.into_u32_expr())
        };
        acc = jsast::cond(ne, ord, acc);
    }
    acc
}

pub fn cmp_limbs(
    cx: &mut JsCx<'_>,
    stmts: &mut Vec<Stmt>,
    op: BinaryOp,
    signed: bool,
    a: [Expr; 4],
    b: [Expr; 4],
) -> Expr {
    cmp_limbs_typed(
        cx,
        stmts,
        op,
        signed,
        I128LimbsExpr::from_array(a),
        I128LimbsExpr::from_array(b),
    )
}

pub fn min_max_limbs(
    cx: &mut JsCx<'_>,
    stmts: &mut Vec<Stmt>,
    is_max: bool,
    signed: bool,
    a: [Expr; 4],
    b: [Expr; 4],
) -> [Expr; 4] {
    let a = I128LimbsExpr::from_array(a).materialize(cx, stmts);
    let b = I128LimbsExpr::from_array(b).materialize(cx, stmts);
    let cmp_op = if is_max { BinaryOp::Gt } else { BinaryOp::Lt };
    let cmp = cmp_limbs_typed(cx, stmts, cmp_op, signed, a.clone(), b.clone());
    let pick_a = materialize(cx, stmts, cmp);
    let [a0, a1, a2, a3] = a.0;
    let [b0, b1, b2, b3] = b.0;
    [
        jsast::cond(pick_a.clone(), a0.into_expr(), b0.into_expr()),
        jsast::cond(pick_a.clone(), a1.into_expr(), b1.into_expr()),
        jsast::cond(pick_a.clone(), a2.into_expr(), b2.into_expr()),
        jsast::cond(pick_a, a3.into_expr(), b3.into_expr()),
    ]
}

pub fn three_way_ordering_limbs(
    cx: &mut JsCx<'_>,
    stmts: &mut Vec<Stmt>,
    signed: bool,
    a: [Expr; 4],
    b: [Expr; 4],
    [less, equal, greater]: [Expr; 3],
) -> Expr {
    let a = I128LimbsExpr::from_array(a).materialize(cx, stmts);
    let b = I128LimbsExpr::from_array(b).materialize(cx, stmts);
    let mut acc = equal;
    for idx in 0..4usize {
        let la = &a.0[idx];
        let lb = &b.0[idx];
        let ne = jsast::binary(
            JsBinOp::StrictNe,
            la.as_expr().clone(),
            lb.as_expr().clone(),
        );
        let lt = if signed && idx == 3 {
            jsast::binary(JsBinOp::Lt, la.as_expr().clone(), lb.as_expr().clone())
        } else {
            jsast::binary(
                JsBinOp::Lt,
                la.clone().into_u32_expr(),
                lb.clone().into_u32_expr(),
            )
        };
        acc = jsast::cond(ne, jsast::cond(lt, less.clone(), greater.clone()), acc);
    }
    acc
}
