//! 64-bit scalar-pair arithmetic, multiplication, division/remainder, comparison, overflow,
//! and saturating lowering.

use mires_jir_ssa::repr::{OpKind, ValueId};
use mires_jsast::jsast::{self, BinOp as JsBinOp, Expr, Stmt};
use rcgjs_object::jir::semantic::{BinaryOp, CastKind};
use rcgjs_object::opts::Profile;

use super::super::JsCx;
use super::bitwise::{
    bitwise_pair_typed, fold_bit_or_i32, fold_shl, shl_pair_typed, shr_pair_typed,
};
use super::carriers::{
    discard_i32_effect, discard_pair_effects, materialize, I64PairExpr, Int32Expr,
};
use super::helpers::{
    HELPER_HI, HELPER_MUL, HELPER_MUL_OVF, HELPER_OVF, HELPER_RH, HELPER_RL, HELPER_SDIV,
    HELPER_SDIVREM, HELPER_SREM, HELPER_UDIV, HELPER_UDIVREM, HELPER_UREM,
};

pub(super) fn add_pair_typed(
    cx: &mut JsCx<'_>,
    stmts: &mut Vec<Stmt>,
    a: I64PairExpr,
    b: I64PairExpr,
) -> I64PairExpr {
    if let (Some(av), Some(bv)) = (a.const_u64(), b.const_u64()) {
        return I64PairExpr::literal(u128::from(av.wrapping_add(bv)));
    }
    if b.is_zero() {
        return a;
    }
    if a.is_zero() {
        return b;
    }
    let al = a.lo.materialize(cx, stmts);
    let sum_lo = Int32Expr::wrap(jsast::binary(
        JsBinOp::Add,
        al.as_expr().clone(),
        b.lo.into_expr(),
    ));
    let (bind_lo, lo_raw) = cx.temp(sum_lo.into_expr());
    stmts.push(bind_lo);
    let lo_var = Int32Expr::from_i32(lo_raw);
    let carry = Int32Expr::from_bool(jsast::binary(
        JsBinOp::Lt,
        lo_var.clone().into_u32_expr(),
        al.into_u32_expr(),
    ));
    let hi_sum = if b.hi.is_zero() {
        jsast::binary(JsBinOp::Add, a.hi.into_expr(), carry.into_expr())
    } else if a.hi.is_zero() {
        jsast::binary(JsBinOp::Add, b.hi.into_expr(), carry.into_expr())
    } else {
        jsast::binary(
            JsBinOp::Add,
            jsast::binary(JsBinOp::Add, a.hi.into_expr(), b.hi.into_expr()),
            carry.into_expr(),
        )
    };
    I64PairExpr::new(lo_var, Int32Expr::wrap(hi_sum))
}

/// Computes `(lo, hi)` for `Add`, emitting statements into `stmts` and returning the two `Expr`s.
pub fn add_pair(
    cx: &mut JsCx<'_>,
    stmts: &mut Vec<Stmt>,
    a: (Expr, Expr),
    b: (Expr, Expr),
) -> (Expr, Expr) {
    add_pair_typed(
        cx,
        stmts,
        I64PairExpr::from_pair(a),
        I64PairExpr::from_pair(b),
    )
    .into_pair()
}

fn sub_pair_typed(
    cx: &mut JsCx<'_>,
    stmts: &mut Vec<Stmt>,
    a: I64PairExpr,
    b: I64PairExpr,
) -> I64PairExpr {
    if let (Some(av), Some(bv)) = (a.const_u64(), b.const_u64()) {
        return I64PairExpr::literal(u128::from(av.wrapping_sub(bv)));
    }
    if b.is_zero() {
        return a;
    }
    let al = a.lo.materialize(cx, stmts);
    let bl = b.lo.materialize(cx, stmts);
    let lo = Int32Expr::wrap(jsast::binary(
        JsBinOp::Sub,
        al.as_expr().clone(),
        bl.as_expr().clone(),
    ));
    let borrow = Int32Expr::from_bool(jsast::binary(
        JsBinOp::Lt,
        al.into_u32_expr(),
        bl.into_u32_expr(),
    ));
    let hi_base = if b.hi.is_zero() {
        a.hi.into_expr()
    } else {
        jsast::binary(JsBinOp::Sub, a.hi.into_expr(), b.hi.into_expr())
    };
    let hi = Int32Expr::wrap(jsast::binary(JsBinOp::Sub, hi_base, borrow.into_expr()));
    I64PairExpr::new(lo, hi)
}

/// Computes `(lo, hi)` for `Sub`.
pub fn sub_pair(
    cx: &mut JsCx<'_>,
    stmts: &mut Vec<Stmt>,
    a: (Expr, Expr),
    b: (Expr, Expr),
) -> (Expr, Expr) {
    sub_pair_typed(
        cx,
        stmts,
        I64PairExpr::from_pair(a),
        I64PairExpr::from_pair(b),
    )
    .into_pair()
}

fn neg_pair_typed(cx: &mut JsCx<'_>, stmts: &mut Vec<Stmt>, a: I64PairExpr) -> I64PairExpr {
    if let Some(av) = a.const_u64() {
        return I64PairExpr::literal(u128::from(av.wrapping_neg()));
    }
    let lo = Int32Expr::wrap(jsast::neg(a.lo.into_expr()));
    let lo_var = lo.materialize(cx, stmts);
    let carry = Int32Expr::from_bool(jsast::binary(
        JsBinOp::StrictEq,
        lo_var.as_expr().clone(),
        jsast::num(0.0),
    ));
    let hi = Int32Expr::wrap(jsast::binary(
        JsBinOp::Add,
        jsast::bit_not(a.hi.into_expr()),
        carry.into_expr(),
    ));
    I64PairExpr::new(lo_var, hi)
}

/// Computes `(lo, hi)` for two's complement `Neg` (`-x`).
pub fn neg_pair(cx: &mut JsCx<'_>, stmts: &mut Vec<Stmt>, a: (Expr, Expr)) -> (Expr, Expr) {
    neg_pair_typed(cx, stmts, I64PairExpr::from_pair(a)).into_pair()
}

fn mul_pair_typed(
    cx: &mut JsCx<'_>,
    stmts: &mut Vec<Stmt>,
    a: I64PairExpr,
    b: I64PairExpr,
    lhs_val: Option<ValueId>,
    rhs_val: Option<ValueId>,
) -> I64PairExpr {
    if let (Some(av), Some(bv)) = (a.const_u64(), b.const_u64()) {
        return I64PairExpr::literal(u128::from(av.wrapping_mul(bv)));
    }
    if a.is_zero() || b.is_zero() {
        discard_pair_effects(stmts, a);
        discard_pair_effects(stmts, b);
        return I64PairExpr::zero();
    }
    if b.is_one() {
        return a;
    }
    if a.is_one() {
        return b;
    }
    if let Some((var, c)) = small_mul_const(&b)
        .map(|c| (a.clone(), c))
        .or_else(|| small_mul_const(&a).map(|c| (b.clone(), c)))
    {
        if c.is_power_of_two() {
            return shl_pair_typed(cx, stmts, var, Int32Expr::lit(c.trailing_zeros() as i32));
        }
        let vl = var.lo.materialize(cx, stmts);
        let vh = var.hi;
        let c_expr = Int32Expr::lit(c as i32);
        let a0 = jsast::binary(JsBinOp::BitAnd, vl.as_expr().clone(), jsast::num(65535.0));
        let a1 = jsast::binary(JsBinOp::UShr, vl.into_expr(), jsast::num(16.0));
        let p0 = Int32Expr::from_i32(jsast::call(
            jsast::member(jsast::id("Math"), "imul"),
            vec![a0, c_expr.as_expr().clone()],
        ))
        .materialize(cx, stmts);
        let p1_sum = jsast::binary(
            JsBinOp::Add,
            jsast::call(
                jsast::member(jsast::id("Math"), "imul"),
                vec![a1, c_expr.as_expr().clone()],
            ),
            jsast::binary(JsBinOp::UShr, p0.as_expr().clone(), jsast::num(16.0)),
        );
        let p1 = Int32Expr::wrap(p1_sum).materialize(cx, stmts);
        let lo = Int32Expr::from_i32(jsast::binary(
            JsBinOp::BitOr,
            jsast::binary(JsBinOp::BitAnd, p0.into_expr(), jsast::num(65535.0)),
            jsast::binary(JsBinOp::Shl, p1.as_expr().clone(), jsast::num(16.0)),
        ));
        let hi = Int32Expr::wrap(jsast::binary(
            JsBinOp::Add,
            jsast::call(
                jsast::member(jsast::id("Math"), "imul"),
                vec![vh.into_expr(), c_expr.into_expr()],
            ),
            jsast::binary(JsBinOp::UShr, p1.into_expr(), jsast::num(16.0)),
        ));
        return I64PairExpr::new(lo, hi);
    }
    if cx.opts.is_optimized() && cx.opts.link.profile != Some(Profile::ReleaseSize) {
        return inline_mul_pair(cx, stmts, a, b, lhs_val, rhs_val);
    }
    let call = jsast::call(
        jsast::id(HELPER_MUL),
        vec![
            a.lo.into_expr(),
            a.hi.into_expr(),
            b.lo.into_expr(),
            b.hi.into_expr(),
        ],
    );
    let (bind, lo_var) = cx.temp(call);
    stmts.push(bind);
    I64PairExpr::new(Int32Expr::from_i32(lo_var), Int32Expr::ident(HELPER_HI))
}

/// Computes `(lo, hi)` for 64-bit `Mul`. Under optimized non-`ReleaseSize` profiles, inlines
/// 16-bit `Math.imul` partial products directly into `stmts` (eliminating the `$__mires_i64_mul`
/// call and `$__mires_i64_hi` global spill while specializing away zero high halves and constant
/// 16-bit limbs); under `ReleaseSize` / debug falls back to `$__mires_i64_mul` + `$__mires_i64_hi`.
pub fn mul_pair(
    cx: &mut JsCx<'_>,
    stmts: &mut Vec<Stmt>,
    a: (Expr, Expr),
    b: (Expr, Expr),
) -> (Expr, Expr) {
    mul_pair_typed(
        cx,
        stmts,
        I64PairExpr::from_pair(a),
        I64PairExpr::from_pair(b),
        None,
        None,
    )
    .into_pair()
}

/// Computes `(lo, hi)` for 64-bit `Mul`, reusing per-block cached 16-bit split temps for repeated
/// immutable SSA operands.
pub fn mul_pair_values(
    cx: &mut JsCx<'_>,
    stmts: &mut Vec<Stmt>,
    lhs_val: ValueId,
    rhs_val: ValueId,
    a: (Expr, Expr),
    b: (Expr, Expr),
) -> (Expr, Expr) {
    mul_pair_typed(
        cx,
        stmts,
        I64PairExpr::from_pair(a),
        I64PairExpr::from_pair(b),
        Some(lhs_val),
        Some(rhs_val),
    )
    .into_pair()
}

/// Peels copies, moves, and low-32-preserving `IntToInt` casts (`u32|i32 -> u64|i64`,
/// `u64|i64 -> u64|i64`) to a canonical immutable SSA [`ValueId`] for per-block 16-bit split reuse.
fn canonical_mul_lo32_source(cx: &JsCx<'_>, mut v: ValueId) -> Option<ValueId> {
    for _ in 0..8 {
        if cx.env.i64_analysis.setfield_bases.contains(&v) {
            return None;
        }
        let Some(def) = cx.def_of(v) else {
            return Some(v);
        };
        match &def.kind {
            OpKind::Copy(src) | OpKind::Move(src) => v = *src,
            OpKind::Cast {
                kind: CastKind::IntToInt,
                v: src,
                from,
                to,
            } => match (cx.table.int_info(*from), cx.table.int_info(*to)) {
                (Some((_, 32)), Some((_, 64))) | (Some((_, 64)), Some((_, 64))) => v = *src,
                _ => return Some(v),
            },
            _ => return Some(v),
        }
    }
    (!cx.env.i64_analysis.setfield_bases.contains(&v)).then_some(v)
}

fn split_mul_u16_halves(
    cx: &mut JsCx<'_>,
    stmts: &mut Vec<Stmt>,
    lane: &Int32Expr,
    src_val: Option<ValueId>,
) -> (Int32Expr, Int32Expr) {
    if let Some(v) = lane.const_val() {
        return (
            Int32Expr::lit(v & 0xffff),
            Int32Expr::lit(((v as u32) >> 16) as i32),
        );
    }
    if let Some(canon) = src_val.and_then(|v| canonical_mul_lo32_source(cx, v)) {
        if let Some((lo16, hi16)) = cx.state.mul_u16_halves.get(&canon) {
            return (
                Int32Expr::ident(lo16.clone()),
                Int32Expr::ident(hi16.clone()),
            );
        }
        let (bind0, id0) = cx.temp_var(jsast::binary(
            JsBinOp::BitAnd,
            lane.as_expr().clone(),
            jsast::num(65535.0),
        ));
        let (bind1, id1) = cx.temp_var(jsast::binary(
            JsBinOp::UShr,
            lane.as_expr().clone(),
            jsast::num(16.0),
        ));
        stmts.push(bind0);
        stmts.push(bind1);
        cx.state
            .mul_u16_halves
            .insert(canon, (id0.clone(), id1.clone()));
        return (Int32Expr::ident(id0), Int32Expr::ident(id1));
    }
    let lo16 = Int32Expr::from_i32(jsast::binary(
        JsBinOp::BitAnd,
        lane.as_expr().clone(),
        jsast::num(65535.0),
    ))
    .materialize(cx, stmts);
    let hi16 = Int32Expr::from_i32(jsast::binary(
        JsBinOp::UShr,
        lane.as_expr().clone(),
        jsast::num(16.0),
    ))
    .materialize(cx, stmts);
    (lo16, hi16)
}

/// Inline bit-exact 64-bit wrapping multiplication via 16-bit `Math.imul` partial products with
/// zero global spills (`$__mires_i64_hi`), specializing away zero high halves and constant limbs.
fn inline_mul_pair(
    cx: &mut JsCx<'_>,
    stmts: &mut Vec<Stmt>,
    a: I64PairExpr,
    b: I64PairExpr,
    lhs_val: Option<ValueId>,
    rhs_val: Option<ValueId>,
) -> I64PairExpr {
    let imul_opt = |x: Int32Expr, y: Int32Expr| -> Int32Expr {
        match (x.const_val(), y.const_val()) {
            (Some(0), _) | (_, Some(0)) => Int32Expr::zero(),
            (Some(1), _) => y,
            (_, Some(1)) => x,
            (Some(xv), Some(yv)) => Int32Expr::lit(xv.wrapping_mul(yv)),
            _ => Int32Expr::from_i32(jsast::imul(x.into_expr(), y.into_expr())),
        }
    };
    let ushr16_opt = |x: Int32Expr| -> Int32Expr {
        match x.const_val() {
            Some(v) => Int32Expr::lit(((v as u32) >> 16) as i32),
            None => Int32Expr::from_i32(jsast::binary(
                JsBinOp::UShr,
                x.into_expr(),
                jsast::num(16.0),
            )),
        }
    };
    let mask16_opt = |x: Int32Expr| -> Int32Expr {
        match x.const_val() {
            Some(v) => Int32Expr::lit(v & 0xffff),
            None => Int32Expr::from_i32(jsast::binary(
                JsBinOp::BitAnd,
                x.into_expr(),
                jsast::num(65535.0),
            )),
        }
    };

    let al = a.lo.materialize(cx, stmts);
    let bl = b.lo.materialize(cx, stmts);
    let ah = if a.hi.is_zero() {
        discard_i32_effect(stmts, a.hi);
        Int32Expr::zero()
    } else {
        a.hi.materialize(cx, stmts)
    };
    let bh = if b.hi.is_zero() {
        discard_i32_effect(stmts, b.hi);
        Int32Expr::zero()
    } else {
        b.hi.materialize(cx, stmts)
    };

    let (a0, a1) = split_mul_u16_halves(cx, stmts, &al, lhs_val);
    let (b0, b1) = split_mul_u16_halves(cx, stmts, &bl, rhs_val);

    // `p00 = a0 * b0` (unsigned 0..=0xfffe_0001).
    let p00 = imul_opt(a0.clone(), b0.clone()).materialize(cx, stmts);
    // `v = (p00 >>> 16) + a1 * b0 | 0` (exact unsigned 32-bit, <= 0xfffe_ffff).
    let p00_hi = ushr16_opt(p00.clone());
    let p10 = imul_opt(a1.clone(), b0);
    let v_expr = if p10.is_zero() {
        p00_hi
    } else if p00_hi.is_zero() {
        p10
    } else {
        Int32Expr::wrap(jsast::binary(
            JsBinOp::Add,
            p00_hi.into_expr(),
            p10.into_expr(),
        ))
    };
    let v = v_expr.materialize(cx, stmts);
    // `f = (v & 65535) + a0 * b1 | 0` (exact unsigned 32-bit, <= 0xffff_0000).
    let v_lo = mask16_opt(v.clone());
    let p01 = imul_opt(a0, b1.clone());
    let f_expr = if p01.is_zero() {
        v_lo
    } else if v_lo.is_zero() {
        p01
    } else {
        Int32Expr::wrap(jsast::binary(
            JsBinOp::Add,
            v_lo.into_expr(),
            p01.into_expr(),
        ))
    };
    let f = f_expr.materialize(cx, stmts);

    let lo = fold_bit_or_i32(mask16_opt(p00), fold_shl(f.clone(), Int32Expr::lit(16)));

    let mut hi_terms: Vec<Int32Expr> = Vec::with_capacity(5);
    for term in [
        imul_opt(ah, bl),
        imul_opt(a1, b1),
        imul_opt(al, bh),
        ushr16_opt(v),
        ushr16_opt(f),
    ] {
        if !term.is_zero() {
            hi_terms.push(term);
        }
    }
    let hi = match hi_terms.len() {
        0 => Int32Expr::zero(),
        1 => Int32Expr::wrap(hi_terms.pop().expect("len 1").into_expr()),
        _ => {
            let mut iter = hi_terms.into_iter().map(Int32Expr::into_expr);
            let first = iter.next().expect("non-empty");
            let sum = iter.fold(first, |acc, t| jsast::binary(JsBinOp::Add, acc, t));
            Int32Expr::wrap(sum)
        }
    };
    I64PairExpr::new(lo, hi)
}

fn small_mul_const(pair: &I64PairExpr) -> Option<u32> {
    if !pair.hi.is_zero() {
        return None;
    }
    let c = pair.lo.const_val()? as u32;
    (c <= 0xffff).then_some(c)
}

fn div_rem_pair_typed(
    cx: &mut JsCx<'_>,
    stmts: &mut Vec<Stmt>,
    signed: bool,
    is_rem: bool,
    a: I64PairExpr,
    b: I64PairExpr,
) -> I64PairExpr {
    if let (Some(blo), Some(bhi)) = (b.lo.const_val(), b.hi.const_val()) {
        let bv = u64::from(blo as u32) | (u64::from(bhi as u32) << 32);
        if bv != 0 {
            if let Some(av) = a.const_u64() {
                if !(signed && av == (i64::MIN as u64) && bv == u64::MAX) {
                    let out = match (signed, is_rem) {
                        (true, false) => ((av as i64) / (bv as i64)) as u64,
                        (true, true) => ((av as i64) % (bv as i64)) as u64,
                        (false, false) => av / bv,
                        (false, true) => av % bv,
                    };
                    return I64PairExpr::literal(u128::from(out));
                }
            }
            if bv == 1 {
                if is_rem {
                    discard_pair_effects(stmts, a);
                    return I64PairExpr::zero();
                }
                return a;
            }
            if !signed && bhi == 0 && (blo as u32).is_power_of_two() {
                let b_u32 = blo as u32;
                if is_rem {
                    discard_i32_effect(stmts, a.hi);
                    let mask = Int32Expr::lit((b_u32 - 1) as i32);
                    let res = bitwise_pair_typed(
                        JsBinOp::BitAnd,
                        I64PairExpr::new(a.lo, Int32Expr::zero()),
                        I64PairExpr::new(mask, Int32Expr::zero()),
                    );
                    return I64PairExpr::new(res.lo, Int32Expr::zero());
                }
                return shr_pair_typed(
                    cx,
                    stmts,
                    false,
                    a,
                    Int32Expr::lit(b_u32.trailing_zeros() as i32),
                );
            }
            if !signed && blo == 0 && (bhi as u32).is_power_of_two() {
                let bhi_u32 = bhi as u32;
                if is_rem {
                    let mask = Int32Expr::lit((bhi_u32 - 1) as i32);
                    let res = bitwise_pair_typed(
                        JsBinOp::BitAnd,
                        I64PairExpr::new(a.hi, Int32Expr::zero()),
                        I64PairExpr::new(mask, Int32Expr::zero()),
                    );
                    return I64PairExpr::new(a.lo, res.lo);
                }
                return shr_pair_typed(
                    cx,
                    stmts,
                    false,
                    a,
                    Int32Expr::lit((32 + bhi_u32.trailing_zeros()) as i32),
                );
            }
            // Compile-time small positive unsigned constant divisor `2 <= v <= 2^21`:
            // `(uah % v) * 2^32 + ual < 2^21 * 2^32 = 2^53`, which is 100% exact in IEEE-754 f64.
            if !signed
                && bhi == 0
                && cx.opts.is_optimized()
                && cx.opts.link.profile != Some(Profile::ReleaseSize)
            {
                let v = blo as u32;
                if (2..=2_097_152).contains(&v) {
                    if a.hi.is_zero() {
                        discard_i32_effect(stmts, a.hi);
                        let op = if is_rem { JsBinOp::Rem } else { JsBinOp::Div };
                        let lo = Int32Expr::wrap(jsast::binary(
                            op,
                            a.lo.into_u32_expr(),
                            jsast::num(f64::from(v)),
                        ));
                        return I64PairExpr::new(lo, Int32Expr::zero());
                    }
                    let uah = a.hi.into_u32_expr();
                    let ual = a.lo.into_u32_expr();
                    let v_expr = jsast::num(f64::from(v));
                    if is_rem {
                        let r0 = jsast::binary(JsBinOp::Rem, uah, v_expr.clone());
                        let mid = jsast::binary(
                            JsBinOp::Add,
                            jsast::binary(JsBinOp::Mul, r0, jsast::num(4_294_967_296.0)),
                            ual,
                        );
                        let rl = Int32Expr::wrap(jsast::binary(JsBinOp::Rem, mid, v_expr));
                        return I64PairExpr::new(rl, Int32Expr::zero());
                    }
                    // `v >= 2`, so `qh = (uah / v) | 0` fits in `[0, 2^31 - 1]` and
                    // `qh * v <= uah < 2^32` is exact in IEEE-754 `f64` (unlike `Math.imul`,
                    // which wraps `>= 2^31` negative!).
                    let uah = materialize(cx, stmts, uah);
                    let qh =
                        Int32Expr::wrap(jsast::binary(JsBinOp::Div, uah.clone(), v_expr.clone()))
                            .materialize(cx, stmts);
                    let r0 = jsast::binary(
                        JsBinOp::Sub,
                        uah,
                        jsast::binary(JsBinOp::Mul, qh.as_expr().clone(), v_expr.clone()),
                    );
                    let mid = jsast::binary(
                        JsBinOp::Add,
                        jsast::binary(JsBinOp::Mul, r0, jsast::num(4_294_967_296.0)),
                        ual,
                    );
                    let ql = Int32Expr::wrap(jsast::binary(JsBinOp::Div, mid, v_expr));
                    return I64PairExpr::new(ql, qh);
                }
            }
        }
    }
    // Compile-time zero high halves for unsigned division/remainder: single JS 32-bit `/` or `%`.
    if !signed && a.hi.is_zero() && b.hi.is_zero() {
        discard_i32_effect(stmts, a.hi);
        discard_i32_effect(stmts, b.hi);
        let op = if is_rem { JsBinOp::Rem } else { JsBinOp::Div };
        let lo = Int32Expr::wrap(jsast::binary(
            op,
            a.lo.into_u32_expr(),
            b.lo.into_u32_expr(),
        ));
        return I64PairExpr::new(lo, Int32Expr::zero());
    }
    let helper = match (signed, is_rem) {
        (true, false) => HELPER_SDIV,
        (false, false) => HELPER_UDIV,
        (true, true) => HELPER_SREM,
        (false, true) => HELPER_UREM,
    };
    let call = jsast::call(
        jsast::id(helper),
        vec![
            a.lo.into_expr(),
            a.hi.into_expr(),
            b.lo.into_expr(),
            b.hi.into_expr(),
        ],
    );
    let (bind, lo_var) = cx.temp(call);
    stmts.push(bind);
    I64PairExpr::new(Int32Expr::from_i32(lo_var), Int32Expr::ident(HELPER_HI))
}

/// Computes `(lo, hi)` for `Div` or `Rem`, folding constants and unsigned power-of-two divisors
/// inline and otherwise dispatching to a monomorphic, V8-inlinable fast-path helper
/// (`$__mires_i64_{sdiv,udiv,srem,urem}`).
pub fn div_rem_pair(
    cx: &mut JsCx<'_>,
    stmts: &mut Vec<Stmt>,
    signed: bool,
    is_rem: bool,
    a: (Expr, Expr),
    b: (Expr, Expr),
) -> (Expr, Expr) {
    div_rem_pair_typed(
        cx,
        stmts,
        signed,
        is_rem,
        I64PairExpr::from_pair(a),
        I64PairExpr::from_pair(b),
    )
    .into_pair()
}

fn div_rem_both_pair_typed(
    cx: &mut JsCx<'_>,
    stmts: &mut Vec<Stmt>,
    signed: bool,
    a: I64PairExpr,
    b: I64PairExpr,
) -> (I64PairExpr, I64PairExpr) {
    if let (Some(blo), Some(bhi)) = (b.lo.const_val(), b.hi.const_val()) {
        let bv = u64::from(blo as u32) | (u64::from(bhi as u32) << 32);
        if bv != 0 {
            if let Some(av) = a.const_u64() {
                if !(signed && av == (i64::MIN as u64) && bv == u64::MAX) {
                    let (q, r) = if signed {
                        (
                            ((av as i64) / (bv as i64)) as u64,
                            ((av as i64) % (bv as i64)) as u64,
                        )
                    } else {
                        (av / bv, av % bv)
                    };
                    return (
                        I64PairExpr::literal(u128::from(q)),
                        I64PairExpr::literal(u128::from(r)),
                    );
                }
            }
            if bv == 1 {
                return (a, I64PairExpr::zero());
            }
            if !signed && bhi == 0 && (blo as u32).is_power_of_two() {
                let b_u32 = blo as u32;
                let a = a.materialize(cx, stmts);
                let q = shr_pair_typed(
                    cx,
                    stmts,
                    false,
                    a.clone(),
                    Int32Expr::lit(b_u32.trailing_zeros() as i32),
                );
                let mask = Int32Expr::lit((b_u32 - 1) as i32);
                let r = bitwise_pair_typed(
                    JsBinOp::BitAnd,
                    I64PairExpr::new(a.lo, Int32Expr::zero()),
                    I64PairExpr::new(mask, Int32Expr::zero()),
                );
                return (q, I64PairExpr::new(r.lo, Int32Expr::zero()));
            }
            if !signed && blo == 0 && (bhi as u32).is_power_of_two() {
                let bhi_u32 = bhi as u32;
                let a = a.materialize(cx, stmts);
                let q = shr_pair_typed(
                    cx,
                    stmts,
                    false,
                    a.clone(),
                    Int32Expr::lit((32 + bhi_u32.trailing_zeros()) as i32),
                );
                let mask = Int32Expr::lit((bhi_u32 - 1) as i32);
                let r = bitwise_pair_typed(
                    JsBinOp::BitAnd,
                    I64PairExpr::new(a.hi, Int32Expr::zero()),
                    I64PairExpr::new(mask, Int32Expr::zero()),
                );
                return (q, I64PairExpr::new(a.lo, r.lo));
            }
            // Compile-time small positive unsigned constant divisor `2 <= v <= 2^21`:
            // `(uah % v) * 2^32 + ual < 2^21 * 2^32 = 2^53` and `qlu * v < 2^53`, so both
            // quotient and remainder are 100% exact in IEEE-754 f64 with one division per limb.
            if !signed
                && bhi == 0
                && cx.opts.is_optimized()
                && cx.opts.link.profile != Some(Profile::ReleaseSize)
            {
                let v = blo as u32;
                if (2..=2_097_152).contains(&v) {
                    let v_expr = jsast::num(f64::from(v));
                    if a.hi.is_zero() {
                        discard_i32_effect(stmts, a.hi);
                        let ual = materialize(cx, stmts, a.lo.into_u32_expr());
                        let ql = Int32Expr::wrap(jsast::binary(
                            JsBinOp::Div,
                            ual.clone(),
                            v_expr.clone(),
                        ))
                        .materialize(cx, stmts);
                        let rl = Int32Expr::wrap(jsast::binary(
                            JsBinOp::Sub,
                            ual,
                            jsast::binary(JsBinOp::Mul, ql.as_expr().clone(), v_expr),
                        ));
                        return (
                            I64PairExpr::new(ql, Int32Expr::zero()),
                            I64PairExpr::new(rl, Int32Expr::zero()),
                        );
                    }
                    let uah = materialize(cx, stmts, a.hi.into_u32_expr());
                    let qh =
                        Int32Expr::wrap(jsast::binary(JsBinOp::Div, uah.clone(), v_expr.clone()))
                            .materialize(cx, stmts);
                    let r0 = jsast::binary(
                        JsBinOp::Sub,
                        uah,
                        jsast::binary(JsBinOp::Mul, qh.as_expr().clone(), v_expr.clone()),
                    );
                    let mid = materialize(
                        cx,
                        stmts,
                        jsast::binary(
                            JsBinOp::Add,
                            jsast::binary(JsBinOp::Mul, r0, jsast::num(4_294_967_296.0)),
                            a.lo.into_u32_expr(),
                        ),
                    );
                    let qlu = materialize(
                        cx,
                        stmts,
                        jsast::u32_wrap(jsast::binary(JsBinOp::Div, mid.clone(), v_expr.clone())),
                    );
                    let ql = Int32Expr::wrap(qlu.clone());
                    let rl = Int32Expr::wrap(jsast::binary(
                        JsBinOp::Sub,
                        mid,
                        jsast::binary(JsBinOp::Mul, qlu, v_expr),
                    ));
                    return (
                        I64PairExpr::new(ql, qh),
                        I64PairExpr::new(rl, Int32Expr::zero()),
                    );
                }
            }
        }
    }
    if !signed && a.hi.is_zero() && b.hi.is_zero() {
        discard_i32_effect(stmts, a.hi);
        discard_i32_effect(stmts, b.hi);
        let u = materialize(cx, stmts, a.lo.into_u32_expr());
        let v = materialize(cx, stmts, b.lo.into_u32_expr());
        let qu = materialize(
            cx,
            stmts,
            jsast::u32_wrap(jsast::binary(JsBinOp::Div, u.clone(), v.clone())),
        );
        let ql = Int32Expr::wrap(qu.clone());
        let rl = Int32Expr::wrap(jsast::binary(
            JsBinOp::Sub,
            u,
            jsast::binary(JsBinOp::Mul, qu, v),
        ));
        return (
            I64PairExpr::new(ql, Int32Expr::zero()),
            I64PairExpr::new(rl, Int32Expr::zero()),
        );
    }
    let helper = if signed {
        HELPER_SDIVREM
    } else {
        HELPER_UDIVREM
    };
    let call = jsast::call(
        jsast::id(helper),
        vec![
            a.lo.into_expr(),
            a.hi.into_expr(),
            b.lo.into_expr(),
            b.hi.into_expr(),
        ],
    );
    let (bind, qlo) = cx.temp(call);
    stmts.push(bind);
    (
        I64PairExpr::new(Int32Expr::from_i32(qlo), Int32Expr::ident(HELPER_HI)),
        I64PairExpr::new(Int32Expr::ident(HELPER_RL), Int32Expr::ident(HELPER_RH)),
    )
}

/// Computes BOTH quotient `(q_lo, q_hi)` and remainder `(r_lo, r_hi)` for a fused same-block
/// 64-bit `Div` + `Rem` pair on identical operands, folding constants, power-of-two divisors,
/// small unsigned constant divisors (under non-`ReleaseSize` optimization), and 32-bit zero-high
/// unsigned division inline, and otherwise issuing ONE call to `$__mires_i64_{u,s}divrem`.
pub fn div_rem_both_pair(
    cx: &mut JsCx<'_>,
    stmts: &mut Vec<Stmt>,
    signed: bool,
    a: (Expr, Expr),
    b: (Expr, Expr),
) -> ((Expr, Expr), (Expr, Expr)) {
    let (q, r) = div_rem_both_pair_typed(
        cx,
        stmts,
        signed,
        I64PairExpr::from_pair(a),
        I64PairExpr::from_pair(b),
    );
    (q.into_pair(), r.into_pair())
}

fn cmp_pair_typed(
    cx: &mut JsCx<'_>,
    stmts: &mut Vec<Stmt>,
    op: BinaryOp,
    signed: bool,
    a: I64PairExpr,
    b: I64PairExpr,
) -> Expr {
    if matches!(op, BinaryOp::Eq | BinaryOp::Ne) {
        if b.is_zero() || a.is_zero() {
            let x = if b.is_zero() { a } else { b };
            let cmp = if op == BinaryOp::Eq {
                JsBinOp::StrictEq
            } else {
                JsBinOp::StrictNe
            };
            return jsast::binary(
                cmp,
                jsast::binary(JsBinOp::BitOr, x.lo.into_expr(), x.hi.into_expr()),
                jsast::num(0.0),
            );
        }
        let (cmp_op, join_op) = if op == BinaryOp::Eq {
            (JsBinOp::StrictEq, JsBinOp::And)
        } else {
            (JsBinOp::StrictNe, JsBinOp::Or)
        };
        return jsast::binary(
            join_op,
            jsast::binary(cmp_op, a.lo.into_expr(), b.lo.into_expr()),
            jsast::binary(cmp_op, a.hi.into_expr(), b.hi.into_expr()),
        );
    }

    let ah = a.hi.materialize(cx, stmts);
    let bh = b.hi.materialize(cx, stmts);
    let js_ord = match op {
        BinaryOp::Lt => JsBinOp::Lt,
        BinaryOp::Le => JsBinOp::Le,
        BinaryOp::Gt => JsBinOp::Gt,
        BinaryOp::Ge => JsBinOp::Ge,
        _ => unreachable!(),
    };
    let hi_strict = match op {
        BinaryOp::Lt | BinaryOp::Le => JsBinOp::Lt,
        BinaryOp::Gt | BinaryOp::Ge => JsBinOp::Gt,
        _ => unreachable!(),
    };
    let hi_eq = jsast::binary(
        JsBinOp::StrictNe,
        ah.as_expr().clone(),
        bh.as_expr().clone(),
    );
    let hi_cmp = if signed {
        jsast::binary(hi_strict, ah.into_expr(), bh.into_expr())
    } else {
        jsast::binary(hi_strict, ah.into_u32_expr(), bh.into_u32_expr())
    };
    let lo_cmp = jsast::binary(js_ord, a.lo.into_u32_expr(), b.lo.into_u32_expr());
    jsast::cond(hi_eq, hi_cmp, lo_cmp)
}

/// Computes a boolean comparison between two 64-bit `(lo, hi)` pairs.
pub fn cmp_pair(
    cx: &mut JsCx<'_>,
    stmts: &mut Vec<Stmt>,
    op: BinaryOp,
    signed: bool,
    a: (Expr, Expr),
    b: (Expr, Expr),
) -> Expr {
    cmp_pair_typed(
        cx,
        stmts,
        op,
        signed,
        I64PairExpr::from_pair(a),
        I64PairExpr::from_pair(b),
    )
}

fn three_way_ordering_typed(
    cx: &mut JsCx<'_>,
    stmts: &mut Vec<Stmt>,
    signed: bool,
    a: I64PairExpr,
    b: I64PairExpr,
    [less, equal, greater]: [Expr; 3],
) -> Expr {
    let a = a.materialize(cx, stmts);
    let b = b.materialize(cx, stmts);
    let hi_lt = if signed {
        jsast::binary(JsBinOp::Lt, a.hi.as_expr().clone(), b.hi.as_expr().clone())
    } else {
        jsast::binary(
            JsBinOp::Lt,
            a.hi.clone().into_u32_expr(),
            b.hi.clone().into_u32_expr(),
        )
    };
    let lo_lt = jsast::binary(
        JsBinOp::Lt,
        a.lo.clone().into_u32_expr(),
        b.lo.clone().into_u32_expr(),
    );
    jsast::cond(
        jsast::binary(JsBinOp::StrictNe, a.hi.into_expr(), b.hi.into_expr()),
        jsast::cond(hi_lt, less.clone(), greater.clone()),
        jsast::cond(
            jsast::binary(JsBinOp::StrictNe, a.lo.into_expr(), b.lo.into_expr()),
            jsast::cond(lo_lt, less, greater),
            equal,
        ),
    )
}

/// Converts two 64-bit `(lo, hi)` pairs into `Ordering` variants (`[less, equal, greater]`).
pub fn three_way_ordering(
    cx: &mut JsCx<'_>,
    stmts: &mut Vec<Stmt>,
    signed: bool,
    a: (Expr, Expr),
    b: (Expr, Expr),
    outcomes: [Expr; 3],
) -> Expr {
    three_way_ordering_typed(
        cx,
        stmts,
        signed,
        I64PairExpr::from_pair(a),
        I64PairExpr::from_pair(b),
        outcomes,
    )
}

/// Computes `-1 | 0 | 1` three-way ordering on two 64-bit `(lo, hi)` pairs.
#[expect(
    dead_code,
    reason = "i64 three-way ordering helper retained for lowering tests and extensions"
)]
pub fn three_way_sign_expr(
    cx: &mut JsCx<'_>,
    stmts: &mut Vec<Stmt>,
    signed: bool,
    a: (Expr, Expr),
    b: (Expr, Expr),
) -> Expr {
    three_way_ordering_typed(
        cx,
        stmts,
        signed,
        I64PairExpr::from_pair(a),
        I64PairExpr::from_pair(b),
        [jsast::num(-1.0), jsast::num(0.0), jsast::num(1.0)],
    )
}

fn with_overflow_pair_typed(
    cx: &mut JsCx<'_>,
    stmts: &mut Vec<Stmt>,
    op: BinaryOp,
    signed: bool,
    a: I64PairExpr,
    b: I64PairExpr,
) -> (I64PairExpr, Expr) {
    match op {
        BinaryOp::AddWithOverflow => {
            let a = a.materialize(cx, stmts);
            let b = b.materialize(cx, stmts);
            let (bind_lo, lo_raw) = cx.temp(
                Int32Expr::wrap(jsast::binary(
                    JsBinOp::Add,
                    a.lo.as_expr().clone(),
                    b.lo.into_expr(),
                ))
                .into_expr(),
            );
            stmts.push(bind_lo);
            let lo = Int32Expr::from_i32(lo_raw);
            let (bind_c, c0_raw) = cx.temp(
                Int32Expr::from_bool(jsast::binary(
                    JsBinOp::Lt,
                    lo.clone().into_u32_expr(),
                    a.lo.into_u32_expr(),
                ))
                .into_expr(),
            );
            stmts.push(bind_c);
            let c0 = Int32Expr::from_i32(c0_raw);
            let (bind_hi, hi_raw) = cx.temp(
                Int32Expr::wrap(jsast::binary(
                    JsBinOp::Add,
                    jsast::binary(JsBinOp::Add, a.hi.as_expr().clone(), b.hi.as_expr().clone()),
                    c0.as_expr().clone(),
                ))
                .into_expr(),
            );
            stmts.push(bind_hi);
            let hi = Int32Expr::from_i32(hi_raw);
            let ovf = if signed {
                // `((ah ^ hi) & (bh ^ hi)) < 0`
                let ax = jsast::binary(JsBinOp::BitXor, a.hi.into_expr(), hi.as_expr().clone());
                let bx = jsast::binary(JsBinOp::BitXor, b.hi.into_expr(), hi.as_expr().clone());
                jsast::binary(
                    JsBinOp::Lt,
                    jsast::binary(JsBinOp::BitAnd, ax, bx),
                    jsast::num(0.0),
                )
            } else {
                // `(hi >>> 0) < (ah >>> 0) || (c0 !== 0 && bh === -1)`
                let hi_lt = jsast::binary(
                    JsBinOp::Lt,
                    hi.clone().into_u32_expr(),
                    a.hi.into_u32_expr(),
                );
                let edge = jsast::binary(
                    JsBinOp::And,
                    jsast::binary(JsBinOp::StrictNe, c0.into_expr(), jsast::num(0.0)),
                    jsast::binary(JsBinOp::StrictEq, b.hi.into_expr(), jsast::num(-1.0)),
                );
                jsast::binary(JsBinOp::Or, hi_lt, edge)
            };
            (I64PairExpr::new(lo, hi), ovf)
        }
        BinaryOp::SubWithOverflow => {
            let a = a.materialize(cx, stmts);
            let b = b.materialize(cx, stmts);
            let (bind_lo, lo_raw) = cx.temp(
                Int32Expr::wrap(jsast::binary(
                    JsBinOp::Sub,
                    a.lo.as_expr().clone(),
                    b.lo.as_expr().clone(),
                ))
                .into_expr(),
            );
            stmts.push(bind_lo);
            let lo = Int32Expr::from_i32(lo_raw);
            let (bind_b, b0_raw) = cx.temp(
                Int32Expr::from_bool(jsast::binary(
                    JsBinOp::Lt,
                    a.lo.into_u32_expr(),
                    b.lo.into_u32_expr(),
                ))
                .into_expr(),
            );
            stmts.push(bind_b);
            let b0 = Int32Expr::from_i32(b0_raw);
            let (bind_hi, hi_raw) = cx.temp(
                Int32Expr::wrap(jsast::binary(
                    JsBinOp::Sub,
                    jsast::binary(JsBinOp::Sub, a.hi.as_expr().clone(), b.hi.as_expr().clone()),
                    b0.as_expr().clone(),
                ))
                .into_expr(),
            );
            stmts.push(bind_hi);
            let hi = Int32Expr::from_i32(hi_raw);
            let ovf = if signed {
                // `((ah ^ bh) & (ah ^ hi)) < 0`
                let ab = jsast::binary(JsBinOp::BitXor, a.hi.as_expr().clone(), b.hi.into_expr());
                let ah_hi = jsast::binary(JsBinOp::BitXor, a.hi.into_expr(), hi.as_expr().clone());
                jsast::binary(
                    JsBinOp::Lt,
                    jsast::binary(JsBinOp::BitAnd, ab, ah_hi),
                    jsast::num(0.0),
                )
            } else {
                // `(ah >>> 0) < (bh >>> 0) || (b0 !== 0 && ah === bh)`
                let ah_lt = jsast::binary(
                    JsBinOp::Lt,
                    a.hi.clone().into_u32_expr(),
                    b.hi.clone().into_u32_expr(),
                );
                let edge = jsast::binary(
                    JsBinOp::And,
                    jsast::binary(JsBinOp::StrictNe, b0.into_expr(), jsast::num(0.0)),
                    jsast::binary(JsBinOp::StrictEq, a.hi.into_expr(), b.hi.into_expr()),
                );
                jsast::binary(JsBinOp::Or, ah_lt, edge)
            };
            (I64PairExpr::new(lo, hi), ovf)
        }
        BinaryOp::MulWithOverflow => {
            let call = jsast::call(
                jsast::id(HELPER_MUL_OVF),
                vec![
                    a.lo.into_expr(),
                    a.hi.into_expr(),
                    b.lo.into_expr(),
                    b.hi.into_expr(),
                    jsast::boolean(signed),
                ],
            );
            let (bind_lo, lo) = cx.temp(call);
            stmts.push(bind_lo);
            let (bind_hi, hi) = cx.temp(jsast::id(HELPER_HI));
            stmts.push(bind_hi);
            let (bind_ovf, ovf) = cx.temp(jsast::id(HELPER_OVF));
            stmts.push(bind_ovf);
            (
                I64PairExpr::new(Int32Expr::from_i32(lo), Int32Expr::from_i32(hi)),
                ovf,
            )
        }
        _ => unreachable!(),
    }
}

/// Computes `(lo, hi, ovf)` for `AddWithOverflow`, `SubWithOverflow`, or `MulWithOverflow`.
pub fn with_overflow_pair(
    cx: &mut JsCx<'_>,
    stmts: &mut Vec<Stmt>,
    op: BinaryOp,
    signed: bool,
    a: (Expr, Expr),
    b: (Expr, Expr),
) -> (Expr, Expr, Expr) {
    let (pair, ovf) = with_overflow_pair_typed(
        cx,
        stmts,
        op,
        signed,
        I64PairExpr::from_pair(a),
        I64PairExpr::from_pair(b),
    );
    let (lo, hi) = pair.into_pair();
    (lo, hi, ovf)
}

fn saturating_pair_typed(
    cx: &mut JsCx<'_>,
    stmts: &mut Vec<Stmt>,
    add: bool,
    signed: bool,
    a: I64PairExpr,
    b: I64PairExpr,
) -> I64PairExpr {
    let op = if add {
        BinaryOp::AddWithOverflow
    } else {
        BinaryOp::SubWithOverflow
    };
    let (res, ovf) = with_overflow_pair_typed(cx, stmts, op, signed, a, b);
    let ovf = materialize(cx, stmts, ovf);
    let hi = res.hi.materialize(cx, stmts);
    if !signed {
        let sat = Int32Expr::lit(if add { -1 } else { 0 });
        return I64PairExpr::new(
            Int32Expr::from_i32(jsast::cond(
                ovf.clone(),
                sat.as_expr().clone(),
                res.lo.into_expr(),
            )),
            Int32Expr::from_i32(jsast::cond(ovf, sat.into_expr(), hi.into_expr())),
        );
    }
    // Signed overflow wrapped sign: `r_hi < 0` => positive overflow => `i64::MAX` `(-1, 2147483647)`.
    // `r_hi >= 0` => negative overflow => `i64::MIN` `(0, -2147483648)`.
    let sign_mask = Int32Expr::from_i32(jsast::binary(
        JsBinOp::Shr,
        hi.as_expr().clone(),
        jsast::num(31.0),
    ))
    .materialize(cx, stmts);
    let sat_lo = sign_mask.clone();
    let sat_hi = Int32Expr::from_i32(jsast::binary(
        JsBinOp::BitXor,
        sign_mask.into_expr(),
        jsast::num(f64::from(i32::MIN)),
    ));
    I64PairExpr::new(
        Int32Expr::from_i32(jsast::cond(
            ovf.clone(),
            sat_lo.into_expr(),
            res.lo.into_expr(),
        )),
        Int32Expr::from_i32(jsast::cond(ovf, sat_hi.into_expr(), hi.into_expr())),
    )
}

/// Computes `(lo, hi)` for `saturating_add` / `saturating_sub`.
pub fn saturating_pair(
    cx: &mut JsCx<'_>,
    stmts: &mut Vec<Stmt>,
    add: bool,
    signed: bool,
    a: (Expr, Expr),
    b: (Expr, Expr),
) -> (Expr, Expr) {
    saturating_pair_typed(
        cx,
        stmts,
        add,
        signed,
        I64PairExpr::from_pair(a),
        I64PairExpr::from_pair(b),
    )
    .into_pair()
}
