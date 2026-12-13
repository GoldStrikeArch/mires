//! 128-bit 4-limb bitwise, shift, rotate, bit-count, bit-permute, and `[u8; 16]` byte-packing
//! lowerings.

use mires_jsast::jsast::{self, BinOp as JsBinOp, Expr, Stmt};

use super::super::i64_pair::{const_i32, materialize, Int32Expr};
use super::super::JsCx;
use super::carriers::{discard_i32_effect, keep_effect_i32, I128LimbsExpr};

fn fold_bit_and_i32(lhs: Int32Expr, rhs: Int32Expr) -> Int32Expr {
    match (lhs.const_val(), rhs.const_val()) {
        (Some(a), Some(b)) => Int32Expr::lit(a & b),
        (Some(0), _) => keep_effect_i32(rhs.into_expr(), Int32Expr::zero()),
        (_, Some(0)) => keep_effect_i32(lhs.into_expr(), Int32Expr::zero()),
        (Some(-1), _) => rhs,
        (_, Some(-1)) => lhs,
        _ => Int32Expr::from_i32(jsast::binary(
            JsBinOp::BitAnd,
            lhs.into_expr(),
            rhs.into_expr(),
        )),
    }
}

pub(super) fn fold_bit_or_i32(lhs: Int32Expr, rhs: Int32Expr) -> Int32Expr {
    match (lhs.const_val(), rhs.const_val()) {
        (Some(a), Some(b)) => Int32Expr::lit(a | b),
        (Some(0), _) => rhs,
        (_, Some(0)) => lhs,
        (Some(-1), _) => keep_effect_i32(rhs.into_expr(), Int32Expr::lit(-1)),
        (_, Some(-1)) => keep_effect_i32(lhs.into_expr(), Int32Expr::lit(-1)),
        _ => Int32Expr::from_i32(jsast::binary(
            JsBinOp::BitOr,
            lhs.into_expr(),
            rhs.into_expr(),
        )),
    }
}

fn fold_bit_xor_i32(lhs: Int32Expr, rhs: Int32Expr) -> Int32Expr {
    match (lhs.const_val(), rhs.const_val()) {
        (Some(a), Some(b)) => Int32Expr::lit(a ^ b),
        (Some(0), _) => rhs,
        (_, Some(0)) => lhs,
        (Some(-1), _) => Int32Expr::from_i32(jsast::bit_not(rhs.into_expr())),
        (_, Some(-1)) => Int32Expr::from_i32(jsast::bit_not(lhs.into_expr())),
        _ => Int32Expr::from_i32(jsast::binary(
            JsBinOp::BitXor,
            lhs.into_expr(),
            rhs.into_expr(),
        )),
    }
}

pub(super) fn fold_shl_i32(lhs: Int32Expr, rhs: Int32Expr) -> Int32Expr {
    match (lhs.const_val(), rhs.const_val()) {
        (Some(a), Some(b)) => Int32Expr::lit(a.wrapping_shl(b as u32)),
        (Some(0), _) => keep_effect_i32(rhs.into_expr(), Int32Expr::zero()),
        (_, Some(b)) if (b & 31) == 0 => lhs,
        _ => Int32Expr::from_i32(jsast::binary(
            JsBinOp::Shl,
            lhs.into_expr(),
            rhs.into_expr(),
        )),
    }
}

fn fold_shr_signed_i32(lhs: Int32Expr, rhs: Int32Expr) -> Int32Expr {
    match (lhs.const_val(), rhs.const_val()) {
        (Some(a), Some(b)) => Int32Expr::lit(a.wrapping_shr(b as u32)),
        (Some(0), _) => keep_effect_i32(rhs.into_expr(), Int32Expr::zero()),
        (Some(-1), _) => keep_effect_i32(rhs.into_expr(), Int32Expr::lit(-1)),
        (_, Some(b)) if (b & 31) == 0 => lhs,
        _ => Int32Expr::from_i32(jsast::binary(
            JsBinOp::Shr,
            lhs.into_expr(),
            rhs.into_expr(),
        )),
    }
}

/// Unsigned logical right shift guaranteed to return a normalized signed `Int32`.
/// When `rhs` is dynamic, `lhs >>> 0` can evaluate to `>= 2^31`, so we explicitly wrap with `| 0`.
fn fold_ushr_i32(lhs: Int32Expr, rhs: Int32Expr) -> Int32Expr {
    match (lhs.const_val(), rhs.const_val()) {
        (Some(a), Some(b)) => Int32Expr::lit(((a as u32).wrapping_shr(b as u32)) as i32),
        (Some(0), _) => keep_effect_i32(rhs.into_expr(), Int32Expr::zero()),
        (_, Some(b)) => {
            let s = (b as u32) & 31;
            if s == 0 {
                lhs
            } else {
                // `1 <= s <= 31`, so `lhs >>> s` is in `[0, 2^31 - 1]` (already signed `Int32`).
                Int32Expr::from_i32(jsast::binary(
                    JsBinOp::UShr,
                    lhs.into_expr(),
                    jsast::num(f64::from(s)),
                ))
            }
        }
        (_, None) => Int32Expr::wrap(jsast::binary(
            JsBinOp::UShr,
            lhs.into_expr(),
            rhs.into_expr(),
        )),
    }
}

fn fold_cond_i32(cond: Expr, then_val: Int32Expr, else_val: Int32Expr) -> Int32Expr {
    if then_val == else_val && then_val.is_trivial() {
        return keep_effect_i32(cond, then_val);
    }
    Int32Expr::from_i32(jsast::cond(
        cond,
        then_val.into_expr(),
        else_val.into_expr(),
    ))
}

pub(super) fn bitwise_limbs_typed(
    op: JsBinOp,
    a: I128LimbsExpr,
    b: I128LimbsExpr,
) -> I128LimbsExpr {
    let [a0, a1, a2, a3] = a.0;
    let [b0, b1, b2, b3] = b.0;
    let lane = |x: Int32Expr, y: Int32Expr| match op {
        JsBinOp::BitAnd => fold_bit_and_i32(x, y),
        JsBinOp::BitOr => fold_bit_or_i32(x, y),
        JsBinOp::BitXor => fold_bit_xor_i32(x, y),
        _ => Int32Expr::from_i32(jsast::binary(op, x.into_expr(), y.into_expr())),
    };
    I128LimbsExpr::new([lane(a0, b0), lane(a1, b1), lane(a2, b2), lane(a3, b3)])
}

pub fn bitwise_limbs(op: JsBinOp, a: [Expr; 4], b: [Expr; 4]) -> [Expr; 4] {
    bitwise_limbs_typed(
        op,
        I128LimbsExpr::from_array(a),
        I128LimbsExpr::from_array(b),
    )
    .into_array()
}

pub(super) fn bit_not_limbs_typed(a: I128LimbsExpr) -> I128LimbsExpr {
    let not_lane = |x: Int32Expr| match x.const_val() {
        Some(v) => Int32Expr::lit(!v),
        None => Int32Expr::from_i32(jsast::bit_not(x.into_expr())),
    };
    let [a0, a1, a2, a3] = a.0;
    I128LimbsExpr::new([not_lane(a0), not_lane(a1), not_lane(a2), not_lane(a3)])
}

pub fn bit_not_limbs(a: [Expr; 4]) -> [Expr; 4] {
    bit_not_limbs_typed(I128LimbsExpr::from_array(a)).into_array()
}

pub(super) fn shl_limbs_typed(
    cx: &mut JsCx<'_>,
    stmts: &mut Vec<Stmt>,
    a: I128LimbsExpr,
    shift: Int32Expr,
) -> I128LimbsExpr {
    if let Some(c) = shift.const_val() {
        let k = (c as u32) & 127;
        if let Some(av) = a.const_u128() {
            return I128LimbsExpr::literal(av.wrapping_shl(k));
        }
        if k == 0 {
            return a;
        }
        let w = (k / 32) as usize;
        let b = k % 32;
        let mut lanes = a.0;
        for dead in lanes.iter_mut().skip(4 - w) {
            let taken = std::mem::replace(dead, Int32Expr::zero());
            discard_i32_effect(stmts, taken);
        }
        if b == 0 {
            let mut out = [
                Int32Expr::zero(),
                Int32Expr::zero(),
                Int32Expr::zero(),
                Int32Expr::zero(),
            ];
            for i in w..4 {
                out[i] = std::mem::replace(&mut lanes[i - w], Int32Expr::zero());
            }
            return I128LimbsExpr::new(out);
        }
        // Lanes `0..(3 - w)` are read twice (for `<< b` and `>>> (32 - b)`).
        for lane in lanes.iter_mut().take(3 - w) {
            let taken = std::mem::replace(lane, Int32Expr::zero());
            *lane = taken.materialize(cx, stmts);
        }
        let mut out = [
            Int32Expr::zero(),
            Int32Expr::zero(),
            Int32Expr::zero(),
            Int32Expr::zero(),
        ];
        for (i, slot) in out.iter_mut().enumerate().skip(w) {
            let src = &lanes[i - w];
            let lo_part = fold_shl_i32(src.clone(), Int32Expr::lit(b as i32));
            if i == w {
                *slot = lo_part;
            } else {
                let prev = &lanes[i - w - 1];
                let hi_part = fold_ushr_i32(prev.clone(), Int32Expr::lit((32 - b) as i32));
                *slot = fold_bit_or_i32(lo_part, hi_part);
            }
        }
        return I128LimbsExpr::new(out);
    }

    if a.is_zero() {
        discard_i32_effect(stmts, shift);
        return I128LimbsExpr::zero();
    }
    let a = a.materialize(cx, stmts);
    let s = Int32Expr::from_i32(jsast::binary(
        JsBinOp::BitAnd,
        shift.into_expr(),
        jsast::num(127.0),
    ))
    .materialize(cx, stmts);
    let b = Int32Expr::from_i32(jsast::binary(
        JsBinOp::BitAnd,
        s.as_expr().clone(),
        jsast::num(31.0),
    ))
    .materialize(cx, stmts);
    let w = Int32Expr::from_i32(jsast::binary(JsBinOp::UShr, s.into_expr(), jsast::num(5.0)))
        .materialize(cx, stmts);
    let inv = Int32Expr::from_i32(jsast::binary(
        JsBinOp::Sub,
        jsast::num(31.0),
        b.as_expr().clone(),
    ))
    .materialize(cx, stmts);

    // `(prev >>> 1) >>> (31 - b)` avoids JS's `>>> 32 === >>> 0` trap when `b == 0`
    // and stays in `[0, 2^31 - 1]` (normalized signed `Int32`).
    let cross = |prev: &Int32Expr| -> Int32Expr {
        if prev.is_zero() {
            Int32Expr::zero()
        } else {
            let sh1 = jsast::binary(JsBinOp::UShr, prev.as_expr().clone(), jsast::num(1.0));
            Int32Expr::from_i32(jsast::binary(JsBinOp::UShr, sh1, inv.as_expr().clone()))
        }
    };
    let t0 = fold_shl_i32(a.0[0].clone(), b.clone()).materialize(cx, stmts);
    let t1 = fold_bit_or_i32(fold_shl_i32(a.0[1].clone(), b.clone()), cross(&a.0[0]))
        .materialize(cx, stmts);
    let t2 = fold_bit_or_i32(fold_shl_i32(a.0[2].clone(), b.clone()), cross(&a.0[1]))
        .materialize(cx, stmts);
    let t3 = fold_bit_or_i32(fold_shl_i32(a.0[3].clone(), b), cross(&a.0[2]));

    let w_eq = |k: u32| {
        jsast::binary(
            JsBinOp::StrictEq,
            w.as_expr().clone(),
            jsast::num(f64::from(k)),
        )
    };
    let r0 = fold_cond_i32(w_eq(0), t0.clone(), Int32Expr::zero());
    let r1 = fold_cond_i32(
        w_eq(0),
        t1.clone(),
        fold_cond_i32(w_eq(1), t0.clone(), Int32Expr::zero()),
    );
    let r2 = fold_cond_i32(
        w_eq(0),
        t2.clone(),
        fold_cond_i32(
            w_eq(1),
            t1.clone(),
            fold_cond_i32(w_eq(2), t0.clone(), Int32Expr::zero()),
        ),
    );
    let r3 = fold_cond_i32(
        w_eq(0),
        t3,
        fold_cond_i32(w_eq(1), t2, fold_cond_i32(w_eq(2), t1, t0)),
    );
    I128LimbsExpr::new([r0, r1, r2, r3])
}

pub fn shl_limbs(cx: &mut JsCx<'_>, stmts: &mut Vec<Stmt>, a: [Expr; 4], shift: Expr) -> [Expr; 4] {
    shl_limbs_typed(
        cx,
        stmts,
        I128LimbsExpr::from_array(a),
        Int32Expr::from_i32(shift),
    )
    .into_array()
}

pub(super) fn shr_limbs_typed(
    cx: &mut JsCx<'_>,
    stmts: &mut Vec<Stmt>,
    signed: bool,
    a: I128LimbsExpr,
    shift: Int32Expr,
) -> I128LimbsExpr {
    if let Some(c) = shift.const_val() {
        let k = (c as u32) & 127;
        if let Some(av) = a.const_u128() {
            let shifted = if signed {
                ((av as i128).wrapping_shr(k)) as u128
            } else {
                av.wrapping_shr(k)
            };
            return I128LimbsExpr::literal(shifted);
        }
        if k == 0 {
            return a;
        }
        let w = (k / 32) as usize;
        let b = k % 32;
        let mut lanes = a.0;
        for dead in lanes.iter_mut().take(w) {
            let taken = std::mem::replace(dead, Int32Expr::zero());
            discard_i32_effect(stmts, taken);
        }
        let need_fill_uses = w;
        if signed && need_fill_uses > 0 {
            let taken = std::mem::replace(&mut lanes[3], Int32Expr::zero());
            lanes[3] = taken.materialize(cx, stmts);
        }
        let fill = if signed && need_fill_uses > 0 {
            let raw = fold_shr_signed_i32(lanes[3].clone(), Int32Expr::lit(31));
            if need_fill_uses > 1 {
                raw.materialize(cx, stmts)
            } else {
                raw
            }
        } else {
            Int32Expr::zero()
        };
        if b == 0 {
            let mut out = [
                Int32Expr::zero(),
                Int32Expr::zero(),
                Int32Expr::zero(),
                Int32Expr::zero(),
            ];
            for (i, slot) in out.iter_mut().enumerate() {
                *slot = if i + w >= 4 {
                    fill.clone()
                } else {
                    std::mem::replace(&mut lanes[i + w], Int32Expr::zero())
                };
            }
            return I128LimbsExpr::new(out);
        }
        // Lanes `(w + 1)..4` are read twice when `b > 0`.
        for lane in lanes.iter_mut().skip(w + 1) {
            let taken = std::mem::replace(lane, Int32Expr::zero());
            *lane = taken.materialize(cx, stmts);
        }
        let mut out = [
            Int32Expr::zero(),
            Int32Expr::zero(),
            Int32Expr::zero(),
            Int32Expr::zero(),
        ];
        for (i, slot) in out.iter_mut().enumerate() {
            let src_idx = i + w;
            if src_idx >= 4 {
                *slot = fill.clone();
            } else if src_idx == 3 {
                *slot = if signed {
                    fold_shr_signed_i32(lanes[3].clone(), Int32Expr::lit(b as i32))
                } else {
                    fold_ushr_i32(lanes[3].clone(), Int32Expr::lit(b as i32))
                };
            } else {
                let lo_part = fold_ushr_i32(lanes[src_idx].clone(), Int32Expr::lit(b as i32));
                let hi_part =
                    fold_shl_i32(lanes[src_idx + 1].clone(), Int32Expr::lit((32 - b) as i32));
                *slot = fold_bit_or_i32(lo_part, hi_part);
            }
        }
        return I128LimbsExpr::new(out);
    }

    if a.is_zero() {
        discard_i32_effect(stmts, shift);
        return I128LimbsExpr::zero();
    }
    let a = a.materialize(cx, stmts);
    let s = Int32Expr::from_i32(jsast::binary(
        JsBinOp::BitAnd,
        shift.into_expr(),
        jsast::num(127.0),
    ))
    .materialize(cx, stmts);
    let b = Int32Expr::from_i32(jsast::binary(
        JsBinOp::BitAnd,
        s.as_expr().clone(),
        jsast::num(31.0),
    ))
    .materialize(cx, stmts);
    let w = Int32Expr::from_i32(jsast::binary(JsBinOp::UShr, s.into_expr(), jsast::num(5.0)))
        .materialize(cx, stmts);
    let inv = Int32Expr::from_i32(jsast::binary(
        JsBinOp::Sub,
        jsast::num(31.0),
        b.as_expr().clone(),
    ))
    .materialize(cx, stmts);
    let fill = if signed {
        fold_shr_signed_i32(a.0[3].clone(), Int32Expr::lit(31)).materialize(cx, stmts)
    } else {
        Int32Expr::zero()
    };

    // `(next << 1) << (31 - b)` avoids JS's `<< 32 === << 0` trap when `b == 0`.
    // When `next` is zero, `fold_ushr_i32` wraps `(cur >>> b) | 0` so `b == 0` stays signed `Int32`.
    let shift_mid = |cur: &Int32Expr, next: &Int32Expr| -> Int32Expr {
        if next.is_zero() {
            return fold_ushr_i32(cur.clone(), b.clone());
        }
        let sh1 = jsast::binary(JsBinOp::Shl, next.as_expr().clone(), jsast::num(1.0));
        let cross = Int32Expr::from_i32(jsast::binary(JsBinOp::Shl, sh1, inv.as_expr().clone()));
        if cur.is_zero() {
            cross
        } else {
            let lo = jsast::binary(JsBinOp::UShr, cur.as_expr().clone(), b.as_expr().clone());
            Int32Expr::from_i32(jsast::binary(JsBinOp::BitOr, lo, cross.into_expr()))
        }
    };
    let t0 = shift_mid(&a.0[0], &a.0[1]);
    let t1 = shift_mid(&a.0[1], &a.0[2]).materialize(cx, stmts);
    let t2 = shift_mid(&a.0[2], &a.0[3]).materialize(cx, stmts);
    // Unsigned dynamic `t3` MUST normalize via `| 0` (`fold_ushr_i32`) for `b == 0`.
    let t3 = if signed {
        fold_shr_signed_i32(a.0[3].clone(), b)
    } else {
        fold_ushr_i32(a.0[3].clone(), b)
    }
    .materialize(cx, stmts);

    let w_eq = |k: u32| {
        jsast::binary(
            JsBinOp::StrictEq,
            w.as_expr().clone(),
            jsast::num(f64::from(k)),
        )
    };
    let r0 = fold_cond_i32(
        w_eq(0),
        t0,
        fold_cond_i32(
            w_eq(1),
            t1.clone(),
            fold_cond_i32(w_eq(2), t2.clone(), t3.clone()),
        ),
    );
    let r1 = fold_cond_i32(
        w_eq(0),
        t1,
        fold_cond_i32(
            w_eq(1),
            t2.clone(),
            fold_cond_i32(w_eq(2), t3.clone(), fill.clone()),
        ),
    );
    let r2 = fold_cond_i32(
        w_eq(0),
        t2,
        fold_cond_i32(w_eq(1), t3.clone(), fill.clone()),
    );
    let r3 = fold_cond_i32(w_eq(0), t3, fill);
    I128LimbsExpr::new([r0, r1, r2, r3])
}

pub fn shr_limbs(
    cx: &mut JsCx<'_>,
    stmts: &mut Vec<Stmt>,
    signed: bool,
    a: [Expr; 4],
    shift: Expr,
) -> [Expr; 4] {
    shr_limbs_typed(
        cx,
        stmts,
        signed,
        I128LimbsExpr::from_array(a),
        Int32Expr::from_i32(shift),
    )
    .into_array()
}

pub(super) fn rotate_limbs_typed(
    cx: &mut JsCx<'_>,
    stmts: &mut Vec<Stmt>,
    is_left: bool,
    a: I128LimbsExpr,
    shift: Int32Expr,
) -> I128LimbsExpr {
    if let Some(c) = shift.const_val() {
        let r = if is_left {
            (c as u32) & 127
        } else {
            (128 - ((c as u32) & 127)) & 127
        };
        if let Some(av) = a.const_u128() {
            return I128LimbsExpr::literal(av.rotate_left(r));
        }
        if r == 0 {
            return a;
        }
        let w = (r / 32) as usize;
        let b = r % 32;
        if b == 0 {
            let [a0, a1, a2, a3] = a.0;
            return match w {
                1 => I128LimbsExpr::new([a3, a0, a1, a2]),
                2 => I128LimbsExpr::new([a2, a3, a0, a1]),
                3 => I128LimbsExpr::new([a1, a2, a3, a0]),
                _ => unreachable!(),
            };
        }
        let a = a.materialize(cx, stmts);
        let mut out = [
            Int32Expr::zero(),
            Int32Expr::zero(),
            Int32Expr::zero(),
            Int32Expr::zero(),
        ];
        for (i, slot) in out.iter_mut().enumerate() {
            let lo_src = &a.0[(i + 4 - w) & 3];
            let hi_src = &a.0[(i + 3 - w) & 3];
            let lo_part = fold_shl_i32(lo_src.clone(), Int32Expr::lit(b as i32));
            let hi_part = fold_ushr_i32(hi_src.clone(), Int32Expr::lit((32 - b) as i32));
            *slot = fold_bit_or_i32(lo_part, hi_part);
        }
        return I128LimbsExpr::new(out);
    }

    if a.is_zero() {
        discard_i32_effect(stmts, shift);
        return I128LimbsExpr::zero();
    }
    let a = a.materialize(cx, stmts);
    let r_raw = if is_left {
        jsast::binary(JsBinOp::BitAnd, shift.into_expr(), jsast::num(127.0))
    } else {
        jsast::binary(
            JsBinOp::BitAnd,
            jsast::neg(shift.into_expr()),
            jsast::num(127.0),
        )
    };
    let r = Int32Expr::from_i32(r_raw).materialize(cx, stmts);
    let b = Int32Expr::from_i32(jsast::binary(
        JsBinOp::BitAnd,
        r.as_expr().clone(),
        jsast::num(31.0),
    ))
    .materialize(cx, stmts);
    let w = Int32Expr::from_i32(jsast::binary(JsBinOp::UShr, r.into_expr(), jsast::num(5.0)))
        .materialize(cx, stmts);
    let inv = Int32Expr::from_i32(jsast::binary(
        JsBinOp::Sub,
        jsast::num(31.0),
        b.as_expr().clone(),
    ))
    .materialize(cx, stmts);

    let rot_lane = |cx: &mut JsCx<'_>, stmts: &mut Vec<Stmt>, cur: &Int32Expr, prev: &Int32Expr| {
        let lo = fold_shl_i32(cur.clone(), b.clone());
        let hi = if prev.is_zero() {
            Int32Expr::zero()
        } else {
            let sh1 = jsast::binary(JsBinOp::UShr, prev.as_expr().clone(), jsast::num(1.0));
            Int32Expr::from_i32(jsast::binary(JsBinOp::UShr, sh1, inv.as_expr().clone()))
        };
        fold_bit_or_i32(lo, hi).materialize(cx, stmts)
    };
    let t0 = rot_lane(cx, stmts, &a.0[0], &a.0[3]);
    let t1 = rot_lane(cx, stmts, &a.0[1], &a.0[0]);
    let t2 = rot_lane(cx, stmts, &a.0[2], &a.0[1]);
    let t3 = rot_lane(cx, stmts, &a.0[3], &a.0[2]);

    let w_eq = |k: u32| {
        jsast::binary(
            JsBinOp::StrictEq,
            w.as_expr().clone(),
            jsast::num(f64::from(k)),
        )
    };
    let r0 = fold_cond_i32(
        w_eq(0),
        t0.clone(),
        fold_cond_i32(
            w_eq(1),
            t3.clone(),
            fold_cond_i32(w_eq(2), t2.clone(), t1.clone()),
        ),
    );
    let r1 = fold_cond_i32(
        w_eq(0),
        t1.clone(),
        fold_cond_i32(
            w_eq(1),
            t0.clone(),
            fold_cond_i32(w_eq(2), t3.clone(), t2.clone()),
        ),
    );
    let r2 = fold_cond_i32(
        w_eq(0),
        t2.clone(),
        fold_cond_i32(
            w_eq(1),
            t1.clone(),
            fold_cond_i32(w_eq(2), t0.clone(), t3.clone()),
        ),
    );
    let r3 = fold_cond_i32(
        w_eq(0),
        t3,
        fold_cond_i32(w_eq(1), t2, fold_cond_i32(w_eq(2), t1, t0)),
    );
    I128LimbsExpr::new([r0, r1, r2, r3])
}

pub fn rotate_limbs(
    cx: &mut JsCx<'_>,
    stmts: &mut Vec<Stmt>,
    is_left: bool,
    a: [Expr; 4],
    shift: Expr,
) -> [Expr; 4] {
    rotate_limbs_typed(
        cx,
        stmts,
        is_left,
        I128LimbsExpr::from_array(a),
        Int32Expr::from_i32(shift),
    )
    .into_array()
}

fn bswap32(cx: &mut JsCx<'_>, stmts: &mut Vec<Stmt>, x: Int32Expr) -> Int32Expr {
    if let Some(v) = x.const_val() {
        return Int32Expr::lit((v as u32).swap_bytes() as i32);
    }
    let x = x.materialize(cx, stmts);
    let e = |op: JsBinOp, amt: f64| jsast::binary(op, x.as_expr().clone(), jsast::num(amt));
    let b0 = jsast::binary(JsBinOp::BitAnd, e(JsBinOp::UShr, 24.0), jsast::num(255.0));
    let b1 = jsast::binary(JsBinOp::BitAnd, e(JsBinOp::UShr, 8.0), jsast::num(65280.0));
    let b2 = jsast::binary(
        JsBinOp::BitAnd,
        e(JsBinOp::Shl, 8.0),
        jsast::num(16_711_680.0),
    );
    let b3 = e(JsBinOp::Shl, 24.0);
    Int32Expr::from_i32(jsast::binary(
        JsBinOp::BitOr,
        jsast::binary(JsBinOp::BitOr, b0, b1),
        jsast::binary(JsBinOp::BitOr, b2, b3),
    ))
}

fn bitreverse32(cx: &mut JsCx<'_>, stmts: &mut Vec<Stmt>, x: Int32Expr) -> Int32Expr {
    if let Some(v) = x.const_val() {
        return Int32Expr::lit((v as u32).reverse_bits() as i32);
    }
    let step = |cx: &mut JsCx<'_>, stmts: &mut Vec<Stmt>, cur: Int32Expr, mask: u32, shift: f64| {
        let cur = cur.materialize(cx, stmts);
        let lo = jsast::binary(
            JsBinOp::Shl,
            jsast::binary(
                JsBinOp::BitAnd,
                cur.as_expr().clone(),
                jsast::num(f64::from(mask as i32)),
            ),
            jsast::num(shift),
        );
        let hi = jsast::binary(
            JsBinOp::BitAnd,
            jsast::binary(JsBinOp::UShr, cur.into_expr(), jsast::num(shift)),
            jsast::num(f64::from(mask as i32)),
        );
        Int32Expr::from_i32(jsast::binary(JsBinOp::BitOr, lo, hi))
    };
    let x = step(cx, stmts, x, 0x5555_5555, 1.0);
    let x = step(cx, stmts, x, 0x3333_3333, 2.0);
    let x = step(cx, stmts, x, 0x0f0f_0f0f, 4.0);
    bswap32(cx, stmts, x)
}

fn ctpop32(cx: &mut JsCx<'_>, stmts: &mut Vec<Stmt>, x: Int32Expr) -> Expr {
    if let Some(v) = x.const_val() {
        return jsast::num(f64::from((v as u32).count_ones()));
    }
    let x = x.materialize(cx, stmts);
    let s1 = Int32Expr::wrap(jsast::binary(
        JsBinOp::Sub,
        x.as_expr().clone(),
        jsast::binary(
            JsBinOp::BitAnd,
            jsast::binary(JsBinOp::UShr, x.into_expr(), jsast::num(1.0)),
            jsast::num(1_431_655_765.0),
        ),
    ))
    .materialize(cx, stmts);
    let s2 = Int32Expr::wrap(jsast::binary(
        JsBinOp::Add,
        jsast::binary(
            JsBinOp::BitAnd,
            s1.as_expr().clone(),
            jsast::num(858_993_459.0),
        ),
        jsast::binary(
            JsBinOp::BitAnd,
            jsast::binary(JsBinOp::UShr, s1.into_expr(), jsast::num(2.0)),
            jsast::num(858_993_459.0),
        ),
    ))
    .materialize(cx, stmts);
    let s3 = jsast::binary(
        JsBinOp::BitAnd,
        jsast::binary(
            JsBinOp::Add,
            s2.as_expr().clone(),
            jsast::binary(JsBinOp::UShr, s2.into_expr(), jsast::num(4.0)),
        ),
        jsast::num(252_645_135.0),
    );
    jsast::binary(
        JsBinOp::UShr,
        jsast::imul(s3, jsast::num(16_843_009.0)),
        jsast::num(24.0),
    )
}

pub fn bit_permute_limbs(
    cx: &mut JsCx<'_>,
    stmts: &mut Vec<Stmt>,
    name: &str,
    a: [Expr; 4],
) -> [Expr; 4] {
    let [a0, a1, a2, a3] = I128LimbsExpr::from_array(a).0;
    let out = match name {
        "bswap" => I128LimbsExpr::new([
            bswap32(cx, stmts, a3),
            bswap32(cx, stmts, a2),
            bswap32(cx, stmts, a1),
            bswap32(cx, stmts, a0),
        ]),
        "bitreverse" => I128LimbsExpr::new([
            bitreverse32(cx, stmts, a3),
            bitreverse32(cx, stmts, a2),
            bitreverse32(cx, stmts, a1),
            bitreverse32(cx, stmts, a0),
        ]),
        _ => unreachable!(),
    };
    out.into_array()
}

pub fn bit_count_intrinsic_limbs(
    cx: &mut JsCx<'_>,
    stmts: &mut Vec<Stmt>,
    name: &str,
    a: [Expr; 4],
) -> Expr {
    let limbs = I128LimbsExpr::from_array(a);
    if let Some(av) = limbs.const_u128() {
        let count = match name {
            "ctpop" => av.count_ones(),
            "ctlz" | "ctlz_nonzero" => av.leading_zeros(),
            "cttz" | "cttz_nonzero" => av.trailing_zeros(),
            _ => unreachable!(),
        };
        return jsast::num(f64::from(count));
    }
    let clz32 = |e: Expr| jsast::call(jsast::member(jsast::id("Math"), "clz32"), vec![e]);
    match name {
        "ctlz" | "ctlz_nonzero" => {
            let [a0, a1, a2, a3] = limbs.materialize(cx, stmts).0;
            let nz = |x: &Int32Expr| {
                jsast::binary(JsBinOp::StrictNe, x.as_expr().clone(), jsast::num(0.0))
            };
            let base0 = jsast::binary(JsBinOp::Add, clz32(a0.into_expr()), jsast::num(96.0));
            let s1 = if a1.is_zero() {
                base0
            } else {
                jsast::cond(
                    nz(&a1),
                    jsast::binary(JsBinOp::Add, clz32(a1.into_expr()), jsast::num(64.0)),
                    base0,
                )
            };
            let s2 = if a2.is_zero() {
                s1
            } else {
                jsast::cond(
                    nz(&a2),
                    jsast::binary(JsBinOp::Add, clz32(a2.into_expr()), jsast::num(32.0)),
                    s1,
                )
            };
            if a3.is_zero() {
                s2
            } else {
                jsast::cond(nz(&a3), clz32(a3.into_expr()), s2)
            }
        }
        "cttz" | "cttz_nonzero" => {
            let [a0, a1, a2, a3] = limbs.materialize(cx, stmts).0;
            let nz = |x: &Int32Expr| {
                jsast::binary(JsBinOp::StrictNe, x.as_expr().clone(), jsast::num(0.0))
            };
            let ctz_lane = |x: Int32Expr, top_const: f64| {
                let lsb = jsast::binary(
                    JsBinOp::BitAnd,
                    x.as_expr().clone(),
                    jsast::neg(x.into_expr()),
                );
                jsast::binary(JsBinOp::Sub, jsast::num(top_const), clz32(lsb))
            };
            let s3 = if a3.is_zero() {
                jsast::num(128.0)
            } else {
                jsast::cond(nz(&a3), ctz_lane(a3, 127.0), jsast::num(128.0))
            };
            let s2 = if a2.is_zero() {
                s3
            } else {
                jsast::cond(nz(&a2), ctz_lane(a2, 95.0), s3)
            };
            let s1 = if a1.is_zero() {
                s2
            } else {
                jsast::cond(nz(&a1), ctz_lane(a1, 63.0), s2)
            };
            if a0.is_zero() {
                s1
            } else {
                jsast::cond(nz(&a0), ctz_lane(a0, 31.0), s1)
            }
        }
        "ctpop" => {
            let mut terms: Vec<Expr> = Vec::with_capacity(4);
            for lane in limbs.0 {
                if !lane.is_zero() {
                    terms.push(ctpop32(cx, stmts, lane));
                }
            }
            if terms.is_empty() {
                return jsast::num(0.0);
            }
            let mut iter = terms.into_iter();
            let first = iter.next().expect("non-empty");
            let sum = iter.fold(first, |acc, t| jsast::binary(JsBinOp::Add, acc, t));
            jsast::i32_wrap(sum)
        }
        _ => unreachable!(),
    }
}

fn order_16_bytes(mut bytes: [Expr; 16], big_endian: bool) -> [Expr; 16] {
    if big_endian {
        bytes.reverse();
    }
    bytes
}

/// Packs 16 byte expressions `[b0..b15]` (little- or big-endian) directly into signed-`Int32`
/// `[l0, l1, l2, l3]`, eliding `& 255` masks when `known_u8` proves every byte is in `0..=255`.
pub fn pack_16_bytes_with(bytes: [Expr; 16], known_u8: bool, big_endian: bool) -> [Expr; 4] {
    let ordered = order_16_bytes(bytes, big_endian);
    let mask_u8 = |e: Expr| -> Expr {
        if let Some(c) = const_i32(&e) {
            jsast::num(f64::from(c & 255))
        } else if known_u8 {
            e
        } else {
            jsast::binary(JsBinOp::BitAnd, e, jsast::num(255.0))
        }
    };
    let combine4 = |x0: Expr, x1: Expr, x2: Expr, x3: Expr| -> Expr {
        let x0 = mask_u8(x0);
        let x1 = mask_u8(x1);
        let x2 = mask_u8(x2);
        let s1 = jsast::binary(JsBinOp::Shl, x1, jsast::num(8.0));
        let s2 = jsast::binary(JsBinOp::Shl, x2, jsast::num(16.0));
        let s3 = jsast::binary(JsBinOp::Shl, x3, jsast::num(24.0));
        jsast::binary(
            JsBinOp::BitOr,
            jsast::binary(JsBinOp::BitOr, x0, s1),
            jsast::binary(JsBinOp::BitOr, s2, s3),
        )
    };
    let [b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15] = ordered;
    [
        combine4(b0, b1, b2, b3),
        combine4(b4, b5, b6, b7),
        combine4(b8, b9, b10, b11),
        combine4(b12, b13, b14, b15),
    ]
}

/// Converts a `[u8; 16]` array expression into signed-`Int32` `[l0, l1, l2, l3]` with ZERO `BigInt`.
pub fn bytes_expr_to_i128_limbs_with(
    cx: &mut JsCx<'_>,
    stmts: &mut Vec<Stmt>,
    arr: Expr,
    known_u8: bool,
    big_endian: bool,
) -> [Expr; 4] {
    let can_peel_array = |elems: &[jsast::ArgOrElem]| -> bool {
        elems.len() == 16
            && elems.iter().all(|e| {
                e.as_value()
                    .is_some_and(super::super::ast_util::is_side_effect_free_expr)
            })
    };
    match arr {
        Expr::Array(elems) if can_peel_array(&elems) => {
            let bytes: [Expr; 16] = elems
                .into_iter()
                .map(|e| e.into_value().expect("verified non-spread"))
                .collect::<Vec<_>>()
                .try_into()
                .expect("verified 16 elements");
            pack_16_bytes_with(bytes, known_u8, big_endian)
        }
        Expr::Seq(mut items)
            if items.last().is_some_and(
                |tail| matches!(tail, Expr::Array(elems) if can_peel_array(elems)),
            ) =>
        {
            let Some(Expr::Array(elems)) = items.pop() else {
                unreachable!()
            };
            let bytes: [Expr; 16] = elems
                .into_iter()
                .map(|e| e.into_value().expect("verified non-spread"))
                .collect::<Vec<_>>()
                .try_into()
                .expect("verified 16 elements");
            for pre in items {
                stmts.push(jsast::expr_stmt(pre));
            }
            pack_16_bytes_with(bytes, known_u8, big_endian)
        }
        other => {
            let arr = materialize(cx, stmts, other);
            let bytes: [Expr; 16] =
                std::array::from_fn(|i| jsast::index(arr.clone(), jsast::num(i as f64)));
            pack_16_bytes_with(bytes, known_u8, big_endian)
        }
    }
}

/// Converts signed-`Int32` `[l0, l1, l2, l3]` into a 16-element `[u8; 16]` array literal with ZERO `BigInt`.
pub fn i128_limbs_to_bytes_expr(
    cx: &mut JsCx<'_>,
    stmts: &mut Vec<Stmt>,
    limbs: [Expr; 4],
    big_endian: bool,
) -> Expr {
    let limbs = I128LimbsExpr::from_array(limbs).materialize(cx, stmts);
    let extract = |word: &Int32Expr, byte_idx: u32| {
        let shifted = if byte_idx == 0 {
            word.as_expr().clone()
        } else {
            jsast::binary(
                JsBinOp::UShr,
                word.as_expr().clone(),
                jsast::num(f64::from(byte_idx * 8)),
            )
        };
        if byte_idx == 3 {
            shifted
        } else {
            jsast::binary(JsBinOp::BitAnd, shifted, jsast::num(255.0))
        }
    };
    let mut out = Vec::with_capacity(16);
    if big_endian {
        for word in limbs.0.iter().rev() {
            for b in (0..4u32).rev() {
                out.push(extract(word, b));
            }
        }
    } else {
        for word in &limbs.0 {
            for b in 0..4u32 {
                out.push(extract(word, b));
            }
        }
    }
    jsast::array(out)
}
