//! 64-bit scalar-pair bitwise, shift, rotate, and bit-count/permutation intrinsic lowering.

use mires_jsast::jsast::{self, BinOp as JsBinOp, Expr, Stmt};

use super::super::JsCx;
use super::carriers::{discard_i32_effect, keep_effect_i32, materialize, I64PairExpr, Int32Expr};

pub(super) fn bitwise_pair_typed(op: JsBinOp, a: I64PairExpr, b: I64PairExpr) -> I64PairExpr {
    let half = |l: Int32Expr, r: Int32Expr| match (op, l.const_val(), r.const_val()) {
        (JsBinOp::BitAnd, Some(0), _) => keep_effect_i32(r.into_expr(), Int32Expr::zero()),
        (JsBinOp::BitAnd, _, Some(0)) => keep_effect_i32(l.into_expr(), Int32Expr::zero()),
        (JsBinOp::BitAnd, Some(-1), _) => r,
        (JsBinOp::BitAnd, _, Some(-1)) => l,
        (JsBinOp::BitOr, Some(0), _) => r,
        (JsBinOp::BitOr, _, Some(0)) => l,
        (JsBinOp::BitOr, Some(-1), _) => keep_effect_i32(r.into_expr(), Int32Expr::lit(-1)),
        (JsBinOp::BitOr, _, Some(-1)) => keep_effect_i32(l.into_expr(), Int32Expr::lit(-1)),
        (JsBinOp::BitXor, Some(0), _) => r,
        (JsBinOp::BitXor, _, Some(0)) => l,
        (JsBinOp::BitXor, Some(-1), _) => Int32Expr::from_i32(jsast::bit_not(r.into_expr())),
        (JsBinOp::BitXor, _, Some(-1)) => Int32Expr::from_i32(jsast::bit_not(l.into_expr())),
        (_, Some(lv), Some(rv)) => {
            let v = match op {
                JsBinOp::BitAnd => lv & rv,
                JsBinOp::BitOr => lv | rv,
                JsBinOp::BitXor => lv ^ rv,
                _ => unreachable!(),
            };
            Int32Expr::lit(v)
        }
        _ => Int32Expr::from_i32(jsast::binary(op, l.into_expr(), r.into_expr())),
    };
    I64PairExpr::new(half(a.lo, b.lo), half(a.hi, b.hi))
}

/// Computes `(lo, hi)` for bitwise `&`, `|`, `^`.
pub fn bitwise_pair(op: JsBinOp, a: (Expr, Expr), b: (Expr, Expr)) -> (Expr, Expr) {
    bitwise_pair_typed(op, I64PairExpr::from_pair(a), I64PairExpr::from_pair(b)).into_pair()
}

fn bit_not_pair_typed(a: I64PairExpr) -> I64PairExpr {
    let half = |x: Int32Expr| match x.const_val() {
        Some(v) => Int32Expr::lit(!v),
        None => Int32Expr::from_i32(jsast::bit_not(x.into_expr())),
    };
    I64PairExpr::new(half(a.lo), half(a.hi))
}

/// Computes `(lo, hi)` for bitwise `Not` (`~x`).
pub fn bit_not_pair(a: (Expr, Expr)) -> (Expr, Expr) {
    bit_not_pair_typed(I64PairExpr::from_pair(a)).into_pair()
}

/// Masks a shift amount `& 63` as a normalized signed `Int32Expr`.
fn mask_shift_63(amount: Int32Expr) -> Int32Expr {
    Int32Expr::from_i32(jsast::binary(
        JsBinOp::BitAnd,
        amount.into_expr(),
        jsast::num(63.0),
    ))
}

pub(super) fn fold_shl(lhs: Int32Expr, rhs: Int32Expr) -> Int32Expr {
    if lhs.is_zero() {
        return keep_effect_i32(rhs.into_expr(), Int32Expr::zero());
    }
    if let Some(k) = rhs.const_val() {
        let s = (k as u32) & 31;
        if let Some(v) = lhs.const_val() {
            return Int32Expr::lit(v.wrapping_shl(s));
        }
        if s == 0 {
            return lhs;
        }
        return Int32Expr::from_i32(jsast::binary(
            JsBinOp::Shl,
            lhs.into_expr(),
            jsast::num(f64::from(s)),
        ));
    }
    Int32Expr::from_i32(jsast::binary(
        JsBinOp::Shl,
        lhs.into_expr(),
        rhs.into_expr(),
    ))
}

fn fold_ushr_pos_shift(lhs: Int32Expr, rhs: Int32Expr) -> Int32Expr {
    if lhs.is_zero() {
        return keep_effect_i32(rhs.into_expr(), Int32Expr::zero());
    }
    if let Some(k) = rhs.const_val() {
        let s = (k as u32) & 31;
        if let Some(v) = lhs.const_val() {
            return Int32Expr::lit(((v as u32) >> s) as i32);
        }
        return Int32Expr::from_i32(jsast::binary(
            JsBinOp::UShr,
            lhs.into_expr(),
            jsast::num(f64::from(s)),
        ));
    }
    Int32Expr::from_i32(jsast::binary(
        JsBinOp::UShr,
        lhs.into_expr(),
        rhs.into_expr(),
    ))
}

fn fold_ushr_i32(lhs: Int32Expr, rhs: Int32Expr) -> Int32Expr {
    if lhs.is_zero() {
        return keep_effect_i32(rhs.into_expr(), Int32Expr::zero());
    }
    if let Some(k) = rhs.const_val() {
        let s = (k as u32) & 31;
        if let Some(v) = lhs.const_val() {
            return Int32Expr::lit(((v as u32) >> s) as i32);
        }
        if s == 0 {
            return lhs;
        }
        return Int32Expr::from_i32(jsast::binary(
            JsBinOp::UShr,
            lhs.into_expr(),
            jsast::num(f64::from(s)),
        ));
    }
    Int32Expr::wrap(jsast::binary(
        JsBinOp::UShr,
        lhs.into_expr(),
        rhs.into_expr(),
    ))
}

pub(super) fn fold_shr_signed(lhs: Int32Expr, rhs: Int32Expr) -> Int32Expr {
    match lhs.const_val() {
        Some(0) => return keep_effect_i32(rhs.into_expr(), Int32Expr::zero()),
        Some(-1) => return keep_effect_i32(rhs.into_expr(), Int32Expr::lit(-1)),
        _ => {}
    }
    if let Some(k) = rhs.const_val() {
        let s = (k as u32) & 31;
        if let Some(v) = lhs.const_val() {
            return Int32Expr::lit(v >> s);
        }
        if s == 0 {
            return lhs;
        }
        return Int32Expr::from_i32(jsast::binary(
            JsBinOp::Shr,
            lhs.into_expr(),
            jsast::num(f64::from(s)),
        ));
    }
    Int32Expr::from_i32(jsast::binary(
        JsBinOp::Shr,
        lhs.into_expr(),
        rhs.into_expr(),
    ))
}

pub(super) fn fold_bit_or_i32(lhs: Int32Expr, rhs: Int32Expr) -> Int32Expr {
    match (lhs.const_val(), rhs.const_val()) {
        (Some(0), _) => rhs,
        (_, Some(0)) => lhs,
        (Some(-1), _) => keep_effect_i32(rhs.into_expr(), Int32Expr::lit(-1)),
        (_, Some(-1)) => keep_effect_i32(lhs.into_expr(), Int32Expr::lit(-1)),
        (Some(a), Some(b)) => Int32Expr::lit(a | b),
        _ => Int32Expr::from_i32(jsast::binary(
            JsBinOp::BitOr,
            lhs.into_expr(),
            rhs.into_expr(),
        )),
    }
}

pub(super) fn fold_cond_i32(cond: Expr, then_expr: Int32Expr, else_expr: Int32Expr) -> Int32Expr {
    if let (Some(a), Some(b)) = (then_expr.const_val(), else_expr.const_val()) {
        if a == b {
            return keep_effect_i32(cond, then_expr);
        }
    }
    Int32Expr::from_i32(jsast::cond(
        cond,
        then_expr.into_expr(),
        else_expr.into_expr(),
    ))
}

pub(super) fn shl_pair_typed(
    cx: &mut JsCx<'_>,
    stmts: &mut Vec<Stmt>,
    a: I64PairExpr,
    shift_amount: Int32Expr,
) -> I64PairExpr {
    if let Some(k) = shift_amount.const_val().map(|s| (s & 63) as u32) {
        if k == 0 {
            return a;
        }
        if let Some(av) = a.const_u64() {
            return I64PairExpr::literal(u128::from(av.wrapping_shl(k)));
        }
        if k < 32 {
            if a.lo.is_zero() {
                return I64PairExpr::new(
                    Int32Expr::zero(),
                    fold_shl(a.hi, Int32Expr::lit(k as i32)),
                );
            }
            let al = a.lo.materialize(cx, stmts);
            let lo = fold_shl(al.clone(), Int32Expr::lit(k as i32));
            let hi = fold_bit_or_i32(
                fold_shl(a.hi, Int32Expr::lit(k as i32)),
                fold_ushr_pos_shift(al, Int32Expr::lit((32 - k) as i32)),
            );
            return I64PairExpr::new(lo, hi);
        }
        if k == 32 {
            if !jsast::is_droppable(a.hi.as_expr()) {
                let al = a.lo.materialize(cx, stmts);
                stmts.push(Stmt::ExprStmt(a.hi.into_expr()));
                return I64PairExpr::new(Int32Expr::zero(), al);
            }
            return I64PairExpr::new(Int32Expr::zero(), a.lo);
        }
        if !jsast::is_droppable(a.hi.as_expr()) {
            let al = a.lo.materialize(cx, stmts);
            stmts.push(Stmt::ExprStmt(a.hi.into_expr()));
            let hi = fold_shl(al, Int32Expr::lit((k - 32) as i32));
            return I64PairExpr::new(Int32Expr::zero(), hi);
        }
        let hi = fold_shl(a.lo, Int32Expr::lit((k - 32) as i32));
        return I64PairExpr::new(Int32Expr::zero(), hi);
    }
    if a.is_zero() {
        discard_i32_effect(stmts, shift_amount);
        return I64PairExpr::zero();
    }
    let a = a.materialize(cx, stmts);
    let k = mask_shift_63(shift_amount).materialize(cx, stmts);
    let high_flag = jsast::binary(
        JsBinOp::StrictNe,
        jsast::binary(JsBinOp::BitAnd, k.as_expr().clone(), jsast::num(32.0)),
        jsast::num(0.0),
    );
    let lo = fold_cond_i32(
        high_flag.clone(),
        Int32Expr::zero(),
        fold_shl(a.lo.clone(), k.clone()),
    );
    // `(al >>> 1) >>> (31 - k)` equals `al >>> (32 - k)` for `1..=31` and `0` when `k == 0`
    // because `(al >>> 1)` has only 31 significant bits, avoiding JS `x >>> 32 == x`.
    let al_shr1 = fold_ushr_pos_shift(a.lo.clone(), Int32Expr::lit(1));
    let cross = fold_ushr_pos_shift(
        al_shr1,
        Int32Expr::from_i32(jsast::binary(
            JsBinOp::Sub,
            jsast::num(31.0),
            k.as_expr().clone(),
        )),
    );
    let hi_lt32 = fold_bit_or_i32(fold_shl(a.hi, k.clone()), cross);
    let hi = fold_cond_i32(high_flag, fold_shl(a.lo, k), hi_lt32);
    I64PairExpr::new(lo, hi)
}

/// Computes `(lo, hi)` for 64-bit left shift `(a << (amount & 63))`.
pub fn shl_pair(
    cx: &mut JsCx<'_>,
    stmts: &mut Vec<Stmt>,
    a: (Expr, Expr),
    shift_amount: Expr,
) -> (Expr, Expr) {
    shl_pair_typed(
        cx,
        stmts,
        I64PairExpr::from_pair(a),
        Int32Expr::from_i32(shift_amount),
    )
    .into_pair()
}

pub(super) fn shr_pair_typed(
    cx: &mut JsCx<'_>,
    stmts: &mut Vec<Stmt>,
    signed: bool,
    a: I64PairExpr,
    shift_amount: Int32Expr,
) -> I64PairExpr {
    let shift_hi = |expr: Int32Expr, amt: Int32Expr| {
        if signed {
            fold_shr_signed(expr, amt)
        } else {
            fold_ushr_i32(expr, amt)
        }
    };
    let fill_hi = |ah_expr: Int32Expr| {
        if signed {
            fold_shr_signed(ah_expr, Int32Expr::lit(31))
        } else {
            Int32Expr::zero()
        }
    };

    if let Some(k) = shift_amount.const_val().map(|s| (s & 63) as u32) {
        if k == 0 {
            return a;
        }
        if let Some(av) = a.const_u64() {
            let shifted = if signed {
                (av as i64).wrapping_shr(k) as u64
            } else {
                av.wrapping_shr(k)
            };
            return I64PairExpr::literal(u128::from(shifted));
        }
        if k < 32 {
            let ah = a.hi.materialize(cx, stmts);
            let lo = fold_bit_or_i32(
                fold_ushr_pos_shift(a.lo, Int32Expr::lit(k as i32)),
                fold_shl(ah.clone(), Int32Expr::lit((32 - k) as i32)),
            );
            let hi = shift_hi(ah, Int32Expr::lit(k as i32));
            return I64PairExpr::new(lo, hi);
        }
        discard_i32_effect(stmts, a.lo);
        if k == 32 {
            let ah = a.hi.materialize(cx, stmts);
            return I64PairExpr::new(ah.clone(), fill_hi(ah));
        }
        let ah = a.hi.materialize(cx, stmts);
        let lo = shift_hi(ah.clone(), Int32Expr::lit((k - 32) as i32));
        let hi = fill_hi(ah);
        return I64PairExpr::new(lo, hi);
    }

    if a.is_zero() {
        discard_i32_effect(stmts, shift_amount);
        return I64PairExpr::zero();
    }
    let a = a.materialize(cx, stmts);
    let k = mask_shift_63(shift_amount).materialize(cx, stmts);
    let high_flag = jsast::binary(
        JsBinOp::StrictNe,
        jsast::binary(JsBinOp::BitAnd, k.as_expr().clone(), jsast::num(32.0)),
        jsast::num(0.0),
    );
    // `(ah << 1) << (31 - k)` equals `ah << (32 - k)` for `1..=31` and `0` when `k == 0`.
    let ah_shl1 = fold_shl(a.hi.clone(), Int32Expr::lit(1));
    let cross = fold_shl(
        ah_shl1,
        Int32Expr::from_i32(jsast::binary(
            JsBinOp::Sub,
            jsast::num(31.0),
            k.as_expr().clone(),
        )),
    );
    let lo_lt32 = if cross.is_zero() {
        fold_ushr_i32(a.lo, k.clone())
    } else if a.lo.is_zero() {
        cross
    } else {
        Int32Expr::from_i32(jsast::binary(
            JsBinOp::BitOr,
            jsast::binary(JsBinOp::UShr, a.lo.into_expr(), k.as_expr().clone()),
            cross.into_expr(),
        ))
    };
    let lo = fold_cond_i32(
        high_flag.clone(),
        shift_hi(a.hi.clone(), k.clone()),
        lo_lt32,
    );
    let hi = fold_cond_i32(high_flag, fill_hi(a.hi.clone()), shift_hi(a.hi, k));
    I64PairExpr::new(lo, hi)
}

/// Computes `(lo, hi)` for 64-bit right shift (`>>` arithmetic if `signed`, `>>>` logical else).
pub fn shr_pair(
    cx: &mut JsCx<'_>,
    stmts: &mut Vec<Stmt>,
    signed: bool,
    a: (Expr, Expr),
    shift_amount: Expr,
) -> (Expr, Expr) {
    shr_pair_typed(
        cx,
        stmts,
        signed,
        I64PairExpr::from_pair(a),
        Int32Expr::from_i32(shift_amount),
    )
    .into_pair()
}

fn rotate_pair_typed(
    cx: &mut JsCx<'_>,
    stmts: &mut Vec<Stmt>,
    left: bool,
    a: I64PairExpr,
    shift_amount: Int32Expr,
) -> I64PairExpr {
    if let Some(raw) = shift_amount.const_val() {
        let k = if left {
            (raw & 63) as u32
        } else {
            ((64 - (raw & 63)) & 63) as u32
        };
        if k == 0 {
            return a;
        }
        if let Some(av) = a.const_u64() {
            return I64PairExpr::literal(u128::from(av.rotate_left(k)));
        }
        if k == 32 {
            return I64PairExpr::new(a.hi, a.lo);
        }
        let a = a.materialize(cx, stmts);
        let (x, y, r) = if k < 32 {
            (a.lo, a.hi, k)
        } else {
            (a.hi, a.lo, k - 32)
        };
        let lo = fold_bit_or_i32(
            fold_shl(x.clone(), Int32Expr::lit(r as i32)),
            fold_ushr_pos_shift(y.clone(), Int32Expr::lit((32 - r) as i32)),
        );
        let hi = fold_bit_or_i32(
            fold_shl(y, Int32Expr::lit(r as i32)),
            fold_ushr_pos_shift(x, Int32Expr::lit((32 - r) as i32)),
        );
        return I64PairExpr::new(lo, hi);
    }

    if a.is_zero() {
        discard_i32_effect(stmts, shift_amount);
        return I64PairExpr::zero();
    }
    let a = a.materialize(cx, stmts);
    let raw_masked = mask_shift_63(shift_amount);
    let k = if left {
        raw_masked
    } else {
        Int32Expr::from_i32(jsast::binary(
            JsBinOp::BitAnd,
            jsast::neg(raw_masked.into_expr()),
            jsast::num(63.0),
        ))
    }
    .materialize(cx, stmts);
    let m = Int32Expr::from_i32(jsast::binary(
        JsBinOp::BitAnd,
        k.as_expr().clone(),
        jsast::num(31.0),
    ))
    .materialize(cx, stmts);
    let inv_m = Int32Expr::from_i32(jsast::binary(
        JsBinOp::Sub,
        jsast::num(31.0),
        m.as_expr().clone(),
    ))
    .materialize(cx, stmts);
    let rot = |x: Int32Expr, y: Int32Expr| {
        let y_shr1 = fold_ushr_pos_shift(y, Int32Expr::lit(1));
        fold_bit_or_i32(
            fold_shl(x, m.clone()),
            fold_ushr_pos_shift(y_shr1, inv_m.clone()),
        )
    };
    let r_lo = rot(a.lo.clone(), a.hi.clone()).materialize(cx, stmts);
    let r_hi = rot(a.hi, a.lo).materialize(cx, stmts);
    let swap = materialize(
        cx,
        stmts,
        jsast::binary(
            JsBinOp::StrictNe,
            jsast::binary(JsBinOp::BitAnd, k.into_expr(), jsast::num(32.0)),
            jsast::num(0.0),
        ),
    );
    let lo = fold_cond_i32(swap.clone(), r_hi.clone(), r_lo.clone());
    let hi = fold_cond_i32(swap, r_lo, r_hi);
    I64PairExpr::new(lo, hi)
}

/// Computes `(lo, hi)` for `rotate_left` or `rotate_right`.
pub fn rotate_pair(
    cx: &mut JsCx<'_>,
    stmts: &mut Vec<Stmt>,
    left: bool,
    a: (Expr, Expr),
    shift_amount: Expr,
) -> (Expr, Expr) {
    rotate_pair_typed(
        cx,
        stmts,
        left,
        I64PairExpr::from_pair(a),
        Int32Expr::from_i32(shift_amount),
    )
    .into_pair()
}

/// 32-bit SWAR popcount of a signed `Int32Expr` lane (consumed once into a temp).
fn ctpop32(cx: &mut JsCx<'_>, stmts: &mut Vec<Stmt>, val: Int32Expr) -> Int32Expr {
    let and = |l: Expr, mask: u32| jsast::binary(JsBinOp::BitAnd, l, jsast::num(f64::from(mask)));
    let ushr = |l: Expr, s: u32| jsast::binary(JsBinOp::UShr, l, jsast::num(f64::from(s)));
    let (bind, slot_name) = cx.temp_var(val.into_expr());
    let slot = jsast::id(slot_name.clone());
    stmts.push(bind);
    stmts.push(jsast::assign_stmt(
        jsast::AssignTarget::ident(slot_name.clone()),
        jsast::binary(
            JsBinOp::Sub,
            slot.clone(),
            and(ushr(slot.clone(), 1), 0x5555_5555),
        ),
    ));
    stmts.push(jsast::assign_stmt(
        jsast::AssignTarget::ident(slot_name.clone()),
        jsast::binary(
            JsBinOp::Add,
            and(slot.clone(), 0x3333_3333),
            and(ushr(slot.clone(), 2), 0x3333_3333),
        ),
    ));
    stmts.push(jsast::assign_stmt(
        jsast::AssignTarget::ident(slot_name),
        and(
            jsast::binary(JsBinOp::Add, slot.clone(), ushr(slot.clone(), 4)),
            0x0f0f_0f0f,
        ),
    ));
    Int32Expr::from_i32(ushr(
        jsast::imul(slot, jsast::num(f64::from(0x0101_0101u32))),
        24,
    ))
}

/// 32-bit byte swap returning signed [`Int32Expr`].
fn bswap32(cx: &mut JsCx<'_>, stmts: &mut Vec<Stmt>, val: Int32Expr) -> Int32Expr {
    let v = val.materialize(cx, stmts).into_expr();
    let and = |l: Expr, mask: u32| jsast::binary(JsBinOp::BitAnd, l, jsast::num(f64::from(mask)));
    let ushr = |l: Expr, s: u32| jsast::binary(JsBinOp::UShr, l, jsast::num(f64::from(s)));
    let shl = |l: Expr, s: u32| jsast::binary(JsBinOp::Shl, l, jsast::num(f64::from(s)));
    let or = |l: Expr, r: Expr| jsast::binary(JsBinOp::BitOr, l, r);
    Int32Expr::from_i32(or(
        or(ushr(v.clone(), 24), and(ushr(v.clone(), 8), 0x0000_ff00)),
        or(and(shl(v.clone(), 8), 0x00ff_0000), shl(v, 24)),
    ))
}

/// 32-bit bit reversal returning signed [`Int32Expr`].
fn bitreverse32(cx: &mut JsCx<'_>, stmts: &mut Vec<Stmt>, val: Int32Expr) -> Int32Expr {
    let and = |l: Expr, mask: u32| jsast::binary(JsBinOp::BitAnd, l, jsast::num(f64::from(mask)));
    let ushr = |l: Expr, s: u32| jsast::binary(JsBinOp::UShr, l, jsast::num(f64::from(s)));
    let shl = |l: Expr, s: u32| jsast::binary(JsBinOp::Shl, l, jsast::num(f64::from(s)));
    let or = |l: Expr, r: Expr| jsast::binary(JsBinOp::BitOr, l, r);
    let (bind, slot_name) = cx.temp_var(val.into_expr());
    let slot = jsast::id(slot_name.clone());
    stmts.push(bind);
    let swap = |width: u32, pattern: u32| {
        or(
            and(ushr(slot.clone(), width), pattern),
            shl(and(slot.clone(), pattern), width),
        )
    };
    stmts.push(jsast::assign_stmt(
        jsast::AssignTarget::ident(slot_name.clone()),
        swap(1, 0x5555_5555),
    ));
    stmts.push(jsast::assign_stmt(
        jsast::AssignTarget::ident(slot_name.clone()),
        swap(2, 0x3333_3333),
    ));
    stmts.push(jsast::assign_stmt(
        jsast::AssignTarget::ident(slot_name.clone()),
        swap(4, 0x0f0f_0f0f),
    ));
    stmts.push(jsast::assign_stmt(
        jsast::AssignTarget::ident(slot_name),
        swap(8, 0x00ff_00ff),
    ));
    Int32Expr::from_i32(or(ushr(slot.clone(), 16), shl(slot, 16)))
}

fn bit_count_intrinsic_typed(
    cx: &mut JsCx<'_>,
    stmts: &mut Vec<Stmt>,
    name: &str,
    a: I64PairExpr,
) -> Expr {
    let clz = |x: Expr| jsast::call(jsast::member(jsast::id("Math"), "clz32"), vec![x]);
    match name {
        "ctlz" | "ctlz_nonzero" => {
            let ah = a.hi.materialize(cx, stmts).into_expr();
            jsast::cond(
                jsast::binary(JsBinOp::StrictNe, ah.clone(), jsast::num(0.0)),
                clz(ah),
                jsast::binary(JsBinOp::Add, jsast::num(32.0), clz(a.lo.into_expr())),
            )
        }
        "cttz" | "cttz_nonzero" => {
            let a = a.materialize(cx, stmts);
            let al = a.lo.into_expr();
            let ah = a.hi.into_expr();
            let low_lo = jsast::binary(JsBinOp::BitAnd, al.clone(), jsast::neg(al.clone()));
            let low_hi = jsast::binary(JsBinOp::BitAnd, ah.clone(), jsast::neg(ah.clone()));
            jsast::cond(
                jsast::binary(JsBinOp::StrictNe, al, jsast::num(0.0)),
                jsast::binary(JsBinOp::Sub, jsast::num(31.0), clz(low_lo)),
                jsast::cond(
                    jsast::binary(JsBinOp::StrictNe, ah, jsast::num(0.0)),
                    jsast::binary(JsBinOp::Sub, jsast::num(63.0), clz(low_hi)),
                    jsast::num(64.0),
                ),
            )
        }
        "ctpop" => jsast::binary(
            JsBinOp::Add,
            ctpop32(cx, stmts, a.lo).into_expr(),
            ctpop32(cx, stmts, a.hi).into_expr(),
        ),
        _ => unreachable!(),
    }
}

/// Scalar `u32` result of `ctlz` / `ctlz_nonzero` / `cttz` / `cttz_nonzero` / `ctpop`.
pub fn bit_count_intrinsic(
    cx: &mut JsCx<'_>,
    stmts: &mut Vec<Stmt>,
    name: &str,
    a: (Expr, Expr),
) -> Expr {
    bit_count_intrinsic_typed(cx, stmts, name, I64PairExpr::from_pair(a))
}

fn bit_permute_pair_typed(
    cx: &mut JsCx<'_>,
    stmts: &mut Vec<Stmt>,
    name: &str,
    a: I64PairExpr,
) -> I64PairExpr {
    match name {
        "bswap" => I64PairExpr::new(bswap32(cx, stmts, a.hi), bswap32(cx, stmts, a.lo)),
        "bitreverse" => {
            I64PairExpr::new(bitreverse32(cx, stmts, a.hi), bitreverse32(cx, stmts, a.lo))
        }
        _ => unreachable!(),
    }
}

/// 64-bit pair result of `bswap` or `bitreverse`.
pub fn bit_permute_pair(
    cx: &mut JsCx<'_>,
    stmts: &mut Vec<Stmt>,
    name: &str,
    a: (Expr, Expr),
) -> (Expr, Expr) {
    bit_permute_pair_typed(cx, stmts, name, I64PairExpr::from_pair(a)).into_pair()
}
