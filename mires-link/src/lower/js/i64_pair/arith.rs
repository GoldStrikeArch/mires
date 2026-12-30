//! 64-bit scalar-pair arithmetic, multiplication, division/remainder, comparison, overflow,
//! and saturating lowering.

use mires_jir_ssa::repr::ValueId;
use mires_jsast::jsast::{self, BinOp as JsBinOp, Expr, Stmt};
use mires_object::jir::semantic::BinaryOp;
use mires_object::opts::Profile;

use super::super::value::{self, OrderingExprs};
use super::super::JsCx;
use super::analyze::{I64Range, MAX_SAFE_INT53};
use super::bitwise::{bitwise_pair, shl_pair, shr_pair};
use super::carriers::{
    const_i32, discard_i32_effect, discard_pair_effects, materialize, FreshBool, FreshOverflow,
    FreshPair, I64PairExpr, Int32Expr, Volatile,
};
use super::helpers::{
    HELPER_HI, HELPER_MUL, HELPER_MUL_OVF, HELPER_OVF, HELPER_RH, HELPER_RL, HELPER_SDIV,
    HELPER_SDIVREM, HELPER_SREM, HELPER_UDIV, HELPER_UDIVREM, HELPER_UREM,
};

/// Paired quotient and remainder outputs of [`div_rem_both_pair`], where either or both pairs may
/// still reference volatile scratch registers (`$__mires_i64_hi`, `$__mires_i64_rl`,
/// `$__mires_i64_rh`).
#[must_use = "DivRemPairs may reference volatile scratch registers and must be settled or assigned"]
#[derive(Debug, PartialEq)]
pub struct DivRemPairs {
    pub quot: FreshPair,
    pub rem: FreshPair,
}

/// If `expr` is syntactically guaranteed to evaluate to a non-negative 31-bit Smi integer in
/// `[0, max]` (`max <= i32::MAX`), returns `Some(max)` so `>>> 0` coercions and 32-bit carry
/// checks can be elided soundly.
fn syntactic_u31_max(expr: &Expr) -> Option<u32> {
    if let Some(c) = const_i32(expr) {
        return (c >= 0).then_some(c as u32);
    }
    match expr {
        Expr::Binary(JsBinOp::BitAnd, l, r) => {
            let lm = const_i32(l).filter(|&m| m >= 0).map(|m| m as u32);
            let rm = const_i32(r).filter(|&m| m >= 0).map(|m| m as u32);
            match (lm, rm) {
                (Some(a), Some(b)) => Some(a.min(b)),
                (Some(m), None) | (None, Some(m)) => Some(m),
                (None, None) => None,
            }
        }
        Expr::Binary(JsBinOp::UShr, _, r) => const_i32(r)
            .filter(|&s| (1..=31).contains(&s))
            .map(|s| u32::MAX >> (s as u32)),
        Expr::Cond(_, t, f) => Some(syntactic_u31_max(t)?.max(syntactic_u31_max(f)?)),
        _ => None,
    }
}

/// Computes `I64PairExpr` for `Add`, emitting statements into `stmts`.
pub fn add_pair(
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
    // Zero-carry fast path when both operands have `hi === 0` and non-negative 31-bit Smi low
    // halves (`a_lo + b_lo <= 2^32 - 2 < 2^32`), avoiding both the temp binding and carry check.
    if a.hi.is_zero() && b.hi.is_zero() {
        if let (Some(am), Some(bm)) = (
            syntactic_u31_max(a.lo.as_expr()),
            syntactic_u31_max(b.lo.as_expr()),
        ) {
            if u64::from(am) + u64::from(bm) <= u64::from(u32::MAX) {
                discard_i32_effect(stmts, a.hi);
                discard_i32_effect(stmts, b.hi);
                let lo = Int32Expr::wrap(jsast::binary(
                    JsBinOp::Add,
                    a.lo.into_expr(),
                    b.lo.into_expr(),
                ));
                return I64PairExpr::new(lo, Int32Expr::zero());
            }
        }
    }
    // Increment-by-1 Smi carry fast path (`a + 1` or `1 + b`): unsigned wraparound of `x + 1`
    // occurs iff `(x + 1) | 0 === 0`, avoiding two `>>> 0` unsigned promotions.
    if b.is_one() || a.is_one() {
        let var = if b.is_one() { a } else { b };
        let sum_lo = Int32Expr::wrap(jsast::binary(
            JsBinOp::Add,
            var.lo.into_expr(),
            jsast::num(1.0),
        ));
        let lo_var = sum_lo.bind_temp(cx, stmts);
        let carry = Int32Expr::from_bool(jsast::binary(
            JsBinOp::StrictEq,
            lo_var.as_expr().clone(),
            jsast::num(0.0),
        ));
        let hi_sum = if var.hi.is_zero() {
            carry
        } else {
            Int32Expr::wrap(jsast::binary(
                JsBinOp::Add,
                var.hi.into_expr(),
                carry.into_expr(),
            ))
        };
        return I64PairExpr::new(lo_var, hi_sum);
    }
    let al = a.lo.materialize(cx, stmts);
    let sum_lo = Int32Expr::wrap(jsast::binary(
        JsBinOp::Add,
        al.as_expr().clone(),
        b.lo.into_expr(),
    ));
    let lo_var = sum_lo.bind_temp(cx, stmts);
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

/// Computes `I64PairExpr` for `Sub`.
pub fn sub_pair(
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
    // Decrement-by-1 Smi borrow fast path (`a - 1`): unsigned borrow occurs iff `al === 0`,
    // avoiding two `>>> 0` unsigned promotions.
    if b.is_one() {
        let al = a.lo.materialize(cx, stmts);
        let lo = Int32Expr::wrap(jsast::binary(
            JsBinOp::Sub,
            al.as_expr().clone(),
            jsast::num(1.0),
        ));
        let borrow = Int32Expr::from_bool(jsast::binary(
            JsBinOp::StrictEq,
            al.into_expr(),
            jsast::num(0.0),
        ));
        let hi = Int32Expr::wrap(jsast::binary(
            JsBinOp::Sub,
            a.hi.into_expr(),
            borrow.into_expr(),
        ));
        return I64PairExpr::new(lo, hi);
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

/// Computes `I64PairExpr` for two's complement `Neg` (`-x`).
pub fn neg_pair(cx: &mut JsCx<'_>, stmts: &mut Vec<Stmt>, a: I64PairExpr) -> I64PairExpr {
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

/// Exact IEEE-754 binary `2^-32` (`0x1p-32`).
const INV_2_32: f64 = 2.328_306_436_538_696_3e-10;

fn imul_opt(x: Int32Expr, y: Int32Expr) -> Int32Expr {
    match (x.const_val(), y.const_val()) {
        (Some(0), _) | (_, Some(0)) => Int32Expr::zero(),
        (Some(1), _) => y,
        (_, Some(1)) => x,
        (Some(-1), _) => Int32Expr::wrap(jsast::neg(y.into_expr())),
        (_, Some(-1)) => Int32Expr::wrap(jsast::neg(x.into_expr())),
        (Some(xv), Some(yv)) => Int32Expr::lit(xv.wrapping_mul(yv)),
        _ => Int32Expr::imul(x.into_expr(), y.into_expr()),
    }
}

/// Computes a [`FreshPair`] for 64-bit `Mul`. Under optimized non-`ReleaseSize` profiles, inlines
/// the exact 2-op IEEE-754 + `Math.imul` product directly into `stmts` (eliminating
/// `$__mires_i64_mul` and `$__mires_i64_hi` while specializing away zero high halves); under
/// `ReleaseSize` / debug falls back to `$__mires_i64_mul` + volatile `$__mires_i64_hi`.
pub fn mul_pair(
    cx: &mut JsCx<'_>,
    stmts: &mut Vec<Stmt>,
    a: I64PairExpr,
    b: I64PairExpr,
) -> FreshPair {
    if let (Some(av), Some(bv)) = (a.const_u64(), b.const_u64()) {
        return FreshPair::settled(I64PairExpr::literal(u128::from(av.wrapping_mul(bv))));
    }
    if a.is_zero() || b.is_zero() {
        discard_pair_effects(stmts, a);
        discard_pair_effects(stmts, b);
        return FreshPair::settled(I64PairExpr::zero());
    }
    if b.is_one() {
        return FreshPair::settled(a);
    }
    if a.is_one() {
        return FreshPair::settled(b);
    }
    if b.const_u64() == Some(u64::MAX) {
        return FreshPair::settled(neg_pair(cx, stmts, a));
    }
    if a.const_u64() == Some(u64::MAX) {
        return FreshPair::settled(neg_pair(cx, stmts, b));
    }
    if let Some((var, shift)) = pow2_shift(&b)
        .map(|s| (a.clone(), s))
        .or_else(|| pow2_shift(&a).map(|s| (b.clone(), s)))
    {
        return FreshPair::settled(shl_pair(cx, stmts, var, jsast::num(f64::from(shift))));
    }
    if let Some((var, c)) = small_mul_const(&b)
        .map(|c| (a.clone(), c))
        .or_else(|| small_mul_const(&a).map(|c| (b.clone(), c)))
    {
        return FreshPair::settled(mul_pair_small_const(cx, stmts, var, c));
    }
    if a.lo.is_zero() {
        discard_i32_effect(stmts, a.lo);
        let hi = imul_opt(a.hi, b.lo);
        discard_i32_effect(stmts, b.hi);
        return FreshPair::settled(I64PairExpr::new(Int32Expr::zero(), hi));
    }
    if b.lo.is_zero() {
        discard_i32_effect(stmts, b.lo);
        let hi = imul_opt(a.lo, b.hi);
        discard_i32_effect(stmts, a.hi);
        return FreshPair::settled(I64PairExpr::new(Int32Expr::zero(), hi));
    }
    if cx.opts.is_optimized() && cx.opts.profile() != Some(Profile::ReleaseSize) {
        return FreshPair::settled(inline_mul_pair(cx, stmts, a, b));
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
    let (bind, lo_name) = cx.temp_var(call);
    stmts.push(bind);
    FreshPair::volatile_hi(
        Int32Expr::ident(lo_name),
        Volatile::new(Int32Expr::ident(HELPER_HI)),
    )
}

fn pow2_shift(pair: &I64PairExpr) -> Option<i32> {
    let c = pair.const_u64()?;
    (c > 1 && c.is_power_of_two()).then_some(c.trailing_zeros() as i32)
}

fn small_mul_const(pair: &I64PairExpr) -> Option<u32> {
    if !pair.hi.is_zero() {
        return None;
    }
    let c = pair.lo.const_val()? as u32;
    (2..=2_097_152).contains(&c).then_some(c)
}

/// Exact multiply by a small unsigned constant `2 <= c <= 2^21`:
/// `(vl >>> 0) * c < 2^32 * 2^21 = 2^53` is exact in IEEE-754 `f64`, and scaling by exact binary
/// `2^-32` only decrements the exponent, so `((vl >>> 0) * c * 2^-32) | 0` yields the exact
/// unsigned carry into `hi`.
fn mul_pair_small_const(
    cx: &mut JsCx<'_>,
    stmts: &mut Vec<Stmt>,
    var: I64PairExpr,
    c: u32,
) -> I64PairExpr {
    let c_lit = Int32Expr::lit(c as i32);
    if var.lo.is_zero() {
        discard_i32_effect(stmts, var.lo);
        return I64PairExpr::new(Int32Expr::zero(), imul_opt(var.hi, c_lit));
    }
    let vl = var.lo.materialize(cx, stmts);
    let lo = Int32Expr::imul(vl.as_expr().clone(), c_lit.as_expr().clone());
    // Truncate `hi_low` via `| 0` BEFORE adding `Math.imul(ah, c)` so a negative cross-term
    // never cancels the non-negative fractional part `lo / 2^32` toward zero.
    let hi_low = Int32Expr::wrap(jsast::binary(
        JsBinOp::Mul,
        jsast::binary(JsBinOp::Mul, vl.into_u32_expr(), jsast::num(f64::from(c))),
        jsast::num(INV_2_32),
    ));
    let hi = if var.hi.is_zero() {
        discard_i32_effect(stmts, var.hi);
        hi_low
    } else {
        let cross = jsast::imul(var.hi.into_expr(), c_lit.into_expr());
        Int32Expr::wrap(jsast::binary(JsBinOp::Add, hi_low.into_expr(), cross))
    };
    I64PairExpr::new(lo, hi)
}

/// Computes a [`FreshPair`] for 64-bit `Mul` given SSA operand value IDs, exploiting proven
/// 32-bit Smi and 53-bit exact IEEE-754 safe-int operand ranges from `I64FuncAnalysis`.
pub fn mul_pair_values(
    cx: &mut JsCx<'_>,
    stmts: &mut Vec<Stmt>,
    lhs_val: ValueId,
    rhs_val: ValueId,
    mut a: I64PairExpr,
    mut b: I64PairExpr,
) -> FreshPair {
    if let (Some(av), Some(bv)) = (a.const_u64(), b.const_u64()) {
        return FreshPair::settled(I64PairExpr::literal(u128::from(av.wrapping_mul(bv))));
    }
    let lr = cx.env.i64_analysis.value_range(lhs_val);
    let rr = cx.env.i64_analysis.value_range(rhs_val);
    if let (Some(l), Some(r)) = (lr, rr) {
        if l.min >= 0 && r.min >= 0 {
            if let Some(max_prod) = l.max.checked_mul(r.max) {
                if max_prod <= i128::from(u32::MAX) {
                    discard_i32_effect(stmts, a.hi);
                    discard_i32_effect(stmts, b.hi);
                    return FreshPair::settled(I64PairExpr::new(
                        imul_opt(a.lo, b.lo),
                        Int32Expr::zero(),
                    ));
                }
                if l.is_u32()
                    && r.is_u32()
                    && max_prod <= MAX_SAFE_INT53
                    && cx.opts.is_optimized()
                    && cx.opts.profile() != Some(Profile::ReleaseSize)
                {
                    // Exact 53-bit IEEE-754 safe-int non-negative product: `fl(A * B) === A * B`
                    // with zero rounding error and zero high-lane cross-terms.
                    discard_i32_effect(stmts, a.hi);
                    discard_i32_effect(stmts, b.hi);
                    let al = a.lo.materialize(cx, stmts);
                    let bl = b.lo.materialize(cx, stmts);
                    let lo = imul_opt(al.clone(), bl.clone());
                    let hi = Int32Expr::wrap(jsast::binary(
                        JsBinOp::Mul,
                        jsast::binary(JsBinOp::Mul, al.into_u32_expr(), bl.into_u32_expr()),
                        jsast::num(INV_2_32),
                    ));
                    return FreshPair::settled(I64PairExpr::new(lo, hi));
                }
            }
        } else if l.is_i32() && r.is_i32() {
            let corners = [
                l.min.checked_mul(r.min),
                l.min.checked_mul(r.max),
                l.max.checked_mul(r.min),
                l.max.checked_mul(r.max),
            ];
            if corners
                .into_iter()
                .all(|c| c.is_some_and(|p| p >= i128::from(i32::MIN) && p <= i128::from(i32::MAX)))
            {
                discard_i32_effect(stmts, a.hi);
                discard_i32_effect(stmts, b.hi);
                let lo = imul_opt(a.lo, b.lo).materialize(cx, stmts);
                let hi = Int32Expr::shr(lo.as_expr().clone(), jsast::num(31.0));
                return FreshPair::settled(I64PairExpr::new(lo, hi));
            }
        }
    }
    if lr.is_some_and(I64Range::is_u32) && !a.hi.is_zero() {
        discard_i32_effect(stmts, a.hi);
        a.hi = Int32Expr::zero();
    }
    if rr.is_some_and(I64Range::is_u32) && !b.hi.is_zero() {
        discard_i32_effect(stmts, b.hi);
        b.hi = Int32Expr::zero();
    }
    mul_pair(cx, stmts, a, b)
}

/// Exact 2-op IEEE-754 + `Math.imul` 64-bit wrapping multiply with zero global spills.
///
/// For any unsigned 32-bit `A = a_lo >>> 0`, `B = b_lo >>> 0`, with `lo = Math.imul(a_lo, b_lo)`:
/// - If `P = A * B < 2^53`: `fl(A * B) == P` exactly, so `(fl(A * B) - (lo >>> 0)) * 2^-32 == hi`.
/// - If `2^53 <= P < 2^64`: `|fl(A * B) - P| <= 1024`, `|fl(fl(A * B) - (lo >>> 0)) - hi*2^32| <= 2048`;
///   multiplying by exact binary `2^-32` yields `|err| <= 2^-21 < 5e-7`, and since `hi >= 2^21 > 0`,
///   `ToInt32(hi + 0.5 +/- err) === hi | 0` for every `(A, B) in [0, 2^32 - 1]^2`.
///
/// `hi_low` MUST be truncated with `| 0` before adding any signed `Math.imul(a_lo, b_hi)` /
/// `Math.imul(a_hi, b_lo)` cross-terms so `+ 0.5` never biases negative sums toward zero.
fn inline_mul_pair(
    cx: &mut JsCx<'_>,
    stmts: &mut Vec<Stmt>,
    a: I64PairExpr,
    b: I64PairExpr,
) -> I64PairExpr {
    let al = a.lo.materialize(cx, stmts);
    let ah = if a.hi.is_zero() {
        discard_i32_effect(stmts, a.hi);
        Int32Expr::zero()
    } else {
        a.hi.materialize(cx, stmts)
    };
    let bl = b.lo.materialize(cx, stmts);
    let bh = if b.hi.is_zero() {
        discard_i32_effect(stmts, b.hi);
        Int32Expr::zero()
    } else {
        b.hi.materialize(cx, stmts)
    };

    let lo = imul_opt(al.clone(), bl.clone()).materialize(cx, stmts);
    let prod_f64 = jsast::binary(
        JsBinOp::Mul,
        al.clone().into_u32_expr(),
        bl.clone().into_u32_expr(),
    );
    let diff = jsast::binary(JsBinOp::Sub, prod_f64, lo.clone().into_u32_expr());
    let scaled = jsast::binary(JsBinOp::Mul, diff, jsast::num(INV_2_32));
    let hi_low = Int32Expr::wrap(jsast::binary(JsBinOp::Add, scaled, jsast::num(0.5)));

    let mut hi_terms: Vec<Int32Expr> = Vec::with_capacity(3);
    hi_terms.push(hi_low);
    let cross_a = imul_opt(ah, bl);
    if !cross_a.is_zero() {
        hi_terms.push(cross_a);
    }
    let cross_b = imul_opt(al, bh);
    if !cross_b.is_zero() {
        hi_terms.push(cross_b);
    }
    let hi = if hi_terms.len() == 1 {
        hi_terms.pop().expect("len 1")
    } else {
        let mut iter = hi_terms.into_iter().map(Int32Expr::into_expr);
        let first = iter.next().expect("non-empty");
        let sum = iter.fold(first, |acc, t| jsast::binary(JsBinOp::Add, acc, t));
        Int32Expr::wrap(sum)
    };
    I64PairExpr::new(lo, hi)
}

/// Computes a [`FreshPair`] for `Div` or `Rem`, folding constants and unsigned power-of-two
/// divisors inline and otherwise dispatching to a monomorphic, V8-inlinable fast-path helper
/// (`$__mires_i64_{sdiv,udiv,srem,urem}`).
pub fn div_rem_pair(
    cx: &mut JsCx<'_>,
    stmts: &mut Vec<Stmt>,
    signed: bool,
    is_rem: bool,
    a: I64PairExpr,
    b: I64PairExpr,
) -> FreshPair {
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
                    return FreshPair::settled(I64PairExpr::literal(u128::from(out)));
                }
            }
            if bv == 1 {
                if is_rem {
                    discard_pair_effects(stmts, a);
                    return FreshPair::settled(I64PairExpr::zero());
                }
                return FreshPair::settled(a);
            }
            if (!signed || a.hi.is_zero()) && bhi == 0 && (blo as u32).is_power_of_two() {
                let b_u32 = blo as u32;
                if is_rem {
                    discard_i32_effect(stmts, a.hi);
                    let mask = Int32Expr::lit((b_u32 - 1) as i32);
                    let res = bitwise_pair(
                        JsBinOp::BitAnd,
                        I64PairExpr::new(a.lo, Int32Expr::zero()),
                        I64PairExpr::new(mask, Int32Expr::zero()),
                    );
                    return FreshPair::settled(I64PairExpr::new(res.lo, Int32Expr::zero()));
                }
                return FreshPair::settled(shr_pair(
                    cx,
                    stmts,
                    false,
                    a,
                    jsast::num(f64::from(b_u32.trailing_zeros())),
                ));
            }
            if !signed && blo == 0 && (bhi as u32).is_power_of_two() {
                let bhi_u32 = bhi as u32;
                if is_rem {
                    let mask = Int32Expr::lit((bhi_u32 - 1) as i32);
                    let res = bitwise_pair(
                        JsBinOp::BitAnd,
                        I64PairExpr::new(a.hi, Int32Expr::zero()),
                        I64PairExpr::new(mask, Int32Expr::zero()),
                    );
                    return FreshPair::settled(I64PairExpr::new(a.lo, res.lo));
                }
                return FreshPair::settled(shr_pair(
                    cx,
                    stmts,
                    false,
                    a,
                    jsast::num(f64::from(32 + bhi_u32.trailing_zeros())),
                ));
            }
            // Compile-time small positive unsigned constant divisor `2 <= v <= 2^21`:
            // `(uah % v) * 2^32 + ual < 2^21 * 2^32 = 2^53`, which is 100% exact in IEEE-754 f64.
            if !signed
                && bhi == 0
                && cx.opts.is_optimized()
                && cx.opts.profile() != Some(Profile::ReleaseSize)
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
                        return FreshPair::settled(I64PairExpr::new(lo, Int32Expr::zero()));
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
                        return FreshPair::settled(I64PairExpr::new(rl, Int32Expr::zero()));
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
                    return FreshPair::settled(I64PairExpr::new(ql, qh));
                }
            }
        }
    }
    // Compile-time zero high halves prove both operands lie in `[0, 2^32 - 1]` (non-negative
    // even for signed `i64`), so division/remainder is a single JS 32-bit `/` or `%`.
    if a.hi.is_zero() && b.hi.is_zero() {
        discard_i32_effect(stmts, a.hi);
        discard_i32_effect(stmts, b.hi);
        let op = if is_rem { JsBinOp::Rem } else { JsBinOp::Div };
        let lo = Int32Expr::wrap(jsast::binary(
            op,
            a.lo.into_u32_expr(),
            b.lo.into_u32_expr(),
        ));
        return FreshPair::settled(I64PairExpr::new(lo, Int32Expr::zero()));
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
    let (bind, lo_name) = cx.temp_var(call);
    stmts.push(bind);
    FreshPair::volatile_hi(
        Int32Expr::ident(lo_name),
        Volatile::new(Int32Expr::ident(HELPER_HI)),
    )
}

/// Computes BOTH quotient and remainder for a fused same-block 64-bit `Div` + `Rem` pair on
/// identical operands, folding constants, power-of-two divisors, small unsigned constant divisors
/// (under non-`ReleaseSize` optimization), and 32-bit zero-high unsigned division inline, and
/// otherwise issuing ONE call to `$__mires_i64_{u,s}divrem`.
pub fn div_rem_both_pair(
    cx: &mut JsCx<'_>,
    stmts: &mut Vec<Stmt>,
    signed: bool,
    a: I64PairExpr,
    b: I64PairExpr,
) -> DivRemPairs {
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
                    return DivRemPairs {
                        quot: FreshPair::settled(I64PairExpr::literal(u128::from(q))),
                        rem: FreshPair::settled(I64PairExpr::literal(u128::from(r))),
                    };
                }
            }
            if bv == 1 {
                return DivRemPairs {
                    quot: FreshPair::settled(a),
                    rem: FreshPair::settled(I64PairExpr::zero()),
                };
            }
            if (!signed || a.hi.is_zero()) && bhi == 0 && (blo as u32).is_power_of_two() {
                let b_u32 = blo as u32;
                let a = a.materialize(cx, stmts);
                let q = shr_pair(
                    cx,
                    stmts,
                    false,
                    a.clone(),
                    jsast::num(f64::from(b_u32.trailing_zeros())),
                );
                let mask = Int32Expr::lit((b_u32 - 1) as i32);
                let r = bitwise_pair(
                    JsBinOp::BitAnd,
                    I64PairExpr::new(a.lo, Int32Expr::zero()),
                    I64PairExpr::new(mask, Int32Expr::zero()),
                );
                return DivRemPairs {
                    quot: FreshPair::settled(q),
                    rem: FreshPair::settled(I64PairExpr::new(r.lo, Int32Expr::zero())),
                };
            }
            if !signed && blo == 0 && (bhi as u32).is_power_of_two() {
                let bhi_u32 = bhi as u32;
                let a = a.materialize(cx, stmts);
                let q = shr_pair(
                    cx,
                    stmts,
                    false,
                    a.clone(),
                    jsast::num(f64::from(32 + bhi_u32.trailing_zeros())),
                );
                let mask = Int32Expr::lit((bhi_u32 - 1) as i32);
                let r = bitwise_pair(
                    JsBinOp::BitAnd,
                    I64PairExpr::new(a.hi, Int32Expr::zero()),
                    I64PairExpr::new(mask, Int32Expr::zero()),
                );
                return DivRemPairs {
                    quot: FreshPair::settled(q),
                    rem: FreshPair::settled(I64PairExpr::new(a.lo, r.lo)),
                };
            }
            // Compile-time small positive unsigned constant divisor `2 <= v <= 2^21`:
            // `(uah % v) * 2^32 + ual < 2^21 * 2^32 = 2^53` and `qlu * v < 2^53`, so both
            // quotient and remainder are 100% exact in IEEE-754 f64 with one division per limb.
            if !signed
                && bhi == 0
                && cx.opts.is_optimized()
                && cx.opts.profile() != Some(Profile::ReleaseSize)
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
                        return DivRemPairs {
                            quot: FreshPair::settled(I64PairExpr::new(ql, Int32Expr::zero())),
                            rem: FreshPair::settled(I64PairExpr::new(rl, Int32Expr::zero())),
                        };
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
                    return DivRemPairs {
                        quot: FreshPair::settled(I64PairExpr::new(ql, qh)),
                        rem: FreshPair::settled(I64PairExpr::new(rl, Int32Expr::zero())),
                    };
                }
            }
        }
    }
    if a.hi.is_zero() && b.hi.is_zero() {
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
        return DivRemPairs {
            quot: FreshPair::settled(I64PairExpr::new(ql, Int32Expr::zero())),
            rem: FreshPair::settled(I64PairExpr::new(rl, Int32Expr::zero())),
        };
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
    let (bind, qlo_name) = cx.temp_var(call);
    stmts.push(bind);
    DivRemPairs {
        quot: FreshPair::volatile_hi(
            Int32Expr::ident(qlo_name),
            Volatile::new(Int32Expr::ident(HELPER_HI)),
        ),
        rem: FreshPair::volatile_both(
            Volatile::new(Int32Expr::ident(HELPER_RL)),
            Volatile::new(Int32Expr::ident(HELPER_RH)),
        ),
    }
}

fn js_cmp_binop(op: BinaryOp) -> JsBinOp {
    match op {
        BinaryOp::Eq => JsBinOp::StrictEq,
        BinaryOp::Ne => JsBinOp::StrictNe,
        BinaryOp::Lt => JsBinOp::Lt,
        BinaryOp::Le => JsBinOp::Le,
        BinaryOp::Gt => JsBinOp::Gt,
        BinaryOp::Ge => JsBinOp::Ge,
        _ => unreachable!(),
    }
}

fn direct_bigint_cmp_operands(
    cx: &JsCx<'_>,
    signed: bool,
    a: &I64PairExpr,
    b: &I64PairExpr,
) -> Option<(Expr, Expr)> {
    let taint = &cx.env.i64_analysis.cross_sign_i64;
    match (a.as_unpacked_bigint(), b.as_unpacked_bigint()) {
        (Some(ax), Some(bx)) if taint.is_safe_bigint_expr(ax) && taint.is_safe_bigint_expr(bx) => {
            Some((ax.clone(), bx.clone()))
        }
        (Some(ax), None) if taint.is_safe_bigint_expr(ax) => b.const_u64().map(|bv| {
            (
                ax.clone(),
                value::wide_int_literal(signed, 64, u128::from(bv)),
            )
        }),
        (None, Some(bx)) if taint.is_safe_bigint_expr(bx) => a.const_u64().map(|av| {
            (
                value::wide_int_literal(signed, 64, u128::from(av)),
                bx.clone(),
            )
        }),
        _ => None,
    }
}

/// Computes a boolean comparison between two 64-bit [`I64PairExpr`]s.
pub fn cmp_pair(
    cx: &mut JsCx<'_>,
    stmts: &mut Vec<Stmt>,
    op: BinaryOp,
    signed: bool,
    a: I64PairExpr,
    b: I64PairExpr,
) -> Expr {
    if let (Some(av), Some(bv)) = (a.const_u64(), b.const_u64()) {
        let res = match op {
            BinaryOp::Eq => av == bv,
            BinaryOp::Ne => av != bv,
            BinaryOp::Lt => {
                if signed {
                    (av as i64) < (bv as i64)
                } else {
                    av < bv
                }
            }
            BinaryOp::Le => {
                if signed {
                    (av as i64) <= (bv as i64)
                } else {
                    av <= bv
                }
            }
            BinaryOp::Gt => {
                if signed {
                    (av as i64) > (bv as i64)
                } else {
                    av > bv
                }
            }
            BinaryOp::Ge => {
                if signed {
                    (av as i64) >= (bv as i64)
                } else {
                    av >= bv
                }
            }
            _ => unreachable!(),
        };
        return jsast::boolean(res);
    }

    if let Some((lhs_big, rhs_big)) = direct_bigint_cmp_operands(cx, signed, &a, &b) {
        return jsast::binary(js_cmp_binop(op), lhs_big, rhs_big);
    }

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

    let js_ord = match op {
        BinaryOp::Lt => JsBinOp::Lt,
        BinaryOp::Le => JsBinOp::Le,
        BinaryOp::Gt => JsBinOp::Gt,
        BinaryOp::Ge => JsBinOp::Ge,
        _ => unreachable!(),
    };
    let cmp_lo = |a_lo: Int32Expr, b_lo: Int32Expr| -> Expr {
        if syntactic_u31_max(a_lo.as_expr()).is_some()
            && syntactic_u31_max(b_lo.as_expr()).is_some()
        {
            jsast::binary(js_ord, a_lo.into_expr(), b_lo.into_expr())
        } else {
            jsast::binary(js_ord, a_lo.into_u32_expr(), b_lo.into_u32_expr())
        }
    };
    if let (Some(ah_c), Some(bh_c)) = (a.hi.const_val(), b.hi.const_val()) {
        discard_i32_effect(stmts, a.hi);
        discard_i32_effect(stmts, b.hi);
        if ah_c == bh_c {
            return cmp_lo(a.lo, b.lo);
        }
        discard_i32_effect(stmts, a.lo);
        discard_i32_effect(stmts, b.lo);
        let less_than = if signed {
            ah_c < bh_c
        } else {
            (ah_c as u32) < (bh_c as u32)
        };
        let res = match op {
            BinaryOp::Lt | BinaryOp::Le => less_than,
            BinaryOp::Gt | BinaryOp::Ge => !less_than,
            _ => unreachable!(),
        };
        return jsast::boolean(res);
    }

    let ah = a.hi.materialize(cx, stmts);
    let bh = b.hi.materialize(cx, stmts);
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
    let lo_cmp = cmp_lo(a.lo, b.lo);
    jsast::cond(hi_eq, hi_cmp, lo_cmp)
}

/// Converts two 64-bit [`I64PairExpr`]s into `Ordering` variants (`less`, `equal`, `greater`).
pub fn three_way_ordering(
    cx: &mut JsCx<'_>,
    stmts: &mut Vec<Stmt>,
    signed: bool,
    a: I64PairExpr,
    b: I64PairExpr,
    outcomes: OrderingExprs,
) -> Expr {
    let OrderingExprs {
        less,
        equal,
        greater,
    } = outcomes;
    if let (Some(av), Some(bv)) = (a.const_u64(), b.const_u64()) {
        let ord = if signed {
            (av as i64).cmp(&(bv as i64))
        } else {
            av.cmp(&bv)
        };
        return match ord {
            std::cmp::Ordering::Less => less,
            std::cmp::Ordering::Equal => equal,
            std::cmp::Ordering::Greater => greater,
        };
    }
    if let Some((lhs_big, rhs_big)) = direct_bigint_cmp_operands(cx, signed, &a, &b) {
        return jsast::cond(
            jsast::binary(JsBinOp::Lt, lhs_big.clone(), rhs_big.clone()),
            less,
            jsast::cond(jsast::binary(JsBinOp::Gt, lhs_big, rhs_big), greater, equal),
        );
    }
    if let (Some(ah_c), Some(bh_c)) = (a.hi.const_val(), b.hi.const_val()) {
        discard_i32_effect(stmts, a.hi);
        discard_i32_effect(stmts, b.hi);
        if ah_c != bh_c {
            discard_i32_effect(stmts, a.lo);
            discard_i32_effect(stmts, b.lo);
            let less_than = if signed {
                ah_c < bh_c
            } else {
                (ah_c as u32) < (bh_c as u32)
            };
            return if less_than { less } else { greater };
        }
        let al = a.lo.materialize(cx, stmts);
        let bl = b.lo.materialize(cx, stmts);
        let lo_lt = if syntactic_u31_max(al.as_expr()).is_some()
            && syntactic_u31_max(bl.as_expr()).is_some()
        {
            jsast::binary(JsBinOp::Lt, al.as_expr().clone(), bl.as_expr().clone())
        } else {
            jsast::binary(
                JsBinOp::Lt,
                al.clone().into_u32_expr(),
                bl.clone().into_u32_expr(),
            )
        };
        return jsast::cond(
            jsast::binary(JsBinOp::StrictNe, al.into_expr(), bl.into_expr()),
            jsast::cond(lo_lt, less, greater),
            equal,
        );
    }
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

/// Computes [`FreshOverflow`] for `AddWithOverflow`, `SubWithOverflow`, or `MulWithOverflow`.
pub fn with_overflow_pair(
    cx: &mut JsCx<'_>,
    stmts: &mut Vec<Stmt>,
    op: BinaryOp,
    signed: bool,
    a: I64PairExpr,
    b: I64PairExpr,
) -> FreshOverflow {
    match op {
        BinaryOp::AddWithOverflow => {
            let a = a.materialize(cx, stmts);
            let b = b.materialize(cx, stmts);
            let lo = Int32Expr::wrap(jsast::binary(
                JsBinOp::Add,
                a.lo.as_expr().clone(),
                b.lo.into_expr(),
            ))
            .bind_temp(cx, stmts);
            let c0 = Int32Expr::from_bool(jsast::binary(
                JsBinOp::Lt,
                lo.clone().into_u32_expr(),
                a.lo.into_u32_expr(),
            ))
            .bind_temp(cx, stmts);
            let hi = Int32Expr::wrap(jsast::binary(
                JsBinOp::Add,
                jsast::binary(JsBinOp::Add, a.hi.as_expr().clone(), b.hi.as_expr().clone()),
                c0.as_expr().clone(),
            ))
            .bind_temp(cx, stmts);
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
            FreshOverflow::settled(I64PairExpr::new(lo, hi), ovf)
        }
        BinaryOp::SubWithOverflow => {
            let a = a.materialize(cx, stmts);
            let b = b.materialize(cx, stmts);
            let lo = Int32Expr::wrap(jsast::binary(
                JsBinOp::Sub,
                a.lo.as_expr().clone(),
                b.lo.as_expr().clone(),
            ))
            .bind_temp(cx, stmts);
            let b0 = Int32Expr::from_bool(jsast::binary(
                JsBinOp::Lt,
                a.lo.into_u32_expr(),
                b.lo.into_u32_expr(),
            ))
            .bind_temp(cx, stmts);
            let hi = Int32Expr::wrap(jsast::binary(
                JsBinOp::Sub,
                jsast::binary(JsBinOp::Sub, a.hi.as_expr().clone(), b.hi.as_expr().clone()),
                b0.as_expr().clone(),
            ))
            .bind_temp(cx, stmts);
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
            FreshOverflow::settled(I64PairExpr::new(lo, hi), ovf)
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
            let (bind_lo, lo_name) = cx.temp_var(call);
            stmts.push(bind_lo);
            FreshOverflow {
                pair: FreshPair::volatile_hi(
                    Int32Expr::ident(lo_name),
                    Volatile::new(Int32Expr::ident(HELPER_HI)),
                ),
                ovf: FreshBool::volatile(Volatile::new(jsast::id(HELPER_OVF))),
            }
        }
        _ => unreachable!(),
    }
}

/// Computes [`I64PairExpr`] for `saturating_add` / `saturating_sub`.
pub fn saturating_pair(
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
    let (res, ovf) = with_overflow_pair(cx, stmts, op, signed, a, b).settle(cx, stmts);
    let ovf = materialize(cx, stmts, ovf);
    let hi = res.hi.materialize(cx, stmts);
    if !signed {
        let sat = Int32Expr::lit(if add { -1 } else { 0 });
        return I64PairExpr::new(
            Int32Expr::cond(ovf.clone(), sat.clone(), res.lo),
            Int32Expr::cond(ovf, sat, hi),
        );
    }
    // Signed overflow wrapped sign: `r_hi < 0` => positive overflow => `i64::MAX` `(-1, 2147483647)`.
    // `r_hi >= 0` => negative overflow => `i64::MIN` `(0, -2147483648)`.
    let sign_mask = Int32Expr::shr(hi.as_expr().clone(), jsast::num(31.0)).materialize(cx, stmts);
    let sat_lo = sign_mask.clone();
    let sat_hi = Int32Expr::bit_xor(sign_mask.into_expr(), jsast::num(f64::from(i32::MIN)));
    I64PairExpr::new(
        Int32Expr::cond(ovf.clone(), sat_lo, res.lo),
        Int32Expr::cond(ovf, sat_hi, hi),
    )
}

/// Computes [`I64PairExpr`] for `integer_min` / `integer_max`.
pub fn min_max_pair(
    cx: &mut JsCx<'_>,
    stmts: &mut Vec<Stmt>,
    is_max: bool,
    signed: bool,
    a: I64PairExpr,
    b: I64PairExpr,
) -> I64PairExpr {
    let a = a.materialize(cx, stmts);
    let b = b.materialize(cx, stmts);
    let cmp_op = if is_max { BinaryOp::Gt } else { BinaryOp::Lt };
    let cmp = cmp_pair(cx, stmts, cmp_op, signed, a.clone(), b.clone());
    let pick_a = materialize(cx, stmts, cmp);
    I64PairExpr::new(
        Int32Expr::cond(pick_a.clone(), a.lo, b.lo),
        Int32Expr::cond(pick_a, a.hi, b.hi),
    )
}
