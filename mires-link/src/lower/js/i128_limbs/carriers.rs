//! Zero-cost 4-limb `Int32` expression carrier ([`I128LimbsExpr`]), canonical `BigInt`
//! pack/unpack conversions, narrower-integer conversions, and cycle-safe 4-lane parallel
//! assignment.

use mires_jsast::jsast::{self, BinOp as JsBinOp, Expr, Stmt};

use super::super::i64_pair::{BigIntExpr, I64PairExpr, Int32Expr};
use super::super::{ast_util, JsCx};

/// The `[l0, l1, l2, l3]` variable names for a named 128-bit SSA binding or temporary.
pub fn limb_names(base: &str) -> [String; 4] {
    [
        format!("{base}$l0"),
        format!("{base}$l1"),
        format!("{base}$l2"),
        format!("{base}$l3"),
    ]
}

/// Zero-cost carrier for a 128-bit integer lowered as four little-endian normalized signed-`Int32`
/// lanes `[l0, l1, l2, l3]` (bits `0..32`, `32..64`, `64..96`, `96..128`).
#[derive(Clone, Debug, PartialEq)]
pub struct I128LimbsExpr(pub [Int32Expr; 4]);

impl I128LimbsExpr {
    #[inline]
    #[must_use]
    pub fn new(lanes: [Int32Expr; 4]) -> Self {
        Self(lanes)
    }

    #[inline]
    #[must_use]
    pub fn from_array([l0, l1, l2, l3]: [Expr; 4]) -> Self {
        Self([
            Int32Expr::from_i32(l0),
            Int32Expr::from_i32(l1),
            Int32Expr::from_i32(l2),
            Int32Expr::from_i32(l3),
        ])
    }

    #[inline]
    #[must_use]
    pub fn into_array(self) -> [Expr; 4] {
        let [l0, l1, l2, l3] = self.0;
        [
            l0.into_expr(),
            l1.into_expr(),
            l2.into_expr(),
            l3.into_expr(),
        ]
    }

    #[inline]
    #[must_use]
    pub fn literal(raw: u128) -> Self {
        Self([
            Int32Expr::lit((raw as u32) as i32),
            Int32Expr::lit(((raw >> 32) as u32) as i32),
            Int32Expr::lit(((raw >> 64) as u32) as i32),
            Int32Expr::lit(((raw >> 96) as u32) as i32),
        ])
    }

    #[inline]
    #[must_use]
    pub fn zero() -> Self {
        Self([
            Int32Expr::zero(),
            Int32Expr::zero(),
            Int32Expr::zero(),
            Int32Expr::zero(),
        ])
    }

    #[inline]
    #[must_use]
    pub fn const_u128(&self) -> Option<u128> {
        let l0 = u128::from(self.0[0].const_val()? as u32);
        let l1 = u128::from(self.0[1].const_val()? as u32);
        let l2 = u128::from(self.0[2].const_val()? as u32);
        let l3 = u128::from(self.0[3].const_val()? as u32);
        Some(l0 | (l1 << 32) | (l2 << 64) | (l3 << 96))
    }

    #[inline]
    #[must_use]
    pub fn is_zero(&self) -> bool {
        self.0.iter().all(Int32Expr::is_zero)
    }

    #[inline]
    #[must_use]
    pub fn is_one(&self) -> bool {
        self.0[0].const_val() == Some(1)
            && self.0[1].is_zero()
            && self.0[2].is_zero()
            && self.0[3].is_zero()
    }

    #[inline]
    #[must_use]
    pub fn materialize(self, cx: &mut JsCx<'_>, stmts: &mut Vec<Stmt>) -> Self {
        let [l0, l1, l2, l3] = self.0;
        Self([
            l0.materialize(cx, stmts),
            l1.materialize(cx, stmts),
            l2.materialize(cx, stmts),
            l3.materialize(cx, stmts),
        ])
    }

    /// Zero-extends a 64-bit `(lo, hi)` pair into `[lo, hi, 0, 0]`.
    #[inline]
    #[must_use]
    pub fn from_i64_pair_zext(pair: I64PairExpr) -> Self {
        Self([pair.lo, pair.hi, Int32Expr::zero(), Int32Expr::zero()])
    }

    /// Sign-extends a 64-bit `(lo, hi)` pair into `[lo, hi, hi >> 31, hi >> 31]`.
    #[must_use]
    pub fn from_i64_pair_sext(cx: &mut JsCx<'_>, stmts: &mut Vec<Stmt>, pair: I64PairExpr) -> Self {
        if let Some(h) = pair.hi.const_val() {
            let sign = Int32Expr::lit(h >> 31);
            return Self([pair.lo, pair.hi, sign.clone(), sign]);
        }
        let hi = pair.hi.materialize(cx, stmts);
        let sign = Int32Expr::from_i32(jsast::binary(
            JsBinOp::Shr,
            hi.as_expr().clone(),
            jsast::num(31.0),
        ))
        .materialize(cx, stmts);
        Self([pair.lo, hi, sign.clone(), sign])
    }

    /// Truncates `[l0, l1, l2, l3]` to a 64-bit `(l0, l1)` pair, preserving any side effects on
    /// dropped upper limbs.
    #[must_use]
    pub fn into_i64_pair(self, stmts: &mut Vec<Stmt>) -> I64PairExpr {
        let [l0, l1, l2, l3] = self.0;
        discard_i32_effect(stmts, l2);
        discard_i32_effect(stmts, l3);
        I64PairExpr::new(l0, l1)
    }

    /// Zero-extends a 32-bit signed-`Int32` expression into `[lo, 0, 0, 0]`.
    #[inline]
    #[must_use]
    pub fn from_i32_zext(lo: Int32Expr) -> Self {
        Self([lo, Int32Expr::zero(), Int32Expr::zero(), Int32Expr::zero()])
    }

    /// Sign-extends a 32-bit signed-`Int32` expression into `[lo, lo >> 31, lo >> 31, lo >> 31]`.
    #[must_use]
    pub fn from_i32_sext(cx: &mut JsCx<'_>, stmts: &mut Vec<Stmt>, lo: Int32Expr) -> Self {
        if let Some(v) = lo.const_val() {
            let sign = Int32Expr::lit(v >> 31);
            return Self([lo, sign.clone(), sign.clone(), sign]);
        }
        let lo = lo.materialize(cx, stmts);
        let sign = Int32Expr::from_i32(jsast::binary(
            JsBinOp::Shr,
            lo.as_expr().clone(),
            jsast::num(31.0),
        ))
        .materialize(cx, stmts);
        Self([lo, sign.clone(), sign.clone(), sign])
    }

    /// Unpacks a trivial canonical 128-bit `BigInt` expression into signed-`Int32` limbs.
    /// Uses `jsast::bigint(32u32 / 64u32 / 96u32)` so ES2018 constant hoisting handles them cleanly.
    #[must_use]
    pub fn unpack_bigint(src: BigIntExpr) -> Self {
        let s = src.into_expr();
        let as_int32 = |arg: Expr| {
            Int32Expr::wrap(jsast::to_number(jsast::call(
                jsast::member(jsast::id("BigInt"), "asIntN"),
                vec![jsast::num(32.0), arg],
            )))
        };
        let l0 = as_int32(s.clone());
        let l1 = as_int32(jsast::binary(JsBinOp::Shr, s.clone(), jsast::bigint(32u32)));
        let l2 = as_int32(jsast::binary(JsBinOp::Shr, s.clone(), jsast::bigint(64u32)));
        let l3 = as_int32(jsast::binary(JsBinOp::Shr, s, jsast::bigint(96u32)));
        Self([l0, l1, l2, l3])
    }

    /// Packs normalized signed-`Int32` limbs `[l0, l1, l2, l3]` into a canonical 128-bit `BigInt`,
    /// eliding leading droppable zero limbs.
    ///
    /// Soundness invariant: ONLY limb 3 carries bit 127 (the sign bit of `i128`). Limbs 0, 1, 2
    /// MUST ALWAYS be widened via `>>> 0` even when `signed == true` and limb 3 is elided as zero,
    /// otherwise a positive `i128` with bit 95 set would be mis-signed negative.
    #[must_use]
    pub fn into_bigint(self, signed: bool) -> BigIntExpr {
        if let Some(raw) = self.const_u128() {
            let lit = if signed {
                jsast::bigint(raw as i128)
            } else {
                jsast::bigint(raw)
            };
            return BigIntExpr::from_bigint(lit);
        }
        let [l0, l1, l2, l3] = self.0;
        let is_droppable_zero =
            |lane: &Int32Expr| lane.is_zero() && jsast::is_droppable(lane.as_expr());
        let limbs = [l0, l1, l2, l3];
        let mut top = 3usize;
        while top > 0 && is_droppable_zero(&limbs[top]) {
            top -= 1;
        }
        let mut lanes = limbs.into_iter().take(top + 1);
        let mut parts: Vec<Expr> = Vec::with_capacity(top + 1);
        for idx in 0..=top {
            let lane = lanes.next().expect("idx <= top");
            if idx < top && is_droppable_zero(&lane) {
                continue;
            }
            let word = if idx == 3 && signed {
                lane.into_expr()
            } else {
                lane.into_u32_expr()
            };
            let big = jsast::call(jsast::id("BigInt"), vec![word]);
            let term = match idx {
                0 => big,
                1 => jsast::binary(JsBinOp::Shl, big, jsast::bigint(32u32)),
                2 => jsast::binary(JsBinOp::Shl, big, jsast::bigint(64u32)),
                3 => jsast::binary(JsBinOp::Shl, big, jsast::bigint(96u32)),
                _ => unreachable!(),
            };
            parts.push(term);
        }
        let mut iter = parts.into_iter().rev();
        let first = iter.next().expect("at least limb 0");
        let combined = iter.fold(first, |acc, part| jsast::binary(JsBinOp::BitOr, acc, part));
        BigIntExpr::from_bigint(combined)
    }
}

pub fn literal_limbs(raw: u128) -> [Expr; 4] {
    I128LimbsExpr::literal(raw).into_array()
}

pub fn materialize_limbs(cx: &mut JsCx<'_>, stmts: &mut Vec<Stmt>, limbs: [Expr; 4]) -> [Expr; 4] {
    I128LimbsExpr::from_array(limbs)
        .materialize(cx, stmts)
        .into_array()
}

pub fn pack_bigint(signed: bool, limbs: [Expr; 4]) -> Expr {
    I128LimbsExpr::from_array(limbs)
        .into_bigint(signed)
        .into_expr()
}

pub fn unpack_bigint_exprs(src: Expr) -> [Expr; 4] {
    I128LimbsExpr::unpack_bigint(BigIntExpr::from_bigint(src)).into_array()
}

pub fn unpack_bigint_stmts(cx: &mut JsCx<'_>, stmts: &mut Vec<Stmt>, src: Expr) -> [Expr; 4] {
    let trivial = BigIntExpr::from_bigint(src).materialize(cx, stmts);
    I128LimbsExpr::unpack_bigint(trivial).into_array()
}

/// Assigns 4 limbs into `dst` without clobbering any lane still read by another lane's RHS.
///
/// Uses Kahn topological ordering for pure expressions (zero temps on DAG updates such as shifts,
/// additions, and straight copies, minimal temps on swap/rotation cycles), and preserves strict
/// left-to-right side-effect evaluation order whenever any RHS contains a call.
pub fn emit_assign_limbs_typed(
    cx: &mut JsCx<'_>,
    stmts: &mut Vec<Stmt>,
    dst: [&str; 4],
    limbs: I128LimbsExpr,
) {
    let mut srcs = limbs.into_array();
    let mut pending = [false; 4];
    let mut any_call = false;
    for i in 0..4 {
        if matches!(&srcs[i], Expr::Ident(name) if name == dst[i]) {
            continue;
        }
        pending[i] = true;
        if ast_util::expr_has_call(&srcs[i]) {
            any_call = true;
        }
    }
    if !pending.iter().any(|&p| p) {
        return;
    }
    if any_call {
        for i in 0..4 {
            if !pending[i] {
                continue;
            }
            let later_reads_dst =
                (i + 1..4).any(|j| pending[j] && ast_util::expr_mentions_ident(&srcs[j], dst[i]));
            if later_reads_dst {
                let expr = std::mem::replace(&mut srcs[i], jsast::num(0.0));
                let (bind, tmp) = cx.temp(expr);
                stmts.push(bind);
                srcs[i] = tmp;
            } else {
                let expr = std::mem::replace(&mut srcs[i], jsast::num(0.0));
                stmts.push(jsast::assign_stmt(jsast::AssignTarget::ident(dst[i]), expr));
                pending[i] = false;
            }
        }
        for i in 0..4 {
            if pending[i] {
                let expr = std::mem::replace(&mut srcs[i], jsast::num(0.0));
                stmts.push(jsast::assign_stmt(jsast::AssignTarget::ident(dst[i]), expr));
            }
        }
        return;
    }

    while pending.iter().any(|&p| p) {
        let ready = (0..4).find(|&i| {
            pending[i]
                && !(0..4).any(|j| {
                    j != i && pending[j] && ast_util::expr_mentions_ident(&srcs[j], dst[i])
                })
        });
        if let Some(i) = ready {
            let expr = std::mem::replace(&mut srcs[i], jsast::num(0.0));
            stmts.push(jsast::assign_stmt(jsast::AssignTarget::ident(dst[i]), expr));
            pending[i] = false;
            continue;
        }
        // Every remaining lane's destination is read by another pending RHS (cycle or clique).
        // Materializing one pending RHS that references another pending destination strictly
        // removes at least one cross-edge and guarantees termination in <= 4 iterations.
        let breaker = (0..4)
            .find(|&k| {
                pending[k]
                    && (0..4).any(|j| {
                        j != k && pending[j] && ast_util::expr_mentions_ident(&srcs[k], dst[j])
                    })
            })
            .expect("invariant: cycle in pending 4-lane assignment must have cross-edge");
        let expr = std::mem::replace(&mut srcs[breaker], jsast::num(0.0));
        let (bind, tmp) = cx.temp(expr);
        stmts.push(bind);
        srcs[breaker] = tmp;
    }
}

pub fn emit_assign_limbs(
    cx: &mut JsCx<'_>,
    stmts: &mut Vec<Stmt>,
    dst: [&str; 4],
    limbs: [Expr; 4],
) {
    emit_assign_limbs_typed(cx, stmts, dst, I128LimbsExpr::from_array(limbs));
}

pub(super) fn discard_effect(stmts: &mut Vec<Stmt>, expr: Expr) {
    if !jsast::is_droppable(&expr) {
        stmts.push(Stmt::ExprStmt(expr));
    }
}

pub(super) fn discard_i32_effect(stmts: &mut Vec<Stmt>, expr: Int32Expr) {
    discard_effect(stmts, expr.into_expr());
}

pub(super) fn discard_limbs_effects(stmts: &mut Vec<Stmt>, limbs: I128LimbsExpr) {
    for lane in limbs.0 {
        discard_i32_effect(stmts, lane);
    }
}

pub(super) fn keep_effect_i32(dropped: Expr, val: Int32Expr) -> Int32Expr {
    if jsast::is_droppable(&dropped) {
        val
    } else {
        Int32Expr::from_i32(jsast::seq(vec![dropped, val.into_expr()]))
    }
}
